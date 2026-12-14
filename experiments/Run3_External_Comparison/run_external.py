import csv
import json
import msvcrt
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from stage_cohort import ARCHIVE, CASES, ROOT, WORK, ZIP_MD5, digest

CODE = ROOT / "BraTS_Run2_MultiSeed_Pipeline" / "Run2_Code"
sys.path.insert(0, str(CODE))
import config
from evaluate import build_model
from metrics import decode_regions, postprocess_prediction, score_case
from preprocessing import preprocess_case
from swinunetr_model import load_checkpoint
from trainer import DEFAULT_SW_BATCH, predict_probs

OUT = WORK / "brats_africa_v2"
PATCH = (96, 96, 96)
OVERLAP = 0.70
THRESHOLDS = (0.50, 0.50, 0.60)
WT_COMPONENT = ET_COMPONENT = 150
ET_TOTAL = 200
SMALL_ET = 500
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
FLIPS = tuple(tuple(a) for a in config.TTA_FLIP_AXES)
DICE = ("dice_wt", "dice_tc", "dice_et", "dice_mean")
PREPROCESSING = config.preprocessing_settings()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def status(state, **details):
    write_json(OUT / "status.json", {"status": state, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **details})


def arm_paths():
    dirs = {"reference": ROOT / "archive/Run1_20261203/model/finetune"}
    for seed in range(2027, 2032):
        dirs[f"seed_{seed}"] = ROOT / f"experiments/Run2_FiveSeeds/seed_{seed}/model/finetune_et"
    return {arm: [folder / f"swinunetr_cbam_{which}.pth" for which in ("best", "last")] for arm, folder in dirs.items()}


def freeze(intake, arms):
    for case in intake["cases"]:
        for modality, sha in case["files_sha256"].items():
            path = CASES / case["case"] / f"{case['case']}_{modality.upper()}.nii.gz"
            if digest(path) != sha:
                raise ValueError(f"Cohort input modified after intake: {path.name}")
    manifest = {
        "cohort": intake["cohort"],
        "archive_md5": ZIP_MD5,
        "intake_sha256": digest(WORK / "cohort_intake.json"),
        "independence": intake["overlap_check"],
        "case_ids": [c["case"] for c in intake["cases"]],
        "label_mapping": {"0": "background", "1": "non-enhancing core", "2": "FLAIR abnormality", "3": "enhancing tumor"},
        "software_sha256": {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), *[CODE / n for n in (
            "config.py", "preprocessing.py", "trainer.py", "evaluate.py", "metrics.py", "swinunetr_model.py")]]},
        "arms": {name: [{"file": str(path.relative_to(ROOT)), "sha256": digest(path)} for path in paths]
                 for name, paths in arms.items()},
        "preprocessing": PREPROCESSING,
        "crop_source": "image-only",
        "roi": list(PATCH),
        "overlap": OVERLAP,
        "window_mode": "gaussian",
        "tta_axes": [list(a) for a in FLIPS],
        "thresholds": list(THRESHOLDS),
        "postprocessing": {"min_wt_component": WT_COMPONENT, "min_et_component": ET_COMPONENT,
                           "min_total_et": ET_TOTAL, "fill_holes": True},
        "lesion_scoring": "ET 26-connected components; one-to-one maximum-cardinality overlap matching, ties prefer total IoU",
        "exploratory_small_et_below_mm3": SMALL_ET,
        "hd95_units": "mm on 1 mm grid",
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    path = OUT / "frozen_manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
            raise ValueError("The frozen run inputs changed. Use a separate output for a different experiment.")
    else:
        write_json(path, manifest)


def lesion_counts(prediction, target_components, reference_sizes):
    predicted_components, n_pred = ndimage.label(prediction == 3, structure=CONNECTIVITY)
    n_ref = len(reference_sizes)
    overlap = (target_components > 0) & (predicted_components > 0)
    matches = np.array([], dtype=int)
    if overlap.any():
        pred_sizes = np.bincount(predicted_components.ravel())[1:]
        pair_ids = (target_components[overlap].astype(np.int64) - 1) * n_pred + predicted_components[overlap] - 1
        intersections = np.bincount(pair_ids, minlength=n_ref * n_pred).reshape(n_ref, n_pred)
        union = reference_sizes[:, None] + pred_sizes[None, :] - intersections

        quality = (intersections > 0) * (min(n_ref, n_pred) + 1 + intersections / union)
        truth_idx, pred_idx = linear_sum_assignment(quality, maximize=True)
        matches = truth_idx[intersections[truth_idx, pred_idx] > 0]
    return {
        "et_reference_lesions": n_ref,
        "et_detected_lesions": int(matches.size),
        "et_false_positive_lesions": int(n_pred - matches.size),
        "small_et_reference_lesions": int(np.count_nonzero(reference_sizes < SMALL_ET)),
        "small_et_detected_lesions": int(np.count_nonzero(reference_sizes[matches] < SMALL_ET)),
        "et_reference_present": bool(n_ref),
        "et_prediction_present": bool(n_pred),
    }


def save_mask(path, label, reference):
    temp = path.with_name(path.name.removesuffix(".nii.gz") + ".tmp.nii.gz")
    h = reference.header.copy()
    h.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(label, reference.affine, header=h), temp)
    temp.replace(path)


@torch.inference_mode()
def evaluate_case(case, models, target):
    folder = CASES / case
    array, _, meta = preprocess_case(str(folder), case, PREPROCESSING, with_label=False)
    if not np.isfinite(array).all() or not np.any(array):
        raise ValueError(f"Degenerate image preprocessing output for {case}.")
    image = torch.from_numpy(array[None]).to("cuda")
    del array
    probs = None
    for model in models:
        p = predict_probs(model, image, PATCH, DEFAULT_SW_BATCH, OVERLAP, "gaussian", FLIPS)[0].cpu()
        if probs is None:
            probs = p
        else:
            probs += p
    probs /= len(models)
    if not torch.isfinite(probs).all():
        raise ValueError(f"Non-finite prediction for {case}.")
    region_crop = decode_regions(probs, *THRESHOLDS)
    del probs, image, p

    ref = nib.load(folder / f"{case}_SEG.nii.gz")
    truth = np.asarray(ref.dataobj, dtype=np.uint8)
    before = np.zeros(ref.shape, dtype=np.uint8)
    before[tuple(slice(lo, hi) for lo, hi in meta["bbox"])] = region_crop
    final = postprocess_prediction(before, min_component_vox=WT_COMPONENT, et_min_voxels=ET_TOTAL,
                                       fill_holes=True, et_min_component_vox=ET_COMPONENT)
    components, _ = ndimage.label(truth == 3, structure=CONNECTIVITY)
    sizes = np.bincount(components.ravel())[1:]
    row = {"case": case}
    for stage, mask in (("pre_filter", before), ("final", final)):
        metrics = score_case(mask, truth, compute_hd95=(stage == "final"), spacing=(1., 1., 1.))
        if stage == "pre_filter":
            metrics = {key: metrics[key] for key in DICE}
        row.update({f"{stage}_{key}": float(val) if np.isfinite(val) else None for key, val in metrics.items()})
        row.update({f"{stage}_{k}": v for k, v in lesion_counts(mask, components, sizes).items()})
        save_mask(target / f"{case}_{stage}.nii.gz", mask, ref)
    write_json(target / f"{case}.json", row)
    return row


def summarize_arm(arm, rows):
    path = OUT / arm / "per_case.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"cases": len(rows)}
    for stage in ("pre_filter", "final"):
        values = {}
        stats = DICE if stage == "pre_filter" else (*DICE, "hd95")
        for key in stats:
            x = [r[f"{stage}_{key}"] for r in rows if r[f"{stage}_{key}"] is not None]
            values[key] = float(np.mean(x)) if x else None
        for prefix in ("et", "small_et"):
            denominator = sum(r[f"{stage}_{prefix}_reference_lesions"] for r in rows)
            detected = sum(r[f"{stage}_{prefix}_detected_lesions"] for r in rows)
            values[f"{prefix}_reference_lesions"] = denominator
            values[f"{prefix}_detected_lesions"] = detected
            values[f"{prefix}_lesion_sensitivity"] = detected / denominator if denominator else None
        values["et_false_positive_lesions_per_scan"] = sum(r[f"{stage}_et_false_positive_lesions"] for r in rows) / len(rows)
        summary[stage] = values
    write_json(OUT / arm / "summary.json", summary)
    return summary


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this full-volume comparison.")
    intake = json.loads((WORK / "cohort_intake.json").read_text(encoding="utf-8"))
    if intake["archive_md5"] != ZIP_MD5 or intake["overlap_check"]["exact_t1c_file_matches"]:
        raise ValueError("Cohort intake did not clear the explicit overlap checks.")
    case_ids = [c["case"] for c in intake["cases"]]
    if len(case_ids) != 60 or len(set(case_ids)) != 60:
        raise ValueError("Expected 60 distinct BraTS-Africa cases.")
    arms = arm_paths()
    status("checking_inputs", case_count=len(case_ids), total_inferences=len(arms) * len(case_ids))
    freeze(intake, arms)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    totals = {}
    done = 0
    for arm, paths in arms.items():
        target = OUT / arm / "predictions"
        target.mkdir(parents=True, exist_ok=True)
        complete = {case for case in case_ids if (target / f"{case}.json").is_file()
                    and all((target / f"{case}_{s}.nii.gz").is_file() for s in ("pre_filter", "final"))}
        models = []
        if len(complete) < len(case_ids):
            status("loading_checkpoints", arm=arm, arm_completed=len(complete), total_completed=done + len(complete),
                   total_inferences=len(arms) * len(case_ids))
            for path in paths:
                model = build_model(device="cuda")
                _, missing, skipped = load_checkpoint(model, str(path), map_location="cpu")
                if missing or skipped:
                    raise ValueError(f"Checkpoint did not load exactly: {path.name}")
                models.append(model.eval())
        rows = []
        for case in case_ids:
            if case in complete:
                row = json.loads((target / f"{case}.json").read_text(encoding="utf-8"))
                if row["case"] != case:
                    raise ValueError(f"Unexpected case record for {case}.")
            else:
                status("evaluating", arm=arm, case=case, arm_completed=len(complete),
                       total_completed=done + len(complete), total_inferences=len(arms) * len(case_ids))
                start = time.monotonic()
                row = evaluate_case(case, models, target)
                complete.add(case)
                print(f"[{arm}] {len(complete):02d}/{len(case_ids)} {case} ({time.monotonic() - start:.1f}s)", flush=True)
            rows.append(row)
        totals[arm] = summarize_arm(arm, rows)
        done += len(rows)
        models.clear()
        torch.cuda.empty_cache()
        print(f"[{arm}] complete", flush=True)
    write_json(OUT / "summary.json", totals)
    status("complete", total_completed=done, total_inferences=done)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "process.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run()
        except Exception as error:
            status("failed", error_type=type(error).__name__, error=str(error))
            raise


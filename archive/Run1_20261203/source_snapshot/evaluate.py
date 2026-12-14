import os
import sys
import csv
import json
import time
import argparse
import itertools
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from metrics import postprocess_prediction, score_case, decode

DICE_KEYS = ("dice_wt", "dice_tc", "dice_et", "dice_mean")


def build_model(old_model=False, device="cpu"):
    from swinunetr_model import get_swinunetr_hybrid
    if old_model:
        return get_swinunetr_hybrid(in_channels=4, out_channels=4, feature_size=48,
                                    device=device, full_res_head=False)
    return get_swinunetr_hybrid(out_channels=4, feature_size=48, device=device)


def _summ(rows):
    keys = list(DICE_KEYS) + ["hd95_wt", "hd95_tc", "hd95_et", "hd95"]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


def _print_table(results):
    print("\n{:<10} {:>7} {:>7} {:>7} {:>9} {:>8} {:>8} {:>8}".format(
        "stage", "WT", "TC", "ET", "MEAN", "HD95wt", "HD95tc", "HD95et"))
    for stage, s in results.items():
        print("{:<10} {:>7.4f} {:>7.4f} {:>7.4f} {:>9.4f} {:>8.2f} {:>8.2f} {:>8.2f}".format(
            stage, s["dice_wt"], s["dice_tc"], s["dice_et"], s["dice_mean"],
            s["hd95_wt"], s["hd95_tc"], s["hd95_et"]))


def et_report(per_case, path):
    neg = [r for r in per_case if r["gt_et_vox"] == 0]
    pos = [r for r in per_case if r["gt_et_vox"] > 0]
    lines = [f"ET analysis ({len(per_case)} cases)",
             f"  ET-negative cases (no ET in GT): {len(neg)}"]
    if neg:
        fp = [r for r in neg if r["final_pred_et_vox"] > 0]
        lines.append(f"    false-positive ET after post-proc: {len(fp)} "
                     f"(each of these scores ET Dice 0 instead of 1)")
    if pos:
        d = np.array([r["final_dice_et"] for r in pos])
        lines.append(f"  ET-positive cases: {len(pos)} | ET Dice mean {d.mean():.4f}, "
                     f"median {np.median(d):.4f}")
        small = [r for r in pos if r["gt_et_vox"] < 500]
        if small:
            lines.append(f"    tiny ET (<500 vox): {len(small)} cases, mean ET Dice "
                         f"{np.mean([r['final_dice_et'] for r in small]):.4f}")
        missed = [r for r in pos if r["final_pred_et_vox"] == 0]
        lines.append(f"    ET completely missed: {len(missed)}")
    worst = sorted(per_case, key=lambda r: r["final_dice_et"])[:10]
    lines.append("  10 worst ET cases (case, ET Dice, GT ET vox, pred ET vox):")
    for r in worst:
        lines.append(f"    {r['case']:<28} {r['final_dice_et']:.3f} {r['gt_et_vox']:>8} {r['final_pred_et_vox']:>8}")
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(path, "w") as f:
        f.write(txt + "\n")


@torch.no_grad()
def evaluate_checkpoint(ckpt, data_dir=None, val_loader=None, out_dir="report/eval",
                        overlap=None, tta=True, sweep=False, old_model=False,
                        max_cases=None, hd95=True, decode_mode=None, t_et=None,
                        min_comp=None, et_min=None, fill_holes=None, roi_size=None):
    from trainer import predict_probs, DEFAULT_ROI_SIZE, DEFAULT_SW_BATCH
    from swinunetr_model import load_checkpoint

    ckpts = ckpt if isinstance(ckpt, (list, tuple)) else [ckpt]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    overlap = config.SW_OVERLAP if overlap is None else overlap
    decode_mode = config.DECODE_MODE if decode_mode is None else decode_mode
    t_et = config.T_ET if t_et is None else t_et
    min_comp = config.MIN_COMPONENT_VOX if min_comp is None else min_comp
    et_min = config.ET_MIN_VOXELS if et_min is None else et_min
    fill_holes = config.FILL_HOLES if fill_holes is None else fill_holes
    os.makedirs(out_dir, exist_ok=True)
    status_path = os.path.join(out_dir, "evaluation_status.json")

    def write_status(status, **details):
        payload = {"status": status, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "checkpoints": [os.path.abspath(str(c)) for c in ckpts], **details}
        tmp_path = status_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, status_path)

    write_status("running", data_dir=os.path.abspath(data_dir or config.BRATS2023_VAL))
    if roi_size is None:

        roi_size = DEFAULT_ROI_SIZE
        pj = os.path.join(os.path.dirname(os.path.abspath(ckpts[0])), "patch_size.json")
        try:
            with open(pj) as f:
                roi_size = tuple(json.load(f)["patch_size"])
        except Exception:
            pass
    roi_size = tuple(int(v) for v in roi_size)

    models = []
    for c in ckpts:
        m = build_model(old_model, device)
        load_checkpoint(m, c, map_location=device)
        m.eval()
        models.append(m)

    from dataset import BraTSDataset3D
    if val_loader is None:
        ds = BraTSDataset3D(data_dir or config.BRATS2023_VAL, mode="val",
                            settings=config.preprocessing_settings(old_model), strict=True)
    else:


        supplied_ds = getattr(val_loader, "dataset", None)
        if supplied_ds is None or not hasattr(supplied_ds, "root_dir"):
            raise TypeError("val_loader must wrap a BraTSDataset3D-compatible dataset")
        ds = supplied_ds
        if getattr(ds, "mode", None) != "val" or not getattr(ds, "strict", False):
            ds = BraTSDataset3D(
                ds.root_dir, mode="val", settings=getattr(ds, "settings", None),
                use_cache=(getattr(ds, "cdir", None) is not None), strict=True)
    val_loader = DataLoader(ds, batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=False, persistent_workers=False)
    expected_case_ids = list(getattr(ds, "patients", []))

    flips = config.TTA_FLIP_AXES if tta else []
    stages = {"RAW": [], "+TTA": [], "FINAL": []}
    sweep_grid_t = [0.3, 0.4, 0.5, 0.6]
    sweep_grid_mc = [0, 50, 150]
    sweep_grid_fh = [False, True]
    sweep_grid_em = [0, 100, 200, 300, 500, 800]
    sweep_acc = {}
    per_case = []

    n_done = 0
    seen_case_ids = set()
    for batch in tqdm(val_loader, desc="Evaluating", ncols=100):
        cid = batch["case_id"][0] if "case_id" in batch else str(n_done)
        if cid in seen_case_ids:
            write_status("failed", case=cid, reason="duplicate_case_id",
                         processed_cases=n_done, expected_cases=len(expected_case_ids))
            raise RuntimeError(f"Duplicate case encountered during evaluation: {cid}")
        seen_case_ids.add(cid)
        try:
            img = batch["image"].to(device)
            gt = batch["label"][0, 0].numpy()

            t0 = time.time()
            probs, base = None, None
            for m in models:
                p, b = predict_probs(m, img, roi_size, DEFAULT_SW_BATCH, overlap,
                                     config.SW_MODE, flips, return_no_tta=True)
                p = p.cpu()
                probs = p if probs is None else probs + p
                base = b.cpu() if base is None else base
                del p, b
            probs = (probs / len(models))[0].numpy()
            base = base[0].cpu().numpy()
            dt = time.time() - t0

            raw = decode(base, "argmax")
            tta_lab = decode(probs, "argmax")
            final = postprocess_prediction(decode(probs, decode_mode, config.T_WT, config.T_TC, t_et),
                                           min_comp, et_min, fill_holes)

            r_raw = score_case(raw, gt, compute_hd95=hd95)
            r_tta = score_case(tta_lab, gt, compute_hd95=hd95)
            r_fin = score_case(final, gt, compute_hd95=hd95)
            stages["RAW"].append(r_raw); stages["+TTA"].append(r_tta); stages["FINAL"].append(r_fin)
            per_case.append({
                "case": cid, "sec": round(dt, 1),
                **{f"raw_{k}": round(r_raw[k], 5) for k in DICE_KEYS},
                **{f"tta_{k}": round(r_tta[k], 5) for k in DICE_KEYS},
                **{f"final_{k}": round(r_fin[k], 5) for k in DICE_KEYS},
                **{f"final_{k}": round(r_fin[k], 3) for k in ("hd95_wt", "hd95_tc", "hd95_et")},
                "gt_et_vox": int((gt == 3).sum()), "final_pred_et_vox": int((final == 3).sum())})

            if sweep:
                for t in sweep_grid_t:
                    lab = decode(probs, "regions", config.T_WT, config.T_TC, t)
                    for mc, fh in itertools.product(sweep_grid_mc, sweep_grid_fh):
                        cleaned = postprocess_prediction(lab, mc, 0, fh)
                        n_et = int((cleaned == 3).sum())
                        for em in sweep_grid_em:
                            lab2 = cleaned
                            if 0 < n_et < em:
                                lab2 = cleaned.copy(); lab2[lab2 == 3] = 1
                            sweep_acc.setdefault((t, mc, fh, em), []).append(
                                score_case(lab2, gt, compute_hd95=False))

        except Exception as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            write_status("failed", case=cid, error_type=type(e).__name__, error=str(e),
                         processed_cases=n_done, expected_cases=len(expected_case_ids))
            raise RuntimeError(
                f"Evaluation aborted on case {cid}; the case was not skipped or replaced. "
                f"Processed {n_done} case(s) before the failure."
            ) from e
        n_done += 1


        del img, gt, probs, base, raw, tta_lab, final
        if sweep:
            del lab, cleaned, lab2
        del batch
        if max_cases and n_done >= max_cases:
            break

    if not per_case:
        write_status("failed", reason="no_cases_processed", processed_cases=0,
                     expected_cases=len(expected_case_ids))
        raise RuntimeError("evaluation produced no cases (empty data folder?)")

    actual_case_ids = [row["case"] for row in per_case]
    if len(actual_case_ids) != len(set(actual_case_ids)):
        write_status("failed", reason="duplicate_case_ids_after_evaluation",
                     processed_cases=len(actual_case_ids), expected_cases=len(expected_case_ids))
        raise RuntimeError("Evaluation integrity check failed: duplicate case IDs were recorded")
    expected_count = len(expected_case_ids) if expected_case_ids else n_done
    if expected_case_ids:
        if max_cases is not None and max_cases > 0:
            expected_count = min(expected_count, max_cases)
        expected_set = set(expected_case_ids[:expected_count])
        actual_set = set(actual_case_ids)
        missing = sorted(expected_set - actual_set)
        unexpected = sorted(actual_set - set(expected_case_ids))
        if len(actual_case_ids) != expected_count or missing or unexpected:
            write_status("failed", reason="case_coverage_mismatch",
                         processed_cases=len(actual_case_ids), expected_cases=expected_count,
                         missing_cases=missing[:20], unexpected_cases=unexpected[:20])
            raise RuntimeError(
                "Evaluation integrity check failed: expected "
                f"{expected_count} unique case(s), processed {len(actual_case_ids)}; "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )

    results = {k: _summ(v) for k, v in stages.items()}
    _print_table(results)
    print(f"\nCases: {n_done} | ckpts: {len(models)} | overlap={overlap} | TTA flips={len(flips)}")
    print(f"FINAL = decode={decode_mode} (T_ET={t_et}), min_comp={min_comp}, "
          f"fill_holes={fill_holes}, et_min={et_min}")
    print(f">>> REPORT: Mean Dice (WT+TC+ET)/3 = {results['FINAL']['dice_mean']:.4f}")

    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
        w.writeheader(); w.writerows(per_case)
    et_report(per_case, os.path.join(out_dir, "et_report.txt"))

    summary = {"checkpoints": ckpts, "cases": n_done,
               "expected_cases": expected_count,
               "split_cases": len(expected_case_ids) if expected_case_ids else n_done,
               "unique_cases": len(set(actual_case_ids)), "evaluation_complete": True,
               "overlap": overlap, "tta_flips": len(flips),
               "roi_size": list(roi_size),
               "decode": decode_mode, "t_et": t_et, "min_component_vox": min_comp,
               "fill_holes": fill_holes, "et_min_voxels": et_min, "results": results}

    if sweep:
        rows = []
        for (t, mc, fh, em), rs in sweep_acc.items():
            s = {k: float(np.mean([r[k] for r in rs])) for k in DICE_KEYS}
            rows.append({"T_ET": t, "MIN_COMPONENT_VOX": mc, "FILL_HOLES": fh,
                         "ET_MIN_VOXELS": em, **s})
        rows.sort(key=lambda r: -r["dice_mean"])
        with open(os.path.join(out_dir, "sweep.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print("\nDecoding / post-processing sweep, top 5 (chosen on THIS data -> optimistic).")
        print("Copy the winning values into config.py, then report on a held-out split:")
        for r in rows[:5]:
            print(f"  T_ET={r['T_ET']:<4} MIN_COMPONENT_VOX={r['MIN_COMPONENT_VOX']:<4} "
                  f"FILL_HOLES={str(r['FILL_HOLES']):<5} ET_MIN_VOXELS={r['ET_MIN_VOXELS']:<4} -> "
                  f"WT {r['dice_wt']:.4f} TC {r['dice_tc']:.4f} ET {r['dice_et']:.4f} "
                  f"MEAN {r['dice_mean']:.4f}")
        summary["sweep_best"] = rows[0]

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_status("complete", processed_cases=n_done,
                 expected_cases=expected_count,
                 split_cases=len(expected_case_ids) if expected_case_ids else n_done,
                 unique_cases=len(set(actual_case_ids)), summary_file="summary.json")
    print(f"\nSaved in {out_dir}: per_case.csv, et_report.txt, summary.json, "
          f"evaluation_status.json" + (", sweep.csv" if sweep else ""))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate SwinUNETR-X checkpoint(s) on full BraTS volumes")
    ap.add_argument("--ckpt", required=True, nargs="+", help="one or more .pth (several = ensemble)")
    ap.add_argument("--data", default=None, help="case folder (default: config.BRATS2023_VAL)")
    ap.add_argument("--out", default="report/eval")
    ap.add_argument("--overlap", type=float, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--decode", choices=["regions", "argmax"], default=None)
    ap.add_argument("--t-et", type=float, default=None)
    ap.add_argument("--min-comp", type=int, default=None)
    ap.add_argument("--et-min", type=int, default=None)
    ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="grid-search ET threshold + post-proc")
    ap.add_argument("--no-hd95", action="store_true", help="skip HD95 (faster)")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--old-model", action="store_true",
                    help="checkpoint(s) trained with the OLD code (4 channels, no full-res "
                         "head, min-max normalisation, no brain crop)")
    a = ap.parse_args()

    for c in a.ckpt:
        if not os.path.exists(c):
            sys.exit(f"Checkpoint not found: {c}")
    evaluate_checkpoint(a.ckpt, data_dir=a.data, out_dir=a.out, overlap=a.overlap,
                        tta=not a.no_tta, sweep=a.sweep, old_model=a.old_model,
                        max_cases=a.max_cases, hd95=not a.no_hd95, decode_mode=a.decode,
                        t_et=a.t_et, min_comp=a.min_comp, et_min=a.et_min,
                        fill_holes=False if a.no_fill else None)

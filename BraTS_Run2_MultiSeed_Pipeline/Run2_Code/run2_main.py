from __future__ import annotations

import os
import sys
import json
import time
import random
import shutil
import traceback
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader

import config

BASE = Path(config.BASE_DIR)
RUN_ID = os.environ.get("BRATS_RUN_ID", "seed_2027")
SEED = int(os.environ.get("BRATS_RUN_SEED", "2027"))
RUN_ROOT = Path(os.environ.get(
    "BRATS_RUN_ROOT", str(BASE / "experiments" / "Run2_FiveSeeds" / RUN_ID)
)).resolve()
RUN1_ARCHIVE = Path(os.environ.get(
    "BRATS_RUN1_ARCHIVE", str(BASE / "archive" / "Run1_20261203")
)).resolve()
RUN1_BEST = RUN1_ARCHIVE / "model" / "finetune" / "swinunetr_cbam_best.pth"
RUN1_LAST = RUN1_ARCHIVE / "model" / "finetune" / "swinunetr_cbam_last.pth"


config.MODEL_ROOT = str(RUN_ROOT / "model")
config.MODEL_DIR = config.MODEL_ROOT
config.REPORT_ROOT = str(RUN_ROOT / "report")
config.LOG_DIR = str(RUN_ROOT / "logs")
config.EXPERIMENT_SEED = SEED
config.NUM_WORKERS = 0
config.BATCH_SIZE = 1
config.FG_SAMPLE_PROB = 0.85
config.CLASS_SAMPLE_WEIGHTS = {1: 0.15, 2: 0.15, 3: 0.70}
config.REGION_WEIGHTS = (1.0, 1.0, 3.0)
config.DEEP_SUP_WEIGHTS = (0.20, 0.10)
config.RUN2_CE_CLASS_WEIGHTS = (0.5, 1.0, 1.0, 3.0)
config.RUN2_ET_TVERSKY_WEIGHT = 0.30
config.RUN2_TVERSKY_ALPHA = 0.35
config.RUN2_TVERSKY_BETA = 0.65
config.LOSS_W_CE = 0.30
config.WEIGHT_DECAY = 0.01
config.EMA_DECAY = 0.995
config.MIN_COMPONENT_VOX = 150
config.ET_MIN_COMPONENT_VOX = 0
config.ET_MIN_VOXELS = 50
config.T_ET = 0.60
config.T_WT = 0.50
config.T_TC = 0.50
config.FILL_HOLES = True
config.VAL_HD95 = False
config.VAL_INTERVAL = 1
config.RESUME = True
config.AUTO_FIT_PATCH = True
config.FINAL_SWEEP_ON_VAL = False
config.FINAL_EVAL_ON_TEST = False

RUN2_EPOCHS = int(os.environ.get("BRATS_RUN2_EPOCHS", "80"))
RUN2_LR = float(os.environ.get("BRATS_RUN2_LR", "1.0e-5"))
RUN2_WARMUP_EPOCHS = 3
PHASE = "finetune_et"
RUN_STATE_PATH = RUN_ROOT / "run_state.json"


def write_run_state(stage: str, status: str = "running", **details):
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    previous = {}
    if RUN_STATE_PATH.exists():
        try:
            previous = json.loads(RUN_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    payload = {
        **previous,
        "run_id": RUN_ID,
        "seed": SEED,
        "stage": stage,
        "status": status,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **details,
    }
    tmp = RUN_STATE_PATH.with_name(
        f"{RUN_STATE_PATH.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        with open(tmp, "x", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, allow_nan=True)
            f.flush()
            os.fsync(f.fileno())
        last_error = None
        for attempt in range(30):
            try:
                os.replace(tmp, RUN_STATE_PATH)
                return payload
            except PermissionError as exc:
                last_error = exc
                time.sleep(min(0.15 * (attempt + 1), 0.75))
        raise PermissionError(
            f"Could not replace {RUN_STATE_PATH} after 30 retries. "
            "Close programs viewing run_state.json and rerun the pipeline."
        ) from last_error
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass



from dataset import BraTSDataset3D
import trainer
from trainer import train_model
from swinunetr_model import get_swinunetr_hybrid, load_checkpoint


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, text):
        if not isinstance(text, str):
            text = str(text)
        encoding = getattr(self.stream, "encoding", None) or "utf-8"
        try:
            safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
            self.stream.write(safe_text)
        except (UnicodeEncodeError, LookupError):


            self.stream.write(text.encode("ascii", errors="replace").decode("ascii"))
        if "\r" in text and "\n" not in text:
            return len(text)
        self.fh.write(text.split("\r")[-1] if "\r" in text else text)
        self.fh.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()

    def fileno(self):
        return self.stream.fileno()

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


@contextmanager
def seed_process_lock():
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = RUN_ROOT / "seed_process.lock"
    handle = open(lock_path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            if lock_path.stat().st_size == 0:
                handle.write("0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process is already operating {RUN_ID}.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"Another process is already operating {RUN_ID}.") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "run_id": RUN_ID, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
        handle.flush()
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        handle.close()


def evaluation_artifacts_complete(out_dir: Path) -> bool:
    try:
        status = json.loads((out_dir / "evaluation_status.json").read_text(encoding="utf-8"))
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        with open(out_dir / "per_case.csv", "r", newline="", encoding="utf-8") as f:
            import csv
            count = sum(1 for _ in csv.DictReader(f))
        expected = status.get("expected_cases")
        return bool(
            status.get("status") == "complete"
            and expected is not None
            and status.get("processed_cases") == expected
            and status.get("unique_cases") == expected
            and summary.get("evaluation_complete") is True
            and summary.get("cases") == expected
            and count == expected
        )
    except Exception:
        return False


def make_loaders():
    train_path = Path(config.BRATS2023_TRAIN)
    val_path = Path(config.BRATS2023_VAL)
    require(train_path, "BraTS2023 training split")
    require(val_path, "BraTS2023 validation split")
    train_ds = BraTSDataset3D(str(train_path), mode="train", strict=True)
    val_ds = BraTSDataset3D(str(val_path), mode="val", strict=True)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Training or validation dataset is empty")
    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=torch.cuda.is_available(), generator=train_generator,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=0, pin_memory=False,
    )
    print(f"[dataset] Run 2 training cases={len(train_ds)}, validation cases={len(val_ds)}")
    return train_loader, val_loader


def run_final_validation_then_test(roi_size):
    from evaluate import evaluate_checkpoint

    model_dir = Path(config.MODEL_ROOT) / PHASE
    report_dir = Path(config.REPORT_ROOT) / PHASE
    best = model_dir / "swinunetr_cbam_best.pth"
    last = model_dir / "swinunetr_cbam_last.pth"
    require(best, "Run 2 best checkpoint")
    require(last, "Run 2 last checkpoint")
    ckpts = [str(best), str(last)]



    val_out = report_dir / "final_eval_val_ensemble_best_last"
    val_summary_path = val_out / "summary.json"
    val_status_path = val_out / "evaluation_status.json"
    val_complete = False
    if val_summary_path.exists() and val_status_path.exists():
        try:
            val_status = json.loads(val_status_path.read_text(encoding="utf-8"))
            val_summary_existing = json.loads(val_summary_path.read_text(encoding="utf-8"))
            val_complete = (
                evaluation_artifacts_complete(val_out)
                and "et_component_sweep_best" in val_summary_existing
            )
        except Exception:
            val_complete = False
    if val_complete:
        val_summary = val_summary_existing
        print(f"[Run2] Reusing completed VAL evaluation: {val_out}")
    else:
        write_run_state("validation", "running", evaluation_out=str(val_out),
                         resume_note="Per-case progress is stored in cases_progress.jsonl")
        val_summary = evaluate_checkpoint(
            ckpts, data_dir=config.BRATS2023_VAL, out_dir=str(val_out),
            overlap=config.SW_OVERLAP, tta=True, sweep=False, hd95=False,
            decode_mode="regions", t_et=config.T_ET,
            min_comp=config.MIN_COMPONENT_VOX, et_min=0,
            et_min_comp=0, fill_holes=config.FILL_HOLES,
            roi_size=roi_size, sweep_et_components=True,
        )


    chosen = val_summary.get("et_component_sweep_best")
    if not chosen:
        raise RuntimeError("Validation ET component sweep produced no winning parameters")
    write_run_state("validation_complete", "running", validation_summary=str(val_summary_path))
    chosen = {
        "t_et": float(config.T_ET),
        "min_comp_wt": int(config.MIN_COMPONENT_VOX),
        "et_min_component_vox": int(chosen["ET_MIN_COMPONENT_VOX"]),
        "et_min_voxels": int(chosen["ET_MIN_VOXELS"]),
        "fill_holes": bool(config.FILL_HOLES),
        "validation_mean_dice_sweep": float(chosen["dice_mean"]),
        "validation_et_dice_sweep": float(chosen["dice_et"]),
        "validation_et_positive_mean_dice": float(chosen.get("ET_POSITIVE_MEAN_DICE", float("nan"))),
        "validation_et_negative_fp_cases": int(chosen.get("ET_NEGATIVE_FALSE_POSITIVE_CASES", -1)),
        "validation_et_positive_missed_cases": int(chosen.get("ET_POSITIVE_MISSED_CASES", -1)),
    }
    print("[Run2] Validation-selected post-processing:", chosen)

    test_dir = Path(config.BRATS2023_TEST)
    require(test_dir, "BraTS2023 held-out test split")
    test_out = report_dir / "final_eval_test_ensemble_best_last"
    test_status = test_out / "evaluation_status.json"
    test_complete = False
    if test_status.exists() and (test_out / "summary.json").exists():
        try:
            status = json.loads(test_status.read_text(encoding="utf-8"))
            test_summary_existing = json.loads((test_out / "summary.json").read_text(encoding="utf-8"))
            test_complete = evaluation_artifacts_complete(test_out) and test_summary_existing.get("evaluation_complete") is True
        except Exception:
            test_complete = False
    if test_complete:
        test_summary = test_summary_existing
        print(f"[Run2] Reusing completed TEST evaluation: {test_out}")
    else:
        write_run_state("test_evaluation", "running", evaluation_out=str(test_out),
                         resume_note="Per-case progress is stored in cases_progress.jsonl")
        test_summary = evaluate_checkpoint(
            ckpts, data_dir=str(test_dir), out_dir=str(test_out),
            overlap=config.SW_OVERLAP, tta=True, sweep=False, hd95=True,
            decode_mode="regions", t_et=chosen["t_et"],
            min_comp=chosen["min_comp_wt"],
            et_min=chosen["et_min_voxels"],
            et_min_comp=chosen["et_min_component_vox"],
            fill_holes=chosen["fill_holes"], roi_size=roi_size,
        )



    run1_summary = {
        "test_cases": 133,
        "dice_wt": 0.9401559335446048,
        "dice_tc": 0.9112440871223955,
        "dice_et": 0.8812866374886483,
        "dice_mean": 0.9108955527185495,
        "hd95": 8.798155419905143,
        "note": "Previously completed Run 1 test result, preserved from user-provided summary.json."
    }
    r2 = test_summary["results"]["FINAL"]
    comparison = {
        "run1_test": run1_summary,
        "run2_test": {
            "test_cases": test_summary.get("cases"),
            "dice_wt": r2["dice_wt"], "dice_tc": r2["dice_tc"],
            "dice_et": r2["dice_et"], "dice_mean": r2["dice_mean"],
            "hd95": r2.get("hd95"),
        },
        "run2_validation_selected_postprocessing": chosen,
        "interpretation_warning": (
            "Run 2 training changes were motivated in part by inspecting Run 1 held-out test failures. "
            "Therefore this same 133-case test set is no longer an untouched independent test for Run 2. "
            "Use Run 2 test metrics as exploratory comparison only; a new untouched external test cohort "
            "is required for an unbiased final generalisation claim."
        ),
    }
    out_path = report_dir / "RUN1_VS_RUN2_COMPARISON.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, allow_nan=True)
    print("\n[Run2] RUN1 vs RUN2 comparison saved:", out_path)
    print(f"[Run1] Mean Dice={run1_summary['dice_mean']:.4f} | "
          f"[Run2] Mean Dice={r2['dice_mean']:.4f}")
    write_run_state("completed", "complete", validation_summary=str(val_summary_path),
                    test_summary=str(test_out / "summary.json"),
                    best_checkpoint=str(best), last_checkpoint=str(last))


def main():
    if not RUN1_ARCHIVE.is_dir():
        raise RuntimeError(
            f"Run 1 archive is missing: {RUN1_ARCHIVE}\n"
            "Place the reference checkpoints at the paths listed in the README."
        )
    require(RUN1_BEST, "Archived Run 1 best checkpoint")
    require(Path(config.BRATS2023_TRAIN), "BraTS2023 training split")
    require(Path(config.BRATS2023_VAL), "BraTS2023 validation split")
    require(Path(config.BRATS2023_TEST), "BraTS2023 test split")

    os.makedirs(config.MODEL_ROOT, exist_ok=True)
    os.makedirs(config.REPORT_ROOT, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    write_run_state("initializing", "running", run_root=str(RUN_ROOT),
                    run1_checkpoint=str(RUN1_BEST))
    log_path = Path(config.LOG_DIR) / f"{RUN_ID}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log_fh = open(log_path, "a", encoding="utf-8", errors="replace")
    sys.stdout = _Tee(sys.stdout, log_fh)
    sys.stderr = _Tee(sys.stderr, log_fh)

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("BRA TS RUN 2 - ET-SPECIALISED FINE-TUNING")
    print("=" * 72)
    print("Device:", device)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    print("Run ID:", RUN_ID, "Seed:", SEED)
    print("Run 1 start checkpoint (read-only):", RUN1_BEST)
    print("Run 2 isolated output root:", RUN_ROOT)
    print(f"Plan: {RUN2_EPOCHS} epochs, LR={RUN2_LR:g}, ET-biased sampling/loss, seed={SEED}")


    run_cfg = {
        "run": "Run 2 ET-specialised fine-tuning",
        "run_id": RUN_ID,
        "seed": SEED,
        "run_root": str(RUN_ROOT),
        "init_checkpoint": str(RUN1_BEST),
        "training_split": str(Path(config.BRATS2023_TRAIN)),
        "validation_split": str(Path(config.BRATS2023_VAL)),
        "test_split": str(Path(config.BRATS2023_TEST)),
        "epochs": RUN2_EPOCHS, "learning_rate": RUN2_LR,
        "warmup_epochs": RUN2_WARMUP_EPOCHS,
        "fg_sample_prob": config.FG_SAMPLE_PROB,
        "class_sample_weights": {str(k): float(v) for k, v in config.CLASS_SAMPLE_WEIGHTS.items()},
        "region_weights": list(config.REGION_WEIGHTS),
        "deep_supervision_weights": list(config.DEEP_SUP_WEIGHTS),
        "ce_class_weights": list(config.RUN2_CE_CLASS_WEIGHTS),
        "et_tversky_weight": config.RUN2_ET_TVERSKY_WEIGHT,
        "tversky_alpha": config.RUN2_TVERSKY_ALPHA,
        "tversky_beta": config.RUN2_TVERSKY_BETA,
        "et_min_component_during_epoch_val": config.ET_MIN_COMPONENT_VOX,
        "num_workers": config.NUM_WORKERS,
        "note": "Training and selection use BraTS2023 train/validation only. Test is evaluated once after VAL tuning.",
    }
    cfg_path = Path(config.REPORT_ROOT) / "run2_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            old_cfg = json.load(f)
        if old_cfg != run_cfg:
            raise RuntimeError(
                "Existing Run 2 config differs from this script. Do not mix runs. "
                "Rename model\\run2 and report\\run2 before starting a fresh Run 2."
            )
    else:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(run_cfg, f, indent=2)

    train_loader, val_loader = make_loaders()
    model = get_swinunetr_hybrid(out_channels=4, feature_size=48, device=device)
    loaded, missing, skipped = load_checkpoint(model, str(RUN1_BEST), map_location=device)
    expected = len(model.state_dict())
    if loaded != expected or missing or skipped:
        raise RuntimeError(
            f"Run 1 checkpoint compatibility check failed: loaded {loaded}/{expected}; "
            f"missing={len(missing)}, skipped={len(skipped)}. No training was started."
        )
    print(f"[checkpoint] exact Run 1 model loaded: {loaded}/{expected} tensors")



    write_run_state("training", "running", epochs=RUN2_EPOCHS, learning_rate=RUN2_LR,
                    seed=SEED, training_resume_file=str(Path(config.MODEL_ROOT) / PHASE / "resume_state.pth"))
    model = train_model(
        model, train_loader=train_loader, val_loader=val_loader,
        epochs=RUN2_EPOCHS, lr=RUN2_LR, phase=PHASE,
        encoder_freeze_epochs=0, warmup_epochs=RUN2_WARMUP_EPOCHS,
        final_eval=False, test_dir=None,
    )



    model.cpu()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_dir = Path(config.MODEL_ROOT) / PHASE
    write_run_state("training_complete", "running", training_complete_marker=str(model_dir / "TRAINING_COMPLETE.json"))
    with open(model_dir / "patch_size.json", "r", encoding="utf-8") as f:
        roi_size = tuple(json.load(f)["patch_size"])
    run_final_validation_then_test(roi_size)
    print(f"\n{RUN_ID} completed. Run 1 files were not modified.")


if __name__ == "__main__":
    try:
        with seed_process_lock():
            main()
    except KeyboardInterrupt:
        try:
            write_run_state("interrupted", "interrupted", reason="KeyboardInterrupt")
        except Exception:
            pass
        raise
    except Exception as exc:
        try:
            write_run_state("failed", "failed", error_type=type(exc).__name__, error=str(exc))
        except Exception:
            pass
        raise

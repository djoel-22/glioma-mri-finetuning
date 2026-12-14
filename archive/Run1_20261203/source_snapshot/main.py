import os
import sys
import time
import torch
import random
import traceback
import numpy as np
from torch.utils.data import DataLoader
import config
from config import (
    MODEL_ROOT,
    BRATS2023_TRAIN, BRATS2023_VAL,
    BRATS2024_TRAIN, BRATS2024_VAL,
    BATCH_SIZE, NUM_WORKERS, USE_CACHE, CACHE_DIR, BRATS2023_TEST,
    preprocessing_settings,
    EPOCHS_PRETRAIN, EPOCHS_FINETUNE,
    LEARNING_RATE_PRETRAIN, LEARNING_RATE_FINETUNE, WARMUP_EPOCHS,
    SKIP_PRETRAIN_IF_CKPT,
)
from dataset import BraTSDataset3D
from trainer import train_model
from swinunetr_model import get_swinunetr_hybrid, count_parameters, load_checkpoint

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXIT_DATA_INVALID = 3
EXIT_DISK_FULL = 4


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


SEED = 42


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        try:
            self.stream.write(s)
        except Exception:
            pass
        try:
            if "\r" in s and "\n" not in s:
                return len(s)
            self.fh.write(s.split("\r")[-1] if "\r" in s else s)
            self.fh.flush()
        except Exception:
            pass
        return len(s)

    def flush(self):
        for f in (self.stream, self.fh):
            try:
                f.flush()
            except Exception:
                pass

    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()

    def fileno(self):
        return self.stream.fileno()

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")


def setup_logging():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        path = os.path.join(config.LOG_DIR, time.strftime("run_%Y%m%d_%H%M%S.log"))
        fh = open(path, "a", encoding="utf-8", errors="replace")
        sys.stdout = _Tee(sys.stdout, fh)
        sys.stderr = _Tee(sys.stderr, fh)
        print(f"[log] full console log: {path}")
    except Exception as e:
        print(f"[log] could not open log file: {e}")


def free_gb(path):
    from preprocessing import free_gb as _f
    return _f(path)


def validate_split_labels(root_path, name="split", max_samples=10):
    print(f"[PRE-FLIGHT] Validating labels for {name}: {root_path}")
    try:
        ds = BraTSDataset3D(root_path, mode="val", strict=True)
    except Exception as e:
        print(f"[PRE-FLIGHT][ERROR] Could not instantiate dataset for {name}: {e}")
        return False
    n = len(ds)
    if n == 0:
        print(f"[PRE-FLIGHT][ERROR] No samples found in {name}: {root_path}")
        return False
    for i in range(min(n, max_samples)):
        try:
            uniques = np.unique(ds[i]["label"].numpy())
        except Exception as e:
            print(f"[PRE-FLIGHT][ERROR] {name}: case {ds.patients[i]} cannot be loaded: "
                  f"{type(e).__name__}: {e}")
            return False
        if i < 3:
            print(f"  sample {i} label uniques: {uniques}")
        if np.any(uniques < 0) or np.any(uniques > 3):
            print(f"[PRE-FLIGHT][ERROR] Found out-of-range labels in {name}")
            return False
    print(f"[PRE-FLIGHT] {name} ({n} cases) looks fine.")
    return True


def build_dataloader(train_path, val_path, batch_size=BATCH_SIZE):
    train_dataset = BraTSDataset3D(train_path, mode="train")
    val_dataset = BraTSDataset3D(val_path, mode="val", strict=True)


    train_kw = dict(num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
                    persistent_workers=NUM_WORKERS > 0)
    if NUM_WORKERS > 0:
        train_kw["timeout"] = 1800




    val_kw = dict(num_workers=0, pin_memory=False, persistent_workers=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              drop_last=True, **train_kw)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, **val_kw)
    return train_loader, val_loader


def pretrain_needed():
    marker = os.path.join(MODEL_ROOT, "pretrain", "TRAINING_COMPLETE.json")
    if os.path.exists(marker):
        return False
    if SKIP_PRETRAIN_IF_CKPT and config.phase_complete("pretrain"):
        return False
    return True


def main():
    setup_logging()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')} | BASE_DIR = {config.BASE_DIR}")
    print(DEVICE)
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GB)")
    else:
        print("[WARN] CUDA not available - training on CPU will be extremely slow.")
    os.makedirs(MODEL_ROOT, exist_ok=True)
    set_seed(SEED)
    print(f"Using SEED: {SEED}")

    do_pretrain = pretrain_needed()
    has_test = bool(BRATS2023_TEST) and os.path.isdir(BRATS2023_TEST)
    print(f"[plan] pretrain on BraTS-2024: {'YES' if do_pretrain else 'no (already finished)'} | "
          f"fine-tune on BraTS-2023: yes | held-out test split: {'yes' if has_test else 'no'}")

    splits = []
    if do_pretrain:
        splits += [(BRATS2024_TRAIN, "BRATS2024_TRAIN"), (BRATS2024_VAL, "BRATS2024_VAL")]
    splits += [(BRATS2023_TRAIN, "BRATS2023_TRAIN"), (BRATS2023_VAL, "BRATS2023_VAL")]
    if has_test:
        splits += [(BRATS2023_TEST, "BRATS2023_TEST")]
    for path, name in splits:
        if not os.path.isdir(path):
            print(f"[PRE-FLIGHT][HALT] dataset folder for {name} not found: {path}")
            sys.exit(EXIT_DATA_INVALID)


    if USE_CACHE:
        from preprocessing import build_cache, cleanup_unused_caches, cache_dir_for
        settings = preprocessing_settings()
        print(f"[disk] free on cache drive: {free_gb(CACHE_DIR):.1f} GB")
        if getattr(config, "FREE_UNUSED_CACHE", True):
            keep = [cache_dir_for(p_, settings, CACHE_DIR) for p_, _ in splits]
            freed = cleanup_unused_caches(CACHE_DIR, keep)
            if freed:
                print(f"[disk] freed {freed:.1f} GB of unused cache -> "
                      f"{free_gb(CACHE_DIR):.1f} GB free")
        print("[PREPROCESS] building/validating cache:", settings)
        for path, name in splits:
            try:
                build_cache(path, settings, CACHE_DIR, workers=max(1, NUM_WORKERS))
            except Exception as e:
                print(f"[PREPROCESS][WARN] cache for {name} failed ({type(e).__name__}: {e}) -> "
                      f"that split is preprocessed on the fly")
                traceback.print_exc()

    fg = free_gb(MODEL_ROOT)
    need = float(getattr(config, "TRAIN_MIN_FREE_GB", 8))
    print(f"[disk] free for checkpoints/reports: {fg:.1f} GB (need >= {need:.0f} GB)")
    if fg < need:
        print(f"[HALT] Not enough free disk space for checkpoints ({fg:.1f} GB < {need:.0f} GB). "
              f"Free space on {os.path.splitdrive(MODEL_ROOT)[0] or MODEL_ROOT} (e.g. delete old "
              f"folders in {CACHE_DIR}) or lower CACHE_MIN_FREE_GB / TRAIN_MIN_FREE_GB in config.py.")
        sys.exit(EXIT_DISK_FULL)


    print("[PRE-FLIGHT] Validating datasets used in this run.")
    ok = all([validate_split_labels(p_, n_) for p_, n_ in splits])
    if not ok:
        print("\n[PRE-FLIGHT][HALT] Dataset validation failed.")
        sys.exit(EXIT_DATA_INVALID)
    print("[PRE-FLIGHT] Dataset validation passed.\n")


    pretrained_ckpt = os.path.join(MODEL_ROOT, "pretrain", "swinunetr_cbam_best.pth")
    pretrained_student_ckpt = os.path.join(MODEL_ROOT, "pretrain", "swinunetr_cbam_best_student.pth")

    if not do_pretrain:
        print(f"\n⏭️  Pretrain finished ({pretrained_ckpt}) -> skipping the "
              f"{EPOCHS_PRETRAIN}-epoch pretraining. Delete the model/pretrain folder to redo it.")
    else:
        print("\n" + "=" * 60)
        print(" PRETRAINING on BraTS 2024")
        print("=" * 60)

        train_loader_24, val_loader_24 = build_dataloader(BRATS2024_TRAIN, BRATS2024_VAL)

        model = get_swinunetr_hybrid(out_channels=4, feature_size=48, device=DEVICE)
        print(f"Model parameters: {count_parameters(model)/1e6:.2f}M")

        model = train_model(
            model,
            train_loader=train_loader_24,
            val_loader=val_loader_24,
            epochs=EPOCHS_PRETRAIN,
            lr=LEARNING_RATE_PRETRAIN,
            phase="pretrain",
            encoder_freeze_epochs=0,
            warmup_epochs=WARMUP_EPOCHS,
            final_eval=False,
        )

        del model, train_loader_24, val_loader_24
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    ckpt_to_load = pretrained_ckpt if os.path.exists(pretrained_ckpt) else pretrained_student_ckpt
    if not os.path.exists(ckpt_to_load):
        print("⚠️ Pretrained checkpoint not found. Exiting."); sys.exit(1)
    print(f"\n✅ Pretrained weights: {ckpt_to_load}\n")


    print("=" * 60)
    print(" FINE-TUNING on BraTS 2023  (final reported model)")
    print("=" * 60)

    train_loader_23, val_loader_23 = build_dataloader(BRATS2023_TRAIN, BRATS2023_VAL)

    model = get_swinunetr_hybrid(out_channels=4, feature_size=48, device=DEVICE)
    load_checkpoint(model, ckpt_to_load, map_location=DEVICE)
    print("Loaded weight mean:", next(model.parameters()).mean().item())

    encoder_warmup = max(1, int(EPOCHS_FINETUNE * 0.10))

    model = train_model(
        model,
        train_loader=train_loader_23,
        val_loader=val_loader_23,
        epochs=EPOCHS_FINETUNE,
        lr=LEARNING_RATE_FINETUNE,
        phase="finetune",
        encoder_freeze_epochs=encoder_warmup,
        warmup_epochs=WARMUP_EPOCHS,
        final_eval=True,
        test_dir=BRATS2023_TEST if has_test else None,
    )

    finetuned_ckpt = os.path.join(MODEL_ROOT, "finetune", "swinunetr_cbam_best.pth")
    if os.path.exists(finetuned_ckpt):
        print(f"\n✅ Fine-tuning complete. Final model saved at: {finetuned_ckpt}")
    else:
        print("\n⚠️ Fine-tuned weights not found.")
    res = os.path.join(config.REPORT_ROOT, "finetune", "FINAL_RESULTS.txt")
    if os.path.exists(res):
        print(f"Final numbers: {res}")

    print(f"\nTraining pipeline finished successfully. {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":


    try:
        main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except BaseException:
        traceback.print_exc()
        print(f"\n[CRASH] {time.strftime('%Y-%m-%d %H:%M:%S')} - progress is saved after every "
              f"epoch; run main.py again (run_training.bat does this automatically) to resume.")
        sys.stdout.flush()
        sys.exit(1)

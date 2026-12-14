import os
import sys
import json
import time
import traceback
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from copy import deepcopy
from torch.amp import autocast, GradScaler

from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose, RandFlipd, RandScaleIntensityd, RandShiftIntensityd,
    RandGaussianNoised, RandAdjustContrastd,
)
try:
    from monai.transforms import RandAffined
except Exception:
    from monai.transforms import RandAffineD as RandAffined

from swinunetr_model import count_parameters
from metrics import (plot_metrics, log_epoch_metrics, summarize_metrics,
                     postprocess_prediction, score_case, decode)
from config import (PATCH_SIZE, SW_OVERLAP, SW_MODE, USE_TTA, TTA_FLIP_AXES,
                    USE_POSTPROC, MIN_COMPONENT_VOX, ET_MIN_COMPONENT_VOX, ET_MIN_VOXELS, FILL_HOLES,
                    DECODE_MODE, T_WT, T_TC, T_ET,
                    LOSS_W_CE, LOSS_W_REGION_DICE, LOSS_W_REGION_BCE, REGION_WEIGHTS,
                    DEEP_SUP_WEIGHTS,
                    VAL_INTERVAL, VAL_OVERLAP, VAL_TTA, VAL_HD95)
import config as _cfg

AUTO_FIT_PATCH = getattr(_cfg, "AUTO_FIT_PATCH", True)
PATCH_CANDIDATES = [tuple(p) for p in getattr(_cfg, "PATCH_CANDIDATES", [PATCH_SIZE])]
GPU_MEM_HEADROOM = getattr(_cfg, "GPU_MEM_HEADROOM", 0.90)
DEEP_SUP_NATIVE_RES = getattr(_cfg, "DEEP_SUP_NATIVE_RES", True)
MAX_CONSECUTIVE_OOM = 3
RESUME = getattr(_cfg, "RESUME", True)
SKIP_NONFINITE_LOSS = getattr(_cfg, "SKIP_NONFINITE_LOSS", True)
MAX_CONSECUTIVE_NONFINITE = getattr(_cfg, "MAX_CONSECUTIVE_NONFINITE", 20)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_ROI_SIZE = PATCH_SIZE
DEFAULT_SW_BATCH = 2
GRAD_CLIP_NORM = 1.0





def get_train_transforms():
    return Compose([
        RandAffined(keys=["image", "label"],
                    rotate_range=(0.26, 0.26, 0.26),
                    scale_range=(0.15, 0.15, 0.15),
                    prob=0.25, mode=("bilinear", "nearest"), padding_mode="zeros"),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        RandAdjustContrastd(keys=["image"], gamma=(0.7, 1.5), prob=0.15),
        RandGaussianNoised(keys=["image"], prob=0.15, std=0.05),
    ])





class RegionLoss(nn.Module):
    def __init__(self, weights=REGION_WEIGHTS, w_dice=LOSS_W_REGION_DICE,
                 w_bce=LOSS_W_REGION_BCE, smooth=1e-5):
        super().__init__()
        w = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("w", w / w.sum())
        self.w_dice, self.w_bce, self.smooth = w_dice, w_bce, smooth

    def forward(self, logits, target):
        p = torch.softmax(logits.float(), dim=1)
        t = target[:, 0] if target.ndim == logits.ndim else target
        preds = [1.0 - p[:, 0], p[:, 1] + p[:, 3], p[:, 3]]
        gts = [(t > 0), (t == 1) | (t == 3), (t == 3)]
        total = 0.0
        for i, (pr, g) in enumerate(zip(preds, gts)):
            g = g.float()
            inter = (pr * g).sum()
            dice = 1.0 - (2.0 * inter + self.smooth) / (pr.sum() + g.sum() + self.smooth)

            pc = pr.clamp(1e-6, 1 - 1e-6)
            bce = -(g * torch.log(pc) + (1 - g) * torch.log(1 - pc)).mean()
            total = total + self.w[i] * (self.w_dice * dice + self.w_bce * bce)
        return total



RegionDiceLoss = RegionLoss


class CompositeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        ce_weights = torch.tensor(
            getattr(_cfg, "RUN2_CE_CLASS_WEIGHTS", (1.0, 1.0, 1.0, 1.0)),
            dtype=torch.float32,
        )
        if ce_weights.numel() != 4 or torch.any(ce_weights <= 0):
            raise ValueError("RUN2_CE_CLASS_WEIGHTS must contain four positive values")
        self.ce = nn.CrossEntropyLoss(weight=ce_weights)
        self.region = RegionLoss()
        self.et_tversky_weight = float(getattr(_cfg, "RUN2_ET_TVERSKY_WEIGHT", 0.0))
        self.tversky_alpha = float(getattr(_cfg, "RUN2_TVERSKY_ALPHA", 0.35))
        self.tversky_beta = float(getattr(_cfg, "RUN2_TVERSKY_BETA", 0.65))
        if abs((self.tversky_alpha + self.tversky_beta) - 1.0) > 1e-6:
            raise ValueError("RUN2_TVERSKY_ALPHA + RUN2_TVERSKY_BETA must equal 1")
        self.eps = 1e-5

    def forward(self, y_pred, y_true):
        t = y_true[:, 0] if y_true.ndim == y_pred.ndim else y_true
        t = t.long()
        ce = self.ce(y_pred.float(), t)
        region = self.region(y_pred, y_true)

        p_et = torch.softmax(y_pred.float(), dim=1)[:, 3]
        g_et = (t == 3).float()
        dims = tuple(range(1, p_et.ndim))
        tp = (p_et * g_et).sum(dim=dims)
        fp = (p_et * (1.0 - g_et)).sum(dim=dims)
        fn = ((1.0 - p_et) * g_et).sum(dim=dims)
        tversky = (tp + self.eps) / (
            tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.eps
        )
        et_tversky_loss = (1.0 - tversky).mean()
        return (float(getattr(_cfg, "LOSS_W_CE", 0.3)) * ce
                + region
                + self.et_tversky_weight * et_tversky_loss)





def build_scheduler(optimizer, epochs, warmup_epochs, eta_min=1e-6):
    warmup_epochs = max(0, min(warmup_epochs, max(epochs - 1, 0)))
    if warmup_epochs == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=eta_min)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])





def _is_oom(e):
    if isinstance(e, getattr(torch, "OutOfMemoryError", ())):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def _free_cuda():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _labels_to(masks, shape):
    if masks.shape[2:] == tuple(shape):
        return masks
    return nn.functional.interpolate(masks.float(), size=tuple(shape), mode="nearest").long()


def compute_loss(outputs, masks, criterion):
    def fit(t):
        return t if t.shape[2:] == masks.shape[2:] else \
            nn.functional.interpolate(t, size=masks.shape[2:], mode="trilinear", align_corners=False)

    if isinstance(outputs, (tuple, list)):
        out_main, aux1, aux2 = outputs
        w1, w2 = DEEP_SUP_WEIGHTS
        loss = criterion(fit(out_main), masks)
        for w, a in ((w1, aux1), (w2, aux2)):
            if DEEP_SUP_NATIVE_RES:
                loss = loss + w * criterion(a, _labels_to(masks, a.shape[2:]))
            else:
                loss = loss + w * criterion(fit(a), masks)
        return loss
    return criterion(fit(outputs), masks)


def train_epoch(model, loader, optimizer, criterion, scaler,
                ema_model=None, ema_decay=0.999, epoch=0, device=DEVICE):
    model.train()
    running_loss, n_ok, n_oom, consecutive_oom = 0.0, 0, 0, 0
    n_bad, consecutive_bad = 0, 0
    use_amp = device.type == "cuda"
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", ncols=110)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        unscaled = False
        try:
            with autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = compute_loss(outputs, masks, criterion)
            del outputs
            if SKIP_NONFINITE_LOSS and not torch.isfinite(loss.detach()).all():

                n_bad += 1; consecutive_bad += 1
                loss = None
                optimizer.zero_grad(set_to_none=True)
                if consecutive_bad >= MAX_CONSECUTIVE_NONFINITE:
                    raise RuntimeError(f"{consecutive_bad} NaN/Inf losses in a row - training "
                                       f"diverged (try a lower learning rate).")
                continue
            consecutive_bad = 0
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            unscaled = True
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
        except Exception as e:
            if not _is_oom(e):
                raise

            n_oom += 1; consecutive_oom += 1
            outputs = loss = None
            optimizer.zero_grad(set_to_none=True)
            if unscaled:
                try:
                    scaler.update()
                except Exception:
                    pass
            _free_cuda()
            if consecutive_oom >= MAX_CONSECUTIVE_OOM:
                raise RuntimeError(
                    f"CUDA out of memory on {consecutive_oom} consecutive batches. Lower "
                    f"PATCH_SIZE / PATCH_CANDIDATES in config.py (e.g. (96, 96, 96)), set "
                    f"FULL_RES_HEAD = False, or close other programs using the GPU.") from e
            tqdm.write(f"  [OOM] skipped one batch (total skipped this epoch: {n_oom})")
            continue

        consecutive_oom = 0
        if ema_model is not None:
            with torch.no_grad():
                for ep_, p_ in zip(ema_model.parameters(), model.parameters()):
                    ep_.data.mul_(ema_decay).add_(p_.data, alpha=1 - ema_decay)
                for eb_, b_ in zip(ema_model.buffers(), model.buffers()):
                    eb_.data.copy_(b_.data)

        lv = loss.item()
        running_loss += lv; n_ok += 1
        post = {"loss": f"{lv:.4f}"}
        if use_amp:
            post["mem"] = f"{torch.cuda.max_memory_allocated(device) / 1024**3:.1f}G"
        pbar.set_postfix(post)
        del loss
    if n_oom:
        print(f"  [OOM] {n_oom} batch(es) skipped in epoch {epoch}")
    if n_bad:
        print(f"  [NaN] {n_bad} batch(es) with non-finite loss skipped in epoch {epoch}")
    if n_ok == 0:
        return float("nan")
    return running_loss / n_ok





def fit_patch_size(model, criterion, in_channels, candidates=None, device=DEVICE,
                   headroom=GPU_MEM_HEADROOM, n_classes=4):
    candidates = candidates or PATCH_CANDIDATES
    if device.type != "cuda":
        return tuple(candidates[0])
    _free_cuda()
    free, total = torch.cuda.mem_get_info(device)
    budget = headroom * (free + torch.cuda.memory_reserved(device))


    adam_extra = sum(p.numel() * 4 * (2 if p.requires_grad else 3) for p in model.parameters())
    name = torch.cuda.get_device_name(device)
    print(f"[mem] GPU: {name} | total {total/1024**3:.1f} GB | free {free/1024**3:.1f} GB "
          f"| budget {budget/1024**3:.1f} GB")
    was_training = model.training
    model.train()
    chosen = None
    for ps in candidates:
        ps = tuple(int(v) for v in ps)
        x = y = out = loss = None
        try:
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randn(1, in_channels, *ps, device=device)
            y = torch.randint(0, n_classes, (1, 1, *ps), device=device)
            with autocast(device_type="cuda"):
                out = model(x)
                loss = compute_loss(out, y, criterion)
            loss.backward()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            need = peak + adam_extra
            ok = need <= budget
            print(f"[mem] patch {ps}: peak {peak/1024**3:.2f} GB + optimizer state "
                  f"{adam_extra/1024**3:.2f} GB -> {'fits' if ok else 'too big'}")
        except Exception as e:
            if not _is_oom(e):
                raise
            ok = False
            print(f"[mem] patch {ps}: out of memory")
        finally:
            del x, y, out, loss
            model.zero_grad(set_to_none=True)
            _free_cuda()
        if ok:
            chosen = ps
            break
    model.train(was_training)
    torch.cuda.reset_peak_memory_stats(device)
    if chosen is None:
        raise RuntimeError(
            "No patch size in PATCH_CANDIDATES fits in GPU memory. Close other GPU programs, "
            "set FULL_RES_HEAD = False, or add a smaller size such as (64, 64, 64).")
    print(f"[mem] using patch size {chosen} for training and sliding-window validation")
    return chosen





def _main_out(model):
    def f(x):
        y = model(x)
        return y[0] if isinstance(y, (tuple, list)) else y
    return f


_SW_OUT_CPU = False


def _swi(image, roi_size, sw_batch, fn, overlap, mode):
    global _SW_OUT_CPU
    if not _SW_OUT_CPU:
        try:
            with autocast(device_type=image.device.type, enabled=image.device.type == "cuda"):
                return sliding_window_inference(image, roi_size, sw_batch, fn,
                                                overlap=overlap, mode=mode)
        except Exception as e:
            if not _is_oom(e):
                raise
            _free_cuda()
            _SW_OUT_CPU = True
            print("[mem] out of memory in sliding-window inference -> using sw_batch=1 and "
                  "CPU output stitching from now on")
    with autocast(device_type=image.device.type, enabled=image.device.type == "cuda"):
        return sliding_window_inference(image, roi_size, 1, fn, overlap=overlap, mode=mode,
                                        sw_device=image.device, device=torch.device("cpu"))


@torch.no_grad()
def predict_probs(model, image, roi_size=DEFAULT_ROI_SIZE, sw_batch=DEFAULT_SW_BATCH,
                  overlap=SW_OVERLAP, mode=SW_MODE, flip_axes=None, return_no_tta=False):
    roi_size = tuple(int(v) for v in roi_size)
    fn = _main_out(model)
    logits = _swi(image, roi_size, sw_batch, fn, overlap, mode)
    probs = torch.softmax(logits.float(), dim=1)
    del logits
    if probs.shape[2:] != image.shape[2:]:
        probs = nn.functional.interpolate(probs, size=image.shape[2:], mode="trilinear", align_corners=False)
    base = probs.clone() if return_no_tta else None
    n = 1
    for axes in (flip_axes or []):
        dims = list(axes)
        l = _swi(torch.flip(image, dims=dims), roi_size, sw_batch, fn, overlap, mode)
        p = torch.softmax(l.float(), dim=1)
        del l
        if p.shape[2:] != image.shape[2:]:
            p = nn.functional.interpolate(p, size=image.shape[2:], mode="trilinear", align_corners=False)
        p = torch.flip(p, dims=dims)
        if p.device != probs.device:
            probs = probs.cpu(); p = p.cpu()
            base = base.cpu() if base is not None else None
        probs = probs + p
        del p
        n += 1
    probs = probs / n
    return (probs, base) if return_no_tta else probs





@torch.no_grad()
def validate_epoch(model, loader, epoch, device=DEVICE,
                   roi_size=DEFAULT_ROI_SIZE, sw_batch_size=DEFAULT_SW_BATCH,
                   overlap=VAL_OVERLAP, sw_mode=SW_MODE, use_tta=VAL_TTA,
                   use_postproc=USE_POSTPROC, compute_hd95=VAL_HD95):
    model.eval()
    rows = []
    t_inf = []
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]", ncols=100, leave=False)
    for batch in pbar:
        images, masks = batch["image"].to(device), batch["label"]
        for i in range(images.shape[0]):
            t0 = time.time()
            probs = predict_probs(model, images[[i]], roi_size, sw_batch_size, overlap, sw_mode,
                                  TTA_FLIP_AXES if use_tta else None)
            t_inf.append(time.time() - t0)
            pred = decode(probs[0], DECODE_MODE, T_WT, T_TC, T_ET)
            if use_postproc:
                pred = postprocess_prediction(pred, MIN_COMPONENT_VOX, ET_MIN_VOXELS, FILL_HOLES,
                                                et_min_component_vox=ET_MIN_COMPONENT_VOX)
            gt = masks[i, 0].numpy()
            rows.append(score_case(pred, gt, compute_hd95=compute_hd95))
        del images, probs
    if not rows:
        print("[val][WARN] validation loader produced no cases")
        return {}
    out = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    out["inference_time"] = float(np.mean(t_inf))
    _free_cuda()
    return out





def _free_gb(path):
    import shutil
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except Exception:
        return float("inf")


def safe_torch_save(obj, path, what="checkpoint"):
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                time.sleep(2)
        os.replace(tmp, path)
        return True
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        print(f"  [WARN] could not save {what} to {path}: {type(e).__name__}: {e} "
              f"(free disk: {_free_gb(os.path.dirname(path) or '.'):.1f} GB) - training continues")
        return False


def _atomic_write_text(path, text):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception as e:
        print(f"  [WARN] could not write {path}: {e}")


def _truncate_csv_from_epoch(csv_path, start_epoch):
    if not os.path.exists(csv_path):
        return
    try:
        with open(csv_path, newline="") as f:
            lines = f.read().splitlines()
        if not lines:
            return
        keep = [lines[0]]
        for ln in lines[1:]:
            try:
                if int(float(ln.split(",")[0])) < start_epoch:
                    keep.append(ln)
            except ValueError:
                pass
        _atomic_write_text(csv_path, "\n".join(keep) + "\n")
    except Exception as e:
        print(f"  [WARN] could not tidy {csv_path}: {e}")


def _set_encoder_trainable(model, flag):
    for p in model.encoder.swinViT.parameters():
        p.requires_grad = flag


def _training_resume_signature(epochs, lr, phase, roi_size, sw_batch_size,
                               overlap, sw_mode, encoder_freeze_epochs, warmup_epochs):
    import hashlib
    import json
    keys = (
        "BATCH_SIZE", "PATCH_SIZE", "FG_SAMPLE_PROB", "CLASS_SAMPLE_WEIGHTS",
        "REGION_WEIGHTS", "DEEP_SUP_WEIGHTS", "LOSS_W_CE",
        "LOSS_W_REGION_DICE", "LOSS_W_REGION_BCE", "WEIGHT_DECAY",
        "EMA_DECAY", "RUN2_CE_CLASS_WEIGHTS", "RUN2_ET_TVERSKY_WEIGHT",
        "RUN2_TVERSKY_ALPHA", "RUN2_TVERSKY_BETA", "EXPERIMENT_SEED",
        "MIN_COMPONENT_VOX", "ET_MIN_COMPONENT_VOX", "ET_MIN_VOXELS",
        "T_ET", "T_WT", "T_TC", "FILL_HOLES", "IN_CHANNELS",
        "MODALITIES", "NORMALIZATION", "CLIP_PERCENTILES", "BRAIN_CROP",
        "CROP_MARGIN", "ADD_T1C_SUBTRACTION",
    )
    cfg = {}
    for key in keys:
        if hasattr(_cfg, key):
            value = getattr(_cfg, key)
            if isinstance(value, dict):
                value = {str(k): v for k, v in value.items()}
            elif isinstance(value, tuple):
                value = list(value)
            cfg[key] = value
    payload = {
        "epochs": int(epochs), "lr": float(lr), "phase": str(phase),
        "roi_size": [int(x) for x in roi_size],
        "sw_batch_size": int(sw_batch_size), "overlap": float(overlap),
        "sw_mode": str(sw_mode), "encoder_freeze_epochs": int(encoder_freeze_epochs),
        "warmup_epochs": int(warmup_epochs), "config": cfg,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload





def train_model(model, train_loader, val_loader, epochs=200, lr=1e-4,
                phase="pretrain", roi_size=DEFAULT_ROI_SIZE,
                sw_batch_size=DEFAULT_SW_BATCH, overlap=VAL_OVERLAP, sw_mode=SW_MODE,
                encoder_freeze_epochs=0, warmup_epochs=5, final_eval=True, test_dir=None):
    device = DEVICE
    model_root = getattr(_cfg, "MODEL_ROOT", "model")
    report_root = getattr(_cfg, "REPORT_ROOT", "report")
    model_dir = os.path.join(model_root, phase)
    report_dir = os.path.join(report_root, phase)
    plots_dir = os.path.join(report_dir, "plots")
    csv_path = os.path.join(report_dir, "metrics_log.csv")
    for d in (model_dir, report_dir, plots_dir):
        os.makedirs(d, exist_ok=True)

    best_path = os.path.join(model_dir, "swinunetr_cbam_best.pth")
    student_path = os.path.join(model_dir, "swinunetr_cbam_best_student.pth")
    last_path = os.path.join(model_dir, "swinunetr_cbam_last.pth")
    resume_path = os.path.join(model_dir, "resume_state.pth")
    done_marker = os.path.join(model_dir, "TRAINING_COMPLETE.json")
    patch_json = os.path.join(model_dir, "patch_size.json")
    status_path = os.path.join(report_root, "STATUS.txt")

    model = model.to(device)


    if RESUME and os.path.exists(done_marker):
        print(f"\n⏭️  [{phase.upper()}] training already complete ({done_marker}) -> "
              f"skipping the training loop.")
        try:
            with open(patch_json) as f:
                roi_size = tuple(json.load(f)["patch_size"])
        except Exception:
            pass
        if final_eval:
            model.cpu(); _free_cuda()
            run_final_evaluation(model_dir, report_dir, val_loader, roi_size, test_dir)
        return model

    print(f"\n🚀 SwinUNETR-X [{phase.upper()}] on {device} | no early stopping, all {epochs} epochs run "
          f"| full-volume val every {VAL_INTERVAL} ep (overlap={overlap}, TTA={VAL_TTA}, postproc={USE_POSTPROC})")

    ema_model = deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad = False
    print(f"Trainable parameters: {count_parameters(model)/1e6:.2f}M")

    criterion = CompositeLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=float(getattr(_cfg, "WEIGHT_DECAY", 0.02)))
    scheduler = build_scheduler(optimizer, epochs, warmup_epochs, eta_min=1e-6)
    scaler = GradScaler(device.type, enabled=device.type == "cuda")

    best_dice = 0.0
    history = []
    start_epoch = 1
    chosen = None





    has_resume = bool(RESUME and os.path.exists(resume_path))
    if has_resume:
        if not os.path.exists(patch_json):
            raise RuntimeError(
                f"Resume state exists but {patch_json} is missing. Refusing to guess the original patch size."
            )
        with open(patch_json, "r", encoding="utf-8") as f:
            saved_patch = tuple(int(x) for x in json.load(f)["patch_size"])
        if len(saved_patch) != 3 or any(x <= 0 for x in saved_patch):
            raise RuntimeError(f"Invalid saved training patch size in {patch_json}: {saved_patch}")
        roi_size = saved_patch
        chosen = saved_patch
    else:
        if AUTO_FIT_PATCH and device.type == "cuda":
            chosen = fit_patch_size(model, criterion, _cfg.IN_CHANNELS)
        if chosen is not None:
            roi_size = tuple(chosen)
        _atomic_write_text(patch_json, json.dumps({"patch_size": list(roi_size)}))

    if hasattr(train_loader.dataset, "patch_size"):
        train_loader.dataset.patch_size = tuple(roi_size)

    resume_signature, resume_config = _training_resume_signature(
        epochs, lr, phase, roi_size, sw_batch_size, overlap, sw_mode,
        encoder_freeze_epochs, warmup_epochs,
    )


    if has_resume:
        try:
            st = torch.load(resume_path, map_location="cpu", weights_only=False)
            saved_signature = st.get("resume_signature")
            if not saved_signature:
                raise RuntimeError(
                    "Resume checkpoint has no training configuration signature. "
                    "This run cannot be safely resumed with the current strict pipeline."
                )
            if saved_signature != resume_signature:
                raise RuntimeError(
                    "Training configuration differs from the saved resume state. "
                    "The pipeline will not mix different hyperparameters or patch sizes. "
                    f"Saved configuration: {st.get('resume_config')}"
                )
            saved_patch = tuple(int(x) for x in st.get("patch_size", []))
            if saved_patch != tuple(roi_size):
                raise RuntimeError(
                    f"Saved resume patch size {saved_patch} does not match patch_size.json {tuple(roi_size)}"
                )
            model.load_state_dict(st["model"])
            ema_model.load_state_dict(st["ema"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            try:
                scaler.load_state_dict(st["scaler"])
            except Exception:
                pass
            if st.get("phase") != phase:
                raise RuntimeError(f"Resume phase mismatch: {st.get('phase')} != {phase}")
            current_seed = int(getattr(_cfg, "EXPERIMENT_SEED", 0))
            saved_seed = int(st.get("experiment_seed", current_seed))
            if saved_seed != current_seed:
                raise RuntimeError(f"Resume seed mismatch: checkpoint has {saved_seed}, current seed is {current_seed}")
            if int(st.get("epochs", epochs)) != int(epochs):
                raise RuntimeError(
                    f"Resume epoch-count mismatch: checkpoint has {st.get('epochs')}, current config has {epochs}. "
                    "Restore the original run configuration or start a separately named experiment."
                )
            if "lr" in st and abs(float(st["lr"]) - float(lr)) > 1e-15:
                raise RuntimeError(f"Resume learning-rate mismatch: {st['lr']} != {lr}")
            best_dice = float(st.get("best_dice", 0.0))
            history = list(st.get("history", []))
            start_epoch = int(st["epoch"]) + 1
            print(f"\n🔁 [{phase.upper()}] RESUMING from {resume_path}: epoch {start_epoch}/{epochs}, "
                  f"best Mean Dice so far {best_dice:.4f}")



            if st.get("python_rng_state") is not None:
                random.setstate(st["python_rng_state"])
            if st.get("numpy_rng_state") is not None:
                np.random.set_state(st["numpy_rng_state"])
            if st.get("torch_rng_state") is not None:
                torch.set_rng_state(st["torch_rng_state"].cpu())
            if torch.cuda.is_available() and st.get("cuda_rng_state_all") is not None:
                torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda_rng_state_all"]])
            loader_generator_state = st.get("loader_generator_state")
            if loader_generator_state is not None and getattr(train_loader, "generator", None) is not None:
                train_loader.generator.set_state(loader_generator_state.cpu())
            elif start_epoch > 1:
                print("  [resume][WARN] old resume file has no DataLoader RNG state; exact shuffle replay is unavailable.")
            augmentation_rng_state = st.get("augmentation_rng_state")
            if augmentation_rng_state is not None:
                from dataset import set_augmentation_rng_state
                set_augmentation_rng_state(augmentation_rng_state)
            del st
            _truncate_csv_from_epoch(csv_path, start_epoch)
        except Exception as e:

            raise RuntimeError(
                f"Could not safely resume training from {resume_path}: {type(e).__name__}: {e}. "
                "The run has NOT been restarted. Preserve this file and inspect the error."
            ) from e

    encoder_frozen = False
    if encoder_freeze_epochs > 0 and start_epoch <= encoder_freeze_epochs:
        _set_encoder_trainable(model, False)
        encoder_frozen = True
        print(f"  🔒 Encoder frozen until epoch {encoder_freeze_epochs}.")

    t_phase = time.time()
    for epoch in range(start_epoch, epochs + 1):
        if encoder_frozen and epoch > encoder_freeze_epochs:
            _set_encoder_trainable(model, True)
            encoder_frozen = False
            print(f"  🔓 Encoder unfrozen at epoch {epoch}.")

        start = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, scaler,
            ema_model, ema_decay=float(getattr(_cfg, "EMA_DECAY", 0.999)),
            epoch=epoch, device=device)
        scheduler.step()

        do_val = (epoch % VAL_INTERVAL == 0) or epoch == epochs
        val, dice_mean = {}, float("nan")
        if do_val:
            try:
                val = validate_epoch(ema_model, val_loader, epoch, device,
                                     roi_size=roi_size, sw_batch_size=sw_batch_size,
                                     overlap=overlap, sw_mode=sw_mode)
                dice_mean = val.get("dice_mean", np.nan)
            except Exception as e:
                if not _is_oom(e):
                    raise
                _free_cuda()
                print(f"  [OOM] validation of epoch {epoch} ran out of memory - skipped")
                val = {}

        elapsed = (time.time() - start) / 60
        history.append({"epoch": epoch, "train_loss": train_loss, "val_dice": dice_mean})

        if val:
            print(f"Epoch {epoch}: Loss={train_loss:.4f} | WT={val['dice_wt']:.4f} | "
                  f"TC={val['dice_tc']:.4f} | ET={val['dice_et']:.4f} | Mean={dice_mean:.4f} | "
                  f"HD95={val.get('hd95', float('nan')):.2f} | LR={optimizer.param_groups[0]['lr']:.2e} | {elapsed:.2f} min")
            try:
                log_epoch_metrics(epoch, val, csv_path)
                plot_metrics(epoch, val, plots_dir)
            except Exception as e:
                print(f"  [WARN] could not write metrics/plot for epoch {epoch}: {e}")
        else:
            print(f"Epoch {epoch}: Loss={train_loss:.4f} | LR={optimizer.param_groups[0]['lr']:.2e} | {elapsed:.2f} min")

        if val and not np.isnan(dice_mean) and dice_mean > best_dice:
            if not safe_torch_save(ema_model.state_dict(), best_path, "best checkpoint"):
                raise RuntimeError("Could not persist the best EMA checkpoint; stopping to protect the experiment.")
            best_dice = dice_mean
            safe_torch_save(model.state_dict(), student_path, "best student checkpoint")
            print(f"  ✅ New best model saved (Mean Dice={best_dice:.4f})")



        resume_saved = safe_torch_save({
            "phase": phase, "epoch": epoch, "epochs": epochs,
            "model": model.state_dict(), "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_dice": best_dice, "history": history,
            "patch_size": list(roi_size), "lr": float(lr),
            "resume_signature": resume_signature,
            "resume_config": resume_config,
            "experiment_seed": int(getattr(_cfg, "EXPERIMENT_SEED", 0)),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader_generator_state": (
                train_loader.generator.get_state()
                if getattr(train_loader, "generator", None) is not None else None
            ),
            "augmentation_rng_state": __import__("dataset").get_augmentation_rng_state(),
        }, resume_path, "resume state")
        if not resume_saved:
            raise RuntimeError(
                f"Could not save the epoch-{epoch} resume checkpoint. Training stopped; "
                "the previous completed epoch remains the last safe resume point."
            )

        done_ep = epoch - start_epoch + 1
        eta_h = (time.time() - t_phase) / done_ep * (epochs - epoch) / 3600
        _atomic_write_text(status_path,
                           f"{time.strftime('%Y-%m-%d %H:%M:%S')}\nphase: {phase}\n"
                           f"epoch: {epoch}/{epochs}\nlast loss: {train_loss:.4f}\n"
                           f"last val mean dice: {dice_mean:.4f}\nbest val mean dice: {best_dice:.4f}\n"
                           f"ETA for this phase: {eta_h:.1f} h\n")

    if not safe_torch_save(ema_model.state_dict(), last_path, "last checkpoint"):
        raise RuntimeError("Could not persist the final EMA checkpoint; training is not marked complete.")
    if not os.path.exists(best_path):
        if not safe_torch_save(ema_model.state_dict(), best_path, "best checkpoint (fallback = last)"):
            raise RuntimeError("Could not persist fallback best checkpoint; training is not marked complete.")

    try:
        with open(os.path.join(report_dir, "training_log.txt"), "w") as f:
            for e in history:
                f.write(f"Epoch {e['epoch']}: Loss={e['train_loss']:.4f}, MeanDice={e['val_dice']:.4f}\n")
    except Exception as e:
        print(f"  [WARN] could not write training_log.txt: {e}")

    print(f"\n[{phase.upper()}] Training complete. Best per-epoch (fast val) Mean Dice: {best_dice:.4f}")
    try:
        summarize_metrics(csv_path)
    except Exception as e:
        print(f"  [WARN] summarize_metrics failed: {e}")

    _atomic_write_text(done_marker, json.dumps({
        "phase": phase, "epochs": epochs, "best_val_mean_dice": best_dice,
        "patch_size": list(roi_size), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    if not os.path.exists(done_marker) or not os.path.exists(best_path) or not os.path.exists(last_path):
        raise RuntimeError("Training completion artifacts are missing; resume state is being preserved.")
    if os.path.exists(done_marker) and os.path.exists(last_path):
        try:
            os.remove(resume_path)
        except OSError:
            pass


    del optimizer, scaler, scheduler, ema_model
    model.cpu()
    _free_cuda()

    if final_eval:
        run_final_evaluation(model_dir, report_dir, val_loader, roi_size, test_dir)

    print(f"Reports, CSV, and plots saved in: {report_dir}")
    return model





def run_final_evaluation(model_dir, report_dir, val_loader, roi_size, test_dir=None):
    from evaluate import evaluate_checkpoint
    results_json = os.path.join(report_dir, "FINAL_RESULTS.json")
    if os.path.exists(results_json):
        print(f"[final-eval] already done -> {results_json}")
        return
    best_path = os.path.join(model_dir, "swinunetr_cbam_best.pth")
    last_path = os.path.join(model_dir, "swinunetr_cbam_last.pth")
    if not os.path.exists(best_path):
        print("[final-eval] no best checkpoint found - skipped")
        return
    sweep = bool(getattr(_cfg, "FINAL_SWEEP_ON_VAL", True))
    do_test = bool(getattr(_cfg, "FINAL_EVAL_ON_TEST", True)) and test_dir and os.path.isdir(test_dir)

    variants = {"best": [best_path]}
    if os.path.exists(last_path):
        variants["ensemble_best_last"] = [best_path, last_path]

    out, failures = {"roi_size": list(roi_size), "val": {}, "test": {}}, []
    for name, ckpts in variants.items():
        print(f"\n=== FINAL EVALUATION on VAL: {name} (8-way TTA, overlap {SW_OVERLAP}"
              f"{', + post-proc sweep' if sweep else ''}) ===")
        try:
            out["val"][name] = evaluate_checkpoint(
                ckpts, val_loader=val_loader, out_dir=os.path.join(report_dir, f"final_eval_val_{name}"),
                sweep=sweep, roi_size=roi_size)
        except Exception as e:
            failures.append(f"val/{name}: {e}")
            traceback.print_exc()
        _free_cuda()

    if do_test:
        for name, ckpts in variants.items():
            v = out["val"].get(name) or {}
            kw = {}
            sb = v.get("sweep_best")
            if sb:
                kw = dict(decode_mode="regions", t_et=sb["T_ET"], min_comp=sb["MIN_COMPONENT_VOX"],
                          fill_holes=bool(sb["FILL_HOLES"]), et_min=sb["ET_MIN_VOXELS"])
                print(f"\n=== FINAL EVALUATION on held-out TEST: {name} with VAL-tuned "
                      f"post-processing {kw} ===")
            else:
                print(f"\n=== FINAL EVALUATION on held-out TEST: {name} (config post-processing) ===")
            try:
                out["test"][name] = evaluate_checkpoint(
                    ckpts, data_dir=test_dir, out_dir=os.path.join(report_dir, f"final_eval_test_{name}"),
                    roi_size=roi_size, **kw)
            except Exception as e:
                failures.append(f"test/{name}: {e}")
                traceback.print_exc()
            _free_cuda()

    lines = ["FINAL RESULTS (FINAL = TTA + region decoding + post-processing)", ""]
    for split in ("val", "test"):
        for name, summ in out[split].items():
            try:
                r = summ["results"]["FINAL"]
                lines.append(f"{split.upper():<5} {name:<20} WT {r['dice_wt']:.4f}  TC {r['dice_tc']:.4f}  "
                             f"ET {r['dice_et']:.4f}  MEAN {r['dice_mean']:.4f}  | HD95 WT/TC/ET "
                             f"{r['hd95_wt']:.2f}/{r['hd95_tc']:.2f}/{r['hd95_et']:.2f}  ({summ['cases']} cases)")
                if split == "val" and summ.get("sweep_best"):
                    sb = summ["sweep_best"]
                    lines.append(f"      best post-proc on VAL: T_ET={sb['T_ET']} MIN_COMPONENT_VOX="
                                 f"{sb['MIN_COMPONENT_VOX']} FILL_HOLES={sb['FILL_HOLES']} "
                                 f"ET_MIN_VOXELS={sb['ET_MIN_VOXELS']} -> MEAN {sb['dice_mean']:.4f} (optimistic)")
            except Exception:
                pass
    if out["test"]:
        lines += ["", "Report the TEST rows in the paper (thresholds were picked on VAL only)."]
    if failures:
        lines += ["", "FAILED STEPS:"] + [f"  {f}" for f in failures]
    txt = "\n".join(lines)
    print("\n" + txt)
    _atomic_write_text(os.path.join(report_dir, "FINAL_RESULTS.txt"), txt + "\n")
    if not failures:
        _atomic_write_text(results_json, json.dumps(out, indent=2, default=str))

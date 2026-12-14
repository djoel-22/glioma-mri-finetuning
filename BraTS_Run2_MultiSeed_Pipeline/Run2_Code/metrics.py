import os
import csv
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    jaccard_score,
)
from scipy.spatial.distance import cdist






def dice_coefficient(y_true, y_pred, smooth=1e-5):
    intersection = np.sum(y_true * y_pred)
    return (2.0 * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) + smooth)


def hausdorff_95(y_true_bin, y_pred_bin, max_points=2000):
    true_pts = np.argwhere(y_true_bin > 0)
    pred_pts = np.argwhere(y_pred_bin > 0)

    if len(true_pts) == 0 or len(pred_pts) == 0:
        return np.nan


    if len(true_pts) > max_points:
        idx = np.random.choice(len(true_pts), max_points, replace=False)
        true_pts = true_pts[idx]
    if len(pred_pts) > max_points:
        idx = np.random.choice(len(pred_pts), max_points, replace=False)
        pred_pts = pred_pts[idx]

    try:
        d_true_to_pred = cdist(true_pts, pred_pts)
        d_pred_to_true = cdist(pred_pts, true_pts)
        hd1 = np.percentile(np.min(d_true_to_pred, axis=1), 95)
        hd2 = np.percentile(np.min(d_pred_to_true, axis=1), 95)
        return float(max(hd1, hd2))
    except MemoryError:

        return np.nan






def calculate_metrics(y_true, y_pred):

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()


    y_true = np.array(y_true)
    y_pred = np.array(y_pred)


    if y_pred.ndim == 5 and y_pred.shape[1] == 1:


        y_pred_prob = y_pred[:, 0]
        y_pred_bin = (y_pred_prob > 0.5).astype(np.uint8)


        if y_true.ndim == 5 and y_true.shape[1] == 1:
            y_true_label = y_true[:, 0].astype(np.int64)
        elif y_true.ndim == 4:
            y_true_label = y_true.astype(np.int64)
        else:

            y_true_label = y_true.astype(np.int64)

        B = y_true_label.shape[0]

        dice_list = []
        iou_list = []
        f1_list = []
        acc_list = []
        hd95_list = []

        for b in range(B):
            gt = (y_true_label[b] > 0).astype(np.uint8).flatten()
            pred = y_pred_bin[b].astype(np.uint8).flatten()

            dice_list.append(dice_coefficient(gt, pred))
            try:
                iou_list.append(jaccard_score(gt, pred, zero_division=0))
            except Exception:
                iou_list.append(np.nan)
            try:
                f1_list.append(f1_score(gt, pred, zero_division=0))
            except Exception:
                f1_list.append(np.nan)
            try:
                acc_list.append(accuracy_score(gt, pred))
            except Exception:
                acc_list.append(np.nan)


            gt3 = (y_true_label[b] > 0).astype(np.uint8)
            pred3 = y_pred_bin[b].astype(np.uint8)
            hd95_list.append(hausdorff_95(gt3, pred3))

        dice = float(np.nanmean(dice_list)) if dice_list else float("nan")
        iou = float(np.nanmean(iou_list)) if iou_list else float("nan")
        f1 = float(np.nanmean(f1_list)) if f1_list else float("nan")
        acc = float(np.nanmean(acc_list)) if acc_list else float("nan")
        hd95 = float(np.nanmean([v for v in hd95_list if not np.isnan(v)])) if any([not np.isnan(v) for v in hd95_list]) else float("nan")

        return {
            "dice_wt": float(dice),
            "dice_tc": float(dice),
            "dice_et": float(dice),
            "dice_mean": float(dice),
            "iou": float(iou),
            "f1": float(f1),
            "accuracy": float(acc),
            "hd95": float(hd95),
            "hd95_wt": float(hd95),
            "hd95_tc": float(hd95),
            "hd95_et": float(hd95),
            "y_true": y_true_label.flatten() if 'y_true_label' in locals() else y_true.flatten(),
            "y_pred": y_pred_bin.flatten(),
        }


    if y_pred.ndim != 5:
        raise ValueError(f"Unsupported y_pred shape: {y_pred.shape}")


    max_logits = np.max(y_pred, axis=1, keepdims=True)
    exp_logits = np.exp(y_pred - max_logits)
    y_pred_softmax = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    y_pred_label = np.argmax(y_pred_softmax, axis=1).astype(np.int64)


    if y_true.ndim == 5 and y_true.shape[1] == 1:
        y_true_label = y_true[:, 0].astype(np.int64)
    elif y_true.ndim == 4:
        y_true_label = y_true.astype(np.int64)
    else:
        raise ValueError(f"Unsupported y_true shape: {y_true.shape}")

    B = y_true_label.shape[0]


    dice_wt_list = []
    dice_tc_list = []
    dice_et_list = []
    iou_list = []
    f1_list = []
    acc_list = []
    hd95_wt_list = []
    hd95_tc_list = []
    hd95_et_list = []

    for b in range(B):
        gt = y_true_label[b]
        pred = y_pred_label[b]


        wt_gt = (gt > 0).astype(np.uint8)
        wt_pred = (pred > 0).astype(np.uint8)

        tc_gt = ( (gt == 1) | (gt == 3) ).astype(np.uint8)
        tc_pred = ( (pred == 1) | (pred == 3) ).astype(np.uint8)

        et_gt = (gt == 3).astype(np.uint8)
        et_pred = (pred == 3).astype(np.uint8)


        def safe_dice(a, b):
            if a.sum() == 0 and b.sum() == 0:
                return 1.0
            return dice_coefficient(a, b)

        dw = safe_dice(wt_gt, wt_pred)
        dt = safe_dice(tc_gt, tc_pred)
        de = safe_dice(et_gt, et_pred)

        dice_wt_list.append(dw)
        dice_tc_list.append(dt)
        dice_et_list.append(de)


        try:
            i_w = jaccard_score(wt_gt.flatten(), wt_pred.flatten(), zero_division=0)
            i_t = jaccard_score(tc_gt.flatten(), tc_pred.flatten(), zero_division=0)
            i_e = jaccard_score(et_gt.flatten(), et_pred.flatten(), zero_division=0)
            iou_list.append(np.nanmean([i_w, i_t, i_e]))
        except Exception:
            iou_list.append(np.nan)

        f1_list.append(np.nanmean([dw, dt, de]))

        try:
            acc_list.append(accuracy_score(gt.flatten(), pred.flatten()))
        except Exception:
            acc_list.append(np.nan)


        hd95_wt_list.append(hausdorff_95(wt_gt, wt_pred))
        hd95_tc_list.append(hausdorff_95(tc_gt, tc_pred))
        hd95_et_list.append(hausdorff_95(et_gt, et_pred))


    dice_wt = float(np.nanmean(dice_wt_list)) if dice_wt_list else float("nan")
    dice_tc = float(np.nanmean(dice_tc_list)) if dice_tc_list else float("nan")
    dice_et = float(np.nanmean(dice_et_list)) if dice_et_list else float("nan")
    dice_mean = float(np.nanmean([dice_wt, dice_tc, dice_et]))

    iou = float(np.nanmean(iou_list)) if iou_list else float("nan")
    f1 = float(np.nanmean(f1_list)) if f1_list else float("nan")
    acc = float(np.nanmean(acc_list)) if acc_list else float("nan")


    hd95_wt = float(np.nanmean([v for v in hd95_wt_list if not np.isnan(v)])) if any([not np.isnan(v) for v in hd95_wt_list]) else float("nan")
    hd95_tc = float(np.nanmean([v for v in hd95_tc_list if not np.isnan(v)])) if any([not np.isnan(v) for v in hd95_tc_list]) else float("nan")
    hd95_et = float(np.nanmean([v for v in hd95_et_list if not np.isnan(v)])) if any([not np.isnan(v) for v in hd95_et_list]) else float("nan")

    hd_vals = [v for v in [hd95_wt, hd95_tc, hd95_et] if not np.isnan(v)]
    hd95 = float(np.mean(hd_vals)) if hd_vals else float("nan")

    return {
        "dice_wt": float(dice_wt),
        "dice_tc": float(dice_tc),
        "dice_et": float(dice_et),
        "dice_mean": float(dice_mean),
        "iou": float(iou),
        "f1": float(f1),
        "accuracy": float(acc),
        "hd95": float(hd95),
        "hd95_wt": float(hd95_wt),
        "hd95_tc": float(hd95_tc),
        "hd95_et": float(hd95_et),
        "y_true": y_true_label.flatten(),
        "y_pred": y_pred_label.flatten(),
    }






def plot_metrics(epoch, metrics, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    dice_wt = metrics.get("dice_wt", np.nan)
    dice_tc = metrics.get("dice_tc", np.nan)
    dice_et = metrics.get("dice_et", np.nan)
    dice_mean = metrics.get("dice_mean", np.nan)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["WT", "TC", "ET", "Mean"],
                  [dice_wt, dice_tc, dice_et, dice_mean],
                  color=["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"])
    ax.bar_label(bars, fmt="%.3f", label_type="edge")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Dice Score")
    ax.set_title(f"Per-Class Dice – Epoch {epoch}")
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"epoch_{epoch:03d}_dice.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"📊 Saved per-class Dice plot → {save_path}")
    return save_path






def log_epoch_metrics(epoch, metrics, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    fieldnames = [
        "epoch", "dice_wt", "dice_tc", "dice_et", "dice_mean",
        "iou", "f1", "accuracy", "hd95",
        "hd95_wt", "hd95_tc", "hd95_et"
    ]



    mode = "w" if int(epoch) <= 1 else "a"
    write_header = (mode == "w") or (not os.path.exists(csv_path))

    with open(csv_path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        row = {k: round(metrics.get(k, float("nan")), 6) for k in fieldnames if k != "epoch"}
        row["epoch"] = epoch
        writer.writerow(row)


def summarize_metrics(csv_path):
    if not os.path.exists(csv_path):
        print(f"No log file found: {csv_path}")
        return None

    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    if data.dtype.names is None or data.size == 0:
        print(f"Empty log file: {csv_path}")
        return None
    data = np.atleast_1d(data)

    dice_mean = data["dice_mean"]
    valid = ~np.isnan(dice_mean)
    if not valid.any():
        print("No valid dice_mean values logged.")
        return None

    best_i = int(np.nanargmax(np.where(valid, dice_mean, -np.inf)))

    def g(k):
        return float(data[k][best_i]) if k in data.dtype.names else float("nan")

    best_epoch = int(data["epoch"][best_i])
    wt, tc, et = g("dice_wt"), g("dice_tc"), g("dice_et")
    region_mean = float(np.nanmean([wt, tc, et]))

    print("\n=== RESULT TO REPORT  (best epoch = %d) ===" % best_epoch)
    print(f"  Dice  WT = {wt:.4f}")
    print(f"  Dice  TC = {tc:.4f}")
    print(f"  Dice  ET = {et:.4f}")
    print(f"  Mean Dice (WT+TC+ET)/3 = {region_mean:.4f}   <-- report this")
    print(f"  HD95  WT/TC/ET = {g('hd95_wt'):.2f} / {g('hd95_tc'):.2f} / {g('hd95_et'):.2f} mm")

    print("\n--- across-epochs stability (diagnostic only, NOT your result) ---")
    for key in data.dtype.names:
        if key == "epoch":
            continue
        vals = data[key][~np.isnan(data[key])]
        if vals.size:
            print("{:<12}: {:.4f} +/- {:.4f}".format(key.upper(), float(np.mean(vals)), float(np.std(vals))))

    return {"best_epoch": best_epoch, "dice_wt": wt, "dice_tc": tc,
            "dice_et": et, "dice_mean": region_mean}






def _remove_small_components(region_mask, min_component_vox):
    from scipy import ndimage
    if min_component_vox <= 0 or not region_mask.any():
        return region_mask
    lab, n = ndimage.label(region_mask, structure=np.ones((3, 3, 3), dtype=bool))
    if n == 0:
        return region_mask
    sizes = np.bincount(lab.ravel())
    keep_ids = sizes >= min_component_vox
    keep_ids[0] = False
    return keep_ids[lab]


def decode_regions(probs, t_wt=0.5, t_tc=0.5, t_et=0.5):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().float().cpu().numpy()
    wt = (1.0 - probs[0]) > t_wt
    tc = ((probs[1] + probs[3]) > t_tc) & wt
    et = (probs[3] > t_et) & tc


    out = np.zeros(probs.shape[1:], dtype=np.uint8)
    out[wt] = 2
    out[tc] = 1
    out[et] = 3
    return out


def decode(probs, mode="regions", t_wt=0.5, t_tc=0.5, t_et=0.5):
    if mode == "argmax":
        if isinstance(probs, torch.Tensor):


            return torch.argmax(probs, 0).to(dtype=torch.uint8).cpu().numpy()
        out = np.empty(probs.shape[1:], dtype=np.uint8)
        np.argmax(probs, axis=0, out=out)
        return out
    return decode_regions(probs, t_wt, t_tc, t_et)


def postprocess_prediction(pred_label, min_component_vox=50, et_min_voxels=100,
                           fill_holes=False, et_min_component_vox=None):
    try:
        from scipy import ndimage
    except Exception:
        return pred_label


    out = np.asarray(pred_label, dtype=np.uint8).copy()

    wt = _remove_small_components(out > 0, min_component_vox)
    out[(out > 0) & ~wt] = 0

    if et_min_component_vox is None:
        et_min_component_vox = min_component_vox
    et = _remove_small_components(out == 3, int(et_min_component_vox))
    out[(out == 3) & ~et] = 1

    if fill_holes:
        tc = (out == 1) | (out == 3)
        if tc.any():
            tc_f = ndimage.binary_fill_holes(tc)
            out[tc_f & ~tc] = 1
        wt = out > 0
        if wt.any():
            wt_f = ndimage.binary_fill_holes(wt)
            out[wt_f & ~wt] = 2

    if (out == 3).sum() < et_min_voxels:
        out[out == 3] = 1

    return out





REGIONS = {
    "wt": lambda x: x > 0,
    "tc": lambda x: (x == 1) | (x == 3),
    "et": lambda x: x == 3,
}


def _dice_bin(gt, pr):
    s = gt.sum() + pr.sum()
    if s == 0:
        return 1.0
    return float(2.0 * np.logical_and(gt, pr).sum() / s)


def _hd95_bin(gt, pr, spacing=None):
    if not gt.any() and not pr.any():
        return float("nan")
    if not gt.any() or not pr.any():
        return 373.1287
    import warnings
    from monai.metrics import compute_hausdorff_distance
    p = torch.from_numpy(pr[None, None].astype(np.float32))
    g = torch.from_numpy(gt[None, None].astype(np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        v = compute_hausdorff_distance(p, g, include_background=True, percentile=95,
                                       spacing=spacing)
    return float(v.item())


def score_case(pred_label, gt_label, compute_hd95=True, spacing=None):
    pred_label = np.asarray(pred_label)
    gt_label = np.asarray(gt_label)
    r = {}
    ious = []
    for name, fn in REGIONS.items():
        g, p = fn(gt_label), fn(pred_label)
        r[f"dice_{name}"] = _dice_bin(g, p)
        inter = np.logical_and(g, p).sum(); union = np.logical_or(g, p).sum()
        ious.append(1.0 if union == 0 else float(inter / union))
        r[f"hd95_{name}"] = _hd95_bin(g, p, spacing) if compute_hd95 else float("nan")
    r["dice_mean"] = float(np.mean([r["dice_wt"], r["dice_tc"], r["dice_et"]]))
    r["f1"] = r["dice_mean"]
    r["iou"] = float(np.mean(ious))
    r["accuracy"] = float((pred_label == gt_label).mean())
    hv = [r[f"hd95_{n}"] for n in REGIONS if not np.isnan(r[f"hd95_{n}"])]
    r["hd95"] = float(np.mean(hv)) if hv else float("nan")
    return r

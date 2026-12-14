import os
import json
import hashlib
import argparse
import numpy as np
import nibabel as nib

NUM_CLASSES = 4
MAX_COORDS_PER_CLASS = 20000



def settings_key(settings):
    return hashlib.md5(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def cache_dir_for(root_dir, settings, cache_root):
    name = os.path.basename(os.path.normpath(root_dir))
    parent = os.path.basename(os.path.dirname(os.path.normpath(root_dir)))
    return os.path.join(cache_root, f"{parent}_{name}_{settings_key(settings)}")


def map_labels(seg):
    seg = np.rint(seg).astype(np.int16)
    u = set(np.unique(seg).tolist())
    if 3 not in u and 4 in u:
        seg[seg == 4] = 3
    seg[seg < 0] = 0
    seg[seg >= NUM_CLASSES] = 0
    return seg.astype(np.uint8)


def _zscore_in_mask(x, mask, clip=None):
    out = np.zeros_like(x, dtype=np.float32)
    if mask.sum() < 10:
        return out
    v = x[mask]
    if clip is not None:
        lo, hi = np.percentile(v, clip)
        v = np.clip(v, lo, hi)
    mu, sd = float(v.mean()), float(v.std())
    out[mask] = (v - mu) / max(sd, 1e-6)
    return out


def _minmax(x):
    x = x.astype(np.float32)
    mn, mx = x.min(), x.max()
    if mx - mn < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def brain_bbox(mask, margin, extra=None):
    m = mask if extra is None else (mask | extra)
    if not m.any():
        return tuple(slice(0, s) for s in mask.shape)
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))



def preprocess_case(case_dir, case_id, settings, with_label=True):
    mods = settings["mods"]
    raw = []
    for m in mods:
        p = os.path.join(case_dir, f"{case_id}_{m}.nii.gz")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing modality file: {p}")
        raw.append(np.asarray(nib.load(p).dataobj, dtype=np.float32))
    raw = np.stack(raw, 0)
    orig_shape = raw.shape[1:]

    seg = None
    if with_label:
        sp = os.path.join(case_dir, f"{case_id}_SEG.nii.gz")
        if not os.path.exists(sp):
            raise FileNotFoundError(f"Missing segmentation mask: {sp}")
        seg = map_labels(np.asarray(nib.load(sp).dataobj, dtype=np.float32))

    brain = np.any(raw != 0, axis=0)

    if settings["crop"]:
        bb = brain_bbox(brain, settings["margin"], extra=(seg > 0) if seg is not None else None)
    else:
        bb = tuple(slice(0, s) for s in orig_shape)
    raw = raw[(slice(None),) + bb]
    brain = brain[bb]
    if seg is not None:
        seg = seg[bb]

    chans = []
    if settings["norm"] == "minmax":
        chans = [_minmax(raw[i]) for i in range(len(mods))]
    else:
        clip = settings.get("clip")
        chans = [_zscore_in_mask(raw[i], brain, clip) for i in range(len(mods))]

    if settings.get("sub"):
        i_c, i_n = mods.index("T1C"), mods.index("T1N")
        diff = chans[i_c] - chans[i_n]
        chans.append(_zscore_in_mask(diff, brain, settings.get("clip")))

    image = np.stack(chans, 0).astype(np.float32)

    meta = {"case_id": case_id, "orig_shape": [int(s) for s in orig_shape],
            "bbox": [[s.start, s.stop] for s in bb], "shape": list(image.shape[1:])}
    return image, seg, meta


def class_coords(seg, rng=None):
    rng = rng or np.random.default_rng(0)
    out = {}
    for c in (1, 2, 3):
        idx = np.argwhere(seg == c)
        if len(idx) > MAX_COORDS_PER_CLASS:
            idx = idx[rng.choice(len(idx), MAX_COORDS_PER_CLASS, replace=False)]
        out[c] = idx.astype(np.int16)
    return out












import errno
import shutil

NOSPACE = "nospace"


def cache_paths(cdir, case_id):
    return (os.path.join(cdir, f"{case_id}_img.npy"),
            os.path.join(cdir, f"{case_id}_seg.npy"),
            os.path.join(cdir, f"{case_id}_coords.npz"),
            os.path.join(cdir, f"{case_id}_meta.json"))


def _npy_ok(path, ndim=None):
    try:
        if not os.path.isfile(path):
            return False
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        ok = True
        if ndim is not None and arr.ndim != ndim:
            ok = False
        expected = int(arr.offset) + int(arr.size) * int(arr.dtype.itemsize)
        del arr
        return ok and os.path.getsize(path) == expected
    except Exception:
        return False


def _npz_ok(path):
    try:
        if not os.path.isfile(path):
            return False
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                z[k]
        return True
    except Exception:
        return False


def _json_ok(path):
    try:
        with open(path) as f:
            json.load(f)
        return True
    except Exception:
        return False


def case_cache_ok(cdir, case_id, need_coords=True):
    img_p, seg_p, crd_p, meta_p = cache_paths(cdir, case_id)
    return (os.path.isfile(meta_p) and _json_ok(meta_p)
            and _npy_ok(img_p, ndim=4) and _npy_ok(seg_p, ndim=3)
            and (not need_coords or _npz_ok(crd_p)))


def remove_case_cache(cdir, case_id):
    for p in cache_paths(cdir, case_id):
        for q in (p, p + ".tmp"):
            try:
                if os.path.exists(q):
                    os.remove(q)
            except OSError:
                pass


def free_gb(path):
    try:
        p = path
        while p and not os.path.exists(p):
            p = os.path.dirname(p)
        return shutil.disk_usage(p or ".").free / 1024 ** 3
    except Exception:
        return float("inf")


def _atomic_save(path, writer):
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def _is_nospace(e):
    return isinstance(e, OSError) and (getattr(e, "errno", None) in (errno.ENOSPC, 28)
                                       or "No space left" in str(e)
                                       or getattr(e, "winerror", None) == 112)


def write_cache(root_dir, case_id, settings, cdir, min_free_gb=0.0):
    if case_cache_ok(cdir, case_id):
        return case_id, "cached"
    remove_case_cache(cdir, case_id)
    if free_gb(cdir) < min_free_gb + 0.1:
        return case_id, NOSPACE
    image, seg, meta = preprocess_case(os.path.join(root_dir, case_id), case_id, settings)
    img_p, seg_p, crd_p, meta_p = cache_paths(cdir, case_id)
    need = (image.size * 2 + seg.size) / 1024 ** 3
    if free_gb(cdir) < min_free_gb + need + 0.05:
        return case_id, NOSPACE
    coords = {str(k): v for k, v in class_coords(seg).items()}
    try:
        _atomic_save(img_p, lambda f: np.save(f, image.astype(np.float16)))
        _atomic_save(seg_p, lambda f: np.save(f, seg.astype(np.uint8)))
        _atomic_save(crd_p, lambda f: np.savez_compressed(f, **coords))
        _atomic_save(meta_p, lambda f: f.write(json.dumps(meta).encode()))
    except Exception as e:
        remove_case_cache(cdir, case_id)
        if _is_nospace(e):
            return case_id, NOSPACE
        raise
    return case_id, "written"


def _worker(args):
    try:
        return write_cache(*args)
    except Exception as e:
        return args[1], f"ERROR {type(e).__name__}: {e}"


def _list_cases(root_dir):
    return sorted(d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)))


def build_cache(root_dir, settings, cache_root, workers=4, min_free_gb=None):
    if min_free_gb is None:
        try:
            import config
            min_free_gb = float(getattr(config, "CACHE_MIN_FREE_GB", 20))
        except Exception:
            min_free_gb = 20.0
    cdir = cache_dir_for(root_dir, settings, cache_root)
    try:
        os.makedirs(cdir, exist_ok=True)
        _atomic_save(os.path.join(cdir, "settings.json"),
                     lambda f: f.write(json.dumps(settings, indent=2).encode()))
    except Exception as e:
        print(f"[preprocess] cannot write cache folder {cdir} ({e}) -> this split will be "
              f"preprocessed on the fly")
        return cdir

    for fn in os.listdir(cdir):
        if fn.endswith(".tmp"):
            try:
                os.remove(os.path.join(cdir, fn))
            except OSError:
                pass
    cases = _list_cases(root_dir)
    jobs = [(root_dir, c, settings, cdir, min_free_gb) for c in cases]
    counts = {"cached": 0, "written": 0, NOSPACE: 0, "error": 0}
    try:
        from tqdm import tqdm
    except Exception:
        tqdm = lambda x, **k: x
    print(f"[preprocess] {os.path.basename(cdir)}: {len(jobs)} cases, free disk "
          f"{free_gb(cdir):.1f} GB (keeping >= {min_free_gb:.0f} GB free)")

    def _handle(cid, status):
        if status.startswith("ERROR"):
            counts["error"] += 1
            print(f"  {cid}: {status}")
        else:
            counts[status] = counts.get(status, 0) + 1

    if workers > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for cid, status in tqdm(pool.imap_unordered(_worker, jobs), total=len(jobs),
                                    desc=os.path.basename(cdir), ncols=100):
                _handle(cid, status)
    else:
        for j in tqdm(jobs, desc=os.path.basename(cdir), ncols=100):
            _handle(*_worker(j))
    print(f"[preprocess] {root_dir} -> {cdir}  ({len(jobs)} cases: {counts['cached']} already "
          f"cached, {counts['written']} written, {counts[NOSPACE]} skipped for disk space, "
          f"{counts['error']} errors)")
    if counts[NOSPACE]:
        print(f"[preprocess][WARN] disk almost full: {counts[NOSPACE]} case(s) of this split "
              f"are NOT cached and will be preprocessed on the fly (slower, same results). "
              f"Free some space and re-run to cache them.")
    return cdir


def cleanup_unused_caches(cache_root, keep_dirs):
    if not os.path.isdir(cache_root):
        return 0.0
    keep = {os.path.normcase(os.path.abspath(d)) for d in keep_dirs}
    freed = 0.0
    for name in sorted(os.listdir(cache_root)):
        d = os.path.join(cache_root, name)
        if not os.path.isdir(d) or os.path.normcase(os.path.abspath(d)) in keep:
            continue
        if not os.path.isfile(os.path.join(d, "settings.json")):
            continue
        size = 0
        for fn in os.listdir(d):
            try:
                size += os.path.getsize(os.path.join(d, fn))
            except OSError:
                pass
        try:
            shutil.rmtree(d)
            freed += size / 1024 ** 3
            print(f"[cache] removed unused cache {d} ({size / 1024 ** 3:.1f} GB)")
        except Exception as e:
            print(f"[cache] could not remove {d}: {e}")
    return freed


if __name__ == "__main__":
    import config
    ap = argparse.ArgumentParser(description="Build the preprocessed .npy cache")
    ap.add_argument("--data", default=None, help="single case folder (default: all configured splits)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    s = config.preprocessing_settings()
    roots = [a.data] if a.data else [r for r in (config.BRATS2024_TRAIN, config.BRATS2024_VAL,
                                                 config.BRATS2023_TRAIN, config.BRATS2023_VAL,
                                                 config.BRATS2023_TEST) if r]
    print("[preprocess] settings:", s)
    for r in roots:
        if os.path.isdir(r):
            build_cache(r, s, config.CACHE_DIR, a.workers)
        else:
            print(f"[preprocess] skip (not found): {r}")

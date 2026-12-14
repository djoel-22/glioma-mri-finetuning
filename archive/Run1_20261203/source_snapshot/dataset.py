import os
import json
import random
import warnings
import torch
import numpy as np
from torch.utils.data import Dataset

import config
from config import PATCH_SIZE, FG_SAMPLE_PROB, CLASS_SAMPLE_WEIGHTS
from preprocessing import (preprocess_case, class_coords, cache_dir_for, cache_paths,
                           map_labels, case_cache_ok, remove_case_cache)

_TRAIN_TRANSFORMS = None
_AUG_WARNED = False
NUM_CLASSES = 4


def _get_cached_train_transforms():
    global _TRAIN_TRANSFORMS
    if _TRAIN_TRANSFORMS is None:
        from trainer import get_train_transforms
        _TRAIN_TRANSFORMS = get_train_transforms()
    return _TRAIN_TRANSFORMS


class BraTSDataset3D(Dataset):
    def __init__(self, root_dir, modalities=None, augment=False, mode=None,
                 settings=None, use_cache=None, strict=False):
        super().__init__()
        self.root_dir = root_dir
        self.mode = mode or ("train" if augment else "val")
        assert self.mode in ("train", "val")
        self.strict = bool(strict)
        self.settings = settings or config.preprocessing_settings()


        self.patch_size = tuple(PATCH_SIZE)
        if modalities:
            self.settings = dict(self.settings, mods=list(modalities))

        if not os.path.isdir(self.root_dir):
            raise RuntimeError(f"Dataset root not found: {self.root_dir}")
        all_cases = sorted(
            d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)))


        need = [f"{m}.nii.gz" for m in self.settings["mods"]] + ["SEG.nii.gz"]
        self.patients, bad = [], []
        for c in all_cases:
            if all(os.path.exists(os.path.join(root_dir, c, f"{c}_{n}")) for n in need):
                self.patients.append(c)
            else:
                bad.append(c)
        if bad and self.strict:
            preview = bad[:10]
            suffix = " ..." if len(bad) > len(preview) else ""
            raise RuntimeError(
                f"Strict dataset validation failed: {len(bad)} case folder(s) in "
                f"{root_dir} are missing one or more required modality/SEG files: "
                f"{preview}{suffix}. No cases were silently excluded."
            )
        if bad:
            print(f"[dataset][WARN] {len(bad)} case(s) in {root_dir} have missing files and "
                  f"are skipped: {bad[:5]}{' ...' if len(bad) > 5 else ''}")
        if not self.patients:
            raise RuntimeError(f"No usable patient folders found in {root_dir}")

        use_cache = config.USE_CACHE if use_cache is None else use_cache
        self.cdir = None
        if use_cache:
            cdir = cache_dir_for(root_dir, self.settings, config.CACHE_DIR)
            if os.path.isdir(cdir):
                self.cdir = cdir
                print(f"[dataset] using cache {cdir}")
            else:
                print(f"[dataset] no cache for {root_dir} (run `python preprocessing.py` "
                      f"for much faster loading) -> preprocessing on the fly")

    def __len__(self):
        return len(self.patients)


    def _map_labels(self, seg):
        return map_labels(seg)


    def _load_cached(self, cid):
        img_p, seg_p, crd_p, meta_p = cache_paths(self.cdir, cid)
        if not os.path.exists(meta_p):
            return None
        try:




            image_mm = np.load(img_p, mmap_mode="r", allow_pickle=False)
            image = image_mm.astype(np.float32, copy=True)
            del image_mm
            seg = np.load(seg_p, mmap_mode="r", allow_pickle=False)
            coords = None
            if self.mode == "train":
                with np.load(crd_p) as z:
                    coords = {int(k): z[k] for k in z.files}
            if image.ndim != 4 or seg.shape != image.shape[1:]:
                raise ValueError(f"shape mismatch {image.shape} vs {seg.shape}")
            return cid, image, seg, coords
        except MemoryError:


            raise
        except Exception as e:


            print(f"[dataset][WARN] corrupt cache for {cid} ({type(e).__name__}: {e}) -> "
                  f"deleted, using the raw .nii.gz instead")
            if not case_cache_ok(self.cdir, cid, need_coords=(self.mode == "train")):
                remove_case_cache(self.cdir, cid)
            return None

    def _load(self, idx):
        cid = self.patients[idx]
        if self.cdir is not None:
            out = self._load_cached(cid)
            if out is not None:
                return out
        image, seg, _ = preprocess_case(os.path.join(self.root_dir, cid), cid, self.settings)


        coords = class_coords(seg) if self.mode == "train" else None
        return cid, image, seg, coords

    def _load_safe(self, idx):
        if self.mode != "train":
            return self._load(idx)

        last = None
        for attempt in range(10):
            j = idx if attempt == 0 else random.randrange(len(self.patients))
            try:
                return self._load(j)
            except Exception as e:
                last = e
                print(f"[dataset][WARN] could not load training case {self.patients[j]}: "
                      f"{type(e).__name__}: {e} -> trying another training case")
        raise RuntimeError(f"10 training cases in a row failed to load from {self.root_dir}") from last


    def _pick_center(self, coords):
        if random.random() >= FG_SAMPLE_PROB or coords is None:
            return None
        present = [c for c in (1, 2, 3) if c in coords and len(coords[c]) > 0]
        if not present:
            return None
        w = np.array([CLASS_SAMPLE_WEIGHTS.get(c, 0.0) for c in present], dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(present)) / len(present)
        c = present[int(np.random.choice(len(present), p=w))]
        vox = coords[c]
        return vox[random.randint(0, len(vox) - 1)]

    def _crop_or_pad(self, image, seg, coords):
        ph, pw, pd = self.patch_size
        _, h, w, d = image.shape
        pads = [max(p - s, 0) for p, s in zip((ph, pw, pd), (h, w, d))]
        offs = [p // 2 for p in pads]
        if any(pads):
            cfg = ((0, 0),) + tuple((o, p - o) for o, p in zip(offs, pads))
            image = np.pad(image, cfg, mode="constant", constant_values=0.0)
            seg = np.pad(seg, cfg[1:], mode="constant", constant_values=0)
        _, h, w, d = image.shape

        c = self._pick_center(coords)
        if c is not None:
            c = np.asarray(c, dtype=np.int64) + np.asarray(offs)

            c = c + np.random.randint(-ph // 4, ph // 4 + 1, size=3)
            s = [int(np.clip(c[i] - p // 2, 0, dim - p)) for i, (p, dim) in
                 enumerate(zip((ph, pw, pd), (h, w, d)))]
        else:
            s = [random.randint(0, dim - p) for p, dim in zip((ph, pw, pd), (h, w, d))]

        sl = tuple(slice(a, a + p) for a, p in zip(s, (ph, pw, pd)))
        return (np.ascontiguousarray(image[(slice(None),) + sl]),
                np.ascontiguousarray(seg[sl]))

    def __getitem__(self, idx):
        global _AUG_WARNED
        cid, image, seg, coords = self._load_safe(idx)

        if self.mode == "train":
            image, seg = self._crop_or_pad(image, seg, coords)
            label = seg[None]
            try:
                aug = _get_cached_train_transforms()({
                    "image": torch.as_tensor(image, dtype=torch.float32),
                    "label": torch.as_tensor(label, dtype=torch.float32)})
                img_t = torch.as_tensor(aug["image"]).float()
                lbl_t = torch.as_tensor(aug["label"])
                img_t = img_t.as_tensor() if hasattr(img_t, "as_tensor") else img_t
                lbl_t = lbl_t.as_tensor() if hasattr(lbl_t, "as_tensor") else lbl_t
                image = img_t.numpy()
                label = map_labels(lbl_t.numpy())
            except Exception as e:
                if not _AUG_WARNED:
                    warnings.warn(f"[dataset] augmentation failed, using un-augmented patch: {e}")
                    _AUG_WARNED = True
        else:
            label = seg[None]

        image_np = np.ascontiguousarray(image, dtype=np.float32)

        label_np = np.array(label, copy=True, order="C")
        return {"image": torch.from_numpy(image_np),
                "label": torch.from_numpy(label_np),
                "case_id": cid}

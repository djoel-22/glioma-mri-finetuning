import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from scipy import ndimage

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
DATA = ROOT / "external_data" / "BraTS_Africa"
ARCHIVE = DATA / "ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData.zip"
CASES = DATA / "cases"
MODALITIES = {"t1n", "t1c", "t2w", "t2f", "seg"}
PATTERN = re.compile(r"(BraTS-SSA-\d+-\d+)-(t1n|t1c|t2w|t2f|seg)\.nii\.gz")
ZIP_MD5 = "493175e49dba174172b508615a0330bb"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract():
    if digest(ARCHIVE, "md5") != ZIP_MD5:
        raise ValueError("BraTS-Africa archive does not match the official release checksum.")
    print("Verified archive checksum. Extracting 60 cases to the separate external data directory.", flush=True)
    with ZipFile(ARCHIVE) as archive:
        entries = {}
        for member in archive.infolist():
            match = PATTERN.fullmatch(Path(member.filename).name)
            if not match:
                continue
            case, modality = match.groups()
            if modality in entries.setdefault(case, {}):
                raise ValueError(f"Duplicate archive member: {case}, {modality}")
            entries[case][modality] = member
        if len(entries) != 60 or any(set(members) != MODALITIES for members in entries.values()):
            raise ValueError("Expected 60 cases with exactly four modalities and one segmentation each.")
        for case, members in sorted(entries.items()):
            case_path = CASES / case
            case_path.mkdir(parents=True, exist_ok=True)
            for modality, member in members.items():
                path = case_path / f"{case}_{modality.upper()}.nii.gz"
                temp = path.with_suffix(".gz.tmp")
                with archive.open(member) as source, temp.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temp.replace(path)
    if set(p.name for p in CASES.iterdir()) != set(entries):
        raise ValueError("Unexpected files in the normalized external cohort directory.")
    return sorted(entries)


def inspect_case(case):
    folder = CASES / case
    label = nib.load(folder / f"{case}_SEG.nii.gz")
    spacing = label.header.get_zooms()
    if len(label.shape) != 3 or not np.allclose(spacing, [1, 1, 1]):
        raise ValueError(f"{case}: expected a three-dimensional 1 mm isotropic grid")
    for modality in sorted(MODALITIES - {"seg"}):
        image = nib.load(folder / f"{case}_{modality.upper()}.nii.gz")
        if image.shape != label.shape or not np.allclose(image.affine, label.affine):
            raise ValueError(f"{case}: image and label grid differ for {modality}")
    array = np.asarray(label.dataobj)
    labels = np.unique(array)
    if not set(labels).issubset({0, 1, 2, 3}) or not np.any(array):
        raise ValueError(f"{case}: unexpected or empty reference labels {labels}")
    components, _ = ndimage.label(array == 3, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(components.ravel())[1:].tolist()
    return {
        "case": case,
        "shape": list(label.shape),
        "labels": labels.astype(int).tolist(),
        "et_voxels": sum(sizes),
        "et_components_voxels": sizes,
        "files_sha256": {
            m: digest(folder / f"{case}_{m.upper()}.nii.gz") for m in sorted(MODALITIES)
        },
    }


def main():
    case_ids = extract()
    with ThreadPoolExecutor(max_workers=4) as pool:
        cases = list(pool.map(inspect_case, case_ids))
        internal = ROOT / "dataset_split"
        split_ids = {p.name for p in internal.glob("*/*/*") if p.is_dir()}
        group = lambda s: re.sub(r"-\d{3}$", "", s)
        ext_groups = {group(c) for c in case_ids}
        if ext_groups & {group(c) for c in split_ids} or len(ext_groups) != len(case_ids):
            raise ValueError("Case grouping check failed.")
        print("Checking for exact T1-postcontrast file duplicates across the existing BraTS splits.", flush=True)
        source_paths = sorted(internal.glob("*/*/*/*_T1C.nii.gz"))
        external_hashes = {c["files_sha256"]["t1c"] for c in cases}
        matches = [str(p.relative_to(ROOT)) for p, sha in zip(source_paths, pool.map(digest, source_paths)) if sha in external_hashes]
    if not source_paths or matches:
        raise ValueError(f"Internal overlap check failed or found exact matches: {matches}")
    summary = {
        "cohort": "BraTS-Africa 2023 challenge training subset, v2",
        "archive_md5": ZIP_MD5,
        "reference_et_label": 3,
        "voxel_volume_mm3": 1,
        "cases": cases,
        "statistics": {
            "case_count": len(cases),
            "et_positive_cases": sum(c["et_voxels"] > 0 for c in cases),
            "small_et_components_under_500_mm3": sum(n < 500 for c in cases for n in c["et_components_voxels"]),
            "cases_with_small_et_components": sum(any(n < 500 for n in c["et_components_voxels"]) for c in cases),
        },
        "overlap_check": {
            "same_id_patient_groups": 0,
            "internal_t1c_files_checked": len(source_paths),
            "exact_t1c_file_matches": matches,
            "limitation": "Different identifiers or preprocessing can hide cross-release patient overlap. Patient-level disjointness is not established by these checks.",
        },
    }
    temp = WORK / "cohort_intake.json.tmp"
    temp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temp.replace(WORK / "cohort_intake.json")
    print(json.dumps(summary["statistics"], indent=2), flush=True)


if __name__ == "__main__":
    main()

from pathlib import Path
from collections import defaultdict
import random
import os
import re





BASE = Path(os.environ.get("JOURNAL_BASE") or Path(__file__).resolve().parents[2]).resolve()
SOURCE = BASE / "dataset"
DEST = BASE / "dataset_split"

SEED = 42
TEST_RATIO = 0.15

MODALITIES = [
    "T1C",
    "T1N",
    "T2F",
    "T2W",
    "SEG",
]





def patient_group(case_id):
    return re.sub(r"-\d{3}$", "", case_id)


def get_case_map(split_path):

    cases = {}


    for folder in split_path.iterdir():
        if folder.is_dir():
            cases[folder.name] = folder


    flat = defaultdict(list)

    for file in split_path.glob("*.nii.gz"):
        match = re.match(
            r"^(.+?)_(T1C|T1N|T2F|T2W|SEG)\.nii\.gz$",
            file.name,
            re.IGNORECASE,
        )

        if match:
            flat[match.group(1)].append(file)

    return cases, flat


def get_case_files(case_id, folder, flat):
    required = {
        f"{case_id}_{modality}.nii.gz"
        for modality in MODALITIES
    }

    if folder is not None:
        available = {
            p.name: p for p in folder.iterdir() if p.is_file()
        }

        if required.issubset(available):
            return [available[name] for name in sorted(required)]

    available = {
        p.name: p for p in flat.get(case_id, [])
    }

    if required.issubset(available):
        return [available[name] for name in sorted(required)]

    return None






def make_case(case_id, files, destination):
    target = destination / case_id

    if target.exists():
        raise FileExistsError(
            f"Destination already exists: {target}"
        )

    target.mkdir(parents=True)

    try:
        for source_file in files:
            os.link(
                str(source_file),
                str(target / source_file.name)
            )

    except Exception:

        for item in target.iterdir():
            item.unlink()

        target.rmdir()
        raise






def inspect_split(path):
    if not path.exists():
        raise FileNotFoundError(path)

    folders, flat = get_case_map(path)

    case_ids = sorted(set(folders) | set(flat))

    valid = {}
    invalid = []

    for case_id in case_ids:
        files = get_case_files(
            case_id,
            folders.get(case_id),
            flat
        )

        if files is None:
            invalid.append(case_id)
        else:
            valid[case_id] = files

    if invalid:
        raise RuntimeError(
            f"{path}: {len(invalid)} incomplete cases. "
            f"Examples: {invalid[:10]}"
        )

    if not valid:
        raise RuntimeError(f"No valid cases found in {path}")

    return valid






def main():

    if DEST.exists():
        raise FileExistsError(
            f"{DEST} already exists. "
            "Inspect it before running; this script will not overwrite it."
        )

    print("=" * 65)
    print("BraTS DATASET ORGANIZER")
    print("=" * 65)


    train23 = inspect_split(SOURCE / "BraTS2023" / "train")
    val23 = inspect_split(SOURCE / "BraTS2023" / "val")

    train24 = inspect_split(SOURCE / "BraTS2024" / "train")
    val24 = inspect_split(SOURCE / "BraTS2024" / "val")

    print("\nSource validation successful.")
    print(f"BraTS-2023 train: {len(train23)} cases")
    print(f"BraTS-2023 val:   {len(val23)} cases")
    print(f"BraTS-2024 train: {len(train24)} cases")
    print(f"BraTS-2024 val:   {len(val24)} cases")


    val23_groups = {
        patient_group(case_id) for case_id in val23
    }


    brats24_groups = {
        patient_group(case_id)
        for case_id in list(train24) + list(val24)
    }


    eligible_groups = sorted({
        patient_group(case_id)
        for case_id in train23
        if patient_group(case_id) not in val23_groups
        and patient_group(case_id) not in brats24_groups
    })

    if not eligible_groups:
        raise RuntimeError("No eligible BraTS-2023 test groups.")


    rng = random.Random(SEED)
    rng.shuffle(eligible_groups)

    test_count = round(len(eligible_groups) * TEST_RATIO)
    test_groups = set(eligible_groups[:test_count])


    test_cases = {
        cid: files for cid, files in train23.items()
        if patient_group(cid) in test_groups
    }

    remaining_train = {
        cid: files for cid, files in train23.items()
        if patient_group(cid) not in val23_groups
        and patient_group(cid) not in brats24_groups
        and patient_group(cid) not in test_groups
    }

    if not test_cases or not remaining_train:
        raise RuntimeError("Invalid train/test split.")


    train_groups = {
        patient_group(cid) for cid in remaining_train
    }

    assert not (train_groups & test_groups)
    assert not (test_groups & val23_groups)
    assert not (test_groups & brats24_groups)

    print("\n========== SPLIT PLAN ==========")
    print("Test patient groups:", len(test_groups))
    print("Test cases:", len(test_cases))
    print("Remaining eligible training cases:", len(remaining_train))
    print("Existing validation cases:", len(val23))
    print("BraTS-2024 train cases:", len(train24))
    print("BraTS-2024 val cases:", len(val24))

    print("\nCreating destination using hard links...")


    DEST.mkdir(parents=True)

    splits = [
        ("BraTS2023", "train", remaining_train),
        ("BraTS2023", "val", val23),
        ("BraTS2023", "test", test_cases),
        ("BraTS2024", "train", train24),
        ("BraTS2024", "val", val24),
    ]

    try:
        for dataset, split, cases in splits:

            destination = DEST / dataset / split
            destination.mkdir(parents=True)

            print(f"\nPreparing {dataset}/{split}: {len(cases)} cases")

            for index, (case_id, files) in enumerate(
                sorted(cases.items()), start=1
            ):
                make_case(case_id, files, destination)

                if index % 50 == 0:
                    print(f"  {index}/{len(cases)}")

        print("\n========== FINAL VERIFICATION ==========")

        for dataset, split, _ in splits:
            path = DEST / dataset / split
            prepared = inspect_split(path)
            print(f"{dataset}/{split}: {len(prepared)} valid cases")

        print("\nSUCCESS: Dataset preparation completed.")
        print("Original dataset has not been modified.")
        print("Source code has not been modified.")
        print("Destination:", DEST)

    except Exception:
        print("\nERROR: Preparation failed.")
        print("The original dataset remains untouched.")
        print("Inspect the destination before retrying.")
        raise


if __name__ == "__main__":
    main()

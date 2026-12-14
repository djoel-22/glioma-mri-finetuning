import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def read_cases(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        cases = {}
        for row in csv.DictReader(handle):
            case = row["case"]
            if case in cases:
                raise ValueError(f"Duplicate case {case} in {path}")
            cases[case] = row
    return cases


def summarize(reference, continuations, external):
    cases = sorted(reference)
    if any(set(run) != set(cases) for run in continuations):
        raise ValueError("Runs must contain the same cases")
    expected = 60 if external else 133
    if len(cases) != expected:
        raise ValueError(f"Expected {expected} cases")

    groups = {}
    for i, case in enumerate(cases):
        key = case if external else re.sub(r"-\d{3}$", "", case)
        groups.setdefault(key, []).append(i)
    blocks = list(groups.values())
    indices = np.random.default_rng(42).integers(len(blocks), size=(50000, len(blocks)))
    scan_counts = np.array([len(block) for block in blocks])

    for stage in (("pre_filter", "final") if external else ("tta", "final")):
        metrics = {name: None for name in ("dice_wt", "dice_tc", "dice_et", "dice_mean")}
        if external:
            metrics.update({
                "et_detected_lesions": "et_reference_lesions",
                "small_et_detected_lesions": "small_et_reference_lesions",
                "et_false_positive_lesions": None,
            })
        stage_result = {}
        for metric, denominator in metrics.items():
            key = f"{stage}_{metric}"
            ref = np.asarray([float(reference[case][key]) for case in cases])
            seeds = np.asarray([[float(run[case][key]) for case in cases] for run in continuations])
            delta = seeds.mean(axis=0) - ref
            by_group = np.array([delta[block].sum() for block in blocks])
            weights = scan_counts
            if denominator:
                truth = np.asarray([float(reference[case][f"{stage}_{denominator}"]) for case in cases])
                weights = np.array([truth[block].sum() for block in blocks])
            samples = by_group[indices].sum(axis=1) / weights[indices].sum(axis=1)
            stage_result[metric] = {
                "reference": float(ref.sum() / weights.sum()),
                "continuation_mean": float(seeds.mean(axis=0).sum() / weights.sum()),
                "paired_change": float(delta.sum() / weights.sum()),
                "interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
        print(json.dumps({stage: stage_result}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("continuations", type=Path, nargs="+")
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    summarize(read_cases(args.reference), [read_cases(path) for path in args.continuations], args.external)

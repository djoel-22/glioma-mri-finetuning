from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

BASE = Path(os.environ.get("JOURNAL_BASE") or Path(__file__).resolve().parents[1]).resolve()
PACKAGE_DIR = Path(__file__).resolve().parent
CODE_DIR = PACKAGE_DIR / "Run2_Code"
RUN1_ARCHIVE = BASE / "archive" / "Run1_20261203"
RUN1_BEST = RUN1_ARCHIVE / "model" / "finetune" / "swinunetr_cbam_best.pth"
RESULTS_ROOT = BASE / "experiments" / "Run2_FiveSeeds"
STATE_PATH = RESULTS_ROOT / "pipeline_state.json"
MANIFEST_PATH = RESULTS_ROOT / "pipeline_manifest.json"
LOCK_PATH = RESULTS_ROOT / "pipeline.lock"
SEEDS = [2027, 2028, 2029, 2030, 2031]
EPOCHS = int(os.environ.get("BRATS_RUN2_EPOCHS", "80"))
LEARNING_RATE = float(os.environ.get("BRATS_RUN2_LR", "1.0e-5"))

METRICS = ["dice_wt", "dice_tc", "dice_et", "dice_mean", "hd95_wt", "hd95_tc", "hd95_et", "hd95"]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, allow_nan=True)
            f.flush()
            os.fsync(f.fileno())
        last_error = None
        for attempt in range(30):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(min(0.15 * (attempt + 1), 0.75))
        raise PermissionError(f"Could not replace {path} after 30 retries") from last_error
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass

def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_root(seed: int) -> Path:
    return RESULTS_ROOT / f"seed_{seed}"


def seed_outputs(seed: int) -> dict[str, Path]:
    root = seed_root(seed)
    model_dir = root / "model" / "finetune_et"
    report_dir = root / "report" / "finetune_et"
    val_dir = report_dir / "final_eval_val_ensemble_best_last"
    test_dir = report_dir / "final_eval_test_ensemble_best_last"
    return {
        "root": root,
        "model": model_dir,
        "report": report_dir,
        "best": model_dir / "swinunetr_cbam_best.pth",
        "last": model_dir / "swinunetr_cbam_last.pth",
        "done": model_dir / "TRAINING_COMPLETE.json",
        "val": val_dir,
        "test": test_dir,
    }


def evaluation_complete(out_dir: Path) -> bool:
    status = read_json(out_dir / "evaluation_status.json", {}) or {}
    summary = read_json(out_dir / "summary.json", {}) or {}
    per_case = out_dir / "per_case.csv"
    if not per_case.exists():
        return False
    try:
        with open(per_case, "r", newline="", encoding="utf-8") as f:
            count = sum(1 for _ in csv.DictReader(f))
    except Exception:
        return False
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


def seed_artifacts_complete(seed: int) -> bool:
    o = seed_outputs(seed)
    return bool(
        o["done"].exists()
        and o["best"].exists()
        and o["last"].exists()
        and evaluation_complete(o["val"])
        and evaluation_complete(o["test"])
    )


def seed_complete(seed: int) -> bool:
    o = seed_outputs(seed)
    state = read_json(o["root"] / "run_state.json", {}) or {}
    return bool(
        state.get("status") == "complete"
        and state.get("stage") == "completed"
        and seed_artifacts_complete(seed)
    )



def update_pipeline(state: dict[str, Any], **changes) -> dict[str, Any]:
    state.update(changes)
    state["updated_at"] = now()
    atomic_json(STATE_PATH, state)
    return state


@contextmanager
def pipeline_lock():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK_PATH, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if LOCK_PATH.stat().st_size == 0:
                handle.write("0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another five-seed pipeline process appears to be running.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another five-seed pipeline process appears to be running.") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "started_at": now()}))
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


def verify_prerequisites() -> None:
    required = [
        (RUN1_BEST, "archived Run 1 best checkpoint"),
        (CODE_DIR / "run2_main.py", "Run 2 trainer entrypoint"),
        (BASE / "dataset_split" / "BraTS2023" / "train", "BraTS2023 training split"),
        (BASE / "dataset_split" / "BraTS2023" / "val", "BraTS2023 validation split"),
        (BASE / "dataset_split" / "BraTS2023" / "test", "BraTS2023 test split"),
    ]
    missing = [(p, label) for p, label in required if not p.exists()]
    if missing:
        details = "\n".join(f"  - {label}: {path}" for path, label in missing)
        raise FileNotFoundError("Run 2 five-seed prerequisites are missing:\n" + details)


def make_manifest() -> dict[str, Any]:
    st = RUN1_BEST.stat()
    code_files = [PACKAGE_DIR / "run_five_seeds.py"] + sorted(CODE_DIR.glob("*.py"))
    code_hashes = {}
    for path in code_files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        code_hashes[str(path.relative_to(PACKAGE_DIR))] = digest
    return {
        "experiment": "Run2_ET_specialised_five_seed_finetuning",
        "seeds": SEEDS,
        "epochs_per_seed": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "code_sha256": code_hashes,
        "initial_checkpoint": str(RUN1_BEST),
        "initial_checkpoint_size": st.st_size,
        "initial_checkpoint_mtime_ns": st.st_mtime_ns,
        "base_dir": str(BASE),
        "training_design": (
            "Five separate ET-specialised fine-tuning replications from the same archived Run 1 best EMA checkpoint. "
            "Seeds control patch sampling, data order, augmentation and stochastic training. "
            "These are fine-tuning replications, not five independent pretraining trajectories."
        ),
        "test_set_warning": (
            "The 133-case BraTS2023 test split was previously inspected during Run 1 failure analysis and informed "
            "Run 2 design. Per-seed test metrics are exploratory within-project comparisons, not a new untouched test estimate."
        ),
    }


def initial_state(manifest: dict[str, Any]) -> dict[str, Any]:
    existing_manifest = read_json(MANIFEST_PATH)
    if existing_manifest is not None and existing_manifest != manifest:
        raise RuntimeError(
            "The saved five-seed pipeline manifest does not match this code/settings/checkpoint. "
            "Do not reuse its output folder for a different experiment. Preserve it and create a new experiment root."
        )
    if existing_manifest is None:
        atomic_json(MANIFEST_PATH, manifest)
    state = read_json(STATE_PATH)
    if state is None:
        state = {
            "status": "not_started",
            "current_seed": None,
            "completed_seeds": [],
            "seed_status": {str(s): "pending" for s in SEEDS},
            "created_at": now(),
        }
        update_pipeline(state)
    return state


def stream_child(seed: int, state: dict[str, Any]) -> int:
    out = seed_outputs(seed)
    out["root"].mkdir(parents=True, exist_ok=True)
    child_log_path = out["root"] / "orchestrator_console.log"
    env = os.environ.copy()



    env["PYTHONIOENCODING"] = "utf-8"
    env["JOURNAL_BASE"] = str(BASE)
    env["BRATS_RUN_ID"] = f"seed_{seed}"
    env["BRATS_RUN_SEED"] = str(seed)
    env["BRATS_RUN_ROOT"] = str(out["root"])
    env["BRATS_RUN1_ARCHIVE"] = str(RUN1_ARCHIVE)
    env["BRATS_RUN2_EPOCHS"] = str(EPOCHS)
    env["BRATS_RUN2_LR"] = str(LEARNING_RATE)
    command = [sys.executable, str(CODE_DIR / "run2_main.py")]
    print("\n" + "=" * 78)
    print(f"STARTING / RESUMING SEED {seed}  ({SEEDS.index(seed) + 1}/{len(SEEDS)})")
    print("Output:", out["root"])
    print("Command:", subprocess.list2cmdline(command))
    print("=" * 78)
    update_pipeline(state, status="running", current_seed=seed,
                    current_seed_status="running", seed_status={**state.get("seed_status", {}), str(seed): "running"})

    process = subprocess.Popen(
        command, cwd=str(CODE_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    try:
        with open(child_log_path, "a", encoding="utf-8", errors="replace") as log:
            for line in process.stdout:
                print(line, end="")
                log.write(line)
                log.flush()
        return_code = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        update_pipeline(state, status="interrupted", current_seed=seed,
                        current_seed_status="interrupted",
                        seed_status={**state.get("seed_status", {}), str(seed): "interrupted"},
                        note="Child was stopped by the user. Re-run the same command to resume this seed.")
        raise

    if return_code != 0:
        if seed_artifacts_complete(seed):
            print(f"\n[PIPELINE] Seed {seed} produced complete training/VAL/TEST artifacts despite child exit {return_code}; repairing run state.")
            o = seed_outputs(seed)
            recovered = read_json(o["root"] / "run_state.json", {}) or {}
            recovered.update({
                "run_id": f"seed_{seed}", "seed": seed, "stage": "completed", "status": "complete",
                "updated_at": now(), "recovered_after_child_exit": return_code,
                "training_complete_marker": str(o["done"]),
                "best_checkpoint": str(o["best"]), "last_checkpoint": str(o["last"]),
                "validation_summary": str(o["val"] / "summary.json"),
                "test_summary": str(o["test"] / "summary.json"),
            })
            atomic_json(o["root"] / "run_state.json", recovered)
            if seed_complete(seed):
                statuses = {**state.get("seed_status", {}), str(seed): "complete"}
                done_seeds = sorted(set(state.get("completed_seeds", [])) | {seed})
                update_pipeline(state, status="running", current_seed=seed,
                                current_seed_status="complete", seed_status=statuses,
                                completed_seeds=done_seeds, last_completed_seed=seed,
                                recovered_child_exit=return_code)
                print(f"[PIPELINE] Seed {seed} recovery verified; continuing to next seed.")
                return 0
        update_pipeline(state, status="needs_attention", current_seed=seed,
                        current_seed_status="failed",
                        seed_status={**state.get("seed_status", {}), str(seed): "failed"},
                        last_exit_code=return_code,
                        note="Pipeline stopped at this seed; previous seeds remain saved. Fix the error and rerun to resume.")
        return return_code

    if not seed_complete(seed):
        update_pipeline(state, status="needs_attention", current_seed=seed,
                        current_seed_status="incomplete",
                        seed_status={**state.get("seed_status", {}), str(seed): "incomplete"},
                        note="Child exited normally but complete checkpoints/reports failed verification. Rerun to resume/repair.")
        return 2

    statuses = {**state.get("seed_status", {}), str(seed): "complete"}
    done = sorted(set(state.get("completed_seeds", [])) | {seed})
    update_pipeline(state, status="running", current_seed=seed,
                    current_seed_status="complete", seed_status=statuses,
                    completed_seeds=done, last_completed_seed=seed)
    print(f"\n[PIPELINE] Seed {seed} completed and its checkpoints/reports were verified.")
    return 0


def _final_metrics(out_dir: Path, split: str) -> dict[str, Any] | None:
    summary = read_json(out_dir / "summary.json")
    if not summary or not evaluation_complete(out_dir):
        return None
    final = summary.get("results", {}).get("FINAL")
    if not final:
        return None
    return {"cases": summary.get("cases"), **{k: final.get(k) for k in METRICS}}


def build_aggregate_reports(state: dict[str, Any]) -> None:
    rows = []
    per_case = {"val": {}, "test": {}}
    for seed in SEEDS:
        if not seed_complete(seed):
            continue
        o = seed_outputs(seed)
        val_metrics = _final_metrics(o["val"], "val") or {}
        test_metrics = _final_metrics(o["test"], "test") or {}
        row = {"seed": seed}
        for split_name, metric_dict in (("val", val_metrics), ("test", test_metrics)):
            for key, value in metric_dict.items():
                row[f"{split_name}_{key}"] = value
        row["best_checkpoint"] = str(o["best"])
        row["last_checkpoint"] = str(o["last"])
        rows.append(row)

        for split_name, out_dir in (("val", o["val"]), ("test", o["test"])):
            csv_path = out_dir / "per_case.csv"
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                for case_row in csv.DictReader(f):
                    cid = case_row["case"]
                    per_case[split_name].setdefault(cid, {}).setdefault(seed, case_row)

    if not rows:
        return
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row})
    with open(RESULTS_ROOT / "seed_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)

    aggregate = {
        "experiment": "Run2_ET_specialised_five_seed_finetuning",
        "completed_seed_count": len(rows),
        "seeds_included": [r["seed"] for r in rows],
        "summary_method": "Mean and sample standard deviation across independent stochastic fine-tuning seeds.",
        "test_set_warning": read_json(MANIFEST_PATH, {}).get("test_set_warning"),
        "splits": {},
    }
    for split_name in ("val", "test"):
        split_summary = {}
        for metric in METRICS:
            values = [r.get(f"{split_name}_{metric}") for r in rows]
            values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
            if values:
                split_summary[metric] = {
                    "mean": statistics.mean(values),
                    "std_sample": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "n_seeds": len(values),
                    "per_seed": values,
                }
        aggregate["splits"][split_name] = split_summary
    atomic_json(RESULTS_ROOT / "five_seed_summary.json", aggregate)

    for split_name, by_case in per_case.items():
        out_path = RESULTS_ROOT / f"{split_name}_per_case_across_seeds.csv"
        keys = ["final_dice_wt", "final_dice_tc", "final_dice_et", "final_dice_mean",
                "final_hd95_wt", "final_hd95_tc", "final_hd95_et"]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            names = ["case", "n_seed_predictions"]
            for key in keys:
                names.extend([f"{key}_mean", f"{key}_std"])
            w = csv.DictWriter(f, fieldnames=names)
            w.writeheader()
            for cid in sorted(by_case):
                seed_rows = list(by_case[cid].values())
                output = {"case": cid, "n_seed_predictions": len(seed_rows)}
                for key in keys:
                    values = []
                    for cr in seed_rows:
                        try:
                            values.append(float(cr[key]))
                        except (KeyError, TypeError, ValueError):
                            pass
                    output[f"{key}_mean"] = statistics.mean(values) if values else ""
                    output[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else (0.0 if values else "")
                w.writerow(output)

    print("\n[PIPELINE] Aggregate reports updated:")
    print("  ", RESULTS_ROOT / "seed_results.csv")
    print("  ", RESULTS_ROOT / "five_seed_summary.json")


def show_status() -> None:
    state = read_json(STATE_PATH, {}) or {}
    print(json.dumps(state, indent=2))
    for seed in SEEDS:
        root = seed_root(seed)
        seed_state = read_json(root / "run_state.json", {}) or {}
        print(f"seed_{seed}: {seed_state.get('stage', 'not_started')} / {seed_state.get('status', 'pending')}")
        if seed_complete(seed):
            print("  verified: checkpoints + training marker + complete VAL/TEST reports")


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumable sequential five-seed BraTS Run 2 pipeline")
    parser.add_argument("--status", action="store_true", help="show pipeline and per-seed status without training")
    parser.add_argument("--dry-run", action="store_true", help="show paths/seeds/settings without training")
    args = parser.parse_args()

    if args.status:
        show_status()
        return 0
    verify_prerequisites()
    manifest = make_manifest()
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        print("Run roots:")
        for seed in SEEDS:
            print(f"  seed {seed}: {seed_root(seed)}")
        return 0

    with pipeline_lock():
        state = initial_state(manifest)
        if state.get("status") == "complete" and all(seed_complete(s) for s in SEEDS):
            print("All five seeds are already complete. Rebuilding aggregate reports and exiting.")
            build_aggregate_reports(state)
            return 0

        update_pipeline(state, status="running", started_or_resumed_at=now(),
                        seed_order=SEEDS, epochs_per_seed=EPOCHS, learning_rate=LEARNING_RATE)
        for seed in SEEDS:
            if seed_complete(seed):
                statuses = {**state.get("seed_status", {}), str(seed): "complete"}
                completed = sorted(set(state.get("completed_seeds", [])) | {seed})
                update_pipeline(state, status="running", seed_status=statuses,
                                completed_seeds=completed, last_verified_seed=seed)
                print(f"[PIPELINE] Skipping already verified seed {seed}.")
                continue
            code = stream_child(seed, state)
            if code != 0:
                print(f"[PIPELINE] Stopped at seed {seed} (exit code {code}).")
                return code

            state = read_json(STATE_PATH, state)
            build_aggregate_reports(state)

        state = update_pipeline(state, status="complete", current_seed=None,
                                completed_seeds=SEEDS, finished_at=now())
        build_aggregate_reports(state)
        print("\nALL FIVE RUNS AND THEIR VALIDATION/TEST EVALUATIONS ARE COMPLETE.")
        print("Run outputs:", RESULTS_ROOT)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

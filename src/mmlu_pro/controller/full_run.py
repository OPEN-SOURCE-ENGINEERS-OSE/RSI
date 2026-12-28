"""MMLU-Pro Math and Physics experiment controller."""
import argparse
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from src.common import model_client
from src.common.config import get_acceptance_threshold
from src.common.jsonl import read_json_or_empty, read_jsonl_or_empty, write_json
from src.common.paths import HARNESS_DIR, LOG_DIR
from src.common.snapshots import sha256_file
from src.mmlu_pro.controller.datasets import (
    CATEGORIES,
    SPLITS,
    dataset_paths,
    evaluate_splits,
    experiment_dataset_paths,
    validate_experiment_datasets,
)
from src.mmlu_pro.controller.demo import run_demo
from src.mmlu_pro.controller.final_test import evaluate_final_test_pair
from src.mmlu_pro.controller.metrics import summarize_validation_coverage
from src.mmlu_pro.controller.variant import run_variant

load_dotenv(PROJECT_ROOT / ".env")


def run_full(delay=1.0, resume_experiment_id=None, dataset_root=None):
    starting = HARNESS_DIR / "harness.txt"
    snapshot_root = str(Path(dataset_root).resolve()) if dataset_root else None
    experiment_id = resume_experiment_id or os.environ.get("RSI_RESUME_EXPERIMENT_ID")
    if experiment_id and not re.fullmatch(r"[a-f0-9]{32}", experiment_id):
        raise ValueError("Resume experiment ID must be a 32-character hexadecimal ID.")
    if experiment_id and not (LOG_DIR / "mmlu_pro_full_runs" / experiment_id / "experiment_state.json").is_file():
        raise FileNotFoundError(f"No resumable full experiment found for ID {experiment_id}.")
    experiment_id = experiment_id or uuid.uuid4().hex
    experiment_dir = LOG_DIR / "mmlu_pro_full_runs" / experiment_id
    state_path = experiment_dir / "experiment_state.json"
    resume = experiment_dir.exists()
    dataset_validation = validate_experiment_datasets(snapshot_root)
    if resume:
        state = read_json_or_empty(state_path)
        report = state["report"]
        configuration = report["configuration"]
        if configuration.get("dataset_root") != snapshot_root:
            raise RuntimeError("The dataset root differs from the original experiment.")
        for category in CATEGORIES:
            recorded_dataset = configuration["datasets"][category]
            if recorded_dataset.get("manifest_sha256") != dataset_validation[category]["manifest_sha256"]:
                raise RuntimeError(f"{category} dataset manifest changed since this experiment began.")
            for split in SPLITS:
                dataset_file = experiment_dataset_paths(category, snapshot_root)[split]
                if sha256_file(dataset_file) != recorded_dataset[split]["sha256"]:
                    raise RuntimeError(f"{category} {split} dataset changed since this experiment began.")
        if state.get("status") == "complete":
            return report
        current_model = os.environ.get("CLOUDFLARE_MODEL") or model_client.DEFAULT_MODEL
        if configuration.get("provider") != model_client.PROVIDER:
            raise RuntimeError("The provider differs from the original experiment.")
        if configuration.get("model") != current_model:
            raise RuntimeError("The configured model differs from the original experiment.")
        if configuration.get("acceptance_threshold") != get_acceptance_threshold():
            raise RuntimeError("The acceptance threshold differs from the original experiment.")
        starting_digest = report["configuration"]["starting_harness_sha256"]
        if sha256_file(starting) != starting_digest:
            raise RuntimeError("The source harness changed since this experiment began.")
    else:
        starting_text = starting.read_text(encoding="utf-8")
        state = {"status": "running", "baseline_run_ids": {}, "variants": {}}
        report = {
            "mode": "full",
            "experiment_id": experiment_id,
            "configuration": {
                "provider": "cloudflare",
                "model": os.environ.get("CLOUDFLARE_MODEL") or model_client.DEFAULT_MODEL,
                "acceptance_threshold": get_acceptance_threshold(),
                "starting_harness_sha256": sha256_file(starting),
                "dataset_root": snapshot_root,
                "datasets": {},
            },
            "baselines": {},
            "math": {},
            "physics": {},
        }
        for category in CATEGORIES:
            report["configuration"]["datasets"][category] = {
                "source_revision": dataset_validation[category]["source_revision"],
                "revision_pinned": dataset_validation[category]["revision_pinned"],
                "manifest_sha256": dataset_validation[category]["manifest_sha256"],
                **{
                    split: {
                        "count": len(read_jsonl_or_empty(experiment_dataset_paths(category, snapshot_root)[split])),
                        "sha256": sha256_file(experiment_dataset_paths(category, snapshot_root)[split]),
                    }
                    for split in SPLITS
                },
            }
        state["report"] = report
        write_json(state_path, state)

    baseline_dirs = {}
    for category in CATEGORIES:
        category_dir = experiment_dir / category
        baseline_dir = category_dir / "baseline"
        baseline_harness = baseline_dir / "harness.txt"
        if not baseline_harness.exists():
            baseline_harness.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(starting, baseline_harness)
        baseline_dirs[category] = baseline_dir
        baseline_run_id = state["baseline_run_ids"].setdefault(category, uuid.uuid4().hex)
        write_json(state_path, state)
        if category not in state.get("baseline_complete", []):
            reports = evaluate_splits(
                category,
                baseline_harness,
                baseline_dir,
                variant="baseline",
                delay=delay,
                experiment_id=experiment_id,
                run_id=baseline_run_id,
                snapshot_root=snapshot_root,
            )
            expected_ids = set(range(1, len(read_jsonl_or_empty(dataset_paths(category)["validation"])) + 1))
            coverage_by_split = {}
            for split in ("search", "validation"):
                rows = read_jsonl_or_empty(baseline_dir / f"{category}_baseline_{split}.jsonl")
                expected_ids = set(range(
                    1,
                    len(read_jsonl_or_empty(experiment_dataset_paths(category, snapshot_root)[split])) + 1,
                ))
                coverage_by_split[split] = summarize_validation_coverage(rows, expected_ids)
            baseline_is_complete = all(
                not any(coverage[key] for key in (
                    "missing_predictions", "invalid_predictions", "api_errors",
                    "duplicate_question_ids", "unexpected_question_ids",
                ))
                for coverage in coverage_by_split.values()
            )
            report["baselines"][category] = reports
            if not baseline_is_complete:
                state["status"] = "interrupted"
                state["report"] = report
                state["baseline_coverage"] = {
                    **state.get("baseline_coverage", {}),
                    category: {
                        split: {key: value for key, value in coverage.items() if key != "rows_by_id"}
                        for split, coverage in coverage_by_split.items()
                    },
                }
                write_json(state_path, state)
                return report
            state.setdefault("baseline_complete", []).append(category)
            state["report"] = report
            write_json(state_path, state)

        for variant in ("sim", "no_sim"):
            variant_dir = category_dir / variant
            copied_starting_harness = variant_dir / "starting_harness.txt"
            if not copied_starting_harness.exists():
                copied_starting_harness.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(starting, copied_starting_harness)
            if sha256_file(copied_starting_harness) != report["configuration"]["starting_harness_sha256"]:
                raise RuntimeError("Variant starting harness does not match the frozen source harness.")
            variant_key = f"{category}:{variant}"
            variant_state = state.setdefault("variants", {}).get(variant_key, {})
            variant_report = run_variant(
                category,
                copied_starting_harness,
                variant,
                3,
                variant_dir,
                delay,
                experiment_id=experiment_id,
                baseline_result_dir=baseline_dirs[category],
                run_id=variant_state.get("run_id"),
                resume=resume,
                snapshot_root=snapshot_root,
            )
            state["variants"][variant_key] = {
                "run_id": variant_report["run_id"],
                "complete": not variant_report.get("interrupted", False),
            }
            report[category][variant] = variant_report
            state["report"] = report
            state["status"] = "interrupted" if variant_report.get("interrupted") else "running"
            write_json(state_path, state)
            if variant_report.get("interrupted"):
                return report

    for category in CATEGORIES:
        baseline_harness = baseline_dirs[category] / "harness.txt"
        final_dataset = experiment_dataset_paths(category, snapshot_root)["final_test"]
        for variant in ("sim", "no_sim"):
            variant_report = report[category][variant]
            variant_report["final_test"] = evaluate_final_test_pair(
                category,
                baseline_harness,
                Path(variant_report["selected_harness"]),
                final_dataset,
                experiment_dir / category / variant,
                delay,
                experiment_id,
                variant_report["run_id"],
            )
            if not all(
                result["complete_coverage"]
                for result in variant_report["final_test"].values()
            ):
                state["status"] = "interrupted"
                state["report"] = report
                write_json(state_path, state)
                return report

    report_path = experiment_dir / "experiment_report.json"
    report["report_path"] = str(report_path)
    if report_path.exists():
        report_path = experiment_dir / f"experiment_report_resume_{uuid.uuid4().hex}.json"
        report["report_path"] = str(report_path)
    write_json(report_path, report)
    state["status"] = "complete"
    state["report"] = report
    state["report_path"] = str(report_path)
    write_json(state_path, state)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demo", "full"))
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--resume-experiment", metavar="EXPERIMENT_ID")
    parser.add_argument("--dataset-root", type=Path)
    args = parser.parse_args()
    if (args.resume_experiment or args.dataset_root) and args.mode != "full":
        parser.error("--resume-experiment and --dataset-root are supported only with full mode.")
    report = (
        run_demo(args.delay)
        if args.mode == "demo"
        else run_full(
            args.delay,
            resume_experiment_id=args.resume_experiment,
            dataset_root=args.dataset_root,
        )
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

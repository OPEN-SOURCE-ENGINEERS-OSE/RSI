"""Ten-question, one-round demo of the SIM and no-SIM variants."""

import json
import os
import shutil
import uuid
from pathlib import Path

from src.common import model_client
from src.common.config import get_acceptance_threshold
from src.common.jsonl import read_jsonl_or_empty, write_jsonl
from src.common.paths import DATA_DIR, HARNESS_DIR, LOG_DIR
from src.common.runner import evaluate
from src.common.snapshots import sha256_file
from src.mmlu_pro.controller.datasets import CATEGORIES, SPLITS, experiment_dataset_paths
from src.mmlu_pro.controller.final_test import evaluate_final_test_pair
from src.mmlu_pro.controller.metrics import (
    IncompleteValidationError,
    accuracy,
    has_complete_coverage,
    validation_counts,
)
from src.mmlu_pro.controller.sim_memory import append_sim_memory
from src.mmlu_pro.controller.variant import generate_edit, load_search_failures, save_harness


def create_demo_splits(count=10, output_root=None):
    demo_root = Path(output_root) if output_root else DATA_DIR / "mmlu_pro_demo"
    for category in CATEGORIES:
        source = DATA_DIR / f"mmlu_pro_{category}"
        target = demo_root / f"mmlu_pro_{category}"
        target.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            rows = read_jsonl_or_empty(source / f"{split}.jsonl")[:count]
            write_jsonl(target / f"{split}.jsonl", rows)
    return demo_root


def run_demo(delay=1.0):
    experiment_id = uuid.uuid4().hex
    experiment_dir = LOG_DIR / "mmlu_pro_demo_runs" / experiment_id
    demo_root = create_demo_splits(10, experiment_dir / "datasets")
    starting = HARNESS_DIR / "harness.txt"
    starting_text = starting.read_text(encoding="utf-8")
    starting_digest = sha256_file(starting)
    report = {
        "mode": "demo",
        "experiment_id": experiment_id,
        "questions_per_split": 10,
        "rounds": 1,
        "configuration": {
            "provider": "cloudflare",
            "model": os.environ.get("CLOUDFLARE_MODEL") or model_client.DEFAULT_MODEL,
            "acceptance_threshold": get_acceptance_threshold(),
            "starting_harness_sha256": starting_digest,
        },
        "datasets": {},
    }
    for category in CATEGORIES:
        report["datasets"][category] = {
            "sim": run_variant_demo(
                category,
                starting,
                experiment_dir / category / "sim",
                delay,
                "sim",
                demo_root,
                experiment_id,
                uuid.uuid4().hex,
            ),
            "no_sim": run_variant_demo(
                category,
                starting,
                experiment_dir / category / "no_sim",
                delay,
                "no_sim",
                demo_root,
                experiment_id,
                uuid.uuid4().hex,
            ),
        }
    if any(
        variant_report.get("interrupted", False)
        for category_report in report["datasets"].values()
        for variant_report in category_report.values()
    ):
        report["status"] = "interrupted"
        demo_report_path = experiment_dir / "experiment_report.json"
        demo_report_path.parent.mkdir(parents=True, exist_ok=True)
        demo_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    for category in CATEGORIES:
        category_report = report["datasets"][category]
        final_dataset = experiment_dataset_paths(category, demo_root)["final_test"]
        baseline_harness = experiment_dir / category / "baseline_harness.txt"
        save_harness(baseline_harness, starting_text)
        for variant in ("sim", "no_sim"):
            selected_harness = Path(category_report[variant]["selected_harness"])
            category_report[variant]["final_test"] = evaluate_final_test_pair(
                category,
                baseline_harness,
                selected_harness,
                final_dataset,
                experiment_dir / category / variant,
                delay,
                experiment_id,
                category_report[variant]["run_id"],
            )
    demo_report_path = experiment_dir / "experiment_report.json"
    demo_report_path.parent.mkdir(parents=True, exist_ok=True)
    demo_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_variant_demo(
    category, starting_harness, run_dir, delay, variant="sim",
    demo_root=None, experiment_id=None, run_id=None,
):
    demo_root = Path(demo_root) if demo_root else DATA_DIR / "mmlu_pro_demo"
    experiment_id = experiment_id or uuid.uuid4().hex
    run_id = run_id or uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)
    active_harness = run_dir / "harness.txt"
    shutil.copy2(starting_harness, active_harness)
    baselines = {}
    for split in ("search", "validation"):
        baseline_path = run_dir / f"demo_{category}_baseline_{split}.jsonl"
        dataset_file = experiment_dataset_paths(category, demo_root)[split]
        evaluate(
            dataset_file,
            f"demo_{category}_baseline_{split}",
            active_harness,
            baseline_path,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            experiment_id=experiment_id,
            run_id=run_id,
        )
        baselines[split] = accuracy(
            read_jsonl_or_empty(baseline_path),
            expected_count=len(read_jsonl_or_empty(dataset_file)),
        )
        complete, coverage = has_complete_coverage(
            read_jsonl_or_empty(baseline_path), len(read_jsonl_or_empty(dataset_file))
        )
        if not complete:
            return {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "baseline": baselines,
                "validation_status": "INCONCLUSIVE",
                "interrupted": True,
                "reason": f"Baseline {split} coverage is incomplete.",
                "coverage": {split: coverage},
                "selected_harness": str(active_harness),
            }

    search_file = run_dir / f"demo_{category}_candidate_search.jsonl"
    search_dataset = experiment_dataset_paths(category, demo_root)["search"]
    evaluate(
        search_dataset,
        f"demo_{category}_candidate_search",
        active_harness,
        search_file,
        delay_seconds=delay,
        stop_on_api_error=True,
        max_retries=0,
        experiment_id=experiment_id,
        run_id=run_id,
    )
    candidate_search_accuracy = accuracy(
        read_jsonl_or_empty(search_file), expected_count=len(read_jsonl_or_empty(search_dataset))
    )
    search_complete, search_coverage = has_complete_coverage(
        read_jsonl_or_empty(search_file), len(read_jsonl_or_empty(search_dataset))
    )
    if not search_complete:
        return {
            "experiment_id": experiment_id,
            "run_id": run_id,
            "baseline": baselines,
            "candidate_search_accuracy": candidate_search_accuracy,
            "validation_status": "INCONCLUSIVE",
            "interrupted": True,
            "reason": "Candidate search coverage is incomplete.",
            "coverage": {"search": search_coverage},
            "selected_harness": str(active_harness),
        }
    failures = load_search_failures(search_file)
    edit, candidate_text, model = generate_edit(
        active_harness.read_text(encoding="utf-8"),
        failures,
        category,
        1,
        variant == "sim",
        experiment_id=experiment_id,
    )
    candidate_harness = run_dir / "harness_candidate.txt"
    save_harness(candidate_harness, candidate_text)

    candidate_validation_file = run_dir / f"demo_{category}_candidate_validation.jsonl"
    validation_dataset = experiment_dataset_paths(category, demo_root)["validation"]
    evaluate(
        validation_dataset,
        f"demo_{category}_candidate_validation",
        candidate_harness,
        candidate_validation_file,
        delay_seconds=delay,
        stop_on_api_error=True,
        max_retries=0,
        experiment_id=experiment_id,
        run_id=run_id,
    )

    baseline_validation_file = run_dir / f"demo_{category}_baseline_validation.jsonl"
    expected_ids = set(range(1, len(read_jsonl_or_empty(validation_dataset)) + 1))
    validation_status = "COMPLETE"
    validation_coverage = None
    try:
        fixed, broke, diff = validation_counts(
            category,
            baseline_validation_file,
            candidate_validation_file,
            expected_ids=expected_ids,
        )
        accepted = diff >= get_acceptance_threshold()
    except IncompleteValidationError as error:
        fixed, broke, diff = 0, 0, 0
        validation_status = "INCONCLUSIVE"
        validation_coverage = error.coverage
        accepted = False
    if accepted:
        save_harness(active_harness, candidate_text)

    memory_record = {
        "problem": [row.get("question") for row in failures[:30]],
        "edit": edit,
        "reason": f"Demo search failures for {category}.",
        "predicted_fixes": ["Reduced repeated demo search failures"],
        "fixed": fixed,
        "broke": broke,
        "accepted": accepted,
        "dataset": category,
        "variant": variant,
        "model": model,
        "round": 1,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "status": "accepted" if accepted else "rejected",
    }
    if variant == "sim" and validation_status == "COMPLETE":
        append_sim_memory(memory_record, experiment_id)

    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "baseline": baselines,
        "candidate_search_accuracy": candidate_search_accuracy,
        "fixed": fixed,
        "broke": broke,
        "acceptance_diff": diff,
        "accepted": accepted,
        "validation_status": validation_status,
        "validation_coverage": validation_coverage,
        "acceptance_threshold": get_acceptance_threshold(),
        "selected_harness": str(active_harness),
        "interrupted": validation_status != "COMPLETE",
    }

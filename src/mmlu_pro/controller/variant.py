"""Run one SIM or no-SIM variant: diagnose, edit, validate, accept or reject."""

import json
import shutil
import uuid
from pathlib import Path

from src.common import model_client
from src.common.config import get_acceptance_threshold
from src.common.jsonl import read_json_or_empty, read_jsonl_or_empty, write_json
from src.common.runner import evaluate
from src.mmlu_pro.controller.datasets import evaluate_splits, experiment_dataset_paths
from src.mmlu_pro.controller.metrics import (
    IncompleteValidationError,
    accuracy,
    is_valid_complete_row,
    summarize_validation_coverage,
    validation_counts,
)
from src.mmlu_pro.controller.sim_memory import (
    append_sim_memory,
    load_sim_memory,
    relevant_sim_memory,
)


def get_model():
    config = model_client.get_model_config()
    return model_client.get_client(), config["model"]


def load_search_failures(result_file):
    return [
        row for row in read_jsonl_or_empty(result_file)
        if is_valid_complete_row(row) and not row.get("correct")
    ]


def generate_edit(
    current_harness, failures, category, round_number, use_sim,
    experiment_id=None,
):
    client, model = get_model()
    memory = (
        relevant_sim_memory(
            load_sim_memory(category, "sim", experiment_id), failures
        )
        if use_sim
        else []
    )
    failure_text = json.dumps([
        {
            "problem": row.get("question"),
            "expected": row.get("expected"),
            "response": row.get("response", "")[:4000],
            "predicted": row.get("predicted"),
        }
        for row in failures[:30]
    ], ensure_ascii=False, indent=2)
    memory_text = json.dumps(memory[-20:], ensure_ascii=False, indent=2) if memory else "[]"
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": "You improve a multiple-choice answer harness. Return exactly one small general instruction. Never rewrite the harness. Return plain text only."},
            {"role": "user", "content": (
                f"CURRENT HARNESS:\n{current_harness}\n\n"
                f"SEARCH FAILURES ONLY:\n{failure_text}\n\n"
                f"SIM MEMORY (accepted and rejected prior edits):\n{memory_text}\n\n"
                "Propose one concise instruction that is likely to fix search failures."
            )},
        ],
    )
    edit = (response.choices[0].message.content or "").strip()
    if not edit:
        raise ValueError("Revision model returned an empty instruction.")
    if edit in current_harness:
        edit = "Before answering, recheck the selected A-J choice against the question and all options."
    candidate = current_harness.rstrip() + "\n\n" + edit + "\n"
    return edit, candidate, model


def save_harness(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_variant(
    category, starting_harness, variant, rounds, run_dir, delay,
    experiment_id=None, baseline_result_dir=None, run_id=None, resume=False,
    snapshot_root=None,
):
    experiment_id = experiment_id or uuid.uuid4().hex
    state_path = run_dir / "variant_state.json"
    state = read_json_or_empty(state_path) if resume and state_path.exists() else {}
    run_id = state.get("run_id") or run_id or uuid.uuid4().hex
    active_harness = run_dir / "harness.txt"
    if resume and active_harness.exists():
        active_text = active_harness.read_text(encoding="utf-8")
    else:
        active_text = starting_harness.read_text(encoding="utf-8")
        save_harness(active_harness, active_text)
    state.setdefault("experiment_id", experiment_id)
    state.setdefault("run_id", run_id)
    state.setdefault("category", category)
    state.setdefault("variant", variant)
    state.setdefault("rounds", {})
    write_json(state_path, state)
    if baseline_result_dir is None:
        baseline = evaluate_splits(
            category, active_harness, run_dir, variant="baseline", delay=delay,
            experiment_id=experiment_id, run_id=run_id,
            snapshot_root=snapshot_root,
        )
    else:
        baseline_result_dir = Path(baseline_result_dir)
        baseline = {}
        for split in ("search", "validation"):
            source = baseline_result_dir / f"{category}_baseline_{split}.jsonl"
            target = run_dir / f"{category}_baseline_{split}.jsonl"
            shutil.copyfile(source, target)
            baseline[split] = accuracy(
                read_jsonl_or_empty(source),
                expected_count=len(read_jsonl_or_empty(experiment_dataset_paths(category, snapshot_root)[split])),
            )
    version_dir = run_dir / "versions"
    version_dir.mkdir(parents=True, exist_ok=True)
    save_harness(version_dir / f"{category}_{variant}_round0.txt", active_text)

    round_reports = [
        state["rounds"][str(number)]["report"]
        for number in range(1, rounds + 1)
        if state["rounds"].get(str(number), {}).get("status") == "complete"
    ]
    use_sim = variant != "no_sim"
    for round_number in range(1, rounds + 1):
        checkpoint = state["rounds"].get(str(round_number), {})
        if checkpoint.get("status") == "complete":
            continue
        search_file = run_dir / f"{category}_{variant}_round{round_number}_search.jsonl"
        candidate_harness = run_dir / f"harness_candidate_round{round_number}.txt"
        if checkpoint.get("status") in ("candidate_ready", "validation_incomplete"):
            edit = checkpoint["edit"]
            model = checkpoint["model"]
            candidate_text = candidate_harness.read_text(encoding="utf-8")
            search_accuracy = checkpoint["search_accuracy"]
            failures = checkpoint["failures"]
        else:
            search_accuracy = evaluate(
                experiment_dataset_paths(category, snapshot_root)["search"],
                f"{category}_{variant}_round{round_number}_search",
                active_harness,
                search_file,
                delay_seconds=delay,
                stop_on_api_error=True,
                max_retries=0,
                invalid_output=run_dir / f"{category}_{variant}_round{round_number}_search_invalid.jsonl",
                api_error_output=run_dir / f"{category}_{variant}_round{round_number}_search_api_errors.jsonl",
                experiment_id=experiment_id,
                run_id=run_id,
            )
            search_records = read_jsonl_or_empty(search_file)
            search_ids = set(range(
                1,
                len(read_jsonl_or_empty(experiment_dataset_paths(category, snapshot_root)["search"])) + 1,
            ))
            search_coverage = summarize_validation_coverage(search_records, search_ids)
            if any(search_coverage[key] for key in (
                "missing_predictions", "invalid_predictions", "api_errors",
                "duplicate_question_ids", "unexpected_question_ids",
            )):
                checkpoint.update({
                    "status": "search_incomplete",
                    "search_accuracy": search_accuracy,
                    "search_coverage": {key: value for key, value in search_coverage.items() if key != "rows_by_id"},
                })
                state["rounds"][str(round_number)] = checkpoint
                write_json(state_path, state)
                return {
                    "category": category, "variant": variant,
                    "experiment_id": experiment_id, "run_id": run_id,
                    "baseline": baseline, "rounds": round_reports,
                    "selected_harness": str(active_harness), "interrupted": True,
                }
            failures = load_search_failures(search_file)
            edit, candidate_text, model = generate_edit(
                active_text, failures, category, round_number, use_sim,
                experiment_id=experiment_id,
            )
            save_harness(candidate_harness, candidate_text)
            checkpoint.update({
                "status": "candidate_ready",
                "edit": edit,
                "model": model,
                "search_accuracy": search_accuracy,
                "failures": failures,
            })
            state["rounds"][str(round_number)] = checkpoint
            write_json(state_path, state)

        validation_baseline = run_dir / f"{category}_baseline_validation.jsonl"
        validation_candidate = run_dir / f"{category}_{variant}_round{round_number}_validation.jsonl"
        evaluate(
            experiment_dataset_paths(category, snapshot_root)["validation"],
            f"{category}_{variant}_round{round_number}_validation_candidate",
            candidate_harness,
            validation_candidate,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{category}_{variant}_round{round_number}_validation_invalid.jsonl",
            api_error_output=run_dir / f"{category}_{variant}_round{round_number}_validation_api_errors.jsonl",
            experiment_id=experiment_id,
            run_id=run_id,
        )
        try:
            expected_validation_ids = set(range(
                1,
                len(read_jsonl_or_empty(experiment_dataset_paths(category, snapshot_root)["validation"])) + 1,
            ))
            fixed, broke, diff = validation_counts(
                category,
                validation_baseline,
                validation_candidate,
                expected_ids=expected_validation_ids,
            )
            validation_status = "COMPLETE"
            validation_coverage = None
            accepted = diff >= get_acceptance_threshold()
        except IncompleteValidationError as error:
            fixed, broke, diff = 0, 0, 0
            validation_status = "INCONCLUSIVE"
            validation_coverage = error.coverage
            accepted = False
            checkpoint["status"] = "validation_incomplete"
            checkpoint["validation_coverage"] = validation_coverage
            state["rounds"][str(round_number)] = checkpoint
            write_json(state_path, state)
            return {
                "category": category, "variant": variant,
                "experiment_id": experiment_id, "run_id": run_id,
                "baseline": baseline, "rounds": round_reports,
                "selected_harness": str(active_harness), "interrupted": True,
            }

        if accepted:
            active_text = candidate_text
            save_harness(active_harness, active_text)

        save_harness(version_dir / f"{category}_{variant}_round{round_number}_{'accepted' if accepted else 'rejected'}.txt", candidate_text)
        memory_record = {
            "problem": [row.get("question") for row in failures[:30]],
            "edit": edit,
            "reason": f"Search failures diagnosed from {category} search split.",
            "predicted_fixes": ["Reduced repeated search failures"] if failures else ["No search failures to edit against"],
            "fixed": fixed,
            "broke": broke,
            "accepted": accepted,
            "dataset": category,
            "variant": "sim" if use_sim else "no_sim",
            "model": model,
            "round": round_number,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "status": "accepted" if accepted else "rejected",
        }
        if use_sim and validation_status == "COMPLETE":
            append_sim_memory(memory_record, experiment_id)

        round_reports.append({
            "round": round_number,
            "search_accuracy": search_accuracy,
            "search_failures": len(failures),
            "edit": edit,
            "wrong_to_right": fixed,
            "right_to_wrong": broke,
            "acceptance_diff": diff,
            "accepted": accepted,
            "validation_status": validation_status,
            "validation_coverage": validation_coverage,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "acceptance_threshold": get_acceptance_threshold(),
        })
        checkpoint.update({
            "status": "complete",
            "accepted": accepted,
            "report": round_reports[-1],
        })
        state["rounds"][str(round_number)] = checkpoint
        write_json(state_path, state)

        if not accepted:
            continue

    return {
        "category": category,
        "variant": variant,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "baseline": baseline,
        "rounds": round_reports,
        "selected_harness": str(active_harness),
        "interrupted": False,
    }

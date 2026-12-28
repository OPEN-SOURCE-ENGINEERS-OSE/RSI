"""Compare the baseline and selected harness on the final-test split.

Call this only after every accept/reject decision has been made.
"""

from src.common.jsonl import read_jsonl_or_empty
from src.common.runner import evaluate
from src.mmlu_pro.controller.metrics import accuracy, summarize_validation_coverage


def evaluate_final_test_pair(
    category, baseline_harness, selected_harness, dataset_file, run_dir,
    delay, experiment_id, run_id,
):
    expected_count = len(read_jsonl_or_empty(dataset_file))
    expected_ids = set(range(1, expected_count + 1))
    reports = {}
    for label, harness in (
        ("baseline", baseline_harness),
        ("selected", selected_harness),
    ):
        name = f"{category}_{label}_final_test"
        result_path = run_dir / f"{name}.jsonl"
        evaluate(
            dataset_file,
            name,
            harness,
            result_path,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{name}_invalid.jsonl",
            api_error_output=run_dir / f"{name}_api_errors.jsonl",
            experiment_id=experiment_id,
            run_id=run_id,
        )
        rows = read_jsonl_or_empty(result_path)
        coverage = summarize_validation_coverage(rows, expected_ids)
        complete = not any(coverage[key] for key in (
            "missing_predictions", "invalid_predictions", "api_errors",
            "duplicate_question_ids", "unexpected_question_ids",
        ))
        reports[label] = {
            **accuracy(rows, expected_count=expected_count),
            "complete_coverage": complete,
            "coverage": {key: value for key, value in coverage.items() if key != "rows_by_id"},
        }
    return reports

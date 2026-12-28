"""Accuracy, question coverage, and fixed/broke counts for saved result rows."""

from src.common.jsonl import read_jsonl_or_empty
from src.common.paths import DATA_DIR


class IncompleteValidationError(ValueError):
    def __init__(self, coverage):
        self.coverage = coverage
        super().__init__("Validation coverage is incomplete; the round is inconclusive.")


def is_valid_complete_row(row):
    return (
        isinstance(row, dict)
        and row.get("error") is None
        and row.get("predicted") is not None
        and row.get("expected") is not None
    )


def accuracy(records, expected_count=None):
    api_errors = sum(
        row.get("error_type") == "api_error"
        or (row.get("error_type") is None and row.get("error") is not None)
        for row in records
    )
    incomplete = sum(row.get("error_type") == "incomplete_response" for row in records)
    valid = [row for row in records if is_valid_complete_row(row)]
    invalid = sum(
        row.get("predicted") is None
        and row.get("error_type") != "api_error"
        and not (row.get("error_type") is None and row.get("error") is not None)
        for row in records
    )
    correct = sum(bool(row.get("correct")) for row in valid)
    total = expected_count if expected_count is not None else len(records)
    return {
        "correct": correct,
        "valid_evaluations": len(valid),
        "invalid_evaluations": invalid,
        "api_error_evaluations": api_errors,
        "incomplete_evaluations": incomplete,
        "total": total,
        "record_count": len(records),
        "accuracy": 100 * correct / total if total else 0.0,
    }


def summarize_validation_coverage(records, expected_ids):
    rows_by_id = {}
    duplicate_ids = set()
    invalid_predictions = set()
    api_errors = set()
    unexpected_ids = set()
    for row in records:
        question_id = row.get("question_id")
        if question_id not in expected_ids:
            unexpected_ids.add(question_id)
            continue
        if question_id in rows_by_id:
            duplicate_ids.add(question_id)
        rows_by_id[question_id] = row
        error_type = row.get("error_type")
        if error_type == "api_error" or (error_type is None and row.get("error") is not None):
            api_errors.add(question_id)
        elif row.get("predicted") is None or row.get("expected") is None:
            invalid_predictions.add(question_id)
        elif not isinstance(row.get("correct"), bool):
            invalid_predictions.add(question_id)

    missing_ids = expected_ids - set(rows_by_id)
    return {
        "expected": len(expected_ids),
        "missing_predictions": len(missing_ids),
        "invalid_predictions": len(invalid_predictions),
        "api_errors": len(api_errors),
        "duplicate_question_ids": len(duplicate_ids),
        "unexpected_question_ids": len(unexpected_ids),
        "missing_question_ids": sorted(missing_ids),
        "invalid_question_ids": sorted(invalid_predictions),
        "api_error_question_ids": sorted(api_errors),
        "duplicate_ids": sorted(duplicate_ids),
        "unexpected_ids": sorted(unexpected_ids, key=str),
        "rows_by_id": rows_by_id,
    }


def has_complete_coverage(records, expected_count):
    expected_ids = set(range(1, expected_count + 1))
    coverage = summarize_validation_coverage(records, expected_ids)
    complete = not any(coverage[key] for key in (
        "missing_predictions", "invalid_predictions", "api_errors",
        "duplicate_question_ids", "unexpected_question_ids",
    ))
    return complete, {key: value for key, value in coverage.items() if key != "rows_by_id"}


def validation_counts(category, baseline_file, candidate_file, expected_ids=None):
    if expected_ids is None:
        expected_ids = set(range(1, len(read_jsonl_or_empty(DATA_DIR / f"mmlu_pro_{category}" / "validation.jsonl")) + 1))
    baseline_records = read_jsonl_or_empty(baseline_file)
    candidate_records = read_jsonl_or_empty(candidate_file)
    baseline_coverage = summarize_validation_coverage(baseline_records, expected_ids)
    candidate_coverage = summarize_validation_coverage(candidate_records, expected_ids)
    coverage = {"baseline": baseline_coverage, "candidate": candidate_coverage}
    coverage_complete = all(
        not result[key]
        for result in (baseline_coverage, candidate_coverage)
        for key in (
            "missing_predictions", "invalid_predictions", "api_errors",
            "duplicate_question_ids", "unexpected_question_ids",
        )
    )
    if not coverage_complete:
        for result in coverage.values():
            result.pop("rows_by_id")
        raise IncompleteValidationError(coverage)

    baseline_rows = baseline_coverage["rows_by_id"]
    candidate_rows = candidate_coverage["rows_by_id"]
    ids = expected_ids
    fixed = sum(
        not bool(baseline_rows[question_id].get("correct"))
        and bool(candidate_rows[question_id].get("correct"))
        for question_id in ids
    )
    broke = sum(
        bool(baseline_rows[question_id].get("correct"))
        and not bool(candidate_rows[question_id].get("correct"))
        for question_id in ids
    )
    return fixed, broke, fixed - broke

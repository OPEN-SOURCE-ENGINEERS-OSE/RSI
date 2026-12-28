import tempfile
import unittest
from pathlib import Path

from src.mmlu_pro.controller import metrics, variant
from tests.conftest import result_rows, write_jsonl


class MetricsTests(unittest.TestCase):
    def test_search_only_failures_exclude_api_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = write_jsonl(Path(temp_dir) / "search.jsonl", [
                {"question_id": 1, "correct": False, "error": None, "predicted": 1, "expected": 2},
                {"question_id": 2, "correct": False, "error": "timeout", "predicted": None},
                {"question_id": 3, "correct": False, "error": None, "predicted": None},
                {"question_id": 4, "correct": True, "error": None, "predicted": 4},
            ])
            failures = variant.load_search_failures(path)
        self.assertEqual([row["question_id"] for row in failures], [1])

    def test_validation_coverage_mismatch_is_inconclusive(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            baseline = write_jsonl(root / "baseline.jsonl", [
                {"question_id": 1, "correct": False, "error": None, "predicted": 0, "expected": 1},
                {"question_id": 2, "correct": True, "error": None, "predicted": 1, "expected": 1},
                {"question_id": 3, "correct": False, "error": "timeout", "predicted": None, "expected": 1},
                {"question_id": 4, "correct": True, "error": None, "predicted": None, "expected": 1},
            ])
            candidate = write_jsonl(root / "candidate.jsonl", [
                {"question_id": 1, "correct": True, "error": None, "predicted": 1, "expected": 1},
                {"question_id": 2, "correct": False, "error": None, "predicted": 0, "expected": 1},
                {"question_id": 3, "correct": True, "error": None, "predicted": 1, "expected": 1},
                {"question_id": 4, "correct": True, "error": None, "predicted": None, "expected": 1},
            ])
            with self.assertRaises(metrics.IncompleteValidationError) as raised:
                metrics.validation_counts(
                    "math", baseline, candidate, expected_ids={1, 2, 3, 4}
                )
        self.assertEqual(raised.exception.coverage["baseline"]["api_errors"], 1)
        self.assertEqual(raised.exception.coverage["baseline"]["invalid_predictions"], 1)
        self.assertEqual(raised.exception.coverage["candidate"]["api_errors"], 0)
        self.assertEqual(raised.exception.coverage["candidate"]["invalid_predictions"], 1)

    def test_validation_counts_compare_every_expected_question(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            baseline = write_jsonl(root / "baseline.jsonl", result_rows(8, 2))
            candidate = write_jsonl(root / "candidate.jsonl", result_rows(8, 8))
            fixed, broke, diff = metrics.validation_counts(
                "math", baseline, candidate, expected_ids=set(range(1, 9))
            )
        self.assertEqual((fixed, broke, diff), (6, 0, 6))

    def test_metrics_exclude_api_errors_and_invalid_responses(self):
        result = metrics.accuracy([
            {"correct": True, "error": None, "predicted": 1, "expected": 1},
            {"correct": False, "error": None, "predicted": 0, "expected": 1},
            {"correct": False, "error": None, "predicted": None, "expected": 1},
            {"correct": False, "error": "timeout", "predicted": None, "expected": 1},
        ])
        self.assertEqual(result["valid_evaluations"], 2)
        self.assertEqual(result["invalid_evaluations"], 1)
        self.assertEqual(result["api_error_evaluations"], 1)
        self.assertEqual(result["accuracy"], 25.0)

    def test_validation_coverage_rejects_duplicate_and_incomplete_rows(self):
        expected_ids = {1, 2}
        records = [
            {"question_id": 1, "predicted": "A", "expected": "A", "correct": True, "error": None},
            {"question_id": 1, "predicted": "B", "expected": "A", "correct": False, "error": None},
            {"question_id": 2, "predicted": None, "expected": "B", "correct": False, "error": None, "error_type": "invalid_response"},
        ]
        coverage = metrics.summarize_validation_coverage(records, expected_ids)
        self.assertEqual(coverage["duplicate_question_ids"], 1)
        self.assertEqual(coverage["invalid_predictions"], 1)
        self.assertEqual(coverage["missing_predictions"], 0)

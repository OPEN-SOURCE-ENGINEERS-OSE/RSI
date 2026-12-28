import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.common import model_client, runner
from src.common.runner import extract_multiple_choice_answer, normalize_multiple_choice_answer
from tests.conftest import write_jsonl


class RunnerTests(unittest.TestCase):
    def test_answer_extraction_handles_currency_thousands_and_gsm_marker(self):
        self.assertEqual(runner.extract_answer("Work\n#### $1,234.50"), "1234.50")
        self.assertEqual(runner.extract_answer("Final answer: -$12"), "-12")
        self.assertEqual(runner.normalize_answer("$1,234.50"), 1234.5)
        self.assertIsNone(runner.extract_answer("The yearly rate is 10%, so the monthly rate is 0.8%."))

    def test_saved_q3_records_distinguish_complete_and_truncated_answers(self):
        complete_response = "After two years the total is \\n+3,865.03.\n\n#### 3865.03"
        truncated_response = r"The yearly rate is 10%. Future value = 100\;\\frac{(1+r)^{n}-1}{r}=100\\"
        self.assertEqual(runner.extract_answer(complete_response), "3865.03")
        self.assertIsNone(runner.extract_answer(truncated_response))

    def test_length_finished_response_is_incomplete_and_logs_partial_text(self):
        partial = "The yearly rate is 10%. Future value = 100"
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content=partial),
            )]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: completion)
            )
        )
        with (
            patch.object(model_client, "get_model_config", return_value={"provider": "cloudflare", "model": "@cf/meta/llama-3.1-8b-instruct-fp8-fast"}),
            patch.object(model_client, "get_client", return_value=client),
        ):
            with self.assertRaises(runner.IncompleteModelResponseError):
                runner.get_prediction("Q3", "mock harness")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "q3.jsonl", [
                {"question": "Q3", "answer": "#### 3982"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            output = root / "results.jsonl"
            incomplete = runner.IncompleteModelResponseError(partial, "length")
            with patch.object(runner, "get_prediction", side_effect=incomplete):
                runner.evaluate(
                    dataset,
                    "Q3_TRUNCATED",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "q3_invalid.jsonl",
                    api_error_output=root / "q3_api_errors.jsonl",
                )
            row = json.loads(output.read_text(encoding="utf-8").strip())
            self.assertEqual(row["predicted_text"], partial)
            self.assertEqual(row["finish_reason"], "length")
            self.assertIsNone(row["predicted"])
            self.assertIn("incomplete", row["error"])

    def test_evaluate_logs_success_and_api_error_without_network(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "input.jsonl", [
                {"question": "first", "answer": "#### 2"},
                {"question": "second", "answer": "#### 3"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            output = root / "results.jsonl"
            with patch.object(runner, "get_prediction", side_effect=["#### 2", RuntimeError("offline mock")]):
                accuracy = runner.evaluate(
                    dataset,
                    "MOCK",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "mock_invalid.jsonl",
                    api_error_output=root / "mock_api_errors.jsonl",
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(accuracy, 50)
            self.assertTrue(rows[0]["correct"])
            self.assertEqual(rows[1]["error"], "offline mock")
            self.assertIsNone(rows[1]["predicted"])

    def test_resume_skips_completed_questions_and_keeps_one_row_per_question(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "input.jsonl", [
                {"question": "first", "answer": "#### 2"},
                {"question": "second", "answer": "#### 3"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            output = root / "results.jsonl"
            write_jsonl(output, [
                {"question_id": 1, "predicted": 2, "expected": 2, "correct": True, "error": None},
                {"question_id": 1, "predicted": 2, "expected": 2, "correct": True, "error": None},
            ])
            calls = []
            with patch.object(runner, "get_prediction", side_effect=lambda *args: calls.append(args) or "#### 3"):
                score = runner.evaluate(
                    dataset,
                    "RESUME",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "invalid.jsonl",
                    api_error_output=root / "api_errors.jsonl",
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["question_id"] for row in rows], [1, 2])
        self.assertEqual(score, 100)

    def test_accuracy_uses_full_question_denominator_for_invalid_and_api_errors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "input.jsonl", [
                {"question": "first", "answer": "#### 2"},
                {"question": "second", "answer": "#### 3"},
                {"question": "third", "answer": "#### 4"},
            ])
            harness = root / "harness.txt"
            harness.write_text("mock harness", encoding="utf-8")
            invalid = root / "invalid.jsonl"
            api_errors = root / "api_errors.jsonl"
            with patch.object(runner, "get_prediction", side_effect=["#### 2", "I am unsure", RuntimeError("offline")]):
                score = runner.evaluate(
                    dataset,
                    "DENOMINATOR",
                    harness,
                    root / "results.jsonl",
                    delay_seconds=0,
                    invalid_output=invalid,
                    api_error_output=api_errors,
                )
            self.assertAlmostEqual(score, 100 / 3)
            self.assertEqual(len(invalid.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len(api_errors.read_text(encoding="utf-8").splitlines()), 1)

    def test_multiple_choice_parser_handles_common_answer_formats(self):
        cases = {
            "The answer is (C).": "C",
            "Final answer: D": "D",
            "#### B": "B",
            r"\boxed{A}": "A",
            "After checking, the correct option is E.": "E",
            "I choose option J.": "J",
        }
        for response, expected in cases.items():
            with self.subTest(response=response):
                self.assertEqual(extract_multiple_choice_answer(response), expected)
        self.assertIsNone(extract_multiple_choice_answer("The answer is 42."))
        self.assertIsNone(extract_multiple_choice_answer(""))

    def test_runner_evaluates_multiple_choice_rows_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = write_jsonl(root / "mmlu.jsonl", [{
                "task_type": "multiple_choice",
                "question": "What is 1 + 1?",
                "options": ["1", "2", "3", "4"],
                "answer": "B",
            }])
            harness = root / "harness.txt"
            harness.write_text("Base harness", encoding="utf-8")
            output = root / "results.jsonl"
            observed = {}

            def mock_prediction(question, task_harness):
                observed["question"] = question
                observed["harness"] = task_harness
                return "The answer is (B)."

            with patch.object(runner, "get_prediction", side_effect=mock_prediction):
                accuracy = runner.evaluate(
                    dataset,
                    "MMLU_MOCK",
                    harness,
                    output,
                    delay_seconds=0,
                    invalid_output=root / "invalid.jsonl",
                    api_error_output=root / "api_errors.jsonl",
                )

            row = json.loads(output.read_text(encoding="utf-8").strip())
            self.assertEqual(accuracy, 100)
            self.assertEqual(row["expected"], "B")
            self.assertEqual(row["predicted"], "B")
            self.assertTrue(row["correct"])
            self.assertIn("B. 2", observed["question"])
            self.assertIn("multiple-choice", observed["harness"])

    def test_answer_normalization_is_case_and_punctuation_insensitive(self):
        self.assertEqual(normalize_multiple_choice_answer(" (c). "), "C")
        self.assertIsNone(normalize_multiple_choice_answer("K"))
        self.assertIsNone(normalize_multiple_choice_answer("42"))

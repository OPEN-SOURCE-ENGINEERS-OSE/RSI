import tempfile
import unittest
from pathlib import Path

from src.gsm8k.loop import evaluate_candidate
from src.gsm8k.loop.experiment_loop import run_experiment
from tests.conftest import experiment_inputs, result_rows, write_jsonl


class ExperimentLoopTests(unittest.TestCase):
    def test_acceptance_requires_search_gain_and_heldout_nonregression(self):
        self.assertTrue(evaluate_candidate.accepts_candidate(6, 0))
        self.assertFalse(evaluate_candidate.accepts_candidate(6, 1))
        self.assertFalse(evaluate_candidate.accepts_candidate(5, 0))

    def test_promotion_boundary_rejects_unaccepted_scores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            active = root / "active.txt"
            candidate = root / "candidate.txt"
            active.write_text("original", encoding="utf-8")
            candidate.write_text("candidate", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_candidate.promote_candidate({"accepted": False}, candidate, active)
            self.assertEqual(active.read_text(encoding="utf-8"), "original")
            evaluate_candidate.promote_candidate({"accepted": True}, candidate, active)
            self.assertEqual(active.read_text(encoding="utf-8"), "candidate")

    def test_experiment_loop_promotes_only_when_full_policy_accepts(self):
        scenarios = [
            {"screen_correct": 7, "search_correct": 29, "heldout_correct": 28,
             "status": "ACCEPTED", "calls": ["SCREENING", "SEARCH", "HELDOUT"], "promoted": True},
            {"screen_correct": 7, "search_correct": 28, "heldout_correct": 29,
             "status": "REJECTED", "calls": ["SCREENING", "SEARCH"], "promoted": False},
            {"screen_correct": 7, "search_correct": 29, "heldout_correct": 27,
             "status": "REJECTED", "calls": ["SCREENING", "SEARCH", "HELDOUT"], "promoted": False},
        ]
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                inputs = experiment_inputs(root)
                passed_harnesses = []
                calls = []

                def mock_evaluate(dataset, run_name, harness_path, output_path):
                    passed_harnesses.append(Path(harness_path).resolve())
                    if "SCREENING" in run_name:
                        calls.append("SCREENING")
                        rows = result_rows(7, scenario["screen_correct"])
                    elif "SEARCH_CANDIDATE" in run_name:
                        calls.append("SEARCH")
                        rows = result_rows(30, scenario["search_correct"])
                    else:
                        calls.append("HELDOUT")
                        rows = result_rows(30, scenario["heldout_correct"])
                    write_jsonl(output_path, rows)

                reports = run_experiment(
                    rounds=1,
                    evaluate_fn=mock_evaluate,
                    **inputs,
                )
                self.assertEqual(reports[0]["status"], scenario["status"])
                self.assertEqual(reports[0]["promoted"], scenario["promoted"])
                self.assertEqual(calls, scenario["calls"])
                self.assertEqual(passed_harnesses, [inputs["candidate_harness_file"].resolve()] * len(calls))
                expected_active = "candidate" if scenario["promoted"] else "active"
                self.assertEqual(inputs["active_harness_file"].read_text(encoding="utf-8"), expected_active)

    def test_six_of_seven_rejects_without_search(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            inputs = experiment_inputs(root)
            calls = []

            def mock_evaluate(dataset, run_name, harness_path, output_path):
                calls.append(run_name)
                write_jsonl(output_path, result_rows(7, 6))

            report = run_experiment(
                rounds=1,
                evaluate_fn=mock_evaluate,
                **inputs,
            )
            self.assertEqual(calls, ["ROUND_1_SCREENING"])
            self.assertEqual(report[0]["status"], "REJECTED")
            self.assertFalse(report[0]["screening_passed"])
            self.assertEqual(inputs["active_harness_file"].read_text(encoding="utf-8"), "active")

    def test_incomplete_or_failed_screening_is_interrupted(self):
        for mode in ("incomplete", "api_error", "missing_prediction"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                inputs = experiment_inputs(root)
                calls = []

                def mock_evaluate(dataset, run_name, harness_path, output_path):
                    calls.append(run_name)
                    if mode == "incomplete":
                        rows = result_rows(6, 6)
                    else:
                        rows = result_rows(7, 7)
                        if mode == "api_error":
                            rows[0]["error"] = "mock rate limit"
                            rows[0]["predicted"] = None
                        else:
                            rows[0]["predicted"] = None
                    write_jsonl(output_path, rows)

                report = run_experiment(rounds=1, evaluate_fn=mock_evaluate, **inputs)
                self.assertEqual(report[0]["status"], "INTERRUPTED")
                self.assertEqual(report[0]["interruption_stage"], "screening")
                self.assertEqual(calls, ["ROUND_1_SCREENING"])
                self.assertEqual(inputs["active_harness_file"].read_text(encoding="utf-8"), "active")

    def test_new_run_preserves_existing_round_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            inputs = experiment_inputs(root)
            log_dir = inputs["log_dir"]
            log_dir.mkdir()
            old_screen = log_dir / "round1_screening.jsonl"
            old_report = log_dir / "round1_results.json"
            old_screen.write_text("previous screening record\n", encoding="utf-8")
            old_report.write_text("previous report\n", encoding="utf-8")

            def mock_evaluate(dataset, run_name, harness_path, output_path):
                write_jsonl(output_path, result_rows(7, 6))

            run_experiment(rounds=1, evaluate_fn=mock_evaluate, **inputs)
            self.assertEqual(old_screen.read_text(encoding="utf-8"), "previous screening record\n")
            self.assertEqual(old_report.read_text(encoding="utf-8"), "previous report\n")
            self.assertEqual(len(list(log_dir.glob("round1_*_screening.jsonl"))), 1)
            self.assertEqual(len(list(log_dir.glob("experiment_report_*.json"))), 1)

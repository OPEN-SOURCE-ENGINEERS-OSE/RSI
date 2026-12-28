import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src import diagnosis_agent, experiment_loop, failure_logger, reviser


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def make_dataset(count):
    return [
        {"question_id": idx, "question": f"What is {idx} + {idx}?", "expected": idx * 2}
        for idx in range(1, count + 1)
    ]


def make_result_rows(count, correct_ids):
    correct_set = set(correct_ids)
    rows = []
    for idx in range(1, count + 1):
        expected = idx * 2
        is_correct = idx in correct_set
        rows.append({
            "question_id": idx,
            "question": f"What is {idx} + {idx}?",
            "expected": expected,
            "predicted": expected if is_correct else expected + 1,
            "predicted_text": f"Answer: {expected if is_correct else expected + 1}",
            "correct": is_correct,
            "error": None,
        })
    return rows


def make_mock_client(content):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )


class ExperimentLoopTests(unittest.TestCase):
    def _setup_fixture_files(self, root):
        data_dir = root / "data"
        custom_log_dir = root / "custom_logs"
        custom_harness_dir = root / "custom_harness"
        custom_log_dir.mkdir(parents=True, exist_ok=True)
        custom_harness_dir.mkdir(parents=True, exist_ok=True)

        screening_file = data_dir / "search_7.jsonl"
        search_file = data_dir / "search.jsonl"
        heldout_file = data_dir / "heldout.jsonl"
        write_jsonl(screening_file, make_dataset(7))
        write_jsonl(search_file, make_dataset(2))
        write_jsonl(heldout_file, make_dataset(2))

        baseline_search_file = custom_log_dir / "search_baseline.jsonl"
        baseline_heldout_file = custom_log_dir / "heldout_baseline.jsonl"
        write_jsonl(baseline_search_file, make_result_rows(2, correct_ids=[1]))
        write_jsonl(baseline_heldout_file, make_result_rows(2, correct_ids=[1]))

        active_harness_file = custom_harness_dir / "active.txt"
        candidate_harness_file = custom_harness_dir / "candidate.txt"
        active_harness_file.write_text("Solve step by step.\n", encoding="utf-8")
        candidate_harness_file.write_text("Solve step by step.\n", encoding="utf-8")

        return {
            "screening_file": screening_file,
            "search_file": search_file,
            "heldout_file": heldout_file,
            "baseline_search_file": baseline_search_file,
            "baseline_heldout_file": baseline_heldout_file,
            "active_harness_file": active_harness_file,
            "candidate_harness_file": candidate_harness_file,
            "log_dir": custom_log_dir,
        }

    def test_multi_round_custom_paths_stay_isolated_from_globals(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._setup_fixture_files(root)
            global_log_sentinel = root / "global_logs"
            global_harness_sentinel = root / "global_harness"
            global_log_sentinel.mkdir()
            global_harness_sentinel.mkdir()

            seen_candidate_texts = []

            def fake_evaluate(dataset, run_name, candidate_harness, output_file):
                seen_candidate_texts.append(
                    Path(candidate_harness).read_text(encoding="utf-8")
                )
                # Fail 1 question on screening so Round 1 triggers revision and Round 2 runs.
                write_jsonl(output_file, make_result_rows(7, correct_ids=[1, 2, 3, 4, 5, 6]))

            diagnosis_payload = json.dumps({
                "category": "arithmetic_error",
                "explanation": "Missed final addition.",
                "evidence": "Answer: 15",
                "suggested_instruction": "Double-check final arithmetic.",
            })
            diag_client = make_mock_client(diagnosis_payload)
            rev_client = make_mock_client("Double-check final arithmetic before answering.")

            with (
                patch.object(failure_logger, "LOG_DIR", global_log_sentinel),
                patch.object(diagnosis_agent, "LOG_DIR", global_log_sentinel),
                patch.object(reviser, "LOG_DIR", global_log_sentinel),
                patch.object(reviser, "HARNESS_DIR", global_harness_sentinel),
                patch.object(
                    diagnosis_agent,
                    "get_client_and_model",
                    return_value=(diag_client, "mock-model"),
                ),
                patch.object(
                    reviser.model_config,
                    "get_model_config",
                    return_value={"model": "mock-model"},
                ),
                patch.object(
                    reviser.model_config,
                    "get_client",
                    return_value=rev_client,
                ),
            ):
                reports = experiment_loop.run_experiment(
                    rounds=2,
                    evaluate_fn=fake_evaluate,
                    **paths,
                )

            self.assertEqual(len(reports), 2)
            self.assertEqual(list(global_log_sentinel.iterdir()), [])
            self.assertEqual(list(global_harness_sentinel.iterdir()), [])

            self.assertTrue((paths["log_dir"] / "failures.jsonl").exists())
            self.assertTrue((paths["log_dir"] / "diagnosis.jsonl").exists())

            updated_candidate = paths["candidate_harness_file"].read_text(encoding="utf-8")
            self.assertIn("Double-check final arithmetic before answering.", updated_candidate)

            self.assertEqual(len(seen_candidate_texts), 2)
            self.assertNotIn("Double-check final arithmetic before answering.", seen_candidate_texts[0])
            self.assertIn("Double-check final arithmetic before answering.", seen_candidate_texts[1])

            run_id = reports[0]["run_id"]
            report_path = paths["log_dir"] / f"experiment_report_{run_id}.json"
            self.assertTrue(report_path.exists())

    def test_revision_value_error_is_recorded_and_writes_experiment_report(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._setup_fixture_files(root)

            def fake_evaluate(dataset, run_name, candidate_harness, output_file):
                write_jsonl(output_file, make_result_rows(7, correct_ids=[1, 2, 3, 4, 5, 6]))

            diagnosis_payload = json.dumps({
                "category": "arithmetic_error",
                "explanation": "Missed final addition.",
                "evidence": "Answer: 15",
                "suggested_instruction": "Solve step by step.",
            })
            diag_client = make_mock_client(diagnosis_payload)
            # Duplicate of existing active harness instruction -> reviser raises ValueError.
            rev_client = make_mock_client("Solve step by step.")

            with (
                patch.object(
                    diagnosis_agent,
                    "get_client_and_model",
                    return_value=(diag_client, "mock-model"),
                ),
                patch.object(
                    reviser.model_config,
                    "get_model_config",
                    return_value={"model": "mock-model"},
                ),
                patch.object(
                    reviser.model_config,
                    "get_client",
                    return_value=rev_client,
                ),
            ):
                reports = experiment_loop.run_experiment(
                    rounds=2,
                    evaluate_fn=fake_evaluate,
                    **paths,
                )

            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["status"], "INTERRUPTED")
            self.assertEqual(reports[0]["interruption_stage"], "revision")
            self.assertIn("duplicates", reports[0]["interruption_reason"])

            run_id = reports[0]["run_id"]
            round_report = json.loads(
                (paths["log_dir"] / f"round1_{run_id}_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(round_report["status"], "INTERRUPTED")
            self.assertEqual(round_report["interruption_stage"], "revision")

            experiment_report_path = paths["log_dir"] / f"experiment_report_{run_id}.json"
            self.assertTrue(experiment_report_path.exists())
            experiment_report = json.loads(experiment_report_path.read_text(encoding="utf-8"))
            self.assertEqual(len(experiment_report["rounds"]), 1)
            self.assertEqual(experiment_report["rounds"][0]["interruption_stage"], "revision")

    def test_diagnosis_failure_is_recorded_and_writes_experiment_report(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._setup_fixture_files(root)

            def fake_evaluate(dataset, run_name, candidate_harness, output_file):
                write_jsonl(output_file, make_result_rows(7, correct_ids=[1, 2, 3, 4, 5, 6]))

            def failing_diagnosis():
                raise RuntimeError("diagnosis boom")

            reports = experiment_loop.run_experiment(
                rounds=2,
                evaluate_fn=fake_evaluate,
                diagnosis_fn=failing_diagnosis,
                **paths,
            )

            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["status"], "INTERRUPTED")
            self.assertEqual(reports[0]["interruption_stage"], "diagnosis")
            self.assertEqual(reports[0]["interruption_reason"], "diagnosis boom")

            run_id = reports[0]["run_id"]
            experiment_report_path = paths["log_dir"] / f"experiment_report_{run_id}.json"
            self.assertTrue(experiment_report_path.exists())

    def test_failure_analysis_error_is_recorded_and_writes_experiment_report(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = self._setup_fixture_files(root)

            def fake_evaluate(dataset, run_name, candidate_harness, output_file):
                write_jsonl(output_file, make_result_rows(7, correct_ids=[1, 2, 3, 4, 5, 6]))

            def failing_analysis(filename):
                raise OSError("disk full")

            reports = experiment_loop.run_experiment(
                rounds=2,
                evaluate_fn=fake_evaluate,
                failure_analysis_fn=failing_analysis,
                **paths,
            )

            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["status"], "INTERRUPTED")
            self.assertEqual(reports[0]["interruption_stage"], "failure_analysis")
            self.assertEqual(reports[0]["interruption_reason"], "disk full")

            run_id = reports[0]["run_id"]
            experiment_report_path = paths["log_dir"] / f"experiment_report_{run_id}.json"
            self.assertTrue(experiment_report_path.exists())


if __name__ == "__main__":
    unittest.main()
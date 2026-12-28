import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.mmlu_pro import legacy_loop
from src.mmlu_pro.controller import datasets, demo, final_test, variant
from tests.conftest import result_rows, write_jsonl


class FinalTestIsolationTests(unittest.TestCase):
    def test_math_final_test_pair_uses_same_dataset_after_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            final_dataset = write_jsonl(root / "final_test.jsonl", [
                {"question": "final one", "answer": "A"},
                {"question": "final two", "answer": "B"},
            ])
            baseline_harness = root / "baseline.txt"
            selected_harness = root / "selected.txt"
            baseline_harness.write_text("original", encoding="utf-8")
            selected_harness.write_text("selected", encoding="utf-8")
            observations = []

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                observations.append((Path(dataset), Path(harness).read_text(encoding="utf-8")))
                write_jsonl(output, result_rows(2, 2))

            with (
                patch.object(legacy_loop, "FINAL_TEST_FILE", final_dataset),
                patch.object(legacy_loop, "RESULTS_DIR", root / "results"),
                patch.object(legacy_loop, "evaluate", side_effect=mock_evaluate),
            ):
                report_path = legacy_loop.evaluate_final_test_pair(
                    baseline_harness, selected_harness, "run-1", 0
                )
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(observations, [(final_dataset, "original"), (final_dataset, "selected")])
        self.assertFalse(report["used_for_acceptance"])
        self.assertTrue(report["baseline"]["complete_coverage"])
        self.assertTrue(report["selected"]["complete_coverage"])

    def test_math_final_test_is_called_only_after_candidate_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            results_dir = root / "results"
            harness_dir = root / "harness"
            for path in (data_dir, results_dir, harness_dir):
                path.mkdir()
            (harness_dir / "harness.txt").write_text("original", encoding="utf-8")
            (harness_dir / "harness_candidate.txt").write_text("candidate", encoding="utf-8")
            final_dataset = write_jsonl(data_dir / "final_test.jsonl", [{"question": "final", "answer": "A"}])
            for name in ("search.jsonl", "heldout.jsonl", "screening.jsonl"):
                write_jsonl(data_dir / name, [{"question": name, "answer": "A"}])
            write_jsonl(results_dir / "search_baseline.jsonl", result_rows(1, 1))
            write_jsonl(results_dir / "heldout_baseline.jsonl", result_rows(1, 1))
            sequence = []

            def mock_loop(**kwargs):
                sequence.append("decisions_complete")
                (harness_dir / "harness.txt").write_text("selected", encoding="utf-8")
                return [{"accepted": True}]

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                sequence.append((Path(dataset), Path(harness).read_text(encoding="utf-8")))
                write_jsonl(output, result_rows(1, 1))

            with (
                patch.object(legacy_loop, "DATASET_DIR", data_dir),
                patch.object(legacy_loop, "RESULTS_DIR", results_dir),
                patch.object(legacy_loop, "SEARCH_FILE", data_dir / "search.jsonl"),
                patch.object(legacy_loop, "HELDOUT_FILE", data_dir / "heldout.jsonl"),
                patch.object(legacy_loop, "SCREENING_FILE", data_dir / "screening.jsonl"),
                patch.object(legacy_loop, "FINAL_TEST_FILE", final_dataset),
                patch.object(legacy_loop, "BASELINE_SEARCH", results_dir / "search_baseline.jsonl"),
                patch.object(legacy_loop, "BASELINE_HELDOUT", results_dir / "heldout_baseline.jsonl"),
                patch.object(legacy_loop, "HARNESS_DIR", harness_dir),
                patch.object(legacy_loop, "run_experiment", side_effect=mock_loop),
                patch.object(legacy_loop, "evaluate", side_effect=mock_evaluate),
            ):
                result = legacy_loop.run_mmlu_pro_experiment(rounds=1, delay_seconds=0)
        self.assertEqual(result, [{"accepted": True}])
        self.assertEqual(sequence[0], "decisions_complete")
        self.assertEqual(sequence[1][0], final_dataset)
        self.assertEqual(sequence[2][0], final_dataset)
        self.assertEqual([sequence[1][1], sequence[2][1]], ["original", "selected"])

    def test_interrupted_math_decisions_never_trigger_final_test(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            results_dir = root / "results"
            harness_dir = root / "harness"
            for path in (data_dir, results_dir, harness_dir):
                path.mkdir()
            (harness_dir / "harness.txt").write_text("original", encoding="utf-8")
            (harness_dir / "harness_candidate.txt").write_text("candidate", encoding="utf-8")
            for name in ("search.jsonl", "heldout.jsonl", "screening.jsonl", "final_test.jsonl"):
                write_jsonl(data_dir / name, [{"question": name, "answer": "A"}])
            for name in ("search_baseline.jsonl", "heldout_baseline.jsonl"):
                write_jsonl(results_dir / name, result_rows(1, 1))
            with (
                patch.object(legacy_loop, "DATASET_DIR", data_dir),
                patch.object(legacy_loop, "RESULTS_DIR", results_dir),
                patch.object(legacy_loop, "SEARCH_FILE", data_dir / "search.jsonl"),
                patch.object(legacy_loop, "HELDOUT_FILE", data_dir / "heldout.jsonl"),
                patch.object(legacy_loop, "SCREENING_FILE", data_dir / "screening.jsonl"),
                patch.object(legacy_loop, "FINAL_TEST_FILE", data_dir / "final_test.jsonl"),
                patch.object(legacy_loop, "BASELINE_SEARCH", results_dir / "search_baseline.jsonl"),
                patch.object(legacy_loop, "BASELINE_HELDOUT", results_dir / "heldout_baseline.jsonl"),
                patch.object(legacy_loop, "HARNESS_DIR", harness_dir),
                patch.object(legacy_loop, "run_experiment", return_value=[{"status": "INTERRUPTED"}]),
                patch.object(legacy_loop, "evaluate") as evaluate,
            ):
                result = legacy_loop.run_mmlu_pro_experiment(rounds=1, delay_seconds=0)
        self.assertEqual(result, [{"status": "INTERRUPTED"}])
        evaluate.assert_not_called()

    def test_variant_does_not_evaluate_final_test_before_all_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            starting = root / "harness.txt"
            starting.write_text("base", encoding="utf-8")
            run_dir = root / "math_sim"
            (root / "harness").mkdir()
            calls = []

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                calls.append(run_name)
                write_jsonl(output, result_rows(10, 8))
                return 80

            with (
                patch.object(datasets, "evaluate", side_effect=mock_evaluate),
                patch.object(variant, "evaluate", side_effect=mock_evaluate),
                patch.object(variant, "generate_edit", return_value=("edit", "base\n\nedit", "@cf/meta/llama-3.1-8b-instruct-fp8-fast")),
                patch.object(variant, "validation_counts", return_value=(6, 0, 6)),
                patch.object(variant, "append_sim_memory") as append_memory,
            ):
                variant.run_variant("math", starting, "sim", 1, run_dir, 0)

            self.assertFalse(any("final_test" in name for name in calls))

    def test_final_test_pair_uses_identical_questions_and_reports_both_harnesses(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = write_jsonl(root / "final.jsonl", [
                {"question": f"q{index}", "answer": "A"} for index in range(4)
            ])
            baseline_harness = root / "baseline.txt"
            selected_harness = root / "selected.txt"
            baseline_harness.write_text("original", encoding="utf-8")
            selected_harness.write_text("selected", encoding="utf-8")
            observations = []

            def mock_evaluate(dataset_file, run_name, harness, output, **kwargs):
                observations.append((Path(dataset_file), Path(harness).read_text(encoding="utf-8"), kwargs))
                write_jsonl(output, result_rows(4, 3))

            with patch.object(final_test, "evaluate", side_effect=mock_evaluate):
                reports = final_test.evaluate_final_test_pair(
                    "math", baseline_harness, selected_harness, dataset,
                    root / "results", 0, "experiment", "run",
                )
        self.assertEqual([row[0] for row in observations], [dataset, dataset])
        self.assertEqual([row[1] for row in observations], ["original", "selected"])
        self.assertEqual(reports["baseline"]["total"], 4)
        self.assertEqual(reports["selected"]["accuracy"], 75)

    def test_demo_and_full_orchestration_defer_paired_final_tests(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            demo_root = root / "demo_data"
            variant_calls = []
            final_calls = []

            def mock_demo_variant(category, starting, run_dir, delay, variant, demo_root, experiment_id, run_id):
                variant_calls.append((category, variant, starting.read_text(encoding="utf-8")))
                selected = Path(run_dir) / "harness.txt"
                selected.parent.mkdir(parents=True, exist_ok=True)
                selected.write_text(starting.read_text(encoding="utf-8"), encoding="utf-8")
                return {"selected_harness": str(selected), "run_id": run_id}

            with (
                patch.object(demo, "LOG_DIR", root / "logs"),
                patch.object(demo, "create_demo_splits", return_value=demo_root),
                patch.object(demo, "run_variant_demo", side_effect=mock_demo_variant),
                patch.object(demo, "evaluate_final_test_pair", side_effect=lambda *args: final_calls.append(args[0]) or {}),
            ):
                demo.run_demo(delay=0)
            self.assertEqual(len(variant_calls), 4)
            self.assertEqual(len(final_calls), 4)
            self.assertTrue(all(prompt == variant_calls[0][2] for _, _, prompt in variant_calls))

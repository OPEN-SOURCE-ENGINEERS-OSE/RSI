import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.mmlu_pro.controller import datasets, demo, full_run, variant
from tests.conftest import result_rows, write_jsonl


class FullRunTests(unittest.TestCase):
    def test_full_run_resumes_checkpoint_without_replacing_prior_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            log_dir = root / "logs"
            harness_dir = root / "harness"
            harness_dir.mkdir()
            source_harness = harness_dir / "harness.txt"
            source_harness.write_text("frozen prompt", encoding="utf-8")
            split_paths = {}
            for category in ("math", "physics"):
                category_dir = root / "data" / category
                split_paths[category] = {}
                for split in ("search", "validation", "final_test"):
                    split_paths[category][split] = write_jsonl(
                        category_dir / f"{split}.jsonl",
                        [{"question": f"{category}-{split}-{index}", "answer": "A"} for index in (1, 2)],
                    )

            variant_calls = []
            final_calls = []
            failed_once = {"value": False}

            def mock_baseline(category, harness, run_dir, **kwargs):
                for split in ("search", "validation"):
                    write_jsonl(run_dir / f"{category}_baseline_{split}.jsonl", result_rows(2, 2))
                return {"search": {"accuracy": 100}, "validation": {"accuracy": 100}}

            def mock_variant(category, starting, variant, rounds, run_dir, delay, **kwargs):
                variant_calls.append({
                    "category": category,
                    "variant": variant,
                    "experiment_id": kwargs["experiment_id"],
                    "run_id": kwargs.get("run_id"),
                    "resume": kwargs["resume"],
                })
                active = run_dir / "harness.txt"
                active.parent.mkdir(parents=True, exist_ok=True)
                if not active.exists():
                    active.write_text(starting.read_text(encoding="utf-8"), encoding="utf-8")
                if not failed_once["value"]:
                    failed_once["value"] = True
                    return {
                        "category": category, "variant": variant,
                        "experiment_id": kwargs["experiment_id"], "run_id": "stable-sim-run",
                        "baseline": {}, "rounds": [], "selected_harness": str(active),
                        "interrupted": True,
                    }
                return {
                    "category": category, "variant": variant,
                    "experiment_id": kwargs["experiment_id"], "run_id": kwargs.get("run_id") or f"{category}-{variant}",
                    "baseline": {}, "rounds": [], "selected_harness": str(active),
                    "interrupted": False,
                }

            def mock_final(category, baseline, selected, dataset, run_dir, delay, experiment_id, run_id):
                final_calls.append((category, Path(dataset), experiment_id, run_id))
                is_complete = len(final_calls) > 1
                return {
                    "baseline": {"total": 2, "complete_coverage": is_complete},
                    "selected": {"total": 2, "complete_coverage": True},
                }

            with (
                patch.object(full_run, "LOG_DIR", log_dir),
                patch.object(full_run, "HARNESS_DIR", harness_dir),
                patch.object(full_run, "experiment_dataset_paths", side_effect=lambda category, snapshot: split_paths[category]),
                patch.object(full_run, "validate_experiment_datasets", return_value={
                    "math": {"valid": True, "manifest_sha256": "math-manifest", "source_revision": None, "revision_pinned": False},
                    "physics": {"valid": True, "manifest_sha256": "physics-manifest", "source_revision": None, "revision_pinned": False},
                }),
                patch.object(full_run, "evaluate_splits", side_effect=mock_baseline),
                patch.object(full_run, "run_variant", side_effect=mock_variant),
                patch.object(full_run, "evaluate_final_test_pair", side_effect=mock_final),
            ):
                dataset_root = root / "snapshot"
                first_report = full_run.run_full(delay=0, dataset_root=dataset_root)
                experiment_id = first_report["experiment_id"]
                experiment_dir = log_dir / "mmlu_pro_full_runs" / experiment_id
                report_path = experiment_dir / "experiment_report.json"
                report_path.write_text("preserve prior report", encoding="utf-8")
                partial_report = full_run.run_full(
                    delay=0,
                    resume_experiment_id=experiment_id,
                    dataset_root=dataset_root,
                )
                resumed_report = full_run.run_full(
                    delay=0,
                    resume_experiment_id=experiment_id,
                    dataset_root=dataset_root,
                )

            self.assertEqual(variant_calls[0]["resume"], False)
            self.assertEqual(variant_calls[1]["resume"], True)
            self.assertEqual(variant_calls[1]["experiment_id"], experiment_id)
            self.assertEqual(variant_calls[1]["run_id"], "stable-sim-run")
            self.assertEqual(
                resumed_report["configuration"]["dataset_root"],
                str(dataset_root.resolve()),
            )
            self.assertFalse(partial_report["math"]["sim"]["final_test"]["baseline"]["complete_coverage"])
            self.assertEqual(len(final_calls), 5)
            self.assertEqual(report_path.read_text(encoding="utf-8"), "preserve prior report")
            self.assertNotEqual(resumed_report["report_path"], str(report_path))
            self.assertTrue(Path(resumed_report["report_path"]).is_file())

    def test_sim_and_no_sim_start_from_identical_harness_and_conditions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            starting = root / "harness.txt"
            starting.write_text("identical base harness", encoding="utf-8")
            observations = {}
            (root / "harness").mkdir()

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                observations.setdefault(run_name.split("_")[0], []).append(harness.read_text(encoding="utf-8"))
                write_jsonl(output, result_rows(10, 8))
                return 80

            with (
                patch.object(datasets, "evaluate", side_effect=mock_evaluate),
                patch.object(variant, "evaluate", side_effect=mock_evaluate),
                patch.object(variant, "generate_edit", return_value=("edit", "identical base harness\n\nedit", "@cf/meta/llama-3.1-8b-instruct-fp8-fast")),
                patch.object(variant, "validation_counts", return_value=(6, 0, 6)),
                patch.object(variant, "append_sim_memory") as append_memory,
            ):
                variant.run_variant("math", starting, "sim", 1, root / "sim", 0)
                variant.run_variant("math", starting, "no_sim", 1, root / "no_sim", 0)

            self.assertTrue(starting.read_text(encoding="utf-8") == "identical base harness")

    def test_demo_stops_before_revision_when_candidate_search_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            demo_root = root / "demo"
            category_root = demo_root / "mmlu_pro_math"
            category_root.mkdir(parents=True)
            for split in ("search", "validation", "final_test"):
                write_jsonl(category_root / f"{split}.jsonl", [
                    {"task_type": "multiple_choice", "question": f"{split} one", "options": ["a", "b", "c", "d"], "answer": "A"},
                    {"task_type": "multiple_choice", "question": f"{split} two", "options": ["a", "b", "c", "d"], "answer": "A"},
                ])
            starting = root / "harness.txt"
            starting.write_text("base harness", encoding="utf-8")
            calls = []

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                calls.append(run_name)
                rows = result_rows(1, 1) if "candidate_search" in run_name else result_rows(2, 2)
                write_jsonl(output, rows)
                return 100

            with (
                patch.object(demo, "evaluate", side_effect=mock_evaluate),
                patch.object(demo, "generate_edit") as generate_edit,
            ):
                report = demo.run_variant_demo(
                    "math", starting, root / "run", 0, "sim",
                    demo_root=demo_root, experiment_id="exp", run_id="run",
                )

            self.assertTrue(report["interrupted"])
            self.assertEqual(report["validation_status"], "INCONCLUSIVE")
            self.assertIn("Candidate search", report["reason"])
            generate_edit.assert_not_called()
            self.assertEqual(len(calls), 3)

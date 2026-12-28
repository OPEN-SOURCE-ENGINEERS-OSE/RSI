import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.common.jsonl import read_jsonl
from src.gsm8k.data.clean import build_clean_datasets, replay_clean_baseline
from src.gsm8k.loop import clean_replay
from src.gsm8k.loop.clean_replay import run_clean_replay
from tests.conftest import PROJECT_ROOT, result_rows, write_jsonl


class CleanDatasetTests(unittest.TestCase):
    def test_clean_dataset_integrity_exclusions_and_no_overlap(self):
        project = PROJECT_ROOT
        originals = [project / "data/gsm8k/search.jsonl", project / "data/gsm8k/heldout.jsonl"]
        original_bytes = {path: path.read_bytes() for path in originals}
        manifest_path = project / "data/gsm8k/clean_exclusions.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            data_dir.mkdir()
            for name in ("search.jsonl", "heldout.jsonl", "clean_exclusions.json"):
                shutil.copyfile(project / "data" / "gsm8k" / name, data_dir / name)
            counts = build_clean_datasets(data_dir=data_dir)
            clean_search = read_jsonl(data_dir / "search_clean.jsonl")
            clean_heldout = read_jsonl(data_dir / "heldout_clean.jsonl")
            screening = read_jsonl(data_dir / "search_clean_screening.jsonl")
        search_questions = {" ".join(row["question"].split()).casefold() for row in clean_search}
        heldout_questions = {" ".join(row["question"].split()).casefold() for row in clean_heldout}
        self.assertEqual(counts["search_included"], 28)
        self.assertEqual(counts["search_excluded"], 2)
        self.assertEqual(counts["heldout_included"], 29)
        self.assertEqual(counts["heldout_excluded"], 1)
        self.assertEqual(len(screening), 7)
        self.assertFalse(search_questions & heldout_questions)
        self.assertEqual(
            {(row["dataset"], row["question_id"]) for row in manifest["exclusions"]},
            {("search", 7), ("search", 16), ("heldout", 25)},
        )
        allowed_classes = {
            "model_api_failure", "answer_extraction_or_parsing",
            "ambiguous_question_wording", "potentially_incorrect_expected_answer",
            "genuine_reasoning_failure",
        }
        for item in manifest["failure_assessment"]:
            self.assertTrue(set(item["classification"]).issubset(allowed_classes))
        self.assertEqual(original_bytes, {path: path.read_bytes() for path in originals})

    def test_clean_baseline_replay_uses_only_saved_predictions(self):
        project = PROJECT_ROOT
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            for name in ("search.jsonl", "heldout.jsonl", "clean_exclusions.json"):
                shutil.copyfile(project / "data" / "gsm8k" / name, data_dir / name)
            build_clean_datasets(data_dir=data_dir)
            output = root / "replay.jsonl"
            rows = replay_clean_baseline(
                data_dir / "search_clean.jsonl",
                project / "logs/gsm8k/search_baseline.jsonl",
                output,
            )
            self.assertEqual(len(rows), 28)
            self.assertEqual(sum(bool(row["correct"]) for row in rows), 28)
            self.assertTrue(all(row["predicted_text"] is None for row in rows))

    def test_clean_loop_offline_replay_stops_at_nonimproving_search(self):
        project = PROJECT_ROOT
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            log_dir = root / "logs"
            harness_dir = root / "harness"
            data_dir.mkdir()
            log_dir.mkdir()
            harness_dir.mkdir()
            for name in ("search.jsonl", "heldout.jsonl", "clean_exclusions.json"):
                shutil.copyfile(project / "data" / "gsm8k" / name, data_dir / name)
            for name in ("search_baseline.jsonl", "heldout_baseline.jsonl"):
                shutil.copyfile(project / "logs" / "gsm8k" / name, log_dir / name)
            for name in ("harness.txt", "harness_candidate.txt"):
                shutil.copyfile(project / "harness" / name, harness_dir / name)
            summary = run_clean_replay(data_dir, log_dir, harness_dir)
        self.assertEqual(summary["mode"], "offline_cached_prediction_replay")
        self.assertFalse(summary["candidate_prompt_evaluated"])
        self.assertEqual(summary["search_baseline"], {"correct": 28, "total": 28})
        self.assertEqual(summary["heldout_baseline"], {"correct": 29, "total": 29})
        self.assertEqual(summary["rounds"][0]["status"], "REJECTED")
        self.assertEqual(summary["rounds"][0]["search_candidate_correct"], 28)
        self.assertIsNone(summary["rounds"][0]["heldout_candidate_correct"])

    def test_clean_live_entrypoint_passes_candidate_and_fail_fast_without_network(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            harness_dir = root / "harness"
            log_dir = root / "logs"
            output_dir = log_dir / "clean_experiments"
            data_dir.mkdir()
            harness_dir.mkdir()
            (log_dir / "clean_experiments").mkdir(parents=True)
            for name, count in (
                ("search_clean.jsonl", 2),
                ("heldout_clean.jsonl", 2),
                ("search_clean_screening.jsonl", 7),
            ):
                write_jsonl(data_dir / name, [{"question": f"{name}-{index}"} for index in range(count)])
            candidate = harness_dir / "harness_candidate.txt"
            active = harness_dir / "harness.txt"
            candidate.write_text("candidate prompt", encoding="utf-8")
            active.write_text("active prompt", encoding="utf-8")
            write_jsonl(output_dir / "search_active_baseline_replay.jsonl", result_rows(2, 2))
            write_jsonl(output_dir / "heldout_active_baseline_replay.jsonl", result_rows(2, 2))
            observed = {}

            def mocked_evaluate(dataset, run_name, harness_path, output_path, **kwargs):
                observed.update({
                    "dataset": Path(dataset),
                    "run_name": run_name,
                    "harness_path": Path(harness_path),
                    "kwargs": kwargs,
                })
                write_jsonl(output_path, [{
                    "question_id": 1,
                    "expected": 1,
                    "predicted": None,
                    "correct": False,
                    "error": "mock API error",
                }])

            def mocked_run_experiment(**kwargs):
                kwargs["evaluate_fn"](
                    kwargs["screening_file"],
                    "ROUND_1_SCREENING",
                    kwargs["candidate_harness_file"],
                    output_dir / "round1_livecheck_screening.jsonl",
                )
                return [{
                    "run_id": "livecheck",
                    "status": "INTERRUPTED",
                    "screening_correct": None,
                    "screening_total": 7,
                    "screening_passed": False,
                    "accepted": False,
                    "promoted": False,
                }]

            with (
                patch.object(clean_replay, "DATA_DIR", data_dir),
                patch.object(clean_replay, "HARNESS_DIR", harness_dir),
                patch.object(clean_replay, "LOG_DIR", log_dir),
                patch.object(clean_replay, "evaluate", side_effect=mocked_evaluate),
                patch.object(clean_replay, "run_experiment", side_effect=mocked_run_experiment),
            ):
                summary = clean_replay.run_clean_live(delay_seconds=0)

            self.assertEqual(observed["harness_path"], candidate)
            self.assertEqual(observed["kwargs"], {
                "delay_seconds": 0,
                "stop_on_api_error": True,
                "max_retries": 0,
            })
            self.assertEqual(summary["status"], "INTERRUPTED")
            self.assertEqual(summary["actual_api_requests_total"], 1)
            self.assertEqual(active.read_text(encoding="utf-8"), "active prompt")

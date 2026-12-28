import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.gsm8k.scripts import run_q16


class HistoricalScriptTests(unittest.TestCase):
    def test_q16_baseline_and_candidate_paths_are_evaluated_separately(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            harness_dir = root / "harness"
            experiments_dir = root / "experiments"
            harness_dir.mkdir()
            experiments_dir.mkdir()
            original_text = (run_q16.HARNESS_DIR / "harness.txt").read_text(encoding="utf-8")
            candidate_text = (run_q16.HARNESS_DIR / "harness_candidate.txt").read_text(encoding="utf-8")
            (harness_dir / "harness.txt").write_text(original_text, encoding="utf-8")
            (harness_dir / "harness_candidate.txt").write_text(candidate_text, encoding="utf-8")
            source_data = run_q16.EXPERIMENTS_DIR / "q16_test.jsonl"
            (experiments_dir / "q16_test.jsonl").write_bytes(source_data.read_bytes())
            observed_harnesses = []

            def mock_prediction(question, harness):
                observed_harnesses.append(harness)
                return "\\boxed{\\$260}" if harness == original_text else "#### 100"

            with (
                patch.object(run_q16, "HARNESS_DIR", harness_dir),
                patch.object(run_q16, "EXPERIMENTS_DIR", experiments_dir),
                patch.object(run_q16, "get_prediction", side_effect=mock_prediction),
            ):
                baseline = run_q16.evaluate_q16(harness_dir / "harness.txt")
                candidate = run_q16.evaluate_q16(harness_dir / "harness_candidate.txt")
            self.assertTrue(baseline["correct"])
            self.assertFalse(candidate["correct"])
            self.assertEqual(observed_harnesses, [original_text, candidate_text])
            self.assertTrue((experiments_dir / "q16_candidate_result.json").exists())

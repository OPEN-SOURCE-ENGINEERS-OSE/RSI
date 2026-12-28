import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.common import model_client
from src.gsm8k.loop import diagnosis_agent, failure_logger, reviser
from tests.conftest import write_jsonl


class DiagnosisRevisionTests(unittest.TestCase):
    def test_failure_detection_uses_saved_baselines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            row = {
                "question_id": 1, "question": "q", "expected": 2,
                "predicted": 1, "predicted_text": "response", "correct": False,
                "error": None,
            }
            write_jsonl(root / "search_baseline.jsonl", [row])
            write_jsonl(root / "heldout_baseline.jsonl", [dict(row, correct=True)])
            with patch.object(failure_logger, "LOG_DIR", root):
                failures = failure_logger.analyze_failures()
            saved = [json.loads(line) for line in (root / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(failures), 1)
            self.assertEqual(saved[0]["response"], "response")

    def test_diagnosis_and_revision_work_with_mocked_model_outputs(self):
        diagnosis_payload = json.dumps({
            "category": "reasoning_error", "explanation": "mock diagnosis",
            "evidence": "mock evidence", "suggested_instruction": "Check units.",
        })
        fake_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=diagnosis_payload))])
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: fake_response)))
        with (
            patch.object(model_client, "get_client", return_value=fake_client),
            patch.object(model_client, "get_model_config", return_value={"provider": "cloudflare", "model": "@cf/meta/llama-3.1-8b-instruct-fp8-fast"}),
        ):
            diagnosis = diagnosis_agent.diagnose({
                "question": "q", "expected": 2, "predicted": 1,
                "response": "model text", "question_id": 1,
            })
        self.assertEqual(diagnosis["category"], "reasoning_error")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            harness_dir = root / "harness"
            log_dir = root / "logs"
            harness_dir.mkdir()
            log_dir.mkdir()
            active = harness_dir / "harness.txt"
            active.write_text("Base instructions.", encoding="utf-8")
            (log_dir / "diagnosis.jsonl").write_text(json.dumps(diagnosis) + "\n", encoding="utf-8")
            revision_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Check units before combining quantities."))])
            revision_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: revision_response)))
            with (
                patch.object(reviser, "HARNESS_DIR", harness_dir),
                patch.object(reviser, "LOG_DIR", log_dir),
                patch.object(model_client, "get_client", return_value=revision_client),
                patch.object(model_client, "get_model_config", return_value={"provider": "cloudflare", "model": "@cf/meta/llama-3.1-8b-instruct-fp8-fast"}),
            ):
                candidate_path = reviser.generate_candidate()
            self.assertIn("Check units", candidate_path.read_text(encoding="utf-8"))
            self.assertEqual(active.read_text(encoding="utf-8"), "Base instructions.")

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.common.jsonl import read_jsonl
from src.mmlu_pro.controller import datasets, sim_memory, variant
from tests.conftest import result_rows, write_jsonl


class SimMemoryTests(unittest.TestCase):
    def test_no_sim_variant_neither_reads_nor_writes_shared_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            starting = root / "harness.txt"
            starting.write_text("base harness", encoding="utf-8")
            run_dir = root / "no_sim"
            (root / "harness").mkdir()

            def mock_evaluate(dataset, run_name, harness, output, **kwargs):
                write_jsonl(output, result_rows(10, 8))
                return 80

            with (
                patch.object(datasets, "evaluate", side_effect=mock_evaluate),
                patch.object(variant, "evaluate", side_effect=mock_evaluate),
                patch.object(variant, "generate_edit", return_value=("edit", "base harness\n\nedit", "@cf/meta/llama-3.1-8b-instruct-fp8-fast")),
                patch.object(variant, "load_sim_memory") as load_memory,
                patch.object(variant, "append_sim_memory") as append_memory,
                patch.object(variant, "validation_counts", return_value=(6, 0, 6)),
            ):
                variant.run_variant("math", starting, "no_sim", 1, run_dir, 0)

            load_memory.assert_not_called()
            append_memory.assert_not_called()

    def test_sim_memory_is_scoped_to_experiment_category_and_sim_variant(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch.object(sim_memory, "LOG_DIR", root):
                sim_memory.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-1",
                    "round": 1,
                    "dataset": "math",
                    "variant": "sim",
                    "accepted": True,
                    "edit": "Relevant prior edit",
                }, "experiment-a")
                sim_memory.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-1",
                    "round": 1,
                    "dataset": "math",
                    "variant": "sim",
                    "accepted": True,
                    "problem": ["triangle perimeter geometry"],
                    "edit": "Relevant prior edit",
                }, "experiment-a")
                sim_memory.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-2",
                    "dataset": "physics",
                    "variant": "sim",
                    "accepted": False,
                    "edit": "Other category edit",
                }, "experiment-a")
                sim_memory.append_sim_memory({
                    "experiment_id": "experiment-a",
                    "run_id": "run-3",
                    "dataset": "math",
                    "variant": "no_sim",
                    "accepted": True,
                    "edit": "No-SIM must be excluded",
                }, "experiment-a")
                self.assertEqual(
                    [row["edit"] for row in sim_memory.load_sim_memory("math", "sim", "experiment-a")],
                    ["Relevant prior edit"],
                )
                self.assertEqual(
                    sim_memory.load_sim_memory("math", "sim", "experiment-b"),
                    [],
                )
                self.assertEqual(
                    len(read_jsonl(sim_memory.sim_memory_path("experiment-a"))),
                    3,
                )

    def test_sim_memory_is_experiment_and_variant_scoped_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            record = {
                "problem": ["sample question"],
                "edit": "recheck options",
                "reason": "test record",
                "predicted_fixes": ["sample fix"],
                "fixed": 0,
                "broke": 1,
                "accepted": False,
                "dataset": "math",
                "variant": "sim",
                "model": "mock-model",
                "round": 1,
                "experiment_id": "experiment-a",
                "run_id": "run-a",
            }
            with patch.object(sim_memory, "LOG_DIR", Path(temp_dir)):
                sim_memory.append_sim_memory(record, "experiment-a")
                sim_memory.append_sim_memory(record, "experiment-a")
                self.assertEqual(
                    len(sim_memory.load_sim_memory("math", "sim", "experiment-a")),
                    1,
                )
                self.assertEqual(
                    sim_memory.load_sim_memory("physics", "sim", "experiment-a"),
                    [],
                )
                self.assertEqual(
                    sim_memory.load_sim_memory("math", "no_sim", "experiment-a"),
                    [],
                )
                self.assertEqual(
                    sim_memory.load_sim_memory("math", "sim", "experiment-b"),
                    [],
                )


def test_only_the_sim_prompt_contains_earlier_edits(log_dir, mock_model_client, monkeypatch):
    """Runs the real generate_edit, so memory isolation is checked at the prompt."""
    monkeypatch.setattr(sim_memory, "LOG_DIR", log_dir)
    mock_model_client.reply = "Check units."
    failures = [{"question": "triangle perimeter", "expected": "A", "predicted": "B"}]
    sim_memory.append_sim_memory({
        "experiment_id": "exp", "run_id": "run", "round": 1, "dataset": "math",
        "variant": "sim", "accepted": False,
        "problem": ["triangle perimeter"], "edit": "EARLIER EDIT",
    }, "exp")

    prompts = {}
    for label, category, use_sim, experiment_id in (
        ("sim", "math", True, "exp"),
        ("no_sim", "math", False, "exp"),
        ("other_category", "physics", True, "exp"),
        ("other_experiment", "math", True, "other"),
    ):
        variant.generate_edit(
            "base harness", failures, category, 2, use_sim, experiment_id=experiment_id
        )
        prompts[label] = mock_model_client.requests[-1]["messages"][-1]["content"]

    assert "EARLIER EDIT" in prompts.pop("sim")
    assert all("EARLIER EDIT" not in prompt for prompt in prompts.values())

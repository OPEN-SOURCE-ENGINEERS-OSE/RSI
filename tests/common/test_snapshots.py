import tempfile
import unittest
from pathlib import Path

from src.common.jsonl import write_jsonl
from src.common.snapshots import reserve_snapshot_dir
from src.gsm8k.data import download


class SnapshotTests(unittest.TestCase):
    def test_dataset_refresh_writers_preserve_existing_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "search.jsonl"
            output.write_text("historical snapshot\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                download.save("search.jsonl", [{"question": "new"}], root)
            self.assertEqual(output.read_text(encoding="utf-8"), "historical snapshot\n")
            with self.assertRaises(FileExistsError):
                write_jsonl(output, [{"question": "new"}], exclusive=True)
            with self.assertRaises(FileExistsError):
                reserve_snapshot_dir(root, "dataset", root)
            reserved = reserve_snapshot_dir(root / "new_parent", "mmlu")
            self.assertTrue(reserved.is_dir())
            self.assertEqual(output.read_text(encoding="utf-8"), "historical snapshot\n")

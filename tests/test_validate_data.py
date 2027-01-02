import contextlib
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import paths, validate_data


def make_rows(prefix, count=30):
    return [
        {"question": f"{prefix} question {index}?", "answer": f"Work it out.\n#### {index}"}
        for index in range(count)
    ]


class ValidateDataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)
        self.search = make_rows("Search")
        self.heldout = make_rows("Held-out")

    def write_datasets(self):
        for name, rows in (("search", self.search), ("heldout", self.heldout)):
            (self.data_dir / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

    def run_validate(self):
        self.write_datasets()
        output = io.StringIO()
        with patch.object(validate_data, "DATA_DIR", self.data_dir):
            with contextlib.redirect_stdout(output):
                result = validate_data.validate()
        return result, output.getvalue()

    def run_as_script(self):
        self.write_datasets()
        with patch.object(paths, "DATA_DIR", self.data_dir):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    runpy.run_path(validate_data.__file__, run_name="__main__")
        return raised.exception.code

    def assert_invalid(self):
        result, output = self.run_validate()
        self.assertFalse(result)
        self.assertIn("STATUS: DATASET NEEDS CORRECTION", output)

    def test_valid_datasets_pass(self):
        result, output = self.run_validate()
        self.assertTrue(result)
        self.assertIn("STATUS: DATASET VALID", output)

    def test_duplicate_search_questions_fail(self):
        self.search = [self.search[0]] * 30
        self.assert_invalid()

    def test_duplicate_heldout_question_fails_ignoring_case_and_spaces(self):
        self.heldout[1]["question"] = f"  {self.heldout[0]['question'].upper()} "
        self.assert_invalid()

    def test_unreadable_answer_fails_in_either_dataset(self):
        for rows in (self.search, self.heldout):
            original = rows[0]["answer"]
            rows[0]["answer"] = "No number here"
            with self.subTest(question=rows[0]["question"]):
                self.assert_invalid()
            rows[0]["answer"] = original

    def test_overlap_and_wrong_count_still_fail(self):
        self.heldout[0] = dict(self.search[0])
        self.assert_invalid()
        self.heldout = make_rows("Held-out", count=29)
        self.assert_invalid()

    def test_script_exit_code_reports_validity(self):
        self.assertEqual(self.run_as_script(), 0)
        self.search[1] = dict(self.search[0])
        self.assertEqual(self.run_as_script(), 1)


if __name__ == "__main__":
    unittest.main()

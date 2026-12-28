import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.mmlu_pro.data.download import build_category_splits, build_splits, normalize_record, stable_source_id
from src.mmlu_pro.data.validate import validate, validate_category
from tests.conftest import PROJECT_ROOT, sample_rows, write_jsonl


class DataTests(unittest.TestCase):
    def test_normalize_record_creates_stable_source_identity(self):
        row = normalize_record(sample_rows(1)[0])
        self.assertEqual(row["task_type"], "multiple_choice")
        self.assertEqual(row["answer"], "B")
        self.assertEqual(row["source_id"], stable_source_id("math", row["question"]))

    def test_build_splits_is_reproducible_and_disjoint(self):
        rows = sample_rows()
        search_a, heldout_a = build_splits(rows, seed=17, split_size=100)
        search_b, heldout_b = build_splits(rows, seed=17, split_size=100)
        self.assertEqual([r["source_id"] for r in search_a], [r["source_id"] for r in search_b])
        self.assertEqual([r["source_id"] for r in heldout_a], [r["source_id"] for r in heldout_b])
        self.assertEqual(len(search_a), 100)
        self.assertEqual(len(heldout_a), 100)
        self.assertFalse({r["source_id"] for r in search_a} & {r["source_id"] for r in heldout_a})

    def test_split_builder_rejects_insufficient_math_rows(self):
        with self.assertRaises(ValueError):
            build_splits(sample_rows(10), split_size=100)

    def test_validator_checks_counts_schema_and_no_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            search, heldout = build_splits(sample_rows(), split_size=5)
            search_file = write_jsonl(root / "search.jsonl", search)
            heldout_file = write_jsonl(root / "heldout.jsonl", heldout)
            result = validate(search_file, heldout_file, expected_count=5)
            self.assertEqual(result["search_count"], 5)
            self.assertTrue(result["valid"])

            overlapping_file = write_jsonl(root / "heldout_overlap.jsonl", search)
            with self.assertRaises(ValueError):
                validate(search_file, overlapping_file, expected_count=5)

    def test_category_validator_checks_manifest_dataset_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits = build_category_splits(sample_rows(15), "math", seed=3, split_size=5)
            hashes = {}
            manifest = {"sha256": hashes}
            for name, rows in zip(("search", "validation", "final_test"), splits):
                path = write_jsonl(root / f"{name}.jsonl", rows)
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest[{"search": "search_ids", "validation": "validation_ids", "final_test": "final_test_ids"}[name]] = [row["source_id"] for row in rows]
            (root / "dataset_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertTrue(validate_category("math", root=root, expected_count=5)["valid"])
            search_file = root / "search.jsonl"
            search_file.write_text(
                search_file.read_text(encoding="utf-8").replace("What is", "Where is", 1),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "hash"):
                validate_category("math", root=root, expected_count=5)

    def test_physics_split_builder_and_validator_cover_all_three_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {
                    "question": f"What happens to a physics system {index}?",
                    "options": [f"Option {index}", f"Choice {index}", f"Answer {index}", f"Result {index}"],
                    "answer": "B",
                    "category": "physics",
                }
                for index in range(15)
            ]
            splits = build_category_splits(rows, "physics", seed=13, split_size=5)
            hashes = {}
            manifest = {"category": "physics", "seed": 13}
            id_fields = {
                "search": "search_ids",
                "validation": "validation_ids",
                "final_test": "final_test_ids",
            }
            for name, records in zip(("search", "validation", "final_test"), splits):
                path = write_jsonl(root / f"{name}.jsonl", records)
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest[id_fields[name]] = [row["source_id"] for row in records]
            manifest["sha256"] = hashes
            (root / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            result = validate_category("physics", root=root, expected_count=5)
            self.assertTrue(result["valid"])
            self.assertEqual(result["category"], "physics")
            self.assertEqual(result["search_count"], 5)
            self.assertEqual(result["validation_count"], 5)
            self.assertEqual(result["final_test_count"], 5)
            self.assertEqual(result["overlap_count"], 0)

    def test_dataset_revision_resolves_to_immutable_commit(self):
        from src.mmlu_pro.data.download import resolve_dataset_revision

        class FakeHfApi:
            def dataset_info(self, dataset_name, revision=None):
                self.asserted = (dataset_name, revision)
                return SimpleNamespace(sha="a" * 40)

        api = FakeHfApi()
        self.assertEqual(resolve_dataset_revision("main", api=api), "a" * 40)
        self.assertEqual(api.asserted, ("TIGER-Lab/MMLU-Pro", "main"))

    def test_checked_in_math_and_physics_snapshots_match_v2_manifests(self):
        project_root = PROJECT_ROOT
        for category in ("math", "physics"):
            with self.subTest(category=category):
                category_root = project_root / "data" / f"mmlu_pro_{category}"
                manifest_path = category_root / "dataset_manifest.v2.json"
                result = validate_category(
                    category,
                    root=category_root,
                    expected_count=100,
                    manifest_path=manifest_path,
                )
                self.assertTrue(result["valid"])
                self.assertEqual(result["search_count"], 100)
                self.assertEqual(result["validation_count"], 100)
                self.assertEqual(result["final_test_count"], 100)
                self.assertEqual(result["overlap_count"], 0)

    def test_existing_manifest_migrates_to_v2_without_modifying_datasets(self):
        from src.mmlu_pro.data.migrate_manifest import migrate_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits = build_category_splits(sample_rows(15), "math", seed=7, split_size=5)
            original_bytes = {}
            for name, rows in zip(("search", "validation", "final_test"), splits):
                path = write_jsonl(root / f"{name}.jsonl", rows)
                original_bytes[name] = path.read_bytes()
            old_manifest = root / "dataset_manifest.json"
            old_manifest.write_text(json.dumps({"category": "math", "seed": 7}), encoding="utf-8")
            migrated = migrate_manifest(root)
            self.assertEqual(migrated.name, "dataset_manifest.v2.json")
            self.assertTrue(validate_category("math", root=root, expected_count=5, manifest_path=migrated)["valid"])
            self.assertEqual(
                original_bytes,
                {name: (root / f"{name}.jsonl").read_bytes() for name in original_bytes},
            )
            with self.assertRaises(FileExistsError):
                migrate_manifest(root)

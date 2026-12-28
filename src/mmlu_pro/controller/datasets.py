"""Dataset paths, pre-run validation, and baseline evaluation of both splits."""

from pathlib import Path

from src.common.jsonl import read_jsonl_or_empty
from src.common.paths import DATA_DIR
from src.common.runner import evaluate
from src.mmlu_pro.controller.metrics import accuracy
from src.mmlu_pro.data.validate import validate_category

CATEGORIES = ("math", "physics")
SPLITS = ("search", "validation", "final_test")


def dataset_paths(category, root=None):
    data_dir = Path(root) if root else DATA_DIR / f"mmlu_pro_{category}"
    return {split: data_dir / f"{split}.jsonl" for split in SPLITS}


def experiment_dataset_paths(category, snapshot_root=None):
    if snapshot_root is None:
        return dataset_paths(category)
    return dataset_paths(category, Path(snapshot_root) / f"mmlu_pro_{category}")


def validate_experiment_datasets(snapshot_root=None):
    """Validate all three splits and their manifests before any model calls."""
    summaries = {}
    for category in CATEGORIES:
        category_root = (
            Path(snapshot_root) / f"mmlu_pro_{category}"
            if snapshot_root is not None
            else DATA_DIR / f"mmlu_pro_{category}"
        )
        v2_manifest = category_root / "dataset_manifest.v2.json"
        manifest_path = v2_manifest if v2_manifest.is_file() else None
        summaries[category] = validate_category(
            category,
            root=category_root,
            expected_count=100,
            manifest_path=manifest_path,
        )
    return summaries


def evaluate_splits(
    category, harness, run_dir, variant="baseline", delay=1.0,
    experiment_id=None, run_id=None, snapshot_root=None,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = experiment_dataset_paths(category, snapshot_root)
    reports = {}
    for split in ("search", "validation"):
        name = f"{category}_{variant}_{split}"
        result_path = run_dir / f"{name}.jsonl"
        evaluate(
            paths[split],
            name,
            harness,
            result_path,
            delay_seconds=delay,
            stop_on_api_error=True,
            max_retries=0,
            invalid_output=run_dir / f"{name}_invalid.jsonl",
            api_error_output=run_dir / f"{name}_api_errors.jsonl",
            experiment_id=experiment_id,
            run_id=run_id,
        )
        reports[split] = accuracy(
            read_jsonl_or_empty(result_path),
            expected_count=len(read_jsonl_or_empty(paths[split])),
        )
    return reports

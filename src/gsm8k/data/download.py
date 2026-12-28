
import json
import argparse
import random
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.jsonl import write_jsonl
from src.common.paths import DATA_DIR, GSM8K_DATA_DIR
from src.common.snapshots import reserve_snapshot_dir

URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
}


def download(url):

    print("Downloading GSM8K...")

    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read().decode("utf-8")

    return [json.loads(line) for line in data.splitlines() if line.strip()]


def save(filename, data, output_dir=None):
    base_dir = Path(output_dir) if output_dir else GSM8K_DATA_DIR
    path = Path(filename)
    if not path.is_absolute():
        path = base_dir / path
    write_jsonl(path, data, exclusive=True)
    print("Saved:", path)


def main():
    parser = argparse.ArgumentParser(description="Create an immutable GSM8K snapshot.")
    parser.add_argument("--output-dir", help="New, non-existing directory for this snapshot.")
    args = parser.parse_args()
    output_dir = reserve_snapshot_dir(
        DATA_DIR / "snapshots", "gsm8k", args.output_dir
    )
    train = download(URLS["train"])
    test = download(URLS["test"])

    print("Train examples:", len(train))
    print("Test examples:", len(test))

    rng = random.Random(42)
    save("search.jsonl", rng.sample(train, 30), output_dir)
    save("heldout.jsonl", rng.sample(test, 30), output_dir)
    print("\nGSM8K DATASET READY")


if __name__ == "__main__":
    main()

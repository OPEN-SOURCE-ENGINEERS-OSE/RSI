"""Shared JSON and JSONL file helpers.

Two readers exist on purpose. ``read_jsonl`` fails on a missing file, which is
right for datasets and saved results that must exist. ``read_jsonl_or_empty``
returns no rows, which the MMLU-Pro controller relies on when a result or memory
file has not been written yet. Choose one deliberately.
"""

import json
from pathlib import Path


def read_jsonl(path):
    """Return every row, skipping blank lines. Raise if the file is missing."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_jsonl_or_empty(path):
    """Like read_jsonl, but a missing file means "no rows yet"."""
    path = Path(path)
    return read_jsonl(path) if path.exists() else []


def write_jsonl(path, rows, exclusive=False):
    """Write one JSON object per line and return the path.

    ``exclusive=True`` refuses to replace an existing file. Use it for dataset
    snapshots, which must never be overwritten.
    """
    path = Path(path)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def read_json_or_empty(path):
    """Return the parsed JSON file, or {} when it does not exist."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

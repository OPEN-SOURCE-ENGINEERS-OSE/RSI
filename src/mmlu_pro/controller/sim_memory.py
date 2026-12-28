"""Structured experiment memory, scoped by experiment, category, and variant."""

import json
import re

from src.common.jsonl import read_jsonl_or_empty
from src.common.paths import LOG_DIR


def sim_memory_path(experiment_id):
    return LOG_DIR / "sim_memory" / f"{experiment_id}.jsonl"


def load_sim_memory(category, variant, experiment_id):
    if not experiment_id:
        return []
    path = sim_memory_path(experiment_id)
    records = read_jsonl_or_empty(path)
    return [
        row for row in records
        if row.get("experiment_id") == experiment_id
        and row.get("dataset") == category
        and row.get("variant") == variant
        and row.get("accepted") in (True, False)
    ]


def relevant_sim_memory(records, failures, limit=20):
    stop_words = {"the", "and", "for", "with", "from", "what", "which", "that", "this"}
    query = {
        token
        for failure in failures
        for token in re.findall(r"[a-z0-9]+", str(failure.get("question", "")).casefold())
        if len(token) >= 3 and token not in stop_words
    }
    if not query:
        return []
    ranked = []
    for index, record in enumerate(records):
        prior_problem = " ".join(str(value) for value in record.get("problem", []))
        prior_text = prior_problem + " " + str(record.get("edit", ""))
        prior_tokens = set(re.findall(r"[a-z0-9]+", prior_text.casefold()))
        score = len(query & prior_tokens)
        if score:
            ranked.append((score, index, record))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [record for _, _, record in ranked[:limit]]


def append_sim_memory(record, experiment_id):
    path = sim_memory_path(experiment_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if record.get("run_id") is not None and record.get("round") is not None:
        already_saved = any(
            existing.get("run_id") == record["run_id"]
            and existing.get("round") == record["round"]
            and existing.get("dataset") == record.get("dataset")
            and existing.get("variant") == record.get("variant")
            for existing in read_jsonl_or_empty(path)
        )
        if already_saved:
            return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

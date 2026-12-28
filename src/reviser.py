import os
import sys
from pathlib import Path
from src import model_config
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import HARNESS_DIR, LOG_DIR, ROOT_DIR, project_path

load_dotenv(ROOT_DIR / ".env")


def generate_candidate(
    active_harness_file=None,
    candidate_harness_file=None,
    log_dir=None,
):
    model = model_config.get_model_config()["model"]

    harness_path = project_path(
        HARNESS_DIR / "harness.txt" if active_harness_file is None else active_harness_file
    )
    candidate_path = project_path(
        HARNESS_DIR / "harness_candidate.txt"
        if candidate_harness_file is None
        else candidate_harness_file
    )
    log_dir_path = project_path(LOG_DIR if log_dir is None else log_dir)
    diagnoses_path = log_dir_path / "diagnosis.jsonl"

    harness = harness_path.read_text(encoding="utf-8")
    diagnoses = diagnoses_path.read_text(encoding="utf-8")
    client = model_config.get_client()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
You are a harness improvement agent.

Study the current harness and failure diagnoses.

Propose exactly ONE small, general instruction
that addresses the observed failure patterns.

Do not rewrite the entire harness.
Do not include explanations or multiple suggestions.
Return only the new instruction.
"""
            },
            {
                "role": "user",
                "content": f"""
CURRENT HARNESS:
{harness}

FAILURE DIAGNOSES:
{diagnoses}
"""
            },
        ],
    )

    new_instruction = (response.choices[0].message.content or "").strip()
    if not new_instruction:
        raise ValueError("Revision model returned an empty instruction.")
    if new_instruction in harness:
        raise ValueError("Revision duplicates an existing harness instruction.")

    candidate = harness.rstrip() + "\n\n" + new_instruction + "\n"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text(candidate, encoding="utf-8")
    print("\n===== PROPOSED INSTRUCTION =====")
    print(new_instruction)
    print(f"\nCandidate saved as {candidate_path}")
    return candidate_path


if __name__ == "__main__":
    generate_candidate()
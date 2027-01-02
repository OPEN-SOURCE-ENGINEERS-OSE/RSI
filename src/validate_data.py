
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR
from src.runner import extract_answer

def load_dataset(filename):

    path = Path(filename)
    if not path.is_absolute():
        path = DATA_DIR / path

    if not path.exists():
        raise FileNotFoundError(filename)

    questions = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as error:
                print("Invalid JSON at line:", line_number)
                raise error

            if "question" not in item or "answer" not in item:
                raise ValueError(
                    f"Missing fields at line {line_number}"
                )

            questions.append(item)

    return questions


def count_unreadable_answers(questions):
    return sum(extract_answer(item["answer"]) is None for item in questions)


def validate():

    search = load_dataset(DATA_DIR / "search.jsonl")
    heldout = load_dataset(DATA_DIR / "heldout.jsonl")

    print("\n===== DATASET VALIDATION =====")

    print("Search questions:", len(search))
    print("Held-out questions:", len(heldout))

    search_set = {
        item["question"].strip().lower()
        for item in search
    }

    heldout_set = {
        item["question"].strip().lower()
        for item in heldout
    }

    overlap = search_set.intersection(heldout_set)
    search_duplicates = len(search) - len(search_set)
    heldout_duplicates = len(heldout) - len(heldout_set)
    search_unreadable = count_unreadable_answers(search)
    heldout_unreadable = count_unreadable_answers(heldout)

    print("Search duplicates:", search_duplicates)
    print("Held-out duplicates:", heldout_duplicates)
    print("Overlapping questions:", len(overlap))
    print("Search unreadable answers:", search_unreadable)
    print("Held-out unreadable answers:", heldout_unreadable)

    is_valid = (
        len(search) == 30
        and len(heldout) == 30
        and not overlap
        and search_duplicates == 0
        and heldout_duplicates == 0
        and search_unreadable == 0
        and heldout_unreadable == 0
    )

    if is_valid:
        print("\nSTATUS: DATASET VALID")
    else:
        print("\nSTATUS: DATASET NEEDS CORRECTION")

    return is_valid


if __name__ == "__main__":
    sys.exit(0 if validate() else 1)

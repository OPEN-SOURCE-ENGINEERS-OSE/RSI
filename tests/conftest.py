"""Shared fixtures and builders for the offline test suite.

Patch a name in the module that *uses* it. ``variant.evaluate`` and
``datasets.evaluate`` are separate references to the same function, so a test
that runs a whole variant has to patch both.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_live_model_calls(monkeypatch):
    """Fail any test that reaches the network because a mock is missing.

    ``runner.evaluate`` records exceptions as API errors, so raising here is not
    enough. The attempt is remembered and checked after the test.
    """
    attempts = []

    def blocked(request, *args, **kwargs):
        attempts.append(getattr(request, "full_url", request))
        raise RuntimeError("Offline tests must not open network connections.")

    monkeypatch.setattr("urllib.request.urlopen", blocked)
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "offline-test")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "offline-test")
    monkeypatch.delenv("RSI_RESUME_EXPERIMENT_ID", raising=False)
    monkeypatch.delenv("RSI_ACCEPTANCE_THRESHOLD", raising=False)
    yield
    assert not attempts, f"Unmocked model call attempted: {attempts[0]}"


@pytest.fixture
def data_dir(tmp_path):
    path = tmp_path / "data"
    path.mkdir()
    return path


@pytest.fixture
def log_dir(tmp_path):
    path = tmp_path / "logs"
    path.mkdir()
    return path


@pytest.fixture
def harness_dir(tmp_path):
    path = tmp_path / "harness"
    path.mkdir()
    (path / "harness.txt").write_text("base harness\n", encoding="utf-8")
    return path


@pytest.fixture
def mock_model_client(monkeypatch):
    """Replace the shared model client. Set ``.reply``; read ``.requests``."""
    from src.common import model_client

    fake = SimpleNamespace(reply="#### 1", requests=[])

    def create(**kwargs):
        fake.requests.append(kwargs)
        message = SimpleNamespace(content=fake.reply)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])

    fake.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    monkeypatch.setattr(model_client, "get_client", lambda *args, **kwargs: fake)
    monkeypatch.setattr(
        model_client, "get_model_config",
        lambda *args, **kwargs: {"provider": "cloudflare", "model": "mock-model"},
    )
    return fake


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def result_rows(total, correct_count):
    return [
        {
            "question_id": index,
            "expected": 1,
            "predicted": 1 if index <= correct_count else 0,
            "correct": index <= correct_count,
            "error": None,
        }
        for index in range(1, total + 1)
    ]


def experiment_inputs(root):
    screen = write_jsonl(root / "screen.jsonl", [{"question": f"s{index}"} for index in range(7)])
    search = write_jsonl(root / "search.jsonl", [{"question": f"q{index}"} for index in range(30)])
    heldout = write_jsonl(root / "heldout.jsonl", [{"question": f"h{index}"} for index in range(30)])
    baseline_search = write_jsonl(root / "baseline_search.jsonl", result_rows(30, 28))
    baseline_heldout = write_jsonl(root / "baseline_heldout.jsonl", result_rows(30, 22))
    active = root / "harness.txt"
    candidate = root / "harness_candidate.txt"
    active.write_text("active", encoding="utf-8")
    candidate.write_text("candidate", encoding="utf-8")
    return {
        "screening_file": screen,
        "search_file": search,
        "heldout_file": heldout,
        "baseline_search_file": baseline_search,
        "baseline_heldout_file": baseline_heldout,
        "active_harness_file": active,
        "candidate_harness_file": candidate,
        "log_dir": root / "logs",
    }


def sample_rows(count=220):
    return [
        {
            "question": f"What is {index} + 1?",
            "options": [str(index), str(index + 1), str(index + 2), str(index + 3)],
            "answer": "B",
            "category": "math",
        }
        for index in range(count)
    ]

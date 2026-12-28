import pytest

from src.common.jsonl import (
    read_json_or_empty,
    read_jsonl,
    read_jsonl_or_empty,
    write_json,
    write_jsonl,
)


def test_round_trip_keeps_unicode_readable_and_skips_blank_lines(tmp_path):
    path = write_jsonl(tmp_path / "new" / "rows.jsonl", [{"q": "é"}, {"q": "2"}])
    assert path.read_text(encoding="utf-8") == '{"q": "é"}\n{"q": "2"}\n'
    path.write_text('{"q": 1}\n\n{"q": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"q": 1}, {"q": 2}]


def test_missing_file_is_an_error_only_for_the_strict_reader(tmp_path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(FileNotFoundError):
        read_jsonl(missing)
    assert read_jsonl_or_empty(missing) == []
    assert read_json_or_empty(missing) == {}


def test_exclusive_write_never_replaces_a_file(tmp_path):
    path = write_jsonl(tmp_path / "snapshot.jsonl", [{"v": 1}], exclusive=True)
    with pytest.raises(FileExistsError):
        write_jsonl(path, [{"v": 2}], exclusive=True)
    assert read_jsonl(path) == [{"v": 1}]


def test_failed_serialization_leaves_the_existing_file_intact(tmp_path):
    path = write_jsonl(tmp_path / "results.jsonl", [{"v": 1}])
    with pytest.raises(TypeError):
        write_jsonl(path, [{"v": 2}, {"v": object()}])
    assert read_jsonl(path) == [{"v": 1}]


def test_json_round_trip(tmp_path):
    write_json(tmp_path / "state" / "state.json", {"status": "é"})
    assert read_json_or_empty(tmp_path / "state" / "state.json") == {"status": "é"}

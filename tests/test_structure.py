"""Guards for the package layout described in docs/repository_structure.md."""

import ast
import importlib
import json
from graphlib import TopologicalSorter

import pytest

from src.common import paths
from src.common.jsonl import read_jsonl
from tests.conftest import PROJECT_ROOT

SRC = PROJECT_ROOT / "src"
MODULES = {
    ".".join(path.relative_to(PROJECT_ROOT).with_suffix("").parts): path
    for path in SRC.rglob("*.py")
    if path.name != "__init__.py"
}


def project_imports(path):
    """Every src module a file imports, including imports inside functions."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found & MODULES.keys()


GRAPH = {name: project_imports(path) for name, path in MODULES.items()}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_every_module_imports(name):
    importlib.import_module(name)


def test_imports_have_no_cycles():
    TopologicalSorter(GRAPH).prepare()


def test_tracks_do_not_import_each_other():
    crossings = {
        (name, target)
        for name, targets in GRAPH.items()
        for target in targets
        if (name.startswith("src.common.") and not target.startswith("src.common."))
        or (name.startswith("src.gsm8k.") and target.startswith("src.mmlu_pro."))
        or (name.startswith("src.mmlu_pro.") and target.startswith("src.gsm8k."))
    }
    # The legacy MMLU-Pro loop has always reused the GSM8K staged gates.
    assert crossings == {("src.mmlu_pro.legacy_loop", "src.gsm8k.loop.experiment_loop")}


def test_only_the_orchestrators_reach_the_final_test():
    controller = "src.mmlu_pro.controller"
    users = {name for name, targets in GRAPH.items() if f"{controller}.final_test" in targets}
    assert users == {f"{controller}.demo", f"{controller}.full_run"}


def test_paths_still_point_at_the_repository_root():
    assert paths.ROOT_DIR == PROJECT_ROOT
    assert paths.GSM8K_DATA_DIR == PROJECT_ROOT / "data" / "gsm8k"
    assert paths.GSM8K_LOG_DIR == PROJECT_ROOT / "logs" / "gsm8k"
    assert (paths.HARNESS_DIR / "harness.txt").is_file()


def test_historical_records_remain_readable():
    records = [*paths.LOG_DIR.rglob("*.jsonl"), *paths.LOG_DIR.rglob("*.json")]
    assert records
    for path in records:
        if path.suffix == ".jsonl":
            read_jsonl(path)
        else:
            json.loads(path.read_text(encoding="utf-8"))

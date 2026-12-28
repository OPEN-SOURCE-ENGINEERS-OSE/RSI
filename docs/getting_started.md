# Getting started

By the end of this page you will have run the tests, checked the datasets, and looked at one real question. Everything here is offline and free.

## 1. Install

Follow the [Quick start](../README.md#quick-start), then return here. Run every command from the repository root with the virtual environment active. Your prompt should start with `(.venv)`.

## 2. Run the tests

```bash
python -m pytest -q
```

The last line should report that all tests passed. The tests use a fake model. If one tries to reach the network, it is blocked and the test fails.

## 3. Check the datasets

```bash
python -m src.gsm8k.data.validate
python -m src.mmlu_pro.data.validate --math-manifest data/mmlu_pro_math/dataset_manifest.v2.json --physics-manifest data/mmlu_pro_physics/dataset_manifest.v2.json
```

The first command ends with `STATUS: DATASET VALID`. The second prints `"valid": true` for Math and for Physics. The two manifest options are needed because the original manifests have no hashes.

## 4. Look at one question

```bash
python -c "from src.common.jsonl import read_jsonl; from src.common.runner import format_multiple_choice_question as show; q = read_jsonl('data/mmlu_pro_math/search.jsonl')[0]; print(show(q['question'], q['options'])); print('Expected:', q['answer'])"
```

This prints the question as the model sees it, followed by the correct letter. Now open [`harness/harness.txt`](../harness/harness.txt). Those instructions are sent with every question, and they are what the experiment tries to improve.

## Setup problems

### Dataset hash does not match its manifest

```text
ValueError: math search dataset hash does not match its manifest.
```

On Windows, Git may change line endings from `LF` to `CRLF` when it writes files. The questions read the same, but the bytes differ, so the hash differs. Do not edit the hash in the manifest. That check is what shows the data has not changed.

The simplest fix is a fresh clone with the setting from the [Quick start](../README.md#quick-start). To repair an existing clone, first check for your own changes:

```powershell
git status --short
```

If that prints nothing, run these lines. If it lists files, commit or copy them elsewhere first, because the last line discards uncommitted changes.

```powershell
git config core.autocrlf false
git rm -r -q --cached .
git reset --hard
python -m pytest -q
```

### Activate.ps1 cannot be loaded

PowerShell may block scripts. Allow them for the current window only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### No module named src

You are not in the repository root. Change to the folder that contains `README.md`, and run modules with `python -m`, not by file path.

### No module named src.mmlu_pro_experiment, or another old name

The modules moved. Find the new name in [Repository structure](repository_structure.md#where-did-my-module-go).

## Next

- To understand the experiment rules, read [Methodology](methodology.md).
- To follow the code, read [Architecture](architecture.md).
- To run a live experiment, read [Running experiments](running_experiments.md).

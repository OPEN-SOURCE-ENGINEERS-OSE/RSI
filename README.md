# Recursive Self-Improvement (RSI) Harness

[![Offline tests](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/maheka42/Recursive-Self-Improvement/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Can an LLM get better at a task by improving the instructions around it, while the model itself never changes?

This research prototype tests that question. It asks a frozen model to answer questions, shows it the ones it got wrong, and lets it propose one new instruction. The instruction is kept only if a separate set of questions shows that it helps.

> **Status: no improvement has been demonstrated yet.** The code and offline tests work, but no MMLU-Pro experiment has finished and no edit has ever been accepted. See [RESULTS.md](RESULTS.md). Read the [known issues](docs/limitations.md#known-issues) before you spend API quota.

## How it works

The *harness* is everything around the model that we control. Today that is a text file of instructions, [`harness/harness.txt`](harness/harness.txt). The model's weights stay fixed.

```mermaid
flowchart TB
    H[Current harness] --> S[Answer the search questions]
    S --> E[Model sees its mistakes and<br/>proposes one instruction]
    E --> V[Answer the validation questions<br/>with the new instruction]
    V --> D{Fixed minus broke<br/>is at least 6?}
    D -->|yes: keep the edit| H
    D -->|no: discard it| H
    D -.->|SIM only| M[(Memory of<br/>earlier edits)]
    M -.-> E
    H ==>|after the last round| T[Final test]
```

The experiment runs this loop twice from the same starting harness. **SIM** can see a record of its earlier edits. **No-SIM** cannot. Comparing them asks whether that memory helps. New to these ideas? Start with [Concepts](docs/concepts.md).

## Quick start

You need Git and Python 3.10 or newer. These steps are offline: no account, API key, or quota.

**Windows PowerShell**

```powershell
git clone https://github.com/maheka42/Recursive-Self-Improvement.git
cd RSI_Harness_with_a_frozon_model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

**macOS or Linux**

```bash
git clone https://github.com/maheka42/Recursive-Self-Improvement.git
cd RSI_Harness_with_a_frozon_model
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

Every test should pass. On Windows, `core.autocrlf=false` matters: without it, Git changes the dataset files' line endings and [one test fails](docs/getting_started.md#dataset-hash-does-not-match-its-manifest).

Next, follow [Getting started](docs/getting_started.md) to check the datasets and look at a real question.

## Running an experiment

Experiments call a live model on Cloudflare Workers AI and use your quota. A demo makes about 244 requests, and a full run makes about 3,612. Read [Running experiments](docs/running_experiments.md) first. It covers credentials, cost, resuming, and which commands overwrite files.

## Documentation

| I want to | Read |
| --- | --- |
| Understand the ideas and vocabulary | [Concepts](docs/concepts.md) |
| Set up and take a first look | [Getting started](docs/getting_started.md) |
| Know the rules of a fair experiment | [Methodology](docs/methodology.md) |
| See how a run moves through the code | [Architecture](docs/architecture.md) |
| Find a module or an old file | [Repository structure](docs/repository_structure.md) |
| Run or resume an experiment | [Running experiments](docs/running_experiments.md) |
| Know where the questions came from | [Datasets](docs/datasets.md) |
| See what has been shown so far | [Results](RESULTS.md) |
| Know what is broken or uncertain | [Known issues and limitations](docs/limitations.md) |

## Repository layout

```text
src/common/     model client, question runner, shared helpers
src/mmlu_pro/   current track: MMLU-Pro Math and Physics, SIM versus no-SIM
src/gsm8k/      historical track: GSM8K word problems
harness/        the instructions being improved
data/           fixed question sets and their manifests
logs/           saved results from past runs
experiments/    one isolated GSM8K example
tests/          offline tests, laid out like src/
docs/           the guides listed above
```

The two tracks share tools but never share data or results.

## Contributing

Contributions are welcome. Start with **[CONTRIBUTING.md](CONTRIBUTING.md)** for setup, coding and testing expectations, research constraints, and the pull-request process.

Useful links:
- [Open issues](https://github.com/maheka42/Recursive-Self-Improvement/issues)
- [Good first issues and help wanted](https://github.com/maheka42/Recursive-Self-Improvement/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
- [GitHub Actions / CI](https://github.com/maheka42/Recursive-Self-Improvement/actions)
- [MIT License](LICENSE)

## Research guardrails

- Keep model weights frozen. No fine-tuning or weight updates.
- Keep tests offline and deterministic; mock provider/model calls.
- Do not leak final-test data into prompts, optimizer inputs, SIM memory, candidate selection, or acceptance decisions.
- Do not treat API errors, invalid outputs, incomplete demos, cached replays, or mock tests as benchmark scores.
- Preserve experiment artifacts and dataset snapshots; do not overwrite prior runs.
- Report limitations and incomplete coverage plainly.

## License

This project is licensed under the [MIT License](LICENSE).
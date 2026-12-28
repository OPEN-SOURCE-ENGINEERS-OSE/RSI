# Architecture

This page follows a run through the code. For where each file lives, read [Repository structure](repository_structure.md). For why the rules exist, read [Methodology](methodology.md).

## Overview

```mermaid
flowchart TB
    subgraph common[src/common]
        MC[model_client.py] --> RU[runner.py]
    end
    subgraph gsm[src/gsm8k]
        GL[loop/]
    end
    subgraph mmlu[src/mmlu_pro]
        CT[controller/]
    end
    CF[(Cloudflare<br/>Workers AI)] <--> MC
    RU --> GL
    RU --> CT
    MC -->|edit requests| CT
    MC -->|diagnosis and<br/>edit requests| GL
    GL --> LG[(logs/gsm8k)]
    CT --> LM[(logs/mmlu_pro_*_runs<br/>logs/sim_memory)]
```

Arrows show where results flow. Both tracks use the same model client and question runner, then make their own decisions and keep their own logs.

## Asking one question

`evaluate` in `src/common/runner.py` is the core of both tracks. For each question it:

1. Builds the prompt. The harness is the system message and the question is the user message. Multiple-choice questions also get their options and a request for one letter.
2. Calls the model through `model_client.py`, with temperature 0 and at most 2,048 output tokens.
3. Reads the answer: a number for GSM8K, or a letter from A to J for MMLU-Pro.
4. Saves one JSON row, then moves on.

Each row records one of four outcomes, so errors are never counted as wrong answers:

| `error_type` | Meaning | Counts as an answer |
| --- | --- | :---: |
| `null` | A readable answer, right or wrong | Yes |
| `invalid_response` | The model replied, but no answer could be read | No |
| `incomplete_response` | The reply was cut off by the length limit | No |
| `api_error` | The request failed | No |

If the output file already exists, `evaluate` keeps its valid answers and asks only the remaining questions. That is how runs resume.

## A full MMLU-Pro run

The entry point is `src/mmlu_pro/controller/full_run.py`.

```text
full_run.py    check dataset hashes, record the configuration
    │
    │          for Math, then Physics:
datasets.py      evaluate the starting harness on search and validation
    │
variant.py       for sim, then no_sim, three rounds each:
    │              1. evaluate the active harness on search
    │              2. collect the wrong answers
    │              3. sim only: load related edits    ◄── sim_memory.py
    │              4. ask the model for one new instruction
    │              5. evaluate the candidate on validation
    │              6. accept or reject               ◄── metrics.py
    │              7. sim only: record the outcome   ──► sim_memory.py
    │
    │          every Math and Physics decision is now finished
    │
final_test.py  evaluate the baseline and selected harness on the final test
```

Details worth knowing:

- **The same model plays both roles.** It answers the questions and proposes the edits.
- **Edits only add text.** A candidate is the active harness plus one instruction. Existing lines are never rewritten. If the model repeats an instruction already in the harness, a fixed "recheck your answer" instruction is used instead.
- **At most 30 failures** are shown when asking for an edit.
- **Memory lookup is by shared words.** SIM ranks earlier edits by how many words they have in common with the current failures, and shows up to 20.
- **Your harness file is safe.** The controller works on copies inside the run folder. It never changes `harness/harness.txt`, even when an edit is accepted.

`demo.py` runs a smaller version: 10 questions per split and one round.

## What a run saves

A full run writes to `logs/mmlu_pro_full_runs/<experiment_id>/`, which Git ignores.

```text
experiment_state.json             progress, used to resume
experiment_report.json            the final report, written only on completion
math/                             physics/ has the same layout
  baseline/                       starting harness and its answers
  sim/                            no_sim/ has the same layout
    starting_harness.txt
    harness.txt                   the selected harness
    versions/                     every candidate, named accepted or rejected
    variant_state.json            progress within this variant
    *_search.jsonl, *_validation.jsonl, *_final_test.jsonl
```

SIM memory is stored separately in `logs/sim_memory/<experiment_id>.jsonl`.

The report records the provider, model, threshold, starting harness hash, and the count and hash of each dataset split. It also records the manifest hash and the dataset's source revision when known. It does **not** record the Git commit of the code, so note that yourself.

## How a run resumes

Resuming is refused if any of these changed: provider, model, threshold, starting harness, dataset folder, dataset files, or manifests. Otherwise half of a comparison could run under different conditions. Finished rounds and valid answers are kept.

## The GSM8K track

`src/gsm8k/loop/experiment_loop.py` runs up to three rounds of screening, search, and held-out gates. After a rejected round it calls three modules in order:

```text
failure_logger.py  ──►  diagnosis_agent.py  ──►  reviser.py
collect failures        ask the model why        ask for one instruction
```

Unlike the MMLU-Pro controller, this track works directly on `harness/`. A new candidate replaces `harness_candidate.txt`, and an accepted one replaces `harness.txt`.

`clean_replay.py` runs the same gates on saved answers without calling a model. `scripts/` holds one-off repairs of past runs.

## Tests and CI

Tests replace the model with a fake one, and `tests/conftest.py` blocks any real request. GitHub Actions runs them on Python 3.10, 3.11, and 3.12. They check the code, not how well the model performs.

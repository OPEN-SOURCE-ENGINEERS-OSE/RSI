# Known issues and limitations

This page has two parts: bugs that should be fixed, and limits on what any result can mean.

## Known issues

| Issue | Effect | Before a real MMLU-Pro run |
| --- | --- | --- |
| [1. Harmful edits can be accepted](#1-a-harmful-edit-can-be-accepted-after-a-good-one) | Wrong decisions | **Fix first** |
| [2. Legacy loop overwrites GSM8K logs](#2-the-legacy-mmlu-pro-loop-overwrites-gsm8k-history) | Lost history | Do not run that loop |
| [3. Edit prompt lacks the model's reasoning](#3-the-edit-prompt-never-shows-the-models-reasoning) | Weaker edits | **Fix first** |
| [4. GSM8K cannot accept an edit](#4-the-gsm8k-loop-cannot-accept-an-edit-with-default-settings) | Always rejects | Not affected |
| [5. One unreadable answer stops the run](#5-one-unreadable-answer-stops-the-run) | Runs may not finish | Plan for it |
| [6. Smaller problems](#6-smaller-problems) | Inconvenience | Not affected |

Fixes to 1, 3, 4, and 5 change how experiments behave. Make each one separately, with its own tests.

### 1. A harmful edit can be accepted after a good one

`run_variant` in `src/mmlu_pro/controller/variant.py` compares every candidate with the **original baseline**, not with the harness it would replace. Once one good edit is accepted, a later edit can undo part of the gain and still pass.

In a run with a fake model, a variant scored 47 at baseline and 75 after round 1. Round 2 scored 69 and was accepted, because 69 is 22 above the baseline. It is also 6 below the harness it replaced.

### 2. The legacy MMLU-Pro loop overwrites GSM8K history

After a rejected round that is not the last, `src/mmlu_pro/legacy_loop.py` replaces `logs/gsm8k/failures.jsonl` and `logs/gsm8k/diagnosis.jsonl` with MMLU-Pro content. It can also replace the files in `harness/`. Do not run `legacy_loop experiment`. Use the controller instead.

### 3. The edit prompt never shows the model's reasoning

When the controller asks for an edit, it is meant to include the model's full response to each failed question. `generate_edit` reads a field called `response`, but the runner saves the text as `predicted_text`. The response is therefore always empty.

The model sees the question, the correct letter, and the letter it chose, but not how it went wrong. This affects SIM and no-SIM equally.

### 4. The GSM8K loop cannot accept an edit with default settings

The held-out gate needs `fixed - broke` of at least 6. The saved baseline already has 29 of 30 correct, so the largest possible value is 1. On the clean subset, the search gate asks for more than 28 correct out of 28, which is also impossible.

Earlier rejections in this track are still real records, but a new run could not accept anything.

### 5. One unreadable answer stops the run

The controller needs a valid answer to every question. If the model never gives a readable letter for one question, the run stops there. Resuming asks the same question again with the same settings, so it may fail again.

### 6. Smaller problems

- **The default manifests fail validation.** `dataset_manifest.json` has no hashes, so the validation command needs the `.v2.json` files. The full experiment picks them automatically.
- **Line endings break hashes on Windows.** See the [fix](getting_started.md#dataset-hash-does-not-match-its-manifest).
- **The demo leaves files in `logs/`.** Files named `demo_*_api_errors.jsonl` and `demo_*_invalid_responses.jsonl` land outside the ignored run folder. Do not commit them.
- **`RSI_DISABLE_LIVE_API` does nothing.** The CI workflow sets it, but no code reads it. Tests are kept offline by `tests/conftest.py`.
- **The Git commit is not recorded** in the experiment report.

## Limits on what results can mean

### Size and statistics

- Each split has 100 questions per subject. That is a small sample, not the full benchmark.
- The project has no significance test. Small differences may be chance.
- Each full run gives one SIM result and one no-SIM result per subject. One comparison is not enough to say which is better.
- Validation is reused in every round, so edits can become tuned to it. SIM also sees total validation counts.

### Data

- The exact upstream version of the included MMLU-Pro files is unknown. See [Datasets](datasets.md#provenance-of-the-included-files).
- The GSM8K sets are small and include three flawed questions.

### Model and provider

- The provider can change a model or its limits. Temperature 0 does not guarantee identical answers every time.
- The starting harness was written for GSM8K. It asks for a *number* on the last line, while MMLU-Pro needs a *letter*. The runner adds a multiple-choice instruction, but the two conflict. An edit could gain points just by resolving that.

### Scope

- Only the instruction text is improved today. Tools and workflow belong to the research idea, but the code does not change them.
- Offline tests check the code, not the model or the provider.
- This is research software, not a production system.

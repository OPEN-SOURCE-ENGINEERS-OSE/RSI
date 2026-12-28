# Repository structure

This page is the map of the code: what each module does, the rules between modules, and where old modules went. To follow a run from start to finish, read [Architecture](architecture.md).

## The idea in one minute

The repository holds two separate experiments that share some tools.

- **GSM8K** is the historical track. Answers are numbers.
- **MMLU-Pro** is the current track. Answers are letters from A to J, and it compares SIM with no-SIM.

Think of a research building. `common/` is the shared equipment room. `gsm8k/` and `mmlu_pro/` are two labs. Both labs borrow equipment, but they keep separate notebooks.

```text
                 src/common/
        (model, runner, config, files)
              ▲              ▲
              │ imports      │ imports
        src/gsm8k/      src/mmlu_pro/
              │              │
              ▼ writes       ▼ writes
        logs/gsm8k/     logs/mmlu_pro_*, logs/sim_memory/
```

## What each folder does

### `src/common/`: used by both tracks

| Module | Responsibility |
|---|---|
| `paths.py` | Where data, logs, and harness files live |
| `model_client.py` | Calls the frozen model on Cloudflare, with timeouts and retries |
| `runner.py` | Sends each question with the harness, parses the answer, saves one row per question |
| `config.py` | Reads the acceptance threshold (`RSI_ACCEPTANCE_THRESHOLD`, default 6) |
| `jsonl.py` | Reads and writes JSONL and JSON files |
| `snapshots.py` | Reserves new dataset folders and computes SHA-256 hashes |

### `src/gsm8k/`: the historical track

| Folder | Responsibility |
|---|---|
| `data/` | Download, validate, and clean the GSM8K questions |
| `loop/` | Screen, search, and held-out gates, plus failure logging, diagnosis, and revision |
| `scripts/` | One-off repairs of past runs, kept so old results can be explained |

### `src/mmlu_pro/`: the current track

| Module | Responsibility |
|---|---|
| `data/` | Download, validate, and migrate dataset manifests |
| `controller/` | The SIM versus no-SIM experiment |
| `legacy_loop.py` | The earlier Math-only loop, which reuses the GSM8K gates |

Each controller module has one job:

| Module | The question it answers |
|---|---|
| `datasets.py` | Which questions do we use, and are they intact? |
| `metrics.py` | How many were right, and was every question answered? |
| `sim_memory.py` | What did earlier edits in this experiment teach us? |
| `variant.py` | Does this edit get accepted or rejected? |
| `final_test.py` | How do the baseline and the selected harness compare at the very end? |
| `demo.py` | Does the pipeline work on 10 questions per split? |
| `full_run.py` | In what order does everything run, and how does it resume? |

### Other folders

| Folder | Contents |
|---|---|
| `harness/` | `harness.txt` is the active harness, `harness_candidate.txt` is the last GSM8K candidate, and `harness_original_backup.txt` is the original |
| `data/` | Question sets and manifests. See [Datasets](datasets.md) |
| `logs/` | Saved results. See [logs/README.md](../logs/README.md) |
| `experiments/` | The single-question GSM8K Q16 example |
| `tests/` | Offline tests, in the same three areas as `src/` |

## Rules that keep the structure healthy

`tests/test_structure.py` enforces the first four rules.

1. **`common/` never imports a track.** Otherwise a change to one experiment could alter the other.
2. **The tracks do not import each other.** There is one known exception: `legacy_loop.py` uses the GSM8K gates, as it always has.
3. **No circular imports.** If A needs B and B needs A, neither can be understood or loaded alone.
4. **Only `demo.py` and `full_run.py` import `final_test.py`.** Final-test questions must never influence an edit, so code that proposes or accepts edits cannot reach that evaluation.
5. **Pick the JSONL reader on purpose.** `read_jsonl` fails when a file is missing. `read_jsonl_or_empty` returns no rows. Use the strict one for datasets, where a missing file is a mistake. The controller uses the lenient one because result and memory files may not exist yet.
6. **Use `exclusive=True` when writing a dataset snapshot.** It refuses to replace an existing file.

## Writing tests

**Patch a name where it is used.** `variant.py` and `datasets.py` each import `evaluate`, so each holds its own reference. A test that runs a whole variant must replace both:

```python
with (
    patch.object(datasets, "evaluate", side_effect=mock_evaluate),
    patch.object(variant, "evaluate", side_effect=mock_evaluate),
):
    variant.run_variant(...)
```

If you forget one, `tests/conftest.py` blocks the network call and fails the test, so a missing mock cannot spend quota.

## Design decisions and trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Group by experiment first, then by job | You can read one track without the other | Similar names appear twice, such as `data/validate.py` |
| No forwarding files at the old paths | One clear location for each module | Old commands and imports must be updated |
| Two JSONL readers instead of one | Keeps the strict and lenient behaviour the old code had | You must choose the right one |
| Controller split by job | Smaller files, and a visible final-test boundary | Tests may need to patch more than one module |
| `legacy_loop.py` still imports GSM8K gates | Behaviour is unchanged | One exception to track isolation |

## Where did my module go?

| Old module | New module |
|---|---|
| `src/paths.py` | `src/common/paths.py` |
| `src/model_config.py` | `src/common/model_client.py` |
| `src/runner.py` | `src/common/runner.py` |
| `src/experiment_config.py` | `src/common/config.py` |
| `src/dataset_snapshots.py` | `src/common/snapshots.py` |
| repeated `read_jsonl` / `write_jsonl` | `src/common/jsonl.py` |
| `src/download_dataset.py` | `src/gsm8k/data/download.py` |
| `src/validate_data.py` | `src/gsm8k/data/validate.py` |
| `src/clean_dataset.py` | `src/gsm8k/data/clean.py` |
| `src/experiment_loop.py` | `src/gsm8k/loop/experiment_loop.py` |
| `src/evaluate_candidate.py` | `src/gsm8k/loop/evaluate_candidate.py` |
| `src/failure_logger.py` | `src/gsm8k/loop/failure_logger.py` |
| `src/diagnosis_agent.py` | `src/gsm8k/loop/diagnosis_agent.py` |
| `src/reviser.py` | `src/gsm8k/loop/reviser.py` |
| `src/clean_experiment.py` | `src/gsm8k/loop/clean_replay.py` |
| `src/retry_heldout.py` | `src/gsm8k/scripts/retry_heldout.py` |
| `src/retry_question.py` | `src/gsm8k/scripts/retry_question.py` |
| `src/merge_results.py` | `src/gsm8k/scripts/merge_results.py` |
| `src/runner_q16.py` | `src/gsm8k/scripts/run_q16.py` |
| `src/download_mmlu_pro.py` | `src/mmlu_pro/data/download.py` |
| `src/validate_mmlu_pro.py` | `src/mmlu_pro/data/validate.py` |
| `src/migrate_mmlu_manifest.py` | `src/mmlu_pro/data/migrate_manifest.py` |
| `src/mmlu_pro_experiment.py` | `src/mmlu_pro/controller/` |
| `src/experiment_loop_mmlu_pro.py` | `src/mmlu_pro/legacy_loop.py` |

For example, `python -m src.mmlu_pro_experiment full` is now `python -m src.mmlu_pro.controller.full_run full`. Options did not change, and a run that was interrupted before the move can be resumed with the new command. All commands are listed in [Running experiments](running_experiments.md).

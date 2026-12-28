# Running experiments

Run all commands from the repository root. Complete [Getting started](getting_started.md) first.

> **Before a real SIM versus no-SIM run,** read the [known issues](limitations.md#known-issues). Issues 1 and 3 affect what the result would mean.

## Which commands are safe

| Command | Calls the model | Changes tracked files |
| --- | :---: | --- |
| `python -m pytest -q` | No | None |
| `python -m src.gsm8k.data.validate` | No | None |
| `python -m src.mmlu_pro.data.validate` | No | None |
| `python -m src.mmlu_pro.data.download` | No, but uses the network | None. Writes a new folder in `data/snapshots/` |
| `python -m src.gsm8k.data.download` | No, but uses the network | None. Writes a new folder in `data/snapshots/` |
| `python -m src.gsm8k.loop.clean_replay` | No | Adds new reports in `logs/gsm8k/clean_experiments/` and regenerates the clean datasets |
| `python -m src.mmlu_pro.controller.full_run demo` | **Yes** | None. Leaves some extra files in `logs/` |
| `python -m src.mmlu_pro.controller.full_run full` | **Yes** | None |
| `python -m src.gsm8k.loop.clean_replay --live` | **Yes** | Adds reports in `logs/gsm8k/clean_experiments/`. Can replace `harness.txt` |
| `python -m src.gsm8k.loop.experiment_loop` | **Yes** | **Can overwrite** harness files, `failures.jsonl`, and `diagnosis.jsonl` |
| `python -m src.gsm8k.loop.evaluate_candidate` | **Yes** | Can replace `harness.txt` |
| `python -m src.mmlu_pro.legacy_loop experiment` | **Yes** | **Do not use.** See [known issue 2](limitations.md#2-the-legacy-mmlu-pro-loop-overwrites-gsm8k-history) |

The scripts in `src/gsm8k/scripts/` rewrite historical results. They are kept to explain old files, not to be run again.

## Set up credentials

Live runs use [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/). You need an account ID and an API token that can use Workers AI. Copy the example file:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# macOS or Linux
cp .env.example .env
```

Then fill in `.env`. Git ignores this file. Never commit it or paste it into an issue.

| Variable | Required | Default | Purpose |
| --- | :---: | --- | --- |
| `CLOUDFLARE_ACCOUNT_ID` | Yes | | Your account |
| `CLOUDFLARE_API_TOKEN` | Yes | | Your token |
| `CLOUDFLARE_MODEL` | No | `@cf/meta/llama-3.1-8b-instruct-fp8-fast` | The frozen model to test |
| `RSI_ACCEPTANCE_THRESHOLD` | No | `6` | Smallest `fixed - broke` that is accepted |
| `RSI_RESUME_EXPERIMENT_ID` | No | | Resume this run. The command-line option is clearer |

Leave `RSI_RESUME_EXPERIMENT_ID` unset for a new run. If it is set, `full` resumes that experiment.

## Know the cost

| Mode | Questions per split | Rounds | Model requests |
| --- | ---: | ---: | ---: |
| `demo` | 10 | 1 | 244 |
| `full` | 100 | 3 | 3,612 |

These counts are for an uninterrupted run, measured with a fake model. With the default one-second pause after each question, a full run spends at least an hour on pauses alone. Check your current Cloudflare limits and prices before you start.

## Run

1. Run the tests and [validate the datasets](getting_started.md#3-check-the-datasets).
2. Note the code version, because the report does not record it: `git rev-parse HEAD`.
3. Start with the demo. It checks that your credentials and the pipeline work.

   ```bash
   python -m src.mmlu_pro.controller.full_run demo
   ```

   With 10 questions, an edit must fix at least 6 more than it breaks, so expect a rejection. Never report a demo as a benchmark.
4. Run the full experiment.

   ```bash
   python -m src.mmlu_pro.controller.full_run full
   ```

The name of the new folder in `logs/mmlu_pro_full_runs/` is the experiment ID. Do not change the harness, datasets, model, or threshold until the run finishes.

`--delay 2` changes the pause between questions, in seconds. `--dataset-root <folder>` uses a [new snapshot](datasets.md#create-a-new-snapshot).

## Check that it finished

A finished run has `"status": "complete"` in `experiment_state.json` and an `experiment_report.json` beside it. If the report is missing, the run did not finish and there is no result.

Then use the [reporting checklist](../RESULTS.md#when-a-result-counts).

## Resume an interrupted run

A run stops at the first failed request, and also when an evaluation ends without a valid answer to every question. Finished work is saved.

```bash
python -m src.mmlu_pro.controller.full_run full --resume-experiment <experiment_id>
```

Only unanswered questions are asked again. If the first run used `--dataset-root`, pass it again. A demo cannot be resumed.

| Message | What to do |
| --- | --- |
| `Missing Cloudflare configuration` | Fill in `.env` in the repository root |
| `Cloudflare API returned HTTP 429` in the rows | You hit a rate limit. Wait, then resume, perhaps with a longer `--delay` |
| `The configured model differs from the original experiment.` | Restore the original `CLOUDFLARE_MODEL` |
| `The source harness changed since this experiment began.` | Restore `harness/harness.txt` |
| `dataset hash does not match its manifest` | Fix [line endings](getting_started.md#dataset-hash-does-not-match-its-manifest) |
| `No resumable full experiment found` | Check the ID against the folder name |
| The same question fails on every resume | See [known issue 5](limitations.md#5-one-unreadable-answer-stops-the-run) |

## Share a result

Run folders are ignored by Git on purpose. Before you publish anything, check that the run is complete and contains no credentials. Then share the report and the metadata needed to repeat it.

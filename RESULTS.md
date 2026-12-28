# Results

**No improvement has been demonstrated.** No edit has been accepted in any saved run, and no MMLU-Pro experiment has finished.

| Evidence | What it shows | What it does not show |
| --- | --- | --- |
| Offline tests | The code behaves as expected with a fake model | How well any real model performs |
| GSM8K records | One candidate harness scored the same as the baseline | An improvement |
| GSM8K clean replay | The acceptance gates run correctly on saved answers | Anything about a new harness |
| MMLU-Pro demo | An early run hit API errors and invalid answers | A usable score |

## MMLU-Pro Math and Physics

There is no result yet. The repository contains the questions and the code, but no complete run.

`logs/mmlu_pro_demo_report.json` comes from an early 10-question demo that did not complete properly. Its percentages mix in API errors and invalid responses, so do not quote them. The file is kept for debugging.

## GSM8K

These are historical records from an earlier candidate harness, which may differ from today's `harness/harness_candidate.txt`.

| Split | Baseline | Candidate | Difference |
| --- | ---: | ---: | ---: |
| Search, 30 questions | 28 (93.33%) | 28 (93.33%) | 0 |
| Held-out, 30 questions | 29 (96.67%) | 29 (96.67%) | 0 |

Sources, all in `logs/gsm8k/`:

- Baseline: `search_baseline.jsonl` and `heldout_baseline.jsonl`.
- Candidate: `search_candidate_final.jsonl`, where question 25 was retried and merged in, and `heldout_candidate_fixed.jsonl`, the output of the retry script.
- Summary: `final_experiment_report.json`, with zero accepted rounds.

Two files look alarming but are not real scores. `search_candidate.jsonl` and `heldout_candidate.jsonl` show 0 out of 30 because the expected answer was saved as the full worked solution, so even correct answers failed to match.

The clean replay in `logs/gsm8k/clean_experiments/` reuses saved baseline answers on the subset without ambiguous questions: 28 of 28 search and 29 of 29 held-out. No model was called. The [dataset guide](docs/datasets.md#clean-subset) explains which questions were removed.

The single-question Q16 example in `experiments/` has a correct saved baseline answer. The candidate has no live result there.

## When a result counts

Report an improvement only when all of these are true:

- [ ] Every question in every split has a valid answer, with no API errors.
- [ ] The baseline and candidate used the same questions, model, and settings.
- [ ] The datasets passed validation against their manifests.
- [ ] The starting harness hash, model, and threshold are recorded.
- [ ] The run finished and wrote its `experiment_report.json`.
- [ ] The final-test comparison was made only after every edit decision.
- [ ] The [known issues](docs/limitations.md#known-issues) that affect the run were fixed first.

Mock tests, cached replays, partial runs, and question counts are never performance results.

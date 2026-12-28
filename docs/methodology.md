# Methodology

These are the rules that make an experiment fair. For the ideas behind them, read [Concepts](concepts.md). For the code that applies them, read [Architecture](architecture.md).

## Rules for both tracks

1. **The model stays frozen.** Only the harness may change.
2. **The tracks stay separate.** GSM8K and MMLU-Pro never share questions, results, or claims.
3. **Errors are not wrong answers.** An API error, cut-off response, or answer with no readable choice makes an evaluation incomplete. Incomplete evaluations cannot support a decision.
4. **History is kept.** Do not overwrite dataset snapshots or past results.

## MMLU-Pro: the current track

### Design

| Element | Choice |
| --- | --- |
| Question | Does structured memory of earlier edits lead to a better harness? |
| What differs | Whether the edit prompt includes SIM memory |
| What stays the same | Starting harness, model, questions, threshold, number of rounds |
| Subjects | Math and Physics, run separately |
| Rounds | 3 per variant in a full run, 1 in a demo |
| Measured on | The final-test split, baseline against selected harness |

### What each split may influence

| Split | Suggest edits | Accept edits | SIM memory | Final report |
| --- | :---: | :---: | :---: | :---: |
| Search | Yes | No | Yes, the failed questions | Yes |
| Validation | No | Yes | Only fixed and broke counts, and the decision | Yes |
| Final test | **No** | **No** | **No** | Yes |

SIM sees total validation counts, but never validation questions. That is still a small amount of information from validation, so SIM could gradually adapt to that set. The final test is there to reveal this.

### Acceptance rule

```text
accept when  fixed - broke >= RSI_ACCEPTANCE_THRESHOLD   (default 6)
```

Rows are matched by question ID. The intended comparison is between the candidate and the harness it would replace. **The current code compares with the original baseline instead**, which can accept a harmful edit. See [known issue 1](limitations.md#1-a-harmful-edit-can-be-accepted-after-a-good-one).

If any validation answer is missing, duplicated, or invalid, the round is inconclusive and the run stops so that it can be [resumed](running_experiments.md#resume-an-interrupted-run).

### SIM memory

Each record holds the failed search questions, the edit, the fixed and broke counts, and the decision. Records are written only after a complete validation. They are separated by experiment, subject, and variant, so one experiment cannot learn from another.

### Final test

It runs only after every Math and Physics decision is finished. The baseline and the selected harness answer the same questions, and nothing is fed back.

## GSM8K: the historical track

This track uses 30 search questions, 30 held-out questions, and a 7-question screening set. A candidate must pass three gates in order:

| Gate | Rule in the code |
| --- | --- |
| Screening | All 7 correct |
| Search | Strictly more correct than the baseline, so at least 29 of 30 against the saved 28 |
| Held-out | `fixed - broke` at least the acceptance threshold, default 6 |

The saved held-out baseline is already 29 of 30, so a candidate can fix at most one question. With the default threshold, this track cannot accept any edit. See [known issue 4](limitations.md#4-the-gsm8k-loop-cannot-accept-an-edit-with-default-settings).

The track also has a [clean subset](datasets.md#clean-subset) that leaves out three ambiguous questions. An incorrect model answer is never a reason to remove a question.

## Reading a result

- A higher score is not proof. With 100 questions, a few points can come from chance. The code reports counts but runs no significance test.
- Validation is reused every round, so validation gains tend to look better than they are. Trust the final test more.
- One SIM run against one no-SIM run is a single comparison. Repeat it before drawing a conclusion.

The checklist for reporting a result is in [RESULTS.md](../RESULTS.md#when-a-result-counts).

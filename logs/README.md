# Experiment logs and artifacts

This directory contains historical research artifacts and diagnostics. Do not delete or overwrite existing files simply to make the repository smaller.

## Existing tracked material

- `gsm8k/`: historical GSM8K evaluation outputs, retries, diagnostics, round reports and mock/offline records. Read the matching report and methodology before interpreting them.
- `gsm8k/clean_experiments/`: historical GSM8K clean-subset reports and cached offline replay records. These are not fresh model evaluations.
- `mmlu_pro_demo_report.json`: an earlier Math/Physics demo report with incomplete API/invalid-response records. It is a debugging artifact, not a completed benchmark result.

## New generated outputs

The following local run directories are ignored by Git:

- `mmlu_pro_full_runs/<experiment_id>/`: per-experiment state, harness versions, question-level outputs, and report.
- `mmlu_pro_demo_runs/<experiment_id>/`: fresh 10-question demo artifacts.
- `sim_memory/`: experiment-scoped accepted/rejected edit memory.

Do not commit raw live-run directories automatically. Review completeness, remove credentials or personal data, and publish only the minimal reproducible report and metadata needed to support a claim.

An API error, invalid response, interrupted run, cached replay, or offline mocked test is not a completed benchmark result.

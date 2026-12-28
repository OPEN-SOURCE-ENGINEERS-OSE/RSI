# Contributing

Contributions should make the project more correct, more reproducible, or easier to use, while keeping the [research rules](#research-rules).

## Before you start

1. Install the project with the [Quick start](README.md#quick-start) and check that the tests pass.
2. Read [Concepts](docs/concepts.md), then [Architecture](docs/architecture.md).
3. Pick a [starter task](#starter-tasks) or describe your own idea in an [issue](https://github.com/maheka42/Recursive-Self-Improvement/issues). Wait for a reply before doing substantial work, so that nobody duplicates effort.

## Make a change

Never commit directly to `main`. Create a branch:

```bash
git switch main
git pull origin main
git switch -c fix/short-description
```

Make one focused change, with tests, then run:

```bash
python -m pytest -q
```

Commit, push your branch, and open a pull request against `main`:

```bash
git add <changed-files>
git commit -m "fix: describe the change"
git push -u origin fix/short-description
```

Tests must never call a real model. [Writing tests](docs/repository_structure.md#writing-tests) explains how to replace it with a fake one.

## Starter tasks

Read [Known issues](docs/limitations.md#known-issues) first. Issues 1 and 3 matter most, but their fixes change experiment behaviour, so agree on the approach before you write code.

### Test the resume guards

Show that an interrupted run resumes only when nothing important changed.

- A matching run resumes and keeps its finished answers without duplicates.
- Resuming is refused when the model, threshold, starting harness, dataset, or manifest changed.
- Start with `run_full` in `src/mmlu_pro/controller/full_run.py` and `tests/mmlu_pro/test_full_run.py`.

### Test the Physics controller from end to end

Use a fake model to run Physics with SIM and with no-SIM.

- Each variant uses the Physics search and validation splits.
- No-SIM never reads or writes memory.
- Accepted and rejected edits are recorded only after complete validation.
- Final-test questions never appear in an edit prompt or in memory.
- API errors never count as wrong answers.

### Build an offline report checker

Add a command that checks saved MMLU-Pro results without calling a model.

- Report expected and actual question counts, plus missing and duplicate IDs.
- Count invalid answers, cut-off responses, and API errors separately.
- Check that the dataset and configuration details are present.
- Say whether the run is complete enough to report, and exit with an error if not.

## Research rules

These are not negotiable. [Methodology](docs/methodology.md) gives the reasons.

- **Frozen model.** No training, fine-tuning, or weight changes.
- **Separate splits.** Search suggests edits, validation decides, and the final test only reports. Final-test questions never reach a prompt, SIM memory, or a decision.
- **Honest memory.** SIM records describe completed rounds only, within one experiment, subject, and variant.
- **Preserved history.** Never overwrite datasets, manifests, or past results.
- **Honest claims.** Mock tests, replays, demos, and incomplete runs are not performance results. Use the [reporting checklist](RESULTS.md#when-a-result-counts).
- **No surprise costs.** Get the maintainer's approval before using shared credentials or quota.
- **No secrets.** Keep credentials out of code, logs, screenshots, and commits.

## Pull request checklist

- [ ] It makes one clearly scoped change.
- [ ] Tests cover the change, including how it can fail.
- [ ] `python -m pytest -q` passes without credentials.
- [ ] The research rules above still hold.
- [ ] The documentation is updated on the [page that owns the topic](docs/README.md#what-each-page-owns).
- [ ] The description explains what changed, why, and how you tested it.

## Getting help

Ask in an [issue](https://github.com/maheka42/Recursive-Self-Improvement/issues). For a bug, include the command, your Python version, and the error. Remove any credentials first. Report security problems privately, as described in [SECURITY.md](SECURITY.md).

Contributions are released under the project's [MIT License](LICENSE).

# Datasets

The project has two separate question sets. Do not mix them.

| | MMLU-Pro | GSM8K |
| --- | --- | --- |
| Track | Current | Historical |
| Questions | Math and Physics, multiple choice | School word problems |
| Answer | A letter from A to J | A number |
| Splits | 100 search, 100 validation, 100 final test, per subject | 30 search, 30 held-out |
| Folder | `data/mmlu_pro_math/`, `data/mmlu_pro_physics/` | `data/gsm8k/` |
| Source | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), `test` split | [openai/grade-school-math](https://github.com/openai/grade-school-math) |

## MMLU-Pro

### Selection

Questions are sampled at random with seed 42 from each subject. The three splits share no questions. Each question gets a stable `source_id`, made from its subject and normalized text.

### Files

| File | Purpose |
| --- | --- |
| `search.jsonl`, `validation.jsonl`, `final_test.jsonl` | The three splits |
| `screening.jsonl` | First 7 search questions, used only by the legacy loop |
| `dataset_manifest.json` | The original manifest, without hashes |
| `dataset_manifest.v2.json` | Question IDs and a SHA-256 hash per split. Use this one |
| `heldout.jsonl` (Math only) | An exact copy of `validation.jsonl` from an early phase. **Not a fourth split** |

`data/mmlu_pro_demo/` holds small sets from an early demo. New demos write their own copies into their run folder.

### Validation

```bash
python -m src.mmlu_pro.data.validate --math-manifest data/mmlu_pro_math/dataset_manifest.v2.json --physics-manifest data/mmlu_pro_physics/dataset_manifest.v2.json
```

This checks the counts, fields, answer letters, duplicate and overlapping questions, question IDs, and file hashes. The full experiment runs the same checks before its first model call.

### Provenance of the included files

The hashes show that the local files have not changed since the v2 manifests were made. The exact upstream version they came from was not recorded, and the manifests say so (`revision_pinned: false`). Downloading again may therefore select different questions.

### Create a new snapshot

New downloads record the exact upstream commit. Use a new folder each time. Existing folders are refused.

```bash
python -m src.mmlu_pro.data.download --output-dir data/snapshots/mmlu_pro_2026-01-31
python -m src.mmlu_pro.data.validate --math-dir data/snapshots/mmlu_pro_2026-01-31/mmlu_pro_math --physics-dir data/snapshots/mmlu_pro_2026-01-31/mmlu_pro_physics
```

Add `--revision <commit-or-tag>` to choose an upstream version. To use the snapshot, pass `--dataset-root data/snapshots/mmlu_pro_2026-01-31` to the full experiment. Git ignores `data/snapshots/`, so keep your own copy of any snapshot behind a published result.

To add hashes to an older snapshot, run `python -m src.mmlu_pro.data.migrate_manifest <folder>`. It writes a v2 manifest and leaves the questions alone.

## GSM8K

`search.jsonl` and `heldout.jsonl` are the original sets of 30. `search_7.jsonl` is the screening set, made of search questions 1, 5, 7, 10, 14, 16, and 25.

SHA-256 hashes were recorded before the clean subset was made, on files with Windows line endings (`CRLF`). The repository stores the same content with `LF`, which gives different hashes:

| File | As stored (`LF`) | As first recorded (`CRLF`) |
| --- | --- | --- |
| `search.jsonl` | `197197468c9e05ecd9f74b2274cf5eb94c65086b67fd387cd468b859ca4f094f` | `4f448a2a2d0dbc7608bd50882d09db737ac6e86535d3ced5306b130023861641` |
| `heldout.jsonl` | `e9c0ae5945882f75655c6031f95e45c2d675d0831f187ad71b4fba8a1898600b` | `cb3b9ef905bd038ffe1340c87c21c286477bfb56bd1945f82844a29f1d48d8d2` |

### Clean subset

Three questions are ambiguous or contradict themselves. The clean files leave them out, and the originals are unchanged.

| Source | Original | Kept | Removed |
| --- | ---: | ---: | ---: |
| Search | 30 | 28 | 2 |
| Held-out | 30 | 29 | 1 |

A question is removed only for a problem in its wording, listed in `data/gsm8k/clean_exclusions.json`. A wrong model answer is never enough.

**Search 7, Joseph's investment.** The question does not say how often interest compounds or when deposits are made. The reference answer, 3982, assumes yearly batches. The baseline answered 3865.09.

**Search 16, Fern's shoes.** "Five pairs ... for 2/3rds of the price" could mean the price per pair or for all five. The reference answer, 260, uses the price per pair. The baseline answered 100.

**Held-out 25, cows and stalls.** The question says twenty stalls, but the reference solution divides 40 cows by ten and gets 192. Dividing by twenty gives 176.

No API errors were recorded for these. The baseline's full responses were not saved, so a mistake in reading the answer cannot be ruled out.

These three are also the questions the baseline got wrong, so the clean baseline is a perfect 28 of 28 and 29 of 29. Do not report clean-subset scores as gains on the original 30 questions.

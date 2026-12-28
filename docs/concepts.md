# Concepts

This page explains the ideas behind the project. You do not need a machine learning background.

## The model and the harness

A large language model turns input text into output text. What it learned during training is stored in its **weights**, which are billions of numbers. Here the model is **frozen**: we never change its weights.

The **harness** is everything around the model that we can change, such as instructions, tools, and workflow. In the current code, the part that changes is a text file of instructions sent with every question.

Think of a student taking an exam. The weights are what the student knows. The harness is the instruction sheet on the desk. A better sheet can help the student use what they know, but it does not teach them new physics.

| | Model-level improvement | Harness-level improvement |
| --- | --- | --- |
| What changes | The weights | The instructions around the model |
| How | Training or fine-tuning | Editing text, then testing it |
| Used here | No | Yes |

## What makes it recursive

Each round starts from the harness that the previous rounds produced. The model answers questions, its mistakes suggest an edit, and an accepted edit becomes part of the harness for the next round. The system helps improve the instructions that guide it.

This is a narrow kind of self-improvement. The model does not become more capable, and there is no guarantee that the loop finds a better harness.

## Three sets of questions

An edit written to fix certain questions will probably look good on those same questions. That proves little, so each subject has three separate sets of 100.

| Split | Like | Used to |
| --- | --- | --- |
| **Search** | Homework | Find mistakes and suggest edits |
| **Validation** | A practice exam | Accept or reject each edit |
| **Final test** | The real exam | Compare the start and the end, after all decisions |

If final-test questions influence an edit, the exam has leaked and its score means nothing.

## Accepting an edit

For each validation question, compare the answer before and after the edit:

- **Fixed:** wrong before, right after.
- **Broke:** right before, wrong after.

The edit is accepted when `fixed - broke` is at least the threshold, which is 6 by default.

| Fixed | Broke | Difference | Decision |
| ---: | ---: | ---: | --- |
| 9 | 2 | 7 | Accept |
| 6 | 1 | 5 | Reject |
| 6 | 0 | 6 | Accept |

Requiring more than a tiny gain makes it less likely that a lucky result is kept. It does not rule luck out.

## SIM and no-SIM

**SIM** is this project's name for the variant with structured experiment memory. After each completed round it saves the edit, how many answers it fixed and broke, and whether it was accepted. When SIM proposes its next edit, it sees related records.

**No-SIM** runs the same loop without that memory. Both start from the same harness and use the same questions, model, and threshold, so memory is the intended difference.

Whether SIM is better is the open question. Memory could help by avoiding failed ideas, or hurt by steering the model towards bad ones.

## Glossary

| Term | Meaning |
| --- | --- |
| Active harness | The harness in use now |
| Baseline | Results from the starting harness, used for comparison |
| Candidate | The active harness plus one proposed instruction |
| Coverage | Whether every question has exactly one valid answer |
| Inconclusive | Coverage was incomplete, so no decision was made |
| Manifest | A file recording the question IDs and hashes of a dataset |
| Round | One pass through propose, validate, and decide |
| SHA-256 hash | A fingerprint of a file. Changing one byte changes it |
| Track | One of the two separate experiments: GSM8K or MMLU-Pro |
| Variant | SIM or no-SIM |

## Related research

These papers explore nearby ideas. This project does not reproduce their methods or results.

- [OPRO](https://arxiv.org/abs/2309.03409): using a language model as an optimizer, including for prompts.
- [Promptbreeder](https://arxiv.org/abs/2309.16797): evolving prompts over generations.
- [Self-Refine](https://arxiv.org/abs/2303.17651): a model improving an answer using its own feedback.
- [Reflexion](https://arxiv.org/abs/2303.11366): agents that keep written lessons from earlier attempts.

Next: [set up the project](getting_started.md).

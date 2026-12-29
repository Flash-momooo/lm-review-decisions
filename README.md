# Which answers are worth reviewing?

This repository separates two questions: which answer is likely to be wrong, and which answer will improve after review? It contains successful reviews, failures and initially correct answers that a review spoiled.

* **[Additional analyses and public-table results (S13–S16)](additional_analysis/README.md)**: [analysis ZIP](additional_analysis/DKE_Analysis.zip?raw=true), including controlled reanalyses and scored WikiTableQuestions and WikiSQL records. Run `python -B verify_additional.py` from this directory. The original and exploratory parsing results are kept separate.
* **[Original controlled release (S12)](https://github.com/Flash-momooo/lm-review-decisions/tree/42d2d5e7da644a35f8eee4b36f5cb34beb1e222d)**: the underlying records are unchanged. The logged exchanges are experimental manipulations, not annotations of the causes of natural hallucinations.

## Reproduce the controlled release

From this directory, use Python 3.12 and NumPy (collection version 2.3.2). No model download, GPU, user credentials, cloud login or network access is needed for the check.

```sh
python -B verify.py
```

The verifier checks the public SHA-256 manifest, verifies the available parents in the historical locks, replays the budget analysis and bounds, refits the small readouts, reconstructs the physical-choice contrast and reruns the matched comparison. It tests the reported results, not a new sample. Do not use Python optimization flags. The historical standalone entry points can require original launch files. Use the top-level verifier for this data-only release.

## How to read the controlled panels

| Directory | Contents | Statistical unit |
| --- | --- | --- |
| calibration | Finite lookup controls, summary and individual synthetic predictions | 5 repeated seeds on the same split, not 200 independent replications |
| dev2 | Initial train, development, main and stress tables, traces, action outcomes, fitted heads | 512 main test tables in 64 blocks; 5 histories per table |
| audit, post3 | Input prices, selected actions, paired scores and witnesses to the fixed-bill bounds | Budget is charged within each batch |
| fresh | Question crossing: 96 new tables with 2 questions and 2 physical alternatives | 24 template blocks; 384 runs per model |
| checks | Retrospective physical-pair scores and offline checks | One row per table, model, action menu and scoring rule |
| matched29 | Risk-matched follow-up, design, readouts, generations, decisions, individual outcomes and intervals | 48 blocks of 8 pairs of distinct tables; 768 runs per model |
| validation | Reweighting, paired contrasts and alternative rules | Derivative checks, not independent data |

In filenames, g9 means Gemma-2-9B-IT and q8 means Qwen3-8B. The main batch has five histories per table: untouched, object, assignment, digit and a two-field exchange. In text review, actions 0 through 4 are keep, prompt about the object, repeat assignments, repeat the digit list and full reread. In the crossed panel full and auto are separate menus (reread and replay). The query rule chooses before decoding from input addresses and the estimated exchange. The queries share input costs within a pair. In fresh, j is randomized display order; match physical coordinates across queries before comparing decisions.

## Key checks

* On 384 crossed runs per model, the rule linking the exchange to the question gives 336 and 315 correct after one reread per question. The best choice constrained to remain fixed across the two questions on each table gives 276 and 262. These are retrospective restricted optima, not fitted baselines.
* In matched29, both alternatives touch a required row. The matched rows require two frozen predicted risks of at least 0.90 within 0.02. They give 310 and 382 pairs. The additional two-valid-errors audit is computed only for evaluation. The actual selection uses neither correctness labels nor the alternative responses. A choice must allocate exactly one reread per pair. Final accuracy counts both runs.
* Select cohort=match, endpoint=original in the performance and contrast files. Joint gain yields 271/620 and 286/764, versus 277/620 and 287/764 using public features and output scores. The planned criterion for incremental benefit did not pass. The negative results and unparseable answers remain in the data.
* Input costs include the initial prompt and purchased reruns. They do not measure generation latency, access to activations, energy or server cost.

## File conventions and provenance

CSV files have headers. Compressed CSV and JSON use gzip; NPZ archives contain numeric arrays readable with NumPy and allow_pickle=False. Checkpoints, original model parameters, server-specific launchers, author correspondence, and manuscript files are outside this release. The fitted logistic readouts are small analysis coefficients. The synthetic tasks have no human participants. Some research records retain conditional branches that would not be visible at decision time. Do not present those branches to the selector. Test outcomes and scores are for audit, not held-out evidence for any subsequently tuned approach.

The design locks are internal timestamps, not third-party preregistrations. The public manifest covers every distributed file except itself. Older locks also identify historical software dependencies, including unshipped collection utilities. The supplied numerical checks do not require them. For reproducible citations use the commit-specific URL of this release. No journal acceptance or publication status is implied.

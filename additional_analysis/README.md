# Paired review decisions: additional analyses (S13–S16)

[Download the analysis archive](DKE_Analysis.zip?raw=true). It is the same ZIP supplied with the paper. It adds analyses to the [original controlled release](https://github.com/Flash-momooo/lm-review-decisions/tree/42d2d5e7da644a35f8eee4b36f5cb34beb1e222d); it does not replace the original test sets or locks.

## Run from the root of this repository

```sh
python -B verify_additional.py
```

Use Python 3.12 and NumPy. Run without optimization flags. This command checks the ZIP and both sets of records, runs the two controlled reanalyses and reconstructs the public-table summaries in a temporary directory. No model weights, credentials, network or GPU are needed. The root command `python -B verify.py` checks the base analyses separately. The additional verifier does not invoke the optional model-dependent vector check.

To inspect or keep the tables, extract the outer ZIP into a new directory, then run `python -B tools/build_dke_v1_tables.py` **from that directory**. It writes four LaTeX fragments into `paper/DKE_v1/tables/`. Extract `controlled_analysis.zip` separately for its own README, plans and scripts. For its DATA argument, use the absolute path of the repository root.

## What each record means

| Section | Location inside the archive | Unit and scope |
| --- | --- | --- |
| S13 | `controlled_analysis.zip` → `results/` | Reanalysis of controlled decisions: cross-question preferences, held-out template blocks, matched risk and intervention budgets. Action IDs and fitted coefficients are documented in the inner README. |
| S14 | `controlled_analysis.zip` → `v3_results/` | Position and feature comparisons, regularization sensitivity and summary reports for a small activation check. The latter is not a complete model rerun. |
| S15 | `paper/research/dke_wtq_v1/` | WikiTableQuestions pilot. Two questions per table, 192 held-out tables per model. The policy columns in `test_choices.csv` give the weight assigned to each possible review. |
| S15 | `paper/research/dke_wtq_v2/` | A separate follow-up with 128 held-out tables per model. Each pair permits one check: keep one answer and either reread or answer the other question afresh. |
| S16 | `paper/research/dke_sql_v3/` | WikiSQL: 128 test items per model. `rows` and `multi` are linked versions of the same items. The `*_cf.csv` files summarize relevant and control edits. |
| S16 | `paper/research/dke_sql_v3/header_sensitivity/` | Exploratory rescoring after removing a leading format header. These are the same items, not a new test set. The original scores are retained. |

Model identifiers: `g9` = Gemma-2-9B-IT, `q8` = Qwen3-8B (controlled), `q14` = Qwen3-14B (public tables). In the public-table selectors, `IO` uses input/output features and `H` adds internal summaries. The files include correct and incorrect decisions, including reviews that spoiled a correct answer. Final correct count = initial correct count + fixes − spoils. A changed decision need not change correctness.

The records are for analysis. Hindsight choices, gold row IDs, scores of alternative actions and later outcomes are not observable policy inputs. A recorded exchange is an experimental manipulation, not a label for the cause of a natural error. The public-table checks replay saved scores; they do not regenerate text or refit the original selectors.

## Data provenance

The archive contains study-specific IDs, decisions, numerical outcomes, row indices, summaries and analysis code. It does not bundle the upstream tables, question text, model checkpoints or private author materials. For source content, citations and terms, use the original releases:

* Pasupat and Liang (2015), [WikiTableQuestions](https://github.com/ppasupat/WikiTableQuestions/tree/7d455a5a707b96341ef72aff9428749d443d8aa9), [CC BY-SA 4.0](https://github.com/ppasupat/WikiTableQuestions/blob/7d455a5a707b96341ef72aff9428749d443d8aa9/LICENSE). Question IDs and table references identify the input examples.
* Zhong, Xiong and Socher (2017), [WikiSQL](https://github.com/salesforce/WikiSQL/tree/cffb423077756d04c1bac5bcd45167c86903fbcb), [BSD 3-Clause](https://github.com/salesforce/WikiSQL/blob/cffb423077756d04c1bac5bcd45167c86903fbcb/LICENSE). The counterfactual conditions change eligible rows or irrelevant values. See the original project for the source data and attribution.

SHA-256 of `DKE_Analysis.zip`: `b7158cae751f81a769f9fb95e91423abaaf522275fe4f971777388114ca4d251`.

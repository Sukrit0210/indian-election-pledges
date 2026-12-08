# Tracking policy pledges in Indian election manifestos

When a party repeats a promise, can a model tell a change of wording from a change of policy? This project follows commitments across **21 English Lok Sabha manifestos** from six parties, covering the 2009, 2014, 2019 and 2024 elections. It also examines how the way we train a model affects what it recognizes as a revision.

[Research report](REPORT.md) · [Reproduce the experiments](EXPERIMENTS.md) · [Results and examples](outputs/diagnostics/RESULTS.md) · [References](REFERENCES.md)

## Main finding

A model trained with paired examples of equivalent and changed wording made the correct distinction in **46.8%** of 398 controlled tests, up from **20.2%** with mixed training. It improved in all five temporal runs. The gains were concentrated in negation and geographic scope. On a separate set of 250 earlier controls, macro-F1 fell from **0.847 to 0.716**.

**Evidence from real manifesto revisions remains limited.** The language-model-reviewed panel contains just three revisions. The two training approaches each identified one of those three in one seed and missed all three in the other four seeds. The automatic search found no further quantity revisions that met the inclusion rules.

![Macro-F1, revision precision, recall and paired decisions for the three MiniLM training conditions](outputs/diagnostics/figures/04_training_comparison.png)

## What counts as a revision?

| Decision | Meaning | Example |
|---|---|---|
| Same | The commitment survives a change of wording. | Congress proposed abolishing government examination fees in both 2019 and 2024. |
| Revised | A material term changes, such as the action, amount or eligible group. | A controlled test changes “will provide” to “will consider providing”. |
| Different | The two statements describe separate commitments or lack a comparable promise. | A general agricultural objective and a specific research funding proposal. |
| Unclear | The trained model abstains when its highest class probability falls below 0.65. | The original model abstained on a CPI(M) pair about passing a bill and later amending an act. |

The [codebook](data/review/CODEBOOK.md) defines the task. The [worked examples](REPORT.md#worked-examples) separate original wording from edits added for testing.

## Data

The [sentiment project](https://github.com/Sukrit0210/indian-manifesto-sentiment) supplies 9,572 source passages. Sentence and clause splitting produces 15,376 candidate statements. IDs, PDF pages and character offsets trace each statement back to its source. A passage can contain several statements. Each party retains its original document length.

| Party | Elections in the corpus | Statements |
|---|---|---:|
| BJP | 2009, 2014, 2019, 2024 | 3,795 |
| Congress (INC) | 2009, 2014, 2019, 2024 | 3,315 |
| CPI(M) | 2009, 2014, 2019, 2024 | 3,005 |
| AIADMK | 2009, 2014, 2019 | 1,296 |
| DMK | 2014, 2019, 2024 | 1,635 |
| TMC | 2014, 2019, 2024 | 2,330 |

The corpus supports 15 consecutive same-party election comparisons. AIADMK 2024 lacks a verified English edition. [PDF inventory and hashes](data/sources.csv) · [Edition checks](data/edition_notes.md)

## Methods

1. **Detect pledges.** Rules label clear commitments and descriptions. A logistic regression classifier learns from these weak labels using TF-IDF and frozen MiniLM embeddings.
2. **Find earlier commitments.** BM25 and dense MiniLM search the same party’s previous manifesto. Reciprocal rank fusion combines the rankings. A separate experiment tests a pretrained reranker.
3. **Compare statements.** A PyTorch MiniLM cross-encoder reads both texts together. It predicts same, revised or different. The original pipeline also proposes text spans to inspect.
4. **Test numerical shortcuts.** Compare three training conditions, a digit-change rule, frozen DeBERTa NLI and Qwen2.5-1.5B-Instruct. Hold out the evaluation wording and compare matched seeds.
5. **Forecast topics.** ManifestoBERTa assigns policy categories. The forecast tests how well earlier topic shares predict the distribution among detected 2024 pledges.

## Training comparison

The temporal experiment keeps 1,363 training pairs, the underlying source IDs and the class counts fixed. The paired test requires two correct decisions for one source statement. The model must accept equivalent wording as *same* and identify a material edit as *revised*.

| MiniLM training condition | Temporal contrast macro-F1 | Correct paired decisions | Earlier control macro-F1 |
|---|---:|---:|---:|
| A · Numerical changes | 0.713 ± 0.009 | 7.5% | 0.556 |
| B · Mixed policy changes | 0.762 ± 0.028 | 20.2% | 0.847 |
| C · Mixed changes with paired contrasts | 0.849 ± 0.012 | 46.8% | 0.716 |

Values summarize five seeds per condition. The ± values give sample standard deviations. The 1,222 temporal contrast pairs reuse 111 source statements. Their labels follow the construction rules. [Method comparison](outputs/diagnostics/temporal_methods.csv) · [Paired changes by split](outputs/diagnostics/paired_changes.csv) · [Per-example predictions](outputs/diagnostics/temporal_method_predictions.csv)

## Other findings

| Question | Result |
|---|---|
| How well did the detector reproduce the rules? | The original detector reached 99.1% pledge precision and 98.1% recall on 962 decisive 2024 labels. The rules abstained on 3,058 other statements. [Detector results](outputs/diagnostics/detector_baselines.csv) |
| Can search recover an earlier statement? | Fusion retrieved 238/238 normalized repeats and 6/7 reviewed predecessors in its top five before filtering. The original pipeline ultimately selected 2/7 reviewed predecessors. [Retrieval results](outputs/diagnostics/retrieval_metrics.csv) |
| Did recent trends improve the forecast? | Carrying forward the previous distribution produced lower error for all five parties in 2024. Mean total variation distance was 0.186 versus 0.215 for a half-trend forecast. [Backtests](outputs/diagnostics/forecast_holdouts.csv) |

## Run the project

The launcher targets Windows, 64-bit Python 3.14 and an NVIDIA GPU. The repository includes the [source passages](reference/data/master_passages.csv) used in this run. Open PowerShell in the repository and run the following command for a fresh checkout. The first run downloads dependencies and model files.

```powershell
py -3.14 run_all.py --passages ".\reference\data\master_passages.csv"
```

The launcher creates `.venv314` and runs all 18 stages. With `data/processed/master_passages.csv` already in place, simply run `py -3.14 run_all.py`. If stages 1–15 and their local files are already present, run the new experiments with `py -3.14 run_all.py --start 16`. The final training stage verifies saved predictions before reusing them. See the [run guide](EXPERIMENTS.md) for stage numbers, prerequisites, recovery and tests.

## Repository guide

| Path | Contents |
|---|---|
| [src](src/) | Dataset construction, detection, search, training, evaluation and plotting |
| [data/review](data/review/) | Codebook, earlier language-model judgments and controls |
| [outputs/diagnostics](outputs/diagnostics/) | Five-seed study, training sets, individual predictions, audit tables and ten figures |
| [outputs/expanded_evaluation](outputs/expanded_evaluation/) | Eight original split definitions and single-seed results |
| [outputs/comparison](outputs/comparison/) | Earlier retrieval and comparison pipeline |
| [outputs/pledges](outputs/pledges/) | Pledge scores, topic shares and forecasts |
| [reference](reference/) | Archived results for comparison with previous versions |
| [tests](tests/) | Offline checks for the evaluation logic |

## Conclusion

The training examples strongly influenced which changes the model recognized. Paired training helped with negation and scope, but the model still struggled with changes to amounts and obligations. The next step is independent review of real cross-election pairs, especially those where the proposed action changes while the topic stays the same. The study measures manifesto wording. It does not assess whether parties fulfilled their promises.

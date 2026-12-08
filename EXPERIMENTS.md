# Reproducing the pledge experiments

[Overview](README.md) · [Report](REPORT.md) · [Generated results](outputs/diagnostics/RESULTS.md) · [References](REFERENCES.md)

## Choose a starting point

To inspect the completed study without training, open the generated results above. The [temporal comparison](outputs/diagnostics/temporal_methods.csv) gives the main scores. The [prediction table](outputs/diagnostics/temporal_method_predictions.csv) gives the text, source information and decisions behind them.

### Fresh checkout

Use 64-bit Python 3.14 on Windows with an NVIDIA GPU and a compatible driver. The launcher creates `.venv314`, installs PyTorch 2.10.0 with CUDA 12.6 and the [requirements](requirements.txt), and checks CUDA during setup. Allow network access for packages and model weights. Close output CSVs in Excel before running. Open PowerShell in the repository root.

```powershell
py -3.14 run_all.py --passages ".\reference\data\master_passages.csv"
```

The [archived input](reference/data/master_passages.csv) matched the working input byte for byte in the reported run. Stage 1 copies the input into `data/processed/` and builds the statements. To use a new extraction, point `--passages` at the sentiment project’s master CSV instead. Changes in text or IDs can invalidate the saved review links and comparisons.

### Existing workspace

If `data/processed/master_passages.csv` already exists, run `run_all.py` from VS Code with Python 3.14 selected, or use the first command below. Choose **one** command for the work you need.

```powershell
# All 18 stages
py -3.14 run_all.py

# New diagnostics with the earlier pipeline and all eight expanded folds in place
py -3.14 run_all.py --start 16

# Resume an interrupted five-seed comparison after stage 16
py -3.14 run_all.py --start 17

# Rebuild summaries, examples, plots and the generated guide from completed predictions
py -3.14 run_all.py --start 18
```

Stages 16–18 depend on local files. For stage 16 retain the processed master and quasi-sentence CSVs, the cached statement vectors, the earlier outputs and the review files. Stage 17 needs the prepared folds and model files or network access. Stage 18 needs the processed statements, the earlier tables and the completed diagnostic inputs and predictions. A fresh checkout excludes the working cache and generated `data/processed/` directory.

Stage 18 leaves the four repository documents unchanged. Its generated guide is [outputs/diagnostics/RESULTS.md](outputs/diagnostics/RESULTS.md). The final launcher message is `Pledge evaluation complete. Open outputs/diagnostics/RESULTS.md`.

## Launcher stages

`--start` and `--stop` are inclusive positions in [run_all.py](run_all.py). Script numbers diverge after stage 10. For example, `--start 14 --stop 14` builds the eight original evaluation datasets without training them. `--start 15 --stop 15` runs the original eight folds only. Omitting `--stop` continues through stage 18.

| Stage | Script in `src/` | Purpose |
|---:|---|---|
| 1 | `01_build_quasi_sentences.py` | Split passages and verify each text against its source offsets. |
| 2 | `02_encode_statements.py` | Cache dense MiniLM vectors. |
| 3 | `03_detect_pledges.py` | Apply weak rules and fit the pledge detector. |
| 4 | `04_classify_topics.py` | Assign policy categories with ManifestoBERTa. |
| 5 | `05_forecast_topics.py` | Estimate topic shares and compare trend forecasts. |
| 6 | `06_retrieve_pledges.py` | Retrieve candidates in each party’s previous manifesto. |
| 7 | `07_train_cross_encoder.py` | Screen training pairs and fine-tune the original three-class MiniLM. |
| 8 | `08_compare_pledges.py` | Score candidates, suggest evidence spans and select matches. |
| 9 | `09_evaluate.py` | Score the pilot and test panels and review retrieval. |
| 10 | `10_make_plots.py` | Export the original figures and source tables. |
| 11 | `12_retrieval_checks.py` | Compare BM25, dense search, fusion and reranking. |
| 12 | `14_training_ablation.py` | Train the earlier `mixed_revisions` variant. |
| 13 | `13_compare_baselines.py` | Compare both earlier checkpoints with frozen NLI and Qwen. |
| 14 | `15_build_evaluation.py` | Build temporal, strict temporal and six held-out-party folds. |
| 15 | `16_evaluate_splits.py` | Train eight single-seed models and score the temporal baselines. |
| 16 | `17_prepare_diagnostics.py` | Prepare matched data, controlled edits, rule holdouts, mining, search and forecast checks. |
| 17 | `18_train_seeds.py` | Fit or reuse 85 MiniLM runs and score two frozen temporal baselines. |
| 18 | `19_explain_results.py` | Aggregate decisions and export examples, ten figures and the results guide. |

The earlier `11_audit_pilot.py` is a separate audit. The saved TMC checkpoint marks the end of the original eight folds. The additional study continues after that checkpoint.

## What changes between training conditions?

The temporal experiment uses 1,363 training pairs for each condition, with 699 different, 349 same and 315 revised labels. The source identifiers, label sequence and training size are matched. A common exclusion mask applies before fitting.

| Condition | Construction | Fits |
|---|---|---:|
| A | Numerical edits supply all revisions. Run on the temporal fold only. | 5 |
| B | Retain the screened mixture of numerical and qualitative edits. | 40 |
| C | Replace selected B examples with paired equivalent and changed wording. In the temporal fold, replace 123 same and 123 revised examples. | 40 |

The main temporal fold has 3 conditions × 5 seeds = 15 fits. The strict temporal fold and six held-out parties add 7 × 2 × 5 = 70. Each fit starts from the base cross-encoder with a fresh three-class head, trains for five epochs using AdamW at `4e-5`, and uses a fixed 0.65 confidence threshold. Seeds are 1, 7, 21, 42 and 99. The experiment keeps all seeds. Qwen and DeBERTa are frozen and run once each on the temporal panels.

A warning about a newly initialized classifier is expected when switching from one relevance score to three relation classes **before training**. If that warning appears while loading a saved three-class model for inference, check the checkpoint path and label dimensions before using the scores.

[Fold inventory](outputs/expanded_evaluation/folds.csv) · [Earlier comparison](outputs/expanded_evaluation/comparison_metrics.csv) · [Matched training counts](outputs/diagnostics/training_design.csv) · [Screening checks](outputs/diagnostics/split_checks.csv) · [Model versions](data/models.json)

## Verify a run and recover from interruption

In the reported run, all 85 entries in [progress.csv](outputs/diagnostics/progress.csv) were complete. The corresponding files contained 96,865 prediction rows across repeated fits and panels. The frozen models have separate files and do not appear in that progress count. Predictions are retained instead of 85 weight checkpoints.

```powershell
Import-Csv .\outputs\diagnostics\progress.csv | Group-Object arm,status | Select-Object Name,Count
Get-ChildItem .\outputs\diagnostics\temporal\deberta.*, .\outputs\diagnostics\temporal\qwen.*
Get-ChildItem .\outputs\diagnostics\figures\*.png | Measure-Object
```

Look for 5, 40 and 40 complete fits, one CSV and JSON for each frozen method, and ten PNG figures with matching SVGs. The [example prediction file](outputs/diagnostics/temporal/C/seed_1.csv) has a [metadata file](outputs/diagnostics/temporal/C/seed_1.json) recording the seed, input signature, epochs, threshold, row count and SHA-256 digest.

If stage 17 stops, resume with `--start 17` after fixing the error. The code checks the saved digest and a signature covering relevant inputs, model settings and code. Changed inputs, including a change in file line endings, can invalidate cached results. If the source data changed, rebuild the dependent stages first. Starting at stage 18 only summarizes existing decisions.

## Reading the output tables

All paths in this table are relative to [outputs/diagnostics](outputs/diagnostics/).

| Question | Files | How to read them |
|---|---|---|
| Which labels are available? | `weak_supervision.csv`, `rule_diagnostics.csv`, `detector_baselines.csv`, `held_rule_metrics.csv` | Check abstentions, positive-class precision and recall. A withheld rule supplies weak evaluation labels. |
| What did the search find? | `retrieval_metrics.csv`, `retrieval_queries.csv`, `retrieval_examples.csv` | Compare hit rates at 1, 3, 5 and 10 and mean reciprocal rank. A blocked query scores zero. The 2,000 party-bootstrap draws use at most six parties. |
| How many original revisions qualified? | `mined_counts.csv`, `mined_candidates.csv` | Inspect normalized repeats separately from typed numerical changes. Zero eligible revisions makes revision recall undefined. |
| Where could similar wording cross the split? | `embedding_overlap.csv`, `temporal/semantic_flags.csv` | Cosine similarity of at least 0.90 flags extra candidates for inspection. These flags were retained in the fits. |
| How do the six methods compare? | `temporal_methods.csv`, `temporal_method_runs.csv`, `temporal_method_predictions.csv` | Start with the dataset and its reference support. The digit rule can only say same or revised. |
| Which edits are hard? | `temporal_triplets_by_seed.csv`, `contrast_examples.csv`, `paired_changes.csv` | A correct switch requires both the equivalent and the changed case to be right. Compare C minus B within the same seed. |
| How sensitive are the results to the seed? | `metrics_by_seed.csv`, `metrics_summary.csv`, `behaviour_by_seed.csv`, `behaviour_summary.csv` | These top-level files describe B. A and C use the corresponding files inside `model_A/` and `model_C/`. Standard deviations summarize seeds. |
| How does abstention affect coverage? | `threshold_curves.csv` | Compare answered divided by scored with correct divided by answered. The threshold sweep is descriptive. |
| Which forecasts missed? | `forecast_holdouts.csv`, `forecast_examples.csv` | Check the training transitions for each target. Smaller TVD means closer distributions. |

For a worked case, select a pair in [comparison examples](outputs/diagnostics/comparison_examples.csv), inspect its source text and page, then compare the seed decisions in the full prediction table. The [report](REPORT.md#worked-examples) explains examples of both success and failure.

## Additional checks

The following tests exercise the evaluation logic without training models. Run them from the project root after setting up the environment.

```powershell
.\.venv314\Scripts\python.exe -B -m unittest discover -s tests
```

For a future independent review, follow the [codebook](data/review/CODEBOOK.md) and inspect the input requirements in [09_evaluate.py](src/09_evaluate.py) before supplying `--independent-review` directly to that script. The results reported here use the existing language-model judgments. No new human labels or external evaluation datasets were added.

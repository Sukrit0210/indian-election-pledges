# What changes when a party repeats a pledge?

**A study of retrieval, numerical shortcuts and policy revisions in Indian election manifestos**

[Repository overview](README.md) · [Reproduction guide](EXPERIMENTS.md) · [Sources and literature](REFERENCES.md) · [Generated results](outputs/diagnostics/RESULTS.md)

## Summary

The clearest result is a trade-off. Giving MiniLM paired examples of equivalent wording and meaningful changes increased its success rate on a new paired test from **20.2% to 46.8%**. The gain appeared in all five main temporal runs. On a separate set of earlier controls, revision recall fell from **56.0% to 26.7%**.

Money illustrates why both tests matter. The augmented model learned to accept many equivalent expressions. Yet it often accepted a genuinely different amount as well. On the money tests, it got both decisions right only **1.1%** of the time. On negation tests, it got both right **99.3%** of the time.

These are controlled tests of model behaviour. The available original-text evidence is much smaller. A language model marked three of 35 scored pairs as revisions. Automatic mining added no decisive quantity revisions. The study therefore supports conclusions about sensitivity to wording and training choices. It leaves generalization to real policy changes open.

## 1. Research questions

1. Can a classifier reproduce weak pledge labels when it encounters a later election or an unfamiliar rule construction?
2. Can search recover an earlier commitment, and where does the complete pipeline lose relevant matches?
3. Does a comparison model treat any changed digit as a policy revision? Can it recognize a material change when all digits stay fixed?
4. Does training on pairs of equivalent and changed wording improve performance across seeds, election periods and parties?
5. How well does the previous election’s distribution of pledge topics predict the next one?

The first four questions concern language and measurement. The fifth is a secondary forecasting exercise. Determining whether a government delivered a promise would require separate evidence.

## 2. Corpus and units of analysis

The [source register](data/sources.csv) records edition URLs, file hashes, inclusion status and counts. The input is the same `master_passages.csv` used by the sentiment project. The local copies matched byte for byte. The sample retains the available text from each document, so longer manifestos contribute more statements.

| Party | Election years | Passages | Candidate statements | Adjacent transitions |
|---|---|---:|---:|---:|
| BJP | 2009, 2014, 2019, 2024 | 2,249 | 3,795 | 3 |
| Congress | 2009, 2014, 2019, 2024 | 1,857 | 3,315 | 3 |
| CPI(M) | 2009, 2014, 2019, 2024 | 2,193 | 3,005 | 3 |
| AIADMK | 2009, 2014, 2019 | 718 | 1,296 | 2 |
| DMK | 2014, 2019, 2024 | 975 | 1,635 | 2 |
| TMC | 2014, 2019, 2024 | 1,580 | 2,330 | 2 |
| **Total** | **21 English editions** | **9,572** | **15,376** | **15** |

The file listed under AIADMK 2024 in one archive matched the DMK document by checksum. The project requires a verified English edition. The [edition notes](data/edition_notes.md) explain this exclusion and the checks applied to other sources. OCR supplied 848 passages, or 8.9% of the corpus. This measures exposure to OCR, leaving the transcription error rate unknown.

[Sentence segmentation](src/01_build_quasi_sentences.py) uses pySBD and [clause rules](src/boundaries.py) to approximate a quasi-sentence, a short unit expressing one idea. The script flags lengths outside 5–90 words and skips certain short fragments and headings. A statement retains its parent passage, PDF page and character offsets. A fragment can still depend on adjacent text. The classifier reads only the selected statement or pair.

### How to read the labels

| Evidence | How the label is obtained | What the result measures |
|---|---|---|
| Weak pledge labels | Explicit commitment, action, past-record and descriptive rules | Agreement where the rules decide |
| Reviewed pairs | Prior language-model judgments on original statements | Agreement with a small, fallible reference |
| Retrieved and mined pairs | Conservative rules applied to original wording | Behaviour on selected repetitions and distinct commitments |
| Constructed controls and contrasts | A controlled transformation defines the expected answer | Sensitivity to a specified change |

These panels overlap in source material. Their sizes cannot be added to obtain an independent test-set size. Page numbers attached to constructed examples identify the original statement only.

## 3. Pledge detection

### Method

Four positive rules look for a party committing to an action, a future passive action, an action bullet or an action under a parent commitment. Two negative rules look for a past record or a description. The rules abstain when they conflict, lack evidence, or encounter certain headings or attributions.

The original detector learned from 1,906 decisive historical examples through 2019. It concatenates unigram and bigram TF-IDF features with frozen 384-dimensional MiniLM sentence embeddings. A class-weighted logistic regression estimates the probability of a pledge. The decision cutoff is 0.5. The vectorizer learns vocabulary on training statements only. [Detector implementation](src/03_detect_pledges.py)

Across all elections, rules decided 2,868 of 15,376 statements (18.7%). Forty triggered multiple votes, including five conflicts. The classifier assigned the pledge label to 9,215 statements overall and 2,686 in 2024. These are model outputs, not counts verified by readers. [Coverage](outputs/diagnostics/weak_supervision.csv) · [Rule-level counts](outputs/diagnostics/rule_diagnostics.csv)

### Agreement in 2024

Of 4,020 statements, 797 received a positive rule label, 165 received a negative label and 3,058 received neither. The table evaluates the same **962 decisive statements** for each method. Precision is the fraction of predicted pledges that the rules also call pledges. Recall is the fraction of rule-positive statements the detector finds.

| Method | Pledge precision | Pledge recall | Macro-F1 | Agreements |
|---|---:|---:|---:|---:|
| Training majority, always pledge | 0.828 | 1.000 | 0.453 | 797/962 |
| Commitment keywords | 0.997 | 0.863 | 0.836 | 851/962 |
| Original detector | 0.991 | 0.981 | 0.961 | 940/962 |
| Screened temporal detector | 0.990 | 0.977 | 0.954 | 936/962 |
| Strict temporal detector | 0.984 | 0.981 | 0.949 | 934/962 |

The keyword baseline rarely disagreed when it predicted a pledge, but it missed more positive cases. The original detector reached 97.7% agreement on the 23.9% of 2024 statements that the rules labelled. The remaining 76.1% have no reference here. [Baseline table](outputs/diagnostics/detector_baselines.csv)

### What happens when entire rules are withheld?

For each test, one positive and one negative rule were removed together. Training excluded historical examples that fired either rule, along with normalized repeats of test wording. Evaluation used 2024 statements with a single withheld vote. Two parent-commitment combinations lacked positive test cases and were left unscored.

| Withheld positive / negative rule | Test size | Detector precision | Detector recall | Detector F1 | Keyword F1 |
|---|---:|---:|---:|---:|---:|
| Action bullet / description | 181 | 0.937 | 0.802 | 0.864 | 0.035 |
| Action bullet / past record | 196 | 0.754 | 0.829 | 0.790 | 0.035 |
| Passive action / description | 302 | 0.956 | 0.659 | 0.781 | 1.000 |
| Passive action / past record | 317 | 0.869 | 0.944 | 0.905 | 0.996 |
| Party action / description | 521 | 1.000 | 0.965 | 0.982 | 1.000 |
| Party action / past record | 536 | 0.919 | 0.976 | 0.946 | 0.998 |

The detector found 89 of 111 action bullets when tested against descriptions. The keyword baseline found two. Conversely, future auxiliaries made the passive-action test easy for keywords. Withheld-rule testing exposes this dependence on wording. The examples still come from automatic rules and overlap across tests, so the rows are not independent estimates of human accuracy.

![F1 across six withheld-rule combinations](outputs/diagnostics/figures/10_rule_holdouts.png)

[Held-out rules](outputs/diagnostics/held_rule_metrics.csv) · [Individual decisions](outputs/diagnostics/held_rule_examples.csv) · [Source examples](outputs/diagnostics/detector_examples.csv)

## 4. Retrieval

The query is a later statement. The search pool contains the same party’s entire preceding manifesto, including earlier statements the detector would reject. BM25 ranks lexical matches. Dense search ranks normalized MiniLM embeddings by their dot product. Rank fusion adds a dense contribution of `1 / (30 + rank)` and the analogous BM25 term when its score is positive. An earlier reranking experiment applies a pretrained MS MARCO cross-encoder to the top 20 fused candidates. [Search](src/lookup.py) · [Reranking](src/12_retrieval_checks.py)

Hit@k counts a query once if a reference statement occurs among its first k candidates. Mean reciprocal rank (MRR) averages the reciprocal of the best reference rank. A filtered query contributes zero. The following figures use the full unfiltered pool.

| Panel | Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---:|---:|---:|---:|---:|
| 238 repetitions | BM25 | 0.983 | 0.996 | 0.996 | 0.996 | 0.990 |
| 238 repetitions | Dense | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 238 repetitions | Fusion | 0.992 | 1.000 | 1.000 | 1.000 | 0.996 |
| 7 reviewed matches | BM25 | 0.429 | 0.571 | 0.714 | 0.857 | 0.535 |
| 7 reviewed matches | Dense | 0.571 | 0.857 | 0.857 | 0.857 | 0.694 |
| 7 reviewed matches | Fusion | 0.429 | 0.857 | 0.857 | 1.000 | 0.659 |

Dense search recovered every normalized repetition at rank one. CPI(M) supplied 191 of the 238 queries. All three methods found every one of the 21 weak same-pledge queries at rank one. These easy, overlapping panels mainly test repeated wording. The stricter earlier exact-repeat panels used a 12-word minimum and contained 14 temporal or 67 pooled held-out-party queries.

On the seven reviewed cases, the fused top-five result was 6/7. Its descriptive 95% bootstrap interval was 0.625–1.000. Resampling whole parties 2,000 times preserves within-party dependence, but these cases cover just four parties. The reranker also found 6/7 before filtering. With the held-out-party filter, fusion recovered 174/238 repetitions and 4/7 reviewed matches. Many repeated statements may be descriptive.

**Where the original pipeline lost matches.** Eleven queries were reviewed. Four had no located predecessor. Of the remaining seven, the original detector blocked two, one fell outside the fused top five, and final selection missed two more. The pipeline selected the reference ID for 2/7. A correct ID alone does not establish the relation. Across all transitions, the original pipeline searched for 7,625 later statements and scored 38,125 top-five pairs.

[Retrieval metrics and intervals](outputs/diagnostics/retrieval_metrics.csv) · [All ranks](outputs/diagnostics/retrieval_queries.csv) · [Original challenge](outputs/diagnostics/retrieval_examples.csv) · [Earlier retrieval checks](outputs/retrieval_checks/summary.csv)

## 5. Comparing commitments

### Labels and architecture

The [codebook](data/review/CODEBOOK.md) distinguishes a repeated commitment (**same**), a material change to a recognizable commitment (**revised**) and separate or non-comparable commitments (**different**). A new three-class head replaces the single relevance output of the MS MARCO MiniLM cross-encoder. Joint encoding lets each token attend to the other statement. The model abstains with **unclear** when the maximum softmax score is below 0.65.

PyTorch updates the classifier, pooler and final three encoder layers for five epochs. The other encoder layers stay frozen. Training uses AdamW with learning rate 0.00004, batches of 16, a 256-token pair limit, gradient clipping at 1.0 and weighted cross-entropy. The class weight is `N / (3 × class count)`. The 0.65 threshold and epoch count remain fixed. [Trainer](src/07_train_cross_encoder.py) · [Seed loop](src/18_train_seeds.py)

### Training design

The main temporal split trains through 2019 and evaluates later targets from 2024. The strict version stops training at 2014. Each of six held-out-party folds trains on other parties through 2019 and evaluates the held-out party across available years. The strict and main temporal tests share examples. The held-out-party experiment measures cross-party transfer and can involve earlier targets.

| Configuration | How revision examples are constructed | Fits |
|---|---|---:|
| A · Numerical | 70 quantity edits and 245 numerical replacements for the qualitative changes | 5 |
| B · Mixed | 70 quantity edits plus 245 changes to beneficiaries, scope, deadlines or obligations | 40 |
| C · Paired contrasts | Replace 123 of B’s qualitative revisions and their 123 same counterparts with training-only contrasts | 40 |

Counts describing the training examples apply to the main temporal split. All three conditions use 1,363 pairs there, comprising 699 different, 349 same and 315 revised. The order, labels and underlying source IDs match across arms within each fold. A runs on the main split. B and C run on all eight splits. Each uses seeds 1, 7, 21, 42 and 99. This yields **85 new fits**. The comparison changes wording and edit composition together, so it cannot isolate the effect of any one template.

[Training composition](outputs/diagnostics/training_design.csv) · [Completed fits](outputs/diagnostics/progress.csv) · [Fold inventory](outputs/expanded_evaluation/folds.csv)

### Overlap checks

Both sides of training examples are screened by source ID, normalized text and word-trigram Jaccard similarity of at least 0.80 for texts of five or more tokens. A shared exclusion mask preserves matched training support. The experiment also checks that full normalized test qualifiers do not occur in training. Related phrases or semantic patterns can still recur.

The additional embedding audit flagged **27/1,363 temporal training pairs** from 11 unique source statements at cosine similarity of at least 0.90 to a held-out source. For example, the 2019 and 2024 Congress passages about restoring university autonomy scored 0.952. These flags remain in the reported training sets. They measure possible overlap before synthetic editing. A stricter screen would retain 1,336 temporal pairs. No retraining after that extra removal is claimed.

[Split checks](outputs/diagnostics/split_checks.csv) · [Embedding audit](outputs/diagnostics/embedding_overlap.csv) · [Flagged texts](outputs/diagnostics/temporal/semantic_flags.csv)

## 6. Did the model learn a numerical shortcut?

### Experimental test

Starting from 111 held-out statements, the script builds 398 triplets using two evaluation templates for each of seven change types. Each triplet compares an anchor against itself, an equivalent version and a materially changed version. The qualifiers are synthetic. The resulting 1,194 pairs are joined by 28 pairs of distinct actions in the same predicted topic. This gives **1,222 pairs** with 796 same, 398 revised and 28 different labels. They reuse the same sources.

A **correct switch** requires both the equivalent version to receive *same* and the changed version to receive *revised*. A model that always answers *same* can pass an identity check while failing every switch. A directional check separately asks whether the probability of *revised* increases on the material edit. A higher score can still fall short of the decision threshold.

The digit rule calls a pair *revised* if the ordered sequences of digit strings differ and *same* otherwise. It ignores changes without digits and cannot predict *different*. Frozen DeBERTa selects the relation description with the highest entailment score. Qwen receives the same definitions and answers by greedy generation. All six methods receive the same temporal inputs.

### Main temporal results

| Method | Macro-F1 | Revision precision | Revision recall | Numeric equivalents called same | Correct switches |
|---|---:|---:|---:|---:|---:|
| Digit rule | 0.376 | 0.483 | 0.291 | 0.0% | 0.0% |
| A · Numerical | 0.713 ± 0.009 | 0.574 ± 0.025 | 0.248 ± 0.036 | 34.1% | 7.5% |
| B · Mixed | 0.762 ± 0.028 | 0.601 ± 0.115 | 0.514 ± 0.160 | 31.0% | 20.2% |
| C · Paired contrasts | **0.849 ± 0.012** | **0.916 ± 0.041** | 0.527 ± 0.025 | **72.6%** | **46.8%** |
| Frozen DeBERTa | 0.175 | 0.380 | 0.553 | 0.0% | 0.0% |
| Frozen Qwen | 0.458 | 0.407 | 0.575 | 24.1% | 8.3% |

Macro-F1 averages the F1 scores of the three substantive labels, giving each class equal weight. The study reports it only when all three have reference support. An abstention on a decisive case counts as a miss. Precision divides correctly identified revisions by all revision calls. Recall divides them by the number of reference revisions. A missing denominator leaves the corresponding measure undefined. Means and sample SDs summarize defined values over seeds. Fixed methods have one result.

**Most of C’s improvement came from fewer false revision calls.** Precision rose from 0.601 to 0.916, while recall increased from 0.514 to 0.527. Qwen identified 229 of 398 revisions but made 563 revision calls overall. DeBERTa identified 220 and made 579 calls. These methods found more revisions than C on average at the cost of lower precision.

Model A agreed with the digit rule on 92.3% of the contrast pairs. Among the 282 material edits that preserved the digit sequence, A identified only 0.07% on average, compared with 41.4% for B and 61.1% for C. The pattern is consistent with reliance on numerical cues. Agreement alone cannot identify the internal rule a model learned.

![Performance of the three temporal training conditions](outputs/diagnostics/figures/04_training_comparison.png)

[All six methods](outputs/diagnostics/temporal_methods.csv) · [Per-seed denominators](outputs/diagnostics/temporal_method_runs.csv) · [Constructed test inputs](outputs/diagnostics/temporal/contrasts.csv)

### Performance by change type

The table reports the percentage of triplets with a correct switch, averaged over the five temporal seeds. The last column asks the easier question of whether C recognized the changed version on its own.

| Change | Triplets | A switch | B switch | C switch | C revision recall |
|---|---:|---:|---:|---:|---:|
| Negation | 60 | 0.0% | 15.0% | 99.3% | 99.3% |
| Geographic scope | 60 | 0.0% | 51.7% | 94.0% | 97.7% |
| Beneficiary | 60 | 0.0% | 36.7% | 44.3% | 53.3% |
| Strength of commitment | 60 | 0.0% | 3.3% | 34.7% | 34.7% |
| Deadline | 60 | 46.3% | 20.3% | 34.7% | 55.0% |
| Obligation | 42 | 0.0% | 4.8% | 3.3% | 3.3% |
| Money | 56 | 3.9% | 3.9% | 1.1% | 7.9% |

The combined numerical-equivalence measure above includes 116 money and duration restatements. Its improvement coexisted with very low sensitivity to changed amounts. On obligation, C increased the revision probability in 63.8% of triplets, yet made the correct switch in just 3.3%. Recognizing some difference in wording and assigning the expected class are separate outcomes.

[Model A behaviour](outputs/diagnostics/model_A/behaviour_summary.csv) · [Model B behaviour](outputs/diagnostics/behaviour_summary.csv) · [Model C behaviour](outputs/diagnostics/model_C/behaviour_summary.csv) · [Pair-level decisions](outputs/diagnostics/temporal_method_predictions.csv)

### Stability across splits and seeds

| Split | Triplets | B switch | C switch | Paired C − B, percentage points | Seeds favouring C |
|---|---:|---:|---:|---:|---:|
| Temporal | 398 | 20.2% | 46.8% | +26.6 ± 5.9 | 5/5 |
| Strict temporal | 398 | 21.6% | 38.5% | +16.9 ± 17.5 | 4/5 |
| Held-out parties, pooled | 1,328 | 19.8% | 41.9% | +22.1 ± 16.0 | 4/5 |

For each seed, the held-out-party score pools the six sets of predictions before calculating a rate. The comparison subtracts B’s result from C’s for that seed. The larger standard deviations on the other splits show that the gain is less stable. Five seeds measure training variability on fixed data. They do not supply five independent samples of Indian elections.

### A conflicting result on earlier controls

The earlier control panel contains 111 material changes, 111 same comparisons and 28 distinct actions in the temporal split. Its four change families use different wording from the new contrast panel. On this panel the ordering of B and C reverses.

| Split | New contrasts, B macro-F1 | New contrasts, C macro-F1 | Earlier controls, B macro-F1 | Earlier controls, C macro-F1 |
|---|---:|---:|---:|---:|
| Temporal | 0.762 ± 0.028 | 0.849 ± 0.012 | **0.847 ± 0.073** | 0.716 ± 0.007 |
| Strict temporal | 0.759 ± 0.018 | 0.797 ± 0.134 | **0.852 ± 0.096** | 0.754 ± 0.087 |
| Held-out parties, pooled | 0.760 ± 0.016 | 0.835 ± 0.052 | **0.874 ± 0.038** | 0.758 ± 0.042 |

On the earlier temporal controls, B found 56.0% of revisions compared with 26.7% for C. Both panels reuse some of the same source statements. Different wording and family composition provide a plausible explanation for the reversal. The design cannot separate their effects. The results give no basis for naming a universally best model.

[Paired differences](outputs/diagnostics/paired_changes.csv) · [B metrics](outputs/diagnostics/metrics_summary.csv) · [C metrics](outputs/diagnostics/model_C/metrics_summary.csv) · [Seed plot](outputs/diagnostics/figures/06_seeds.png)

## 7. Evidence from original manifestos

### Three sources of evidence

| Panel | Temporal result | What is still unknown |
|---|---|---|
| Retrieved candidates | Of 275 original pairs, rules labelled 11 same and 55 different, leaving 209 uncertain. All three MiniLM conditions matched all 66 decisive labels. | No reference revisions were available for recall. |
| Independent search by wording | Of 55 temporal candidate pairs, 46 were uncertain. Deduplication left eight weak same pairs and zero revisions. | How often parties actually altered quantities. |
| Language-model review | Of 38 unique pairs, 35 were decisive, comprising 25 different, seven same and three revised. | Whether independent readers would agree with those judgments. |

The wording search scans consecutive elections within each party without using retrieval rank. It matches normalized repetitions or masks typed numerical quantities and checks the surrounding wording. Both statements must have positive pledge votes for a decisive label. Across all years the search yielded 240 candidate pairs, all normalized repetitions. There were 21 positive-pledge matches and 20 distinct same pairs after deduplication. No eligible quantity change emerged. This is a limit of the search strategy. Changes accompanied by other wording changes are easily missed.

The six held-out-party retrieval samples contain 320 original pairs with 84 decisive weak labels and 236 uncertain cases. A separate earlier audit flagged 51 possible changes for further inspection, including 17 from 2019 to 2024. These remain uncertain. [Mined counts](outputs/diagnostics/mined_counts.csv) · [Candidate wording](outputs/diagnostics/mined_candidates.csv) · [Earlier candidate spans](outputs/expanded_evaluation/revision_candidates.csv)

### Reviewed test pairs

| Method | Macro-F1 on 35 decisive pairs | Revision recall |
|---|---:|---:|
| Digit rule | 0.224 | 2/3 |
| A · Numerical | 0.590 ± 0.036 | 0.0% mean |
| B · Mixed | 0.602 ± 0.044 | 6.7% mean |
| C · Paired contrasts | 0.642 ± 0.101 | 6.7% mean |
| Frozen DeBERTa | 0.313 | 2/3 |
| Frozen Qwen | 0.560 | 1/3 |

B and C both recognized exactly one revision at seed 21 and zero at each other seed. Both found the same CPI(M) pair. C’s revision precision was defined for only one seed. Reporting that single precision as evidence of reliability would be misleading. A difference of one pair moves single-run recall by 33.3 percentage points. [Reviewed cases](outputs/diagnostics/comparison_examples.csv) · [All decisions by seed](outputs/diagnostics/temporal_method_predictions.csv)

## Worked examples

### Original statements

**A paraphrase recovered at rank one.** Congress 2019, p. 11 says “Application fees for government examinations and government posts will be abolished.” Congress 2024, p. 12 says “We will abolish application fees for government examinations and government posts.” The shift from passive to active voice leaves the action and target intact. All three search methods ranked the earlier statement first. The original pipeline selected it as *same*.

**A change of action.** CPI(M) moved from “Passing the Rights of Transgender Persons Bill, 2014” in 2019, p. 27, to “Amend the Transgender Persons (Protection of Rights) Act, 2019” in 2024, p. 52. The reference treats passage and amendment as different stages of a recognizable policy commitment. The original model abstained. Only one seed of B and C identified the revision. The changed years would also trigger the digit rule without requiring it to interpret either action.

**An ambiguous comparison.** DMK 2019, p. 62 proposed free train travel for students. DMK 2024, p. 32 proposed reinstating concessions for several groups, including students. The reference called this *revised*. Every seed of A, B and C said *different*. Both the eligible population and the benefit changed. A reader could reasonably ask whether the same policy instrument continued. The DMK tax-sharing example on pp. 27 and 29 raises a similar issue because the denominators may differ.

**A detection failure before retrieval.** A BJP 2024 statement on the Uniform Civil Code (p. 57) had a 2019 counterpart (p. 37) ranked first by all three unfiltered methods. The original detector blocked the later statement. Improving the ranking alone would leave that error untouched.

**A passage with two time frames.** TMC 2024, p. 62 describes the previous reach of a girls’ education scheme before proposing an annual transfer of ₹1,000. The passive-action rule labelled it a pledge. The screened temporal detector gave it a pledge probability of 0.284. A retrospective introduction and a future commitment occur in the same unit, illustrating why clause boundaries matter. This example cannot establish which words caused the score.

[Search examples](outputs/diagnostics/retrieval_examples.csv) · [Detector examples](outputs/diagnostics/detector_examples.csv) · [Review notes](data/review/test_reference.csv)

### Controlled edits added to original statements

The following phrases were added by the experiment. **The amounts and extra promises below are synthetic.** The cited pages locate only the underlying source statements.

| Source anchor | Controlled comparison | Outcome |
|---|---|---|
| BJP 2024, p. 52, smart grids | “Funding will total ₹1 crore.” → “Funding will total ₹10 million.” → “Funding will total ₹20 million.” | C called both alternatives same in all five seeds. It preserved equivalence but missed the doubled amount. |
| BJP 2024, p. 15, programme expansion | “We will introduce a public review.” → “We will not introduce a public review.” | C detected the revision in 5/5 seeds. A and B detected it in 0/5. |
| TMC 2024, p. 49, tap water | “We will provide implementation grants.” → “We will consider providing implementation grants.” | C detected the weaker commitment in 4/5 seeds. A and B missed it in all five. |
| Congress 2024, p. 23, bail legislation | “Institutions may participate.” → “Institutions are required to participate.” | All three MiniLM conditions missed the modal change in every seed. Both frozen models called it revised. |

The bail example also exposes a limitation of appending qualifiers. The new sentence may fit the original context poorly. Results describe behaviour on controlled wording and may depend on how natural the added sentence sounds. [Inputs and all model decisions](outputs/diagnostics/temporal_method_predictions.csv)

## 8. Abstention and earlier comparison results

### How much does a higher threshold buy?

The classifier can decline to decide. Coverage is the fraction of pairs it answers. Selective agreement is the fraction of those answers that match the reference. The table pools C’s predictions for 1,222 temporal contrast pairs across five seeds. That gives 6,110 decisions on the same examples, with dependence both across seeds and within source statements.

| Minimum probability | Answered | Matches | Coverage | Agreement among answers |
|---:|---:|---:|---:|---:|
| 0.50 | 6,110 | 5,071 | 100.0% | 83.0% |
| 0.65 | 5,856 | 4,945 | 95.8% | 84.4% |
| 0.90 | 5,114 | 4,412 | 83.7% | 86.3% |
| 0.95 | 3,628 | 3,142 | 59.4% | 86.6% |
| 0.99 | 140 | 140 | 2.3% | 100.0% |

Raising the threshold from 0.65 to 0.95 discards 2,228 answers for a gain of about two percentage points in agreement. At 0.99 the classifier answers very few examples. The main experiments retain the original 0.65 cutoff. This sensitivity check gives no evidence that the probabilities are calibrated on genuine revisions or that this cutoff is optimal.

![Agreement and the fraction of pairs answered as the threshold varies](outputs/diagnostics/figures/07_coverage.png)

[Threshold data by method, seed and panel](outputs/diagnostics/threshold_curves.csv)

### How the original run relates to this experiment

The original comparison pipeline used seed 88. Screening removed 92 of 2,063 training pairs, including 78 sharing an ID, two with matching normalized text and 12 with high word-trigram overlap. The remaining 1,971 consisted of 820 same, 684 different and 467 revised pairs. All 467 revisions were constructed quantity changes. This earlier model used a different training sample from condition A.

| Original evaluation | Correct | Macro-F1 | Revisions identified |
|---|---:|---:|---:|
| Earlier pilot | 32/37 | 0.710 | 1/4 |
| 2019–2024 test | 30/35 | 0.592 | 0/3 |

One test decision was unclear. The model recovered no reviewed test revision with overlapping evidence on both sides. An earlier mixed training experiment contained 413 quantity edits, five scope edits and one instrument change among 1,883 pairs. Its test macro-F1 was 0.586. This small change in the training mix motivated the matched experiment.

A separate single-seed expanded run reached 0.844 macro-F1 on 250 constructed controls. It detected 59 of 111 revisions, including 30/30 beneficiary changes, 19/30 deadline changes, 10/30 scope changes and 0/21 changes in obligation. That breakdown explains why the new study tests each kind of change separately.

**What did the highlighted words establish?** The original pipeline flagged 32 selected 2024 matches as revised. An earlier review examined 16. It judged seven revised, five same, three different and one unclear. The highlighted text supported the change in only four of the seven judged revisions. Sixteen pairs still await review. This selected sample cannot establish the precision of the full pipeline.

[Original split audit](outputs/comparison/training_pairs_split_audit.csv) · [Original evaluation](outputs/comparison/evaluation.json) · [Earlier baselines](outputs/baseline_comparison/metrics.csv) · [Expanded split results](outputs/expanded_evaluation/comparison_metrics.csv) · [Evidence audit](outputs/figures/05_revision_audit.csv)

## 9. Forecasting the distribution of pledge topics

The forecast asks how much of a party’s next manifesto will concern each policy topic, measured as a share of its detected pledges. It does not predict whether a particular promise will return or be fulfilled.

The frozen ManifestoBERTa classifier assigns one of 56 policy categories to each detected pledge. **Persistence** copies the last distribution. The trend model adds a fraction of the change between the two preceding elections, clips negative shares to zero and rescales the distribution to sum to one.

`forecast = last share + α × (last share − previous share)`

Error is total variation distance (TVD), half the sum of absolute differences between predicted and observed shares across all categories. Zero indicates matching distributions. A TVD of 0.186 means 18.6% of the probability mass would have to move between categories to make the distributions match.

### Choosing the trend weight

Four parties had the history needed to predict 2019 from 2009 and 2014. For each held-out party transition, the experiment used the other three to choose among α = 0, 0.25, 0.5 and 1. All four folds chose zero. Mean held-out TVD was 0.199 for persistence and 0.262 for the half-trend. Using all four historical checks to choose a weight for 2024 also selected zero.

| Party in 2024 | Persistence TVD | Half-trend TVD |
|---|---:|---:|
| BJP | 0.149 | 0.195 |
| Congress | 0.154 | 0.162 |
| CPI(M) | 0.124 | 0.134 |
| DMK | 0.297 | 0.362 |
| TMC | 0.206 | 0.223 |
| **Unweighted mean** | **0.186** | **0.215** |

Persistence had the lower error for each party, yet both methods missed important changes. For DMK, 31.44% of detected 2024 pledges fell under Technology and Infrastructure. Persistence predicted 11.90% and the half-trend predicted 9.90%. Extending the earlier decline moved the prediction farther from the observed rise.

![Comparison of 2024 forecast errors](outputs/figures/06_forecast.png)

These are retrospective checks using the pipeline’s detected pledges and topic assignments. The historical exercise reuses the detector rather than refitting it at every election. Four historical transitions give little information for choosing a trend. The 2029 estimates are scenarios without observed outcomes.

[Held-out transitions](outputs/diagnostics/forecast_holdouts.csv) · [Party examples](outputs/diagnostics/forecast_examples.csv) · [Topic-level forecasts](outputs/pledges/topic_forecasts.csv)

## 10. Limitations and future work

- **Reference quality.** Rules, controlled edits and language-model judgments answer different questions. None supplies an independent human estimate of accuracy on Indian pledges. A follow-up study should have independent readers judge both retrieval and revision, record disagreements and mark the words that justify each change.
- **Selection.** Exact repeats favour lexical search. Requiring matching wording around an amount can exclude real revisions. Sample paraphrases, changed instruments, new beneficiaries and commitments with no predecessor, including pairs outside the highest search ranks.
- **Dependence.** Hundreds of edited pairs share a much smaller number of source statements. Seeds measure training variability. More seeds cannot supply new real revisions. Future uncertainty estimates should group examples by source and party election.
- **Coverage.** English editions cover six parties unevenly. OCR, segmentation and weak pledge detection can affect every later stage. Missing documents cannot establish that a party abandoned a policy.
- **Generalization.** The overlap audit flags possible semantic matches left in training. A stricter rerun could remove these before fitting and evaluate entirely new change types. The results here describe the recorded screening procedure.

## 11. Conclusion

The clearest result is that **the choice of training examples changed which policy edits the model could distinguish**. Pairing equivalent wording with substantive changes raised the correct paired decision rate from 20.2% to 46.8%. Gains concentrated in negation and geographic scope. The same model lost ground on the older controls and often missed monetary and obligation changes.

For original manifestos, search frequently found a plausible predecessor, but the comparison stage could still discard it or misread the change. Only three reviewed revisions were available. These results support using the pipeline to find candidates for inspection. They leave open whether paired training improves detection of real policy revisions.

For topic forecasts, the simple carry-forward baseline beat extrapolation for all five parties in 2024. The DMK example shows why even that baseline can miss a major change in emphasis.

[Reproduction guide](EXPERIMENTS.md) · [Research and model references](REFERENCES.md) · [Generated results](outputs/diagnostics/RESULTS.md)

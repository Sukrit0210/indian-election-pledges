# Reading the pledge results

The main question is whether MiniLM can distinguish a rewording from a material change to a commitment. All new examples come from the Indian corpus or from labelled edits to held-out Indian statements. The references come from rules, prior language-model review or controlled construction. None establishes independent human accuracy.

## Does changing the training data help?

All models see the same temporal evaluation pairs. Model A uses numerical revisions, B uses mixed edits and C replaces a subset of B’s examples with paired training contrasts. The three arms have identical training class counts and source IDs. The digit rule predicts revised when the sequences of digit strings differ and same otherwise. It cannot predict different. DeBERTa and Qwen are frozen. The next table uses controlled contrasts and distinct-action pairs.

| Method | Macro-F1 | Revision precision | Revision recall | Equivalent number correct | Obligation recall | Correct switch |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.713 ± 0.009 | 0.574 ± 0.025 | 0.248 ± 0.036 | 0.341 ± 0.117 | 0.000 ± 0.000 | 0.075 ± 0.013 |
| B | 0.762 ± 0.028 | 0.601 ± 0.115 | 0.514 ± 0.160 | 0.310 ± 0.182 | 0.048 ± 0.069 | 0.202 ± 0.051 |
| C | 0.849 ± 0.012 | 0.916 ± 0.041 | 0.527 ± 0.025 | 0.726 ± 0.299 | 0.033 ± 0.049 | 0.468 ± 0.050 |
| deberta | 0.175 | 0.380 | 0.553 | 0.000 | 0.714 | 0.000 |
| digits | 0.376 | 0.483 | 0.291 | 0.000 | 0.000 | 0.000 |
| qwen | 0.458 | 0.407 | 0.575 | 0.241 | 1.000 | 0.083 |

Model A is a matched numerical training condition. It is distinct from the earlier archived run. Five-seed entries use the mean and sample standard deviation. Fixed methods have one result. Check the two diagnostic columns separately. Similarity to a simple rule alone cannot establish how a model reasons.

- **lopo_pooled** — C minus B averaged +22.1 percentage points on the paired switch test (SD 16.0 points). C scored higher in 4/5 seeds, with 0 ties.
- **strict_temporal** — C minus B averaged +16.9 percentage points on the paired switch test (SD 17.5 points). C scored higher in 4/5 seeds, with 0 ties.
- **temporal** — C minus B averaged +26.6 percentage points on the paired switch test (SD 5.9 points). C scored higher in 5/5 seeds, with 0 ties.

A positive difference supports improved performance on these constructed examples. Transfer to natural revisions requires separate evidence. C mixes several training changes, so this comparison cannot isolate the effect of one particular template.

![Training comparison](figures/04_training_comparison.png)

![Shortcut checks](figures/05_shortcuts.png)

### Where the methods disagree

Each example is first by stable hash within its outcome. The page identifies the underlying statement. The model inputs below include synthetic edits. Counts give the number of seeds matching the constructed label.

**C gained · commitment · TMC-2024-p049-b003-i001-q001, p. 49**

> All households will be provided access to tap drinking water connections. We will provide implementation grants.
>
> All households will be provided access to tap drinking water connections. We will consider providing implementation grants.

Expected **revised**. The digit rule said same, DeBERTa said different and Qwen said revised. Correct runs were A 0/5, B 0/5 and C 4/5.

**C lost · beneficiary · TMC-2024-p049-b005-i001-q001, p. 49**

> Dignified housing will be provided to India and Bengal’s poor. The benefit is reserved for graduates.
>
> Dignified housing will be provided to India and Bengal’s poor. Only school pupils can receive the benefit.

Expected **revised**. The digit rule said same, DeBERTa said different and Qwen said different. Correct runs were A 0/5, B 4/5 and C 3/5.

**Both missed · obligation · INC-2024-p023-b008-i002-q001, p. 23**

> We promise to enact a law on bail that will incorporate the principle that ‘bail is the rule, jail is the exception’ in all criminal laws. Institutions may participate.
>
> We promise to enact a law on bail that will incorporate the principle that ‘bail is the rule, jail is the exception’ in all criminal laws. Institutions are required to participate.

Expected **revised**. The digit rule said same, DeBERTa said revised and Qwen said revised. Correct runs were A 0/5, B 0/5 and C 0/5.

**Both succeeded · scope · BJP-2024-p015-b008-i001-q002, p. 15**

> We will continue this and expand the programme. Coverage extends to every district.
>
> We will continue this and expand the programme. Only coastal districts are covered.

Expected **revised**. The digit rule said same, DeBERTa said revised and Qwen said different. Correct runs were A 0/5, B 5/5 and C 5/5.

### Natural pairs and uncertainty

Matching 2019 to 2024 yielded 55 candidate pairs. After pledge screening and deduplication, 8 were weak same pairs and 0 were weak quantity revisions. This search covers changes to an aligned amount, duration or other supported quantity. It cannot validate a beneficiary or obligation change. Pairs may also occur in other panels.

No eligible temporal quantity revisions were found. Natural revision recall is undefined.

The threshold curves are descriptive. Coverage is the fraction answered and selective agreement is the fraction of answers matching the available reference. The main threshold stays fixed at 0.65. A panel with no scored pairs has no curve.

![Threshold sensitivity](figures/07_coverage.png)

### Detection, retrieval and forecasts

Each detector check excludes one positive and one negative rule from historical training. Only 2024 statements exclusively labelled by the withheld rules enter evaluation. Rule pairs with missing classes are flagged. Overlapping test samples should not be pooled. Shared vocabulary can still make the check optimistic.

| Withheld positive / negative | Scored | Pledge precision | Pledge recall |
|---|---:|---:|---:|
| action_bullet / descriptive | 181 | 0.937 | 0.802 |
| action_bullet / past_record | 196 | 0.754 | 0.829 |
| future_policy_action / descriptive | 302 | 0.956 | 0.659 |
| future_policy_action / past_record | 317 | 0.869 | 0.944 |
| party_action / descriptive | 521 | 1.000 | 0.965 |
| party_action / past_record | 536 | 0.919 | 0.976 |

![Withheld rules](figures/10_rule_holdouts.png)

Retrieval searches the full preceding same-party manifesto. Exact repeats include statements without pledge labels. The weak same and quantity panels require pledge votes on both sides. Panels overlap. A rank of zero records a filtered query and contributes zero to every metric. MRR averages the reciprocal of the best reference rank. The 95% intervals resample whole parties 2,000 times. With so few parties, they describe sensitivity and can collapse on easy queries. One-party panels have no interval.

| Panel, all years | Method | Queries | Hit@5 before filter | MRR before filter |
|---|---|---:|---:|---:|
| repeat | bm25 | 238 | 0.996 | 0.990 |
| repeat | dense | 238 | 1.000 | 1.000 |
| repeat | fusion | 238 | 1.000 | 0.996 |
| reviewed | bm25 | 7 | 0.714 | 0.535 |
| reviewed | dense | 7 | 0.857 | 0.694 |
| reviewed | fusion | 7 | 0.857 | 0.659 |
| weak_same | bm25 | 21 | 1.000 | 1.000 |
| weak_same | dense | 21 | 1.000 | 1.000 |
| weak_same | fusion | 21 | 1.000 | 1.000 |

![Retrieval at k](figures/08_retrieval.png)

The temporal embedding audit flagged 27 of 1363 training pairs after the existing screen. This uses the MiniLM embeddings of the source statements, before adding any synthetic wording. Flags at cosine ≥ 0.90 identify possible overlap. They remain in training and can include genuinely distinct commitments.

![Embedding flags](figures/09_embedding_overlap.png)

![Seed variation](figures/06_seeds.png)

- **historical_holdout** — 4 transitions. Mean TVD was 0.199 for persistence, 0.262 for half trend and 0.199 for the selected trend.
- **2024_backtest** — 5 transitions. Mean TVD was 0.186 for persistence, 0.215 for half trend and 0.186 for the selected trend.

The historical check leaves out one party transition at a time. The 2024 backtest uses only earlier targets to choose the trend weight. Topic shares come from the original detector, so this is a descriptive sensitivity check.

[All methods](temporal_methods.csv) · [Predictions and source texts](temporal_method_predictions.csv) · [Paired changes](paired_changes.csv) · [Mined candidates](mined_candidates.csv) · [Retrieval intervals](retrieval_metrics.csv) · [Held-out rules](held_rule_metrics.csv) · [Thresholds](threshold_curves.csv) · [Forecast folds](forecast_holdouts.csv)

## Supporting evidence for the mixed model (B) and original pipeline

## 1. Which statements get a pledge label?

The rules decided 962 of 4020 statements in 2024. They abstained on 3058. These estimates describe only the decided subset.

| Training split | Method | Pledge precision | Pledge recall | Agreements | Share | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| original | train_majority | 0.828 | 1.000 | 797/962 | 82.8% | 0.453 |
| original | keywords | 0.997 | 0.863 | 851/962 | 88.5% | 0.836 |
| original | detector | 0.991 | 0.981 | 940/962 | 97.7% | 0.961 |
| temporal | train_majority | 0.828 | 1.000 | 797/962 | 82.8% | 0.453 |
| temporal | keywords | 0.997 | 0.863 | 851/962 | 88.5% | 0.836 |
| temporal | detector | 0.990 | 0.977 | 936/962 | 97.3% | 0.954 |
| strict_temporal | train_majority | 0.828 | 1.000 | 797/962 | 82.8% | 0.453 |
| strict_temporal | keywords | 0.997 | 0.863 | 851/962 | 88.5% | 0.836 |
| strict_temporal | detector | 0.984 | 0.981 | 934/962 | 97.1% | 0.949 |

Across all years, 40 statements triggered multiple rules. Of these, 5 received opposing votes. A blocked attribution or heading is counted separately. A high majority score can follow simply from one label being frequent. The detector learns these rules indirectly.

![Detector agreement](figures/01_detector_agreement.png)

Examples below use the first saved case per outcome in a fixed hash ordering.

- **TMC-2024, p. 68** — “To enable youth to economically support themselves and more strongly incentivize retention in skill-development courses once enrolled, they will be provided a suitable monthly stipend, so that they can “earn as they learn”.” Rules gave `pledge` (future_policy_action). The keyword baseline gave pledge and the temporal detector gave pledge (pledge score 0.785).
- **CPIM-2024, p. 12** — “In 2023-24 around 9.84 crore households had opted to work under MGNREGA in spite of the hard work and low wages, reflecting the dearth of alternative employment.” Rules gave `non_pledge` (descriptive). The keyword baseline gave non_pledge and the temporal detector gave non_pledge (pledge score 0.148).
- **TMC-2024, p. 62** — “Learning from the success of Bengal’s UN-award winning Kanyashree Prakalpa, which has uplifted over 85 Lakh girls from poor families out of poverty and away from the scourge of premature marriage and helped them get educated, an annual conditional cash transfer of ₹1,000 will be provided to all girls aged 13 to 18 years for every year that they remain enrolled in school and unmarried.” Rules gave `pledge` (future_policy_action). The keyword baseline gave pledge and the temporal detector gave non_pledge (pledge score 0.284).
- **TMC-2024, p. 13** — “A proposal to do so has already been approved by the State Legislature, and was sent to the Union Government, before its authoritarian rejection in 2018.” Rules gave `non_pledge` (descriptive). The keyword baseline gave non_pledge and the temporal detector gave pledge (pledge score 0.519).
- **CPIM-2024, p. 26** — “and allow greater fiscal flexibility for revenue raising by states.” Rules gave `abstain` (no_vote). The keyword baseline gave non_pledge and the temporal detector gave pledge (pledge score 0.891).

[All detector examples](detector_examples.csv) · [Rule coverage](rule_diagnostics.csv)

## 2. Where are earlier commitments lost?

Of 7 queries with an earlier reference, fusion retrieved 6 in the first five before filtering. The filter blocked 2 queries. Another 1 missed the top five and 2 lost the match during final selection. The pipeline selected the reference ID for 2/7. The 4 other queries have no located predecessor and stay outside this denominator. Matching the ID alone does not establish the relation.

- **matched id** — INC-2024, p. 12. “We will abolish application fees for government examinations and government posts.” Earlier wording from INC-2019, p. 11 — “Application fees for government examinations and government posts will be abolished.” Best ranks before filtering were 1 for BM25, 1 for dense search and 1 for fusion.
- **blocked by filter** — BJP-2024, p. 57. “BJP believes that there cannot be gender equality till such time Bharat adopts a Uniform Civil Code, which protects the rights of all women, and the BJP reiterates its stand to draw a Uniform Civil Code, drawing upon the best traditions and harmonising them with the modern times.” Earlier wording from BJP-2019, p. 37 — “BJP believes that there cannot be gender equality till such time India adopts a Uniform Civil Code, which protects the rights of all women, and the BJP reiterates its stand to draft a Uniform Civil Code, drawing upon the best traditions and harmonizing them with the modern times.” Best ranks before filtering were 1 for BM25, 1 for dense search and 1 for fusion.
- **outside top five** — DMK-2024, p. 14. “The completion of the Sethusamudram Project, to ensure the economic development of southern Tamil Nadu and to secure the nation's safety, will be a priority for the new government formed in the union, promising decisive actions.” Earlier wording from DMK-2019 | DMK-2019, p. 57 | 57 — “e With the Centre filing affidavit favouring restoration of project works, the DMK will urge to create a congenial atmosphere for recommencing the work by expediting disposal of the case pending in the apex court, and help the development of southern districts.  /  Since 2009, the DMK had been continuously urging the Centre to take required steps to expeditiously execute this without delay and defeat the evil designs ofreactionary forces.” Best ranks before filtering were 9 for BM25, 43 for dense search and 9 for fusion.
- **selection miss** — INC-2024, p. 12. “Congress guarantees a new Right to Apprenticeship Act to provide a one year apprenticeship with a private or a public sector company to every diploma holder or college graduate below the age of 25.” Earlier wording from INC-2019, p. 12 — “Congress will require businesses employing 100 persons or more to start an apprenticeship” Best ranks before filtering were 19 for BM25, 1 for dense search and 2 for fusion.

[Query-level decisions and ranks](retrieval_examples.csv)

## 3. How stable are the comparisons?

Each split uses five epochs per seed (1, 7, 21, 42, 99). The tables show means ± sample SD. Variation reflects changes in initialization, dropout and batch ordering on fixed data. It does not measure uncertainty across elections. The held-out-party row pools predictions within each seed.

| Split | Panel | Scored / total | Revisions | Macro-F1 | Revision precision | Revision recall |
|---|---|---:|---:|---:|---:|---:|
| lopo_pooled | contrasts | 4046/4046 | 1328 | 0.760 ± 0.016 | 0.553 ± 0.064 | 0.526 ± 0.059 |
| lopo_pooled | controlled | 780/780 | 359 | 0.874 ± 0.038 | 0.982 ± 0.020 | 0.647 ± 0.098 |
| lopo_pooled | mined | 20/20 | 0 | — | — | — |
| lopo_pooled | natural | 84/320 | 0 | — | 0.000 ± 0.000 (4 defined) | — |
| lopo_pooled | reviewed | 35/38 | 3 | 0.609 ± 0.044 | 0.167 ± 0.236 (2 defined) | 0.067 ± 0.149 |
| strict_temporal | contrasts | 1222/1222 | 398 | 0.759 ± 0.018 | 0.584 ± 0.111 | 0.501 ± 0.129 |
| strict_temporal | controlled | 250/250 | 111 | 0.852 ± 0.096 | 0.998 ± 0.005 | 0.584 ± 0.247 |
| strict_temporal | mined | 8/8 | 0 | — | — | — |
| strict_temporal | natural | 66/275 | 0 | — | 0.000 (1 defined) | — |
| strict_temporal | reviewed | 35/38 | 3 | 0.637 ± 0.098 | 0.333 ± 0.471 (4 defined) | 0.133 ± 0.183 |
| temporal | contrasts | 1222/1222 | 398 | 0.762 ± 0.028 | 0.601 ± 0.115 | 0.514 ± 0.160 |
| temporal | controlled | 250/250 | 111 | 0.847 ± 0.073 | 1.000 ± 0.000 | 0.560 ± 0.189 |
| temporal | mined | 8/8 | 0 | — | — | — |
| temporal | natural | 66/275 | 0 | — | — | — |
| temporal | reviewed | 35/38 | 3 | 0.602 ± 0.044 | 0.083 ± 0.167 (4 defined) | 0.067 ± 0.149 |

The natural panel uses weak rules on retrieved pairs. The reviewed panel uses the small earlier language-model review of original texts. Controlled pairs use the previous construction rules. Contrasts repeat anchors with new wording. These panels can share sources and must be interpreted separately. A dash means undefined. Macro-F1 requires all three reference classes. Revision precision asks how often a revision call matched the reference. Recall asks what fraction of reference revisions were found. A model abstention on a decisive reference counts as a miss. Uncertain references are excluded.

![Recall by type](figures/02_revision_recall.png)

### Original manifesto examples

These are all reference revisions plus one example of each other observed outcome from the original run. The reference notes describe a reading of the texts and cannot establish the model’s reasoning.

**CPIM-2019, p. 15 → CPIM-2024, p. 61**

> Revival of Agriculture In order to reverse the agrarian crisis, make agriculture remunerative and ensure enhanced incomes of the peasantry, the CPI(M) proposes steps to:
>
> Provide requisite mission-mode R&D funding for identified sectors of the ‘4th Industrial Revolution’ such as Artificial Intelligence (AI), Internet of Things (IoT), bio and nanotechnology etc; also focus on agricultural research to break monopolies of MNCs and enable climate-resilient agriculture/ horticulture.

The reference label was **different**. General agrarian objective versus R&D funding. The original screened MiniLM predicted **different**, the rule gave different, Qwen gave different and DeBERTa gave different. Of the five new temporal fits, 0 predicted revised and 0 abstained.

**INC-2019, p. 50 → INC-2024, p. 8**

> The Prohibition of Manual Scavenging Act, 2013 will be strictly implemented and any person employing anyone for manual scavenging shall be punished.
>
> The Prohibition of Manual Scavenging Act, 2013, will be strictly implemented and any person employing anyone for manual scavenging shall be punished.

The reference label was **same**. Same act and enforcement pledge. The original screened MiniLM predicted **same**, the rule gave same, Qwen gave same and DeBERTa gave revised. Of the five new temporal fits, 0 predicted revised and 0 abstained.

**DMK-2019, p. 62 → DMK-2024, p. 32**

> With a view to helping poor students who travel by train to their educational institutions, all school and college students will be provided with free train travel facility.
>
> Concessions previously provided in the railway sector to senior citizens, persons with disabilities, transgender people and students will be reinstated.

The reference label was **revised**. Student free travel becomes reinstatement of concessions for multiple groups. The original screened MiniLM predicted **different**, the rule gave different, Qwen gave different and DeBERTa gave revised. Of the five new temporal fits, 0 predicted revised and 0 abstained.

**CPIM-2019, p. 26 → CPIM-2024, p. 50**

> Act 2006, in full; amending the Act to include other traditional forest dwellers with 1980 as the cut-off year; no eviction of Adivasis from their habitat.
>
> amending the Act to include other traditional forest dwellers with 1980 as the cut-off year; no eviction of Adivasis from their habitat.

The reference label was **same**. Same forest dwellers eligibility cut-off and eviction safeguard. The original screened MiniLM predicted **revised**, the rule gave unclear, Qwen gave revised and DeBERTa gave revised. Of the five new temporal fits, 2 predicted revised and 0 abstained.

**CPIM-2019, p. 17 → CPIM-2024, p. 37**

> Implementation of Food Security Act allowance of Rs. 6000 for
>
> Implementation of Food Security Act allowance of Rs 6000 for pregnant women without conditionalities.

The reference label was **unclear**. Earlier text cuts off before beneficiaries and conditions. The original screened MiniLM predicted **same**, the rule gave unclear, Qwen gave revised and DeBERTa gave different. Of the five new temporal fits, 3 predicted revised and 0 abstained.

**CPIM-2019, p. 27 → CPIM-2024, p. 52**

> Passing the Rights of Transgender Persons Bill, 2014 to uphold the rights
>
> Amend the Transgender Persons (Protection of Rights) Act, 2019 to address concerns raised by the community.

The reference label was **revised**. Legislating a bill becomes amending an enacted law. The original screened MiniLM predicted **unclear**, the rule gave unclear, Qwen gave different and DeBERTa gave different. Of the five new temporal fits, 1 predicted revised and 0 abstained.

**CPIM-2019, p. 34 → CPIM-2024, p. 65**

> National/State Human Rights Commissions, Lokpal, Lokayuktas, Womens’ Commissions, SC/ST Commissions etc., and for adopting measures to prevent and control corruption of all kinds, especially in high places; effectively redressing grievances, protecting whistle blowers; making access to justice, speedy and affordable; and reforming the electoral system.
>
> and for adopting measures to prevent and control corruption of all kinds, especially in high places; effectively redressing grievances, protecting whistle blowers; making access to justice, speedy and affordable; and reforming the electoral system.

The reference label was **same**. Shared anti-corruption, grievance and electoral commitments; the old segment starts mid-list. The original screened MiniLM predicted **different**, the rule gave unclear, Qwen gave same and DeBERTa gave revised. Of the five new temporal fits, 0 predicted revised and 0 abstained.

**DMK-2019, p. 27 → DMK-2024, p. 29**

> e 60 percent of the total tax revenue of the Centre should be shared with the States.
>
> It will be proposed that the Finance Commission increase the Horizontal devolution of tax revenue (to all States together) from 42% to 50%.

The reference label was **revised**. Proposed state share changes. Denominator wording should be checked in expert review. The original screened MiniLM predicted **different**, the rule gave unclear, Qwen gave revised and DeBERTa gave revised. Of the five new temporal fits, 0 predicted revised and 0 abstained.

[All reviewed pairs, model decisions and source spans](comparison_examples.csv) · [Per-seed scores](metrics_by_seed.csv) · [All splits](metrics_summary.csv)

## 4. Can the model distinguish equivalent and changed wording?

The same source can appear under two templates. Each triplet compares an anchor to itself, an equivalent restatement and a material edit. The suffixes below are synthetic. They can sound artificial or conflict with the original context, so they test sensitivity to wording and cannot establish historical revisions.

| Temporal family | Triplets | Identity correct | Both unchanged correct | Revised score rose | Correct switch |
|---|---:|---:|---:|---:|---:|
| all | 398 | 0.885 ± 0.142 | 0.616 ± 0.196 | 0.779 ± 0.052 | 0.202 ± 0.051 |
| beneficiary | 60 | 0.973 ± 0.038 | 0.740 ± 0.328 | 0.943 ± 0.065 | 0.367 ± 0.266 |
| commitment | 60 | 0.960 ± 0.080 | 0.947 ± 0.110 | 0.843 ± 0.085 | 0.033 ± 0.066 |
| deadline | 60 | 0.670 ± 0.408 | 0.203 ± 0.155 | 0.803 ± 0.223 | 0.203 ± 0.155 |
| money | 56 | 0.714 ± 0.287 | 0.329 ± 0.236 | 0.550 ± 0.034 | 0.039 ± 0.044 |
| negation | 60 | 0.957 ± 0.072 | 0.890 ± 0.181 | 0.787 ± 0.184 | 0.150 ± 0.224 |
| obligation | 42 | 1.000 ± 0.000 | 0.686 ± 0.143 | 0.438 ± 0.062 | 0.048 ± 0.069 |
| scope | 60 | 0.947 ± 0.094 | 0.517 ± 0.330 | 0.970 ± 0.067 | 0.517 ± 0.330 |

A higher revision score can still fall below the decision threshold. A correct switch requires a same decision on the equivalent version and a revised decision on the material version. A model that always says same can pass identity tests and fail every switch.

The minimum-functionality check also includes 28 pairs of distinct actions within the same predicted topic. Mean agreement with the construction rule was 1.000 ± 0.000.

![Paired probes](figures/03_paired_probes.png)

- **beneficiary** — BJP-2024, p. 23. Source wording “We will expand the Ayushman Bharat Yojana to cover Senior Citizens and provide them access to free and quality healthcare.” Synthetic anchor “All farmers are eligible.” Equivalent “Every farmer qualifies.” Changed “Only small farmers are eligible.” 1/5 seeds made the expected switch.
- **beneficiary** — TMC-2024, p. 19. Source wording “All BPL families will be provided 10 LPG cylinders, free-of-cost, every year to enable them adequate access to clean cooking fuel, thereby promoting environmental-friendly practices” Synthetic anchor “The benefit is reserved for graduates.” Equivalent “Only graduates can receive the benefit.” Changed “Only school pupils can receive the benefit.” 0/5 seeds made the expected switch.

[Paired examples](contrast_examples.csv) · [Template breakdown](behaviour_summary.csv) · [Single aligned quantity rule](quantity_rule.csv)

## 5. What did the forecast capture?

Mean 2024 total variation distance was 0.186 for carrying the last distribution forward and 0.215 for extending half the previous change. Lower is better. A value of 0.10 means ten percentage points of topic share would need to move to match the observed distribution. The observed shares are also model estimates. This small backtest cannot verify a 2029 prediction.

| Party | Largest observed 2024 topic | Observed | Carry forward | Half trend |
|---|---|---:|---:|---:|
| BJP | 411 - Technology and Infrastructure | 19.8% | 15.2% | 14.7% |
| CPIM | 503 - Equality: Positive | 8.7% | 7.7% | 8.5% |
| DMK | 411 - Technology and Infrastructure | 31.4% | 11.9% | 9.9% |
| INC | 503 - Equality: Positive | 8.8% | 7.3% | 7.9% |
| TMC | 504 - Welfare State Expansion | 12.2% | 16.1% | 19.2% |

[Forecast errors by example](forecast_examples.csv). The table selects the largest observed topic per party. The distance above uses every topic.

## 6. What can we conclude from this run?

- The screened detector’s agreement differed from the majority baseline by +14.4 percentage points. Both scores measure how closely a method reproduces the weak labels.
- On the 35 decisive language-model judgments, only 3 pairs were marked revised. The new temporal models found an average of 0.2 of these per seed. Repeating the fit does not increase the number of reference pairs.
- **Beneficiary** — recall was 98.7% on the original 30 controlled changes. The stricter paired test succeeded on 36.7% of 60 triplets on average. This second test also requires recognizing equivalent wording.
- **Deadline** — recall was 44.7% on the original 30 controlled changes. The stricter paired test succeeded on 20.3% of 60 triplets on average. This second test also requires recognizing equivalent wording.
- **Scope** — recall was 62.0% on the original 30 controlled changes. The stricter paired test succeeded on 51.7% of 60 triplets on average. This second test also requires recognizing equivalent wording.
- **Obligation** — recall was 2.9% on the original 21 controlled changes. The stricter paired test succeeded on 4.8% of 42 triplets on average. This second test also requires recognizing equivalent wording.
- Template sensitivity is evidence about behaviour on these edits. A larger independent review of naturally occurring revisions would be needed to estimate real-world performance.

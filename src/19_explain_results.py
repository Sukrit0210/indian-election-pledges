"""Summarize the completed runs and export source-linked examples."""

from collections import Counter
from statistics import mean

from common import OUTPUTS, read
from diagnostic_data import DEST, SEEDS, sources_by_id
from diagnostic_plots import figures
from pledge_examples import comparison_examples, contrast_examples, forecast_examples, retrieval_examples
from seed_metrics import aggregate
from shortcut_analysis import compare_temporal, paired_differences
from study_guide import extension_guide, number
from study_plots import extension_plots


def value(row, metric):
    avg, sd = row[metric + "_mean"], row[metric + "_sd"]
    if avg == "":
        return "—"
    count = row[metric + "_n"]
    spread = f" ± {sd:.3f}" if sd != "" else ""
    suffix = f" ({count} defined)" if count < len(SEEDS) else ""
    return f"{avg:.3f}{spread}{suffix}"


def plain(text):
    return " ".join(text.split()).replace("|", " / ")


def write_guide(metrics, checks, reviewed, contrasts, retrieval, forecasts, study):
    lines = ["# Reading the pledge results", "",
        "The main question is whether MiniLM can distinguish a rewording from a material change to a commitment. "
        "All new examples come from the Indian corpus or from labelled edits to held-out Indian statements. "
        "The references come from rules, prior language-model review or controlled construction. "
        "None establishes independent human accuracy.", "", study,
        "## Supporting evidence for the mixed model (B) and original pipeline", "",
        "## 1. Which statements get a pledge label?", ""]
    add = lines.append
    detector = read(DEST / "detector_baselines.csv")
    r = next(r for r in detector if r["fold"] == "temporal" and r["method"] == "detector")
    add(f"The rules decided {r['scored']} of {r['test_total']} statements in 2024. "
        f"They abstained on {r['abstained_rules']}. These estimates describe only the decided subset.")
    add("")
    add("| Training split | Method | Pledge precision | Pledge recall | Agreements | Share | Macro-F1 |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for r in detector:
        if r["fold"] in {"original", "temporal", "strict_temporal"}:
            add(f"| {r['fold']} | {r['method']} | {number(r['pledge_precision'])} | {number(r['pledge_recall'])} | "
                f"{r['agreeing']}/{r['scored']} | "
                f"{float(r['agreement']):.1%} | {float(r['macro_f1']):.3f} |")
    weak = next(r for r in read(DEST / "weak_supervision.csv") if r["party"] == "all")
    add(f"\nAcross all years, {weak['multiple_votes']} statements triggered multiple rules. "
        f"Of these, {weak['conflicts']} received opposing votes. A blocked attribution or heading is counted separately. "
        "A high majority score can follow simply from one label being frequent. The detector learns these rules indirectly.")
    add("\n![Detector agreement](figures/01_detector_agreement.png)\n")
    add("Examples below use the first saved case per outcome in a fixed hash ordering.\n")
    for key in ["agree_pledge", "agree_non_pledge", "disagree_pledge", "disagree_non_pledge", "conflict", "no_vote"]:
        row = next((x for x in read(DEST / "detector_examples.csv")
                    if x["fold"] == "temporal" and x["outcome"] == key), None)
        if row:
            add(f"- **{row['document_id']}, p. {row['page']}** — “{plain(row['text'])}” "
                f"Rules gave `{row['weak_label']}` ({row['rules']}). The keyword baseline gave {row['keyword']} "
                f"and the temporal detector gave {row['prediction']} (pledge score {float(row['probability']):.3f}).")
    add("\n[All detector examples](detector_examples.csv) · [Rule coverage](rule_diagnostics.csv)")
    add("\n## 2. Where are earlier commitments lost?\n")
    counts = Counter(r["outcome"] for r in retrieval)
    n = len(retrieval) - counts["no_reference_match"]
    hits = sum(r["fusion_rank_before_filter"] != "" and int(r["fusion_rank_before_filter"]) <= 5 for r in retrieval)
    add(f"Of {n} queries with an earlier reference, fusion retrieved {hits} in the first five before filtering. "
        f"The filter blocked {counts['blocked_by_filter']} queries. Another {counts['outside_top_five']} missed the top five "
        f"and {counts['selection_miss']} lost the match during final selection. The pipeline selected the reference ID "
        f"for {counts['matched_id']}/{n}. The {counts['no_reference_match']} other queries have no located predecessor "
        "and stay outside this denominator. Matching the ID alone does not establish the relation.\n")
    for outcome in ["matched_id", "blocked_by_filter", "outside_top_five", "selection_miss"]:
        r = next((x for x in retrieval if x["outcome"] == outcome), None)
        if r:
            add(f"- **{outcome.replace('_', ' ')}** — {r['query_document_id']}, p. {r['query_page']}. "
                f"“{plain(r['query_text'])}” Earlier wording from {r['earlier_documents']}, p. {r['earlier_pages']} — "
                f"“{plain(r['earlier_texts'])}” Best ranks before filtering were "
                f"{r['bm25_rank_before_filter']} for BM25, {r['dense_rank_before_filter']} for dense search "
                f"and {r['fusion_rank_before_filter']} for fusion.")
    add("\n[Query-level decisions and ranks](retrieval_examples.csv)")
    add("\n## 3. How stable are the comparisons?\n")
    add(f"Each split uses five epochs per seed ({', '.join(map(str, SEEDS))}). The tables show means ± sample SD. "
        "Variation reflects changes in initialization, dropout and batch ordering on fixed data. "
        "It does not measure uncertainty across elections. The held-out-party row pools predictions within each seed.\n")
    add("| Split | Panel | Scored / total | Revisions | Macro-F1 | Revision precision | Revision recall |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for r in metrics:
        if r["fold"] in {"temporal", "strict_temporal", "lopo_pooled"} and r["category"] == "all":
            add(f"| {r['fold']} | {r['dataset']} | {r['scored']}/{r['total']} | {r['revision_support']} | "
                f"{value(r, 'macro_f1')} | {value(r, 'revised_precision')} | {value(r, 'revised_recall')} |")
    add("\nThe natural panel uses weak rules on retrieved pairs. The reviewed panel uses the small earlier language-model "
        "review of original texts. Controlled pairs use the previous construction rules. Contrasts repeat anchors with "
        "new wording. These panels can share sources and must be interpreted separately. A dash means undefined. "
        "Macro-F1 requires all three reference classes. Revision precision asks how often a revision call matched the "
        "reference. Recall asks what fraction of reference revisions were found. A model abstention on a decisive "
        "reference counts as a miss. Uncertain references are excluded.\n")
    add("![Recall by type](figures/02_revision_recall.png)\n")
    add("### Original manifesto examples\n")
    add("These are all reference revisions plus one example of each other observed outcome from the original run. "
        "The reference notes describe a reading of the texts and cannot establish the model’s reasoning.\n")
    shown = set()
    for r in reviewed:
        key = (r["original_outcome"], r["reference"])
        if key in shown and r["reference"] != "revised":
            continue
        shown.add(key)
        add(f"**{r['earlier_document_id']}, p. {r['earlier_page']} → {r['later_document_id']}, p. {r['later_page']}**\n")
        add(f"> {plain(r['earlier_text'])}\n>\n> {plain(r['later_text'])}\n")
        add(f"The reference label was **{r['reference']}**. {plain(r['reference_reason'])} "
            f"The original screened MiniLM predicted **{r['original_model']}**, the rule gave {r['rule']}, "
            f"Qwen gave {r['qwen']} and DeBERTa gave {r['deberta']}. "
            f"Of the five new temporal fits, {r['seeds_predicting_revision']} predicted revised and "
            f"{r['seeds_abstaining']} abstained.\n")
    add("[All reviewed pairs, model decisions and source spans](comparison_examples.csv) · "
        "[Per-seed scores](metrics_by_seed.csv) · [All splits](metrics_summary.csv)")
    add("\n## 4. Can the model distinguish equivalent and changed wording?\n")
    add("The same source can appear under two templates. Each triplet compares an anchor to itself, "
        "an equivalent restatement and a material edit. The suffixes below are synthetic. They can sound artificial "
        "or conflict with the original context, so they test sensitivity to wording and cannot establish historical revisions.\n")
    add("| Temporal family | Triplets | Identity correct | Both unchanged correct | Revised score rose | Correct switch |")
    add("|---|---:|---:|---:|---:|---:|")
    for r in checks:
        if r["fold"] == "temporal" and r["template"] == "all":
            add(f"| {r['category']} | {r['triplets']} | {value(r, 'identity_correct')} | "
                f"{value(r, 'preserved_same')} | {value(r, 'probability_increased')} | {value(r, 'correct_switch')} |")
    add("\nA higher revision score can still fall below the decision threshold. A correct switch requires "
        "a same decision on the equivalent version and a revised decision on the material version. "
        "A model that always says same can pass identity tests and fail every switch.\n")
    distinct = next((r for r in metrics if r["fold"] == "temporal" and r["dataset"] == "contrasts"
                     and r["category"] == "same_topic_distinct_actions"), None)
    if distinct:
        add(f"The minimum-functionality check also includes {distinct['scored']} pairs of distinct actions "
            f"within the same predicted topic. Mean agreement with the construction rule was "
            f"{value(distinct, 'fraction_correct')}.\n")
    add("![Paired probes](figures/03_paired_probes.png)\n")
    for kind in ["every_seed", "varies_by_seed", "no_seed"]:
        r = next((x for x in contrasts if x["outcome"] == kind), None)
        if r:
            add(f"- **{r['category']}** — {r['source_document_id']}, p. {r['source_page']}. "
                f"Source wording “{plain(r['source_text'])}” Synthetic anchor “{r['anchor']}” "
                f"Equivalent “{r['equivalent']}” Changed “{r['changed']}” "
                f"{r['correct_switches']}/5 seeds made the expected switch.")
    add("\n[Paired examples](contrast_examples.csv) · [Template breakdown](behaviour_summary.csv) · "
        "[Single aligned quantity rule](quantity_rule.csv)")
    add("\n## 5. What did the forecast capture?\n")
    backtest = [r for r in read(OUTPUTS / "pledges/forecast_summary.csv") if r["target_year"] == "2024"]
    def tv(method):
        return mean(float(r["total_variation"]) for r in backtest if r["model"] == method)
    add(f"Mean 2024 total variation distance was {tv('persistence'):.3f} for carrying the last distribution forward "
        f"and {tv('half_trend'):.3f} for extending half the previous change. Lower is better. A value of 0.10 "
        "means ten percentage points of topic share would need to move to match the observed distribution. "
        "The observed shares are also model estimates. This small backtest cannot verify a 2029 prediction.\n")
    add("| Party | Largest observed 2024 topic | Observed | Carry forward | Half trend |")
    add("|---|---|---:|---:|---:|")
    for r in forecasts:
        add(f"| {r['party']} | {plain(r['topic'])} | {r['observed_share']:.1%} | "
            f"{r['persistence']:.1%} | {r['half_trend']:.1%} |")
    add("\n[Forecast errors by example](forecast_examples.csv). The table selects the largest observed topic per party. "
        "The distance above uses every topic.")
    add("\n## 6. What can we conclude from this run?\n")
    agreement = {r["method"]: float(r["agreement"]) for r in detector if r["fold"] == "temporal"}
    gap = 100 * (agreement["detector"] - agreement["train_majority"])
    add(f"- The screened detector’s agreement differed from the majority baseline by {gap:+.1f} percentage points. "
        "Both scores measure how closely a method reproduces the weak labels.")
    temporal = {(r["dataset"], r["category"]): r for r in metrics if r["fold"] == "temporal"}
    panel = temporal["reviewed", "all"]
    add(f"- On the {panel['scored']} decisive language-model judgments, only {panel['revision_support']} pairs "
        f"were marked revised. The new temporal models found an average of {panel['revisions_found_mean']:.1f} "
        "of these per seed. Repeating the fit does not increase the number of reference pairs.")
    for family in ("beneficiary", "deadline", "scope", "obligation"):
        old = temporal.get(("controlled", family))
        new = next((r for r in checks if r["fold"] == "temporal" and r["category"] == family
                    and r["template"] == "all"), None)
        if old and new and old["revised_recall_mean"] != "":
            add(f"- **{family.capitalize()}** — recall was {old['revised_recall_mean']:.1%} on the original "
                f"{old['revision_support']} controlled changes. The stricter paired test succeeded on "
                f"{new['correct_switch_mean']:.1%} of {new['triplets']} triplets on average. "
                "This second test also requires recognizing equivalent wording.")
    add("- Template sensitivity is evidence about behaviour on these edits. A larger independent review of "
        "naturally occurring revisions would be needed to estimate real-world performance.")
    (DEST / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sources = sources_by_id()
    temporal, metrics, behavior = aggregate(sources)
    trained = {"A": aggregate(sources,"A")[0], "B": temporal, "C": aggregate(sources,"C")[0]}
    summary, examples = compare_temporal(sources, trained)
    study = extension_guide(summary, examples, paired_differences())
    reviewed = comparison_examples(sources, temporal)
    contrasts = contrast_examples(sources, temporal)
    retrieval = retrieval_examples(sources)
    forecasts = forecast_examples()
    figures()
    extension_plots(summary)
    write_guide(metrics, behavior, reviewed, contrasts, retrieval, forecasts, study)
    print("Saved results, examples and figures to", DEST)


if __name__ == "__main__":
    main()

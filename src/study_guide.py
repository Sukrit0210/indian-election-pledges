"""Explain the matched comparisons with denominators and reproducible source examples."""
from statistics import mean

from common import read
from diagnostic_data import DEST
from evaluation_controls import stable_key


def number(x):
    return f"{float(x):.3f}" if x!="" else "—"


def score(r,key):
    tail = f" ± {number(r[key+'_sd'])}" if r[key+"_sd"]!="" else ""
    if 0 < r[key+"_n"] < r["runs"]:
        tail += f" ({r[key+'_n']} defined)"
    return number(r[key])+tail


def extension_guide(summary,examples,changes):
    mined = read(DEST/"mined_counts.csv")
    main = next(r for r in mined if r["fold"]=="temporal")
    lines = ["## Does changing the training data help?", "",
        "All models see the same temporal evaluation pairs. Model A uses numerical revisions, B uses mixed edits "
        "and C replaces a subset of B’s examples with paired training contrasts. The three arms have identical "
        "training class counts and source IDs. The digit rule predicts revised when the sequences of digit strings "
        "differ and same otherwise. It cannot predict different. DeBERTa and Qwen are frozen. "
        "The next table uses controlled contrasts and distinct-action pairs.", "",
        "| Method | Macro-F1 | Revision precision | Revision recall | Equivalent number correct | Obligation recall | Correct switch |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    add = lines.append
    for r in summary:
        if r["dataset"]=="contrasts":
            add("| "+r["method"]+" | "+" | ".join(score(r,k) for k in ("macro_f1","revised_precision",
                "revised_recall","numeric_equivalence","obligation_recall","correct_switch"))+" |")
    add("\nModel A is a matched numerical training condition. It is distinct from the earlier archived run. "
        "Five-seed entries use the mean and sample standard deviation. Fixed methods have one result. "
        "Check the two diagnostic columns separately. Similarity to a simple rule alone cannot establish how a model reasons.\n")
    for r in changes:
        if (r["fold"] in {"temporal","strict_temporal","lopo_pooled"} and r["category"]=="all"
                and r["template"]=="all" and r["metric"]=="correct_switch"):
            add(f"- **{r['fold']}** — C minus B averaged {100*r['mean_C_minus_B']:+.1f} percentage points "
                f"on the paired switch test (SD {100*r['sd_C_minus_B']:.1f} points). "
                f"C scored higher in {r['C_higher']}/5 seeds, with {r['tied']} ties.")
    add("\nA positive difference supports improved performance on these constructed examples. Transfer to natural "
        "revisions requires separate evidence. C mixes several training changes, so this comparison cannot isolate "
        "the effect of one particular template.\n")
    add("![Training comparison](figures/04_training_comparison.png)\n\n![Shortcut checks](figures/05_shortcuts.png)\n")
    add("### Where the methods disagree\n")
    add("Each example is first by stable hash within its outcome. The page identifies the underlying statement. "
        "The model inputs below include synthetic edits. Counts give the number of seeds matching the constructed label.\n")
    for title,keep in [
        ("C gained",lambda r:r["C_correct"]>r["B_correct"]),("C lost",lambda r:r["C_correct"]<r["B_correct"]),
        ("Both missed",lambda r:r["C_correct"]==r["B_correct"]==0),
        ("Both succeeded",lambda r:r["C_correct"]==r["B_correct"]==5)]:
        group = [r for r in examples if r["dataset"]=="contrasts" and r["probe"] in {"equivalent","material"} and keep(r)]
        if group:
            r = min(group,key=lambda r:stable_key(r["pair_id"]))
            add(f"**{title} · {r['category']} · {r['earlier_id']}, p. {r['earlier_page']}**\n")
            add(f"> {r['earlier_input']}\n>\n> {r['later_input']}\n")
            add(f"Expected **{r['reference']}**. The digit rule said {r['digit_rule']}, DeBERTa said {r['deberta']} "
                f"and Qwen said {r['qwen']}. Correct runs were A {r['A_correct']}/5, B {r['B_correct']}/5 "
                f"and C {r['C_correct']}/5.\n")
    add("### Natural pairs and uncertainty\n")
    add(f"Matching 2019 to 2024 yielded {main['raw_candidates']} candidate pairs. "
        f"After pledge screening and deduplication, {main['same']} were weak same pairs and {main['revised']} "
        "were weak quantity revisions. This search covers changes to an aligned amount, duration or other supported "
        "quantity. It cannot validate a beneficiary or obligation change. Pairs may also occur in other panels.")
    if not int(main["revised"]):
        add("\nNo eligible temporal quantity revisions were found. Natural revision recall is undefined.")
    else:
        add("\n| Method | Weak revisions | Recall | Precision |\n|---|---:|---:|---:|")
        for r in summary:
            if r["dataset"]=="mined":
                add(f"| {r['method']} | {r['revision_support']} | {score(r,'revised_recall')} | {score(r,'revised_precision')} |")
    add("\nThe threshold curves are descriptive. Coverage is the fraction answered and selective agreement is "
        "the fraction of answers matching the available reference. The main threshold stays fixed at 0.65. "
        "A panel with no scored pairs has no curve.\n")
    add("![Threshold sensitivity](figures/07_coverage.png)\n")
    add("### Detection, retrieval and forecasts\n")
    add("Each detector check excludes one positive and one negative rule from historical training. Only 2024 "
        "statements exclusively labelled by the withheld rules enter evaluation. Rule pairs with missing classes "
        "are flagged. Overlapping test samples should not be pooled. Shared vocabulary can still make the check optimistic.\n")
    hold = [r for r in read(DEST/"held_rule_metrics.csv") if r["method"]=="detector"]
    if hold:
        add("| Withheld positive / negative | Scored | Pledge precision | Pledge recall |")
        add("|---|---:|---:|---:|")
        for r in hold:
            add(f"| {r['positive_rule']} / {r['negative_rule']} | {r['test']} | {number(r['pledge_precision'])} | {number(r['pledge_recall'])} |")
        add("\n![Withheld rules](figures/10_rule_holdouts.png)\n")
    add("Retrieval searches the full preceding same-party manifesto. Exact repeats include statements without "
        "pledge labels. The weak same and quantity panels require pledge votes on both sides. Panels overlap. "
        "A rank of zero records a filtered query and contributes zero to every metric. MRR averages the reciprocal "
        "of the best reference rank. The 95% intervals resample whole parties 2,000 times. With so few parties, "
        "they describe sensitivity and can collapse on easy queries. One-party panels have no interval.\n")
    add("| Panel, all years | Method | Queries | Hit@5 before filter | MRR before filter |")
    add("|---|---|---:|---:|---:|")
    retrieval = read(DEST/"retrieval_metrics.csv")
    for r in retrieval:
        if r["years"]=="all" and r["mode"]=="all" and r["metric"]=="mrr":
            hit = next(x for x in retrieval if x["metric"]=="hit_at_5" and
                       all(x[k]==r[k] for k in ("panel","method","years","mode")))
            add(f"| {r['panel']} | {r['method']} | {r['queries']} | {number(hit['estimate'])} | {number(r['estimate'])} |")
    add("\n![Retrieval at k](figures/08_retrieval.png)\n")
    overlap = next(r for r in read(DEST/"embedding_overlap.csv") if r["fold"]=="temporal")
    add(f"The temporal embedding audit flagged {overlap['additional_pairs_at_090']} of {overlap['training_pairs']} "
        "training pairs after the existing screen. This uses the MiniLM embeddings of the source statements, "
        "before adding any synthetic wording. Flags at cosine ≥ 0.90 identify possible overlap. They remain in "
        "training and can include genuinely distinct commitments.\n")
    add("![Embedding flags](figures/09_embedding_overlap.png)\n\n![Seed variation](figures/06_seeds.png)\n")
    for split in ["historical_holdout","2024_backtest"]:
        rows = [r for r in read(DEST/"forecast_holdouts.csv") if r["split"]==split]
        if rows:
            avg = lambda key: mean(float(r[key]) for r in rows)
            add(f"- **{split}** — {len(rows)} transitions. Mean TVD was {avg('persistence_tvd'):.3f} for persistence, "
                f"{avg('half_trend_tvd'):.3f} for half trend and {avg('selected_tvd'):.3f} for the selected trend.")
    add("\nThe historical check leaves out one party transition at a time. The 2024 backtest uses only earlier targets "
        "to choose the trend weight. Topic shares come from the original detector, so this is a descriptive sensitivity check.")
    add("\n[All methods](temporal_methods.csv) · [Predictions and source texts](temporal_method_predictions.csv) · "
        "[Paired changes](paired_changes.csv) · [Mined candidates](mined_candidates.csv) · "
        "[Retrieval intervals](retrieval_metrics.csv) · [Held-out rules](held_rule_metrics.csv) · "
        "[Thresholds](threshold_curves.csv) · [Forecast folds](forecast_holdouts.csv)\n")
    return "\n".join(lines)

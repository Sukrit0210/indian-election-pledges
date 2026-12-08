"""Export original wording, model choices and diagnostic examples from this run."""

from collections import defaultdict

from common import OUT, OUTPUTS, REVIEW, read, write
from diagnostic_data import DEST, SEEDS
from evaluation_controls import stable_key
from seed_metrics import paired_checks


def source_fields(sources, sid, side):
    row = sources[sid]
    return {side + "_" + k: row[k] for k in
            ("statement_id", "document_id", "page", "start_char", "end_char", "text")}


def retrieval_examples(sources):
    ranks = defaultdict(dict)
    for row in read(OUTPUTS / "retrieval_checks/per_query.csv"):
        if row["benchmark"] == "exploratory_reference" and row["mode"] == "all_queries":
            ranks[row["later_id"]][row["method"]] = row["rank"]
    examples = []
    for row in read(OUT / "retrieval_challenge.csv"):
        later = row["later_id"]
        targets = [sources[s] for s in row["earlier_ids"].split("|") if s]
        if not targets:
            stage = "no_reference_match"
        elif row["detector_selected"] == "0":
            stage = "blocked_by_filter"
        elif row["fusion_hit_at_5"] == "0":
            stage = "outside_top_five"
        elif row["pipeline_correct_id"] == "0":
            stage = "selection_miss"
        else:
            stage = "matched_id"
        examples.append(dict(outcome=stage, **row, **source_fields(sources, later, "query"),
            earlier_documents=" | ".join(t["document_id"] for t in targets),
            earlier_pages=" | ".join(t["page"] for t in targets),
            earlier_texts=" | ".join(t["text"] for t in targets),
            **{m + "_rank_before_filter": ranks[later].get(m, "") for m in ("bm25", "dense", "fusion", "reranker")}))
    write(DEST / "retrieval_examples.csv", examples)
    return examples


def outcome(reference, decision):
    if reference == "unclear":
        return "unscored_reference"
    if decision == "unclear":
        return "abstention"
    if decision == reference:
        return "agreement"
    if decision == "revised":
        return "extra_revision"
    if reference == "revised":
        return "missed_revision"
    return "other_disagreement"


def comparison_examples(sources, temporal):
    refs = {r["pair_id"]: r for r in read(REVIEW / "test_reference.csv")}
    frozen = {(r["pair_id"], r["method"]): r["prediction"]
              for r in read(OUTPUTS / "baseline_comparison/predictions.csv") if r["split"] == "test"}
    predictions = {(s, r["pair_id"]): r["prediction"] for s, rows in temporal.items()
                   for r in rows if r["dataset"] == "reviewed"}
    examples = []
    for row in read(OUT / "test_decisions.csv"):
        pid = row["pair_id"]
        ref = refs[pid]
        if row["reference"] != ref["relation"]:
            raise ValueError("Review decisions changed. Re-run the evaluation.")
        labels = [predictions[s, pid] for s in SEEDS]
        examples.append(dict(pair_id=pid, party=row["party"], reference=row["reference"],
            reference_source=ref["reviewer"], original_model=row["cross_encoder"],
            original_outcome=outcome(row["reference"], row["cross_encoder"]), rule=row["rule"],
            qwen=frozen[pid, "llm"], deberta=frozen[pid, "nli"],
            **{f"temporal_seed_{s}": predictions[s, pid] for s in SEEDS},
            seeds_predicting_revision=labels.count("revised"), seeds_abstaining=labels.count("unclear"),
            distinct_seed_decisions=len(set(labels)), reference_reason=row["notes"],
            reference_earlier_span=row["reference_earlier"], reference_later_span=row["reference_later"],
            **source_fields(sources, ref["earlier_id"], "earlier"),
            **source_fields(sources, ref["later_id"], "later")))
    write(DEST / "comparison_examples.csv", examples)
    return examples


def contrast_examples(sources, temporal):
    rows = read(DEST / "temporal/contrasts.csv")
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row["group_id"]][row["probe"]] = row
    checks = defaultdict(list)
    for seed, predictions in temporal.items():
        for r in paired_checks(predictions):
            checks[r["group_id"]].append(dict(seed=seed, **r))
    examples, individual = [], []
    buckets = defaultdict(list)
    for gid, runs in checks.items():
        group = by_group[gid]
        sid = group["identity"]["earlier_id"]
        n = sum(r["correct_switch"] for r in runs)
        label = "every_seed" if n == len(SEEDS) else "no_seed" if n == 0 else "varies_by_seed"
        detail = dict(group_id=gid, category=runs[0]["category"], template=runs[0]["template"],
                      correct_switches=n, outcome=label, **source_fields(sources, sid, "source"),
                      anchor=group["identity"]["earlier_change"],
                      equivalent=group["equivalent"]["later_change"], changed=group["material"]["later_change"],
                      **{f"seed_{r['seed']}": " / ".join((r["identity"], r["equivalent"], r["material"])) for r in runs})
        buckets[detail["template"], label].append(detail)
        individual.extend(runs)
    for key, group in sorted(buckets.items()):
        examples.extend(sorted(group, key=lambda r: stable_key(r["group_id"]))[:2])
    write(DEST / "contrast_examples.csv", examples)
    write(DEST / "temporal_triplets_by_seed.csv", individual)
    return examples


def forecast_examples():
    # Select the largest observed topic in each party, independent of forecast error.
    groups = defaultdict(dict)
    for row in read(OUTPUTS / "pledges/topic_forecasts.csv"):
        if row["target_year"] == "2024":
            groups[row["party"], row["topic"]][row["model"]] = row
    examples = []
    for party in sorted({p for p, t in groups}):
        topics = [t for p, t in groups if p == party]
        topic = min(topics, key=lambda t: (-float(groups[party, t]["persistence"]["observed_share"]), t))
        case = groups[party, topic]
        observed = float(case["persistence"]["observed_share"])
        result = dict(party=party, target_year=2024, topic=topic, observed_share=observed)
        for name in ("persistence", "half_trend", "tuned_trend"):
            value = float(case[name]["forecast_share"])
            result[name] = value
            result[name + "_error_pp"] = (value - observed) * 100
        examples.append(result)
    write(DEST / "forecast_examples.csv", examples)
    return examples

"""Audit weak pledge labels and freeze corpus-based contrast tests before training."""

from collections import Counter, defaultdict
import re

from common import OUTPUTS, read, write
from contrast_sets import make_contrasts, quantity_decision
from diagnostic_data import DEST, FOLDS, checked_training, completed_folds, panels, sources_by_id, make_holdout
from evaluation_controls import stable_key
from training_design import prepare_arms, leakage_audit, arms
from lookup import Search
import natural_mining
import rule_holdout
import retrieval_forecast

KEYWORDS = re.compile(r"\b(?:will|shall|promises?|pledges?|committed|undertakes?)\b", re.I)
POSITIVE = {"party_action", "future_policy_action", "action_bullet", "parent_commitment"}
NEGATIVE = {"past_record", "descriptive"}


def vote_info(row):
    votes = set(row["rules"].split("|")) & (POSITIVE | NEGATIVE)
    if votes & POSITIVE and votes & NEGATIVE:
        status = "conflict"
    elif votes:
        status = "overlap" if len(votes) > 1 else "single"
    else:
        status = "no_vote" if row["rules"] == "no_vote" else "guarded"
    return votes, status


def audit_rules(scores):
    summaries, details = [], []
    groups = defaultdict(list)
    for row in scores.values():
        groups["all", "all"].append(row)
        groups[row["party"], row["year"]].append(row)
    for (party, year), rows in sorted(groups.items()):
        votes = [vote_info(r) for r in rows]
        n = len(rows)
        counts = Counter(s for _, s in votes)
        labelled = sum(r["weak_label"] != "abstain" for r in rows)
        summaries.append(dict(party=party, year=year, statements=n, labelled=labelled, coverage=labelled/n,
                              abstentions=n-labelled, abstention_rate=(n-labelled)/n, no_vote=counts["no_vote"],
                              guarded=counts["guarded"], multiple_votes=counts["overlap"]+counts["conflict"],
                              conflicts=counts["conflict"], conflict_rate=counts["conflict"]/n))
        for rule in sorted(POSITIVE | NEGATIVE):
            fired = [v for v, status in votes if rule in v]
            details.append(dict(party=party, year=year, rule=rule, vote="pledge" if rule in POSITIVE else "non_pledge",
                                statements=n, fires=len(fired), coverage=len(fired)/n,
                                overlaps=sum(len(v) > 1 for v in fired),
                                conflicts=sum(bool(v & POSITIVE and v & NEGATIVE) for v in fired)))
    write(DEST / "weak_supervision.csv", summaries)
    write(DEST / "rule_diagnostics.csv", details)


def detector_checks(folds, scores, sources):
    rows, examples = [], defaultdict(list)
    historical = [sid for sid, r in scores.items() if int(r["year"]) <= 2019]
    test = [r for r in scores.values() if r["year"] == "2024"]
    cohorts = [("original", historical, test)]
    for fold in folds:
        path = FOLDS / fold["fold"]
        train = [r["statement_id"] for r in read(path / "eligible_statements.csv")]
        cohorts.append((fold["fold"], train, read(path / "detector_predictions.csv")))
    for name, train, candidates in cohorts:
        counts = Counter(scores[s]["weak_label"] for s in train if scores[s]["weak_label"] != "abstain")
        majority = counts.most_common(1)[0][0]
        pairs = defaultdict(list)
        for r in candidates:
            sid = r["statement_id"]
            source, weak = sources[sid], scores[sid]
            label = weak["weak_label"]
            if r["weak_label"].replace("uncertain", "abstain") != label:
                raise ValueError("Detector inputs disagree. Rebuild the expanded evaluation.")
            keyword = "pledge" if KEYWORDS.search(source["text"]) else "non_pledge"
            if label != "abstain":
                for method, guess in [("train_majority", majority), ("keywords", keyword), ("detector", r["prediction"])]:
                    pairs[method].append((label, guess))
            if name in {"temporal", "original"}:
                status = vote_info(weak)[1]
                outcome = status if label == "abstain" else ("agree_" if label == r["prediction"] else "disagree_") + label
                examples[name, outcome].append(dict(fold=name, outcome=outcome, **source, rules=weak["rules"],
                    weak_label=label, majority=majority, keyword=keyword, prediction=r["prediction"],
                    probability=r["pledge_probability"]))
        for method, values in pairs.items():
            n = len(values)
            agreeing = sum(a == b for a, b in values)
            tp = values.count(("pledge", "pledge"))
            fp = values.count(("non_pledge", "pledge"))
            fn = values.count(("pledge", "non_pledge"))
            tn = n - tp - fp - fn
            rows.append(dict(fold=name, method=method, train_majority=majority, test_total=len(candidates), scored=n,
                             abstained_rules=len(candidates)-n, agreeing=agreeing, agreement=agreeing/n,
                             macro_f1=tp/(2*tp+fp+fn or 1) + tn/(2*tn+fp+fn or 1),
                             **rule_holdout.binary_metrics(values)))
    write(DEST / "detector_baselines.csv", rows)
    write(DEST / "detector_examples.csv", [
        r for key, group in sorted(examples.items())
        for r in sorted(group, key=lambda x: stable_key(x["statement_id"]))[:3]
    ])


def main():
    folds = completed_folds()
    sources = sources_by_id()
    scores = {r["statement_id"]: r for r in read(OUTPUTS / "pledges/pledge_scores.csv")}
    if scores.keys() != sources.keys():
        raise ValueError("Detector outputs do not match the source corpus.")
    audit_rules(scores)
    detector_checks(folds, scores, sources)
    search = Search()
    print("Mining adjacent manifestos and checking the retrieval ranks...", flush=True)
    mined = natural_mining.freeze(sources, scores, folds)
    retrieval_forecast.retrieval(search, mined)
    retrieval_forecast.forecasts()
    print("Fitting held-out-rule detectors...", flush=True)
    rule_holdout.evaluate(search, scores, POSITIVE, NEGATIVE, KEYWORDS)
    training_counts, semantic = [], []
    audit, inventory, numeric = [], [], []
    for fold in folds:
        name = fold["fold"]
        folder = FOLDS / name
        controls = read(folder / "controlled_pairs.csv")
        contrasts = list(make_contrasts(controls, sources, read(folder / "training_pairs.csv")))
        cases = panels(fold, contrasts)
        holdout = make_holdout(fold, cases, sources)
        training_counts.extend(prepare_arms(fold, sources, holdout))
        for arm in arms(name):
            training, _ = checked_training(fold,cases,sources,arm,holdout)
        semantic.append(leakage_audit(search, training, holdout, name))
        if len({r["pair_id"] for r in contrasts}) != len(contrasts) or not contrasts:
            raise ValueError(f"Missing or duplicated contrast identifiers in {name}")
        write(DEST / name / "contrasts.csv", contrasts)
        counts = Counter((r["category"], r["template"], r["probe"], r["reference"]) for r in contrasts)
        inventory.extend(dict(fold=name, category=c, template=t, probe=p, reference=y, pairs=n)
                         for (c, t, p, y), n in sorted(counts.items()))
        audit.append(dict(fold=name, training=len(training), contrast_pairs=len(contrasts),
                          unique_sources=len({r[s+"_id"] for r in contrasts for s in ("earlier", "later")}),
                          training_overlap=0, template_matches=0))
        # Avoid retaining the large shingle index from one fold in the next.
        holdout.text_match.cache_clear()
        for dataset in ["natural", "reviewed", "contrasts", "mined"]:
            for r in cases[dataset]:
                if not re.search(r"\d|₹|\byears?\b|\bmonths?\b", r["earlier_text"]+" "+r["later_text"], re.I):
                    continue
                decision = quantity_decision(r["earlier_text"], r["later_text"])
                numeric.append(dict(fold=name, dataset=dataset, pair_id=r["pair_id"], category=r["category"],
                                    reference=r["reference"], quantity_rule=decision, earlier_id=r["earlier_id"],
                                    later_id=r["later_id"], earlier_text=r["earlier_text"], later_text=r["later_text"]))
        print(f"{name}: {len(contrasts)} contrast pairs, {len(training)} training pairs per arm", flush=True)
    write(DEST / "training_design.csv", training_counts)
    write(DEST / "embedding_overlap.csv", semantic)
    write(DEST / "contrast_counts.csv", inventory)
    write(DEST / "split_checks.csv", audit)
    write(DEST / "quantity_rule.csv", numeric)


if __name__ == "__main__":
    main()

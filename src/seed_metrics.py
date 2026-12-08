"""Score each run separately, pooling held-out parties only within a seed."""

from collections import Counter, defaultdict
from statistics import mean, stdev

from common import read, write
from diagnostic_data import DEST, SEEDS, checked_training, completed_folds, panels, signature, valid_result
from pair_model import LABELS


def divide(x, n):
    return x / n if n else ""


def relation_metrics(rows):
    pairs = [(r["reference"], r["prediction"]) for r in rows if r["reference"] in LABELS]
    actual = Counter(a for a, b in pairs)
    predicted = Counter(b for a, b in pairs)
    correct = Counter(a for a, b in pairs if a == b)
    f1 = [2*correct[c] / (actual[c]+predicted[c]) for c in LABELS if actual[c]]
    return dict(total=len(rows), scored=len(pairs), unscored=len(rows)-len(pairs),
                same_support=actual["same"], different_support=actual["different"],
                revision_support=actual["revised"], revisions_found=correct["revised"],
                predicted_revised=predicted["revised"], abstentions=predicted["unclear"],
                correct=sum(correct.values()), fraction_correct=divide(sum(correct.values()), len(pairs)),
                macro_f1=mean(f1) if len(f1) == 3 else "",
                revised_precision=divide(correct["revised"], predicted["revised"]),
                revised_recall=divide(correct["revised"], actual["revised"]))


def score_panels(rows, fold, seed):
    groups = defaultdict(list)
    for row in rows:
        for category in ("all", row["category"]):
            groups[row["dataset"], category].append(row)
    for (dataset, category), group in sorted(groups.items()):
        yield dict(fold=fold, seed=seed, dataset=dataset, category=category, **relation_metrics(group))


def paired_checks(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["dataset"] == "contrasts" and r["probe"] != "minimum_functionality":
            groups[r["group_id"]][r["probe"]] = r
    for group, triple in sorted(groups.items()):
        if set(triple) != {"identity", "equivalent", "material"}:
            raise ValueError(f"Incomplete contrast group {group}")
        identity, equivalent, material = (triple[k] for k in ("identity", "equivalent", "material"))
        a, b, c = (r["prediction"] for r in (identity, equivalent, material))
        shift = float(material["p_revised"]) - float(equivalent["p_revised"])
        yield dict(category=identity["category"], template=identity["template"], group_id=group,
                   identity=a, equivalent=b, material=c, identity_correct=int(a == "same"),
                   invariant=int(a == b and a != "unclear"), preserved_same=int(a == b == "same"),
                   probability_increased=int(shift > 0), probability_change=shift,
                   correct_switch=int(b == "same" and c == "revised"),
                   all_three_correct=int(a == b == "same" and c == "revised"))


def score_behavior(rows, fold, seed):
    groups = defaultdict(list)
    for check in paired_checks(rows):
        for key in [("all", "all"), (check["category"], "all"), (check["category"], check["template"])]:
            groups[key].append(check)
    for (family, template), group in sorted(groups.items()):
        fields = ("identity_correct", "invariant", "preserved_same", "probability_increased",
                  "probability_change", "correct_switch", "all_three_correct")
        yield dict(fold=fold, seed=seed, category=family, template=template, triplets=len(group),
                   **{field: mean(r[field] for r in group) for field in fields})


def summarize(rows, keys, fixed, measures):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, values in sorted(groups.items()):
        if sorted(r["seed"] for r in values) != sorted(SEEDS):
            raise ValueError(f"Missing or repeated seeds in {key}")
        out = dict(zip(keys, key))
        for field in fixed:
            if len({r[field] for r in values}) != 1:
                raise ValueError("Evaluation support changed between seeds")
            out[field] = values[0][field]
        for field in measures:
            numbers = [r[field] for r in values if r[field] != ""]
            out[field + "_n"] = len(numbers)
            out[field + "_mean"] = mean(numbers) if numbers else ""
            out[field + "_sd"] = stdev(numbers) if len(numbers) > 1 else ""
        yield out


def aggregate(sources, arm='B'):
    from training_design import arms
    output = DEST if arm == 'B' else DEST / ('model_' + arm)
    scores, behavior = [], []
    pooled = defaultdict(list)
    temporal = {}
    for fold in completed_folds():
        name = fold["fold"]
        if arm not in arms(name):
            continue
        folder = DEST / name
        cases = panels(fold, read(folder / "contrasts.csv"))
        training, holdout = checked_training(fold, cases, sources, arm)
        key = signature(training, cases)
        expected = {(ds, r["pair_id"]): r["reference"] for ds, group in cases.items() for r in group}
        for seed in SEEDS:
            path = folder / arm / f"seed_{seed}.csv"
            if not valid_result(path, key, seed):
                raise ValueError(f"Missing or stale {path.name} in {name}. Resume at stage 17.")
            rows = read(path)
            if len(rows) != len(expected) or {(r["dataset"], r["pair_id"]): r["reference"] for r in rows} != expected:
                raise ValueError(f"Predictions do not match the panels for {name}.")
            scores.extend(score_panels(rows, name, seed))
            behavior.extend(score_behavior(rows, name, seed))
            if fold["held_party"]:
                pooled[seed].extend(rows)
            if name == "temporal":
                temporal[seed] = rows
        holdout.text_match.cache_clear()

    for seed, rows in pooled.items():
        scores.extend(score_panels(rows, "lopo_pooled", seed))
        behavior.extend(score_behavior(rows, "lopo_pooled", seed))
    summary = list(summarize(scores, ["fold", "dataset", "category"],
        ["total", "scored", "unscored", "same_support", "different_support", "revision_support"],
        ["correct", "abstentions", "fraction_correct", "macro_f1", "revisions_found",
         "predicted_revised", "revised_precision", "revised_recall"]))
    checks = list(summarize(behavior, ["fold", "category", "template"], ["triplets"],
        ["identity_correct", "invariant", "preserved_same", "probability_increased",
         "probability_change", "correct_switch", "all_three_correct"]))
    write(output / "metrics_by_seed.csv", scores)
    write(output / "metrics_summary.csv", summary)
    write(output / "behaviour_by_seed.csv", behavior)
    write(output / "behaviour_summary.csv", checks)
    return temporal, summary, checks

"""Matched training contrasts. Only the supervised pair wording changes across arms."""
from collections import Counter, defaultdict
import numpy as np

from common import read, write
from contrast_sets import check_templates
from diagnostic_data import DEST, FOLDS
from evaluation_controls import stable_key

# A and C never use the evaluation templates. Keep source IDs and class counts equal.
NUMERIC = [
    ("This will cost ₹4 lakh.", "This will cost ₹4 lakh.", "This will cost ₹7 lakh."),
    ("Work will take 18 months.", "Work will take 18 months.", "Work will take 30 months."),
]
AUGMENT = [
    ("The outlay is ₹3 crore.", "The outlay is ₹30 million.", "The outlay is ₹40 million."),
    ("The grant is ₹8 lakh.", "The grant is ₹800,000.", "The grant is ₹900,000."),
    ("The period is four years.", "The period is 48 months.", "The period is 60 months."),
    ("Participation is voluntary.", "Participation is optional.", "Participation is mandatory."),
    ("We guarantee funding.", "We commit to funding.", "We may consider funding."),
    ("We shall publish an audit.", "We promise to publish an audit.", "We shall not publish an audit."),
    ("It covers every ward.", "It covers all wards.", "It covers selected wards only."),
    ("All applicants qualify.", "Every applicant qualifies.", "Only retired applicants qualify."),
]


def arms(name):
    return ("A", "B", "C") if name == "temporal" else ("B", "C")


def variant_rows(training, sources, arm):
    edited = sorted({(r["source_a"], r["origin"]) for r in training
                     if r["label"] == "revised" and r["origin"].startswith("controlled_")
                     and r["origin"] != "controlled_quantity_edit"}, key=lambda k: stable_key(str(k)))
    positions = {k: i for i, k in enumerate(edited)}
    for row in training:
        key = row["source_a"], row["origin"]
        if arm == "B" or key not in positions or (arm == "C" and positions[key] % 2):
            yield row
            continue
        index = positions[key]
        template = NUMERIC[index % len(NUMERIC)] if arm == "A" else AUGMENT[(index//2) % len(AUGMENT)]
        original, same, revised = template
        prefix = sources[row["source_a"]]["text"].strip().rstrip(".;:") + ". "
        yield dict(row, earlier_text=prefix+original, later_text=prefix+(same if row["label"]=="same" else revised),
                   origin="numeric_only" if arm=="A" else "contrast_training")


def prepare_arms(fold, sources, holdout):
    name = fold["fold"]
    path = FOLDS / name
    base = read(path/"training_pairs.csv")
    if base != read(path/"fitted_training_pairs.csv"):
        raise ValueError("Re-run stage 15 to synchronize the training data.")
    variants = {arm: list(variant_rows(base, sources, arm)) for arm in arms(name)}
    # A shared exclusion mask prevents a change of support after screening.
    removed, seen = {}, {arm: set() for arm in variants}
    for i in range(len(base)):
        for arm, rows in variants.items():
            row = rows[i]
            reason = holdout.reason(row)
            text = row["earlier_text"], row["later_text"]
            if reason or text in seen[arm]:
                removed[i] = reason or "duplicate_pair"
                break
        if i not in removed:
            for arm, rows in variants.items():
                seen[arm].add((rows[i]["earlier_text"], rows[i]["later_text"]))
    write(DEST/name/"shared_exclusions.csv", [dict(reason=v, **base[i]) for i,v in removed.items()],
          fields=["reason", *base[0]])
    counts = []
    for arm, rows in variants.items():
        kept = [r for i,r in enumerate(rows) if i not in removed]
        check_templates(kept)
        if len({r["label"] for r in kept}) != 3:
            raise ValueError(f"Missing class in {name}/{arm}")
        write(DEST/name/f"train_{arm}.csv", kept)
        counts.extend(dict(fold=name, arm=arm, label=label, origin=origin, pairs=n, total=len(kept),
                           shared_exclusions=len(removed))
                      for (label,origin),n in sorted(Counter((r["label"],r["origin"]) for r in kept).items()))
    return counts


def leakage_audit(search, training, holdout, name):
    """Sensitivity only. Measure similarity of underlying source statements before synthetic edits."""
    test_ids = sorted(holdout.ids & search.i.keys())
    train_ids = sorted({r[k] for r in training for k in ("source_a","source_b")})
    test = search.emb[[search.i[s] for s in test_ids]]
    matches = {}
    for start in range(0,len(train_ids),256):
        ids = train_ids[start:start+256]
        sim = search.emb[[search.i[s] for s in ids]] @ test.T
        for sid, scores in zip(ids, sim, strict=True):
            j = int(np.argmax(scores))
            if scores[j] >= .90:
                matches[sid] = (test_ids[j], float(scores[j]))
    details = []
    for i,row in enumerate(training):
        for side in ["source_a","source_b"]:
            sid = row[side]
            if sid in matches:
                target, score = matches[sid]
                details.append(dict(training_index=i, source_id=sid, closest_test_id=target, cosine=score,
                                    source_text=search.rows[search.i[sid]]["text"],
                                    test_text=search.rows[search.i[target]]["text"]))
                break
    write(DEST/name/"semantic_flags.csv", details,
          fields=["training_index","source_id","closest_test_id","cosine","source_text","test_text"])
    return dict(fold=name, training_pairs=len(training), flagged_sources=len(matches),
                additional_pairs_at_090=len(details), retained_if_removed=len(training)-len(details))

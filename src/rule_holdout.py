"""Hold out a positive and a negative rule together for a two-class check."""
from collections import Counter
import importlib
from itertools import product
import numpy as np

from common import read, write
from diagnostic_data import DEST, FOLDS
from seed_metrics import divide
from split_audit import surface


def binary_metrics(values):
    tp = values.count(("pledge","pledge"))
    fp = values.count(("non_pledge","pledge"))
    fn = values.count(("pledge","non_pledge"))
    tn = len(values)-tp-fp-fn
    return dict(pledge_precision=divide(tp,tp+fp), pledge_recall=divide(tp,tp+fn),
                pledge_f1=divide(2*tp,2*tp+fp+fn), tp=tp, fp=fp, fn=fn, tn=tn)


def evaluate(search, scores, positive, negative, keywords):
    detector = importlib.import_module("03_detect_pledges")
    eligible = {r["statement_id"] for r in read(FOLDS/"temporal/eligible_statements.csv")}
    ids = [r["statement_id"] for r in search.rows]
    labels = np.array([{"pledge":1,"non_pledge":0,"abstain":-1}[scores[s]["weak_label"]] for s in ids])
    votes = [set(scores[s]["rules"].split("|")) for s in ids]
    reports, examples = [], []
    for pos, neg in product(sorted(positive), sorted(negative)):
        held = {pos,neg}
        test = [i for i,r in enumerate(search.rows) if r["year"] == "2024" and labels[i]>=0
                and votes[i] in ({pos},{neg})]
        blocked = {surface(search.rows[i]["text"]) for i in test}
        train = np.array([i for i,s in enumerate(ids) if s in eligible and labels[i]>=0 and not votes[i]&held
                          and surface(search.rows[i]["text"]) not in blocked], dtype=int)
        info = dict(positive_rule=pos, negative_rule=neg, training=len(train), test=len(test),
                    test_pledges=sum(labels[i]==1 for i in test))
        if len(set(labels[train]))<2 or len(set(labels[test]))<2:
            reports.append(dict(**info, status="insufficient_classes", method="", **binary_metrics([])))
            continue
        _, _, probabilities = detector.fit_detector(search.rows, search.emb, labels, train)
        majority = "pledge" if Counter(labels[train]).most_common(1)[0][0] else "non_pledge"
        cases = []
        for i in test:
            r = search.rows[i]
            cases.append(dict(**r, positive_rule=pos, negative_rule=neg, reference=scores[ids[i]]["weak_label"],
                              train_majority=majority, keywords="pledge" if keywords.search(r["text"]) else "non_pledge",
                              detector="pledge" if probabilities[i]>=.5 else "non_pledge",
                              probability=float(probabilities[i])))
        examples.extend(cases)
        for method in ("train_majority","keywords","detector"):
            reports.append(dict(**info, status="scored", method=method,
                                **binary_metrics([(r["reference"],r[method]) for r in cases])))
    write(DEST/"held_rule_metrics.csv", reports)
    write(DEST/"held_rule_examples.csv", examples, fields=[*search.rows[0], "positive_rule","negative_rule",
          "reference","train_majority","keywords","detector","probability"])

"""Compare the six methods on identical temporal pairs, retaining paired examples."""
from collections import defaultdict
import importlib
import re
from statistics import mean, stdev

from common import read, write
from diagnostic_data import DEST, SEEDS, THRESHOLD, completed_folds, panels, valid_result
from pair_model import LABELS
from seed_metrics import divide, relation_metrics

METHODS = ("digits", "A", "B", "C", "deberta", "qwen")


def naive_rule(first, second):
    # Deliberately ignore currency units, text meaning and whether commitments are related.
    return "revised" if re.findall(r"\d+",first) != re.findall(r"\d+",second) else "same"


def at_threshold(rows, threshold):
    scored = [r for r in rows if r["reference"] in LABELS]
    guesses = []
    for r in scored:
        top = max(LABELS,key=lambda y:float(r["p_"+y]))
        if float(r["p_"+top]) >= threshold:
            guesses.append((r["reference"],top))
    correct = sum(a==b for a,b in guesses)
    return dict(threshold=threshold, scored=len(scored), answered=len(guesses), correct=correct,
                coverage=divide(len(guesses),len(scored)), selective_agreement=divide(correct,len(guesses)))


def basic_summary(values):
    known = [x for x in values if x != ""]
    return (mean(known) if known else "", stdev(known) if len(known)>1 else "", len(known))


def summarize_runs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["dataset"],r["method"]].append(r)
    for (dataset, method),group in sorted(groups.items()):
        out = dict(dataset=dataset,method=method,runs=len(group),scored=group[0]["scored"],
                   revision_support=group[0]["revision_support"])
        for metric in ("macro_f1","revised_precision","revised_recall","fraction_correct",
                       "numeric_equivalence","obligation_recall","nonnumeric_recall","digit_agreement","correct_switch"):
            avg,sd,n = basic_summary([r[metric] for r in group])
            out.update({metric:avg,metric+"_sd":sd,metric+"_n":n})
        yield out


def performance(rows):
    result = relation_metrics(rows)
    equivalent = [r for r in rows if r["category"] in ("money","deadline") and r["probe"]=="equivalent"]
    obligation = [r for r in rows if r["category"]=="obligation" and r["reference"]=="revised"]
    verbal = [r for r in rows if r["reference"]=="revised" and r["digit_rule"]=="same"]
    pairs = defaultdict(dict)
    for r in rows:
        if r["probe"] in {"material","equivalent"}:
            pairs[r["group_id"]][r["probe"]] = r["prediction"]
    switches = sum(g.get("equivalent")=="same" and g.get("material")=="revised" for g in pairs.values())
    for field, group in [("numeric_equivalence",equivalent),("obligation_recall",obligation),("nonnumeric_recall",verbal)]:
        result[field] = divide(sum(r["prediction"]==r["reference"] for r in group),len(group))
        result[field+"_support"] = len(group)
    result["digit_agreement"] = divide(sum(r["prediction"]==r["digit_rule"] for r in rows),len(rows))
    result["correct_switch"] = divide(switches,len(pairs))
    return result


def compare_temporal(sources, trained):
    fold = next(f for f in completed_folds() if f["fold"]=="temporal")
    folder = DEST/"temporal"
    cases = panels(fold,read(folder/"contrasts.csv"))
    frozen_key = importlib.import_module("18_train_seeds").frozen_key(cases)
    results, coverage, examples = [], [], []
    methods = {}
    for method in ("deberta","qwen"):
        path = folder/f"{method}.csv"
        if not valid_result(path,frozen_key,method):
            raise ValueError("Resume at stage 17 to refresh frozen baselines")
        methods[method,"fixed"] = {(r["dataset"],r["pair_id"]):r["prediction"] for r in read(path)}
    for arm, predictions in trained.items():
        for seed, rows in predictions.items():
            methods[arm,seed] = {(r["dataset"],r["pair_id"]):r["prediction"] for r in rows}
            for ds in cases:
                selected = [r for r in rows if r["dataset"]==ds]
                for t in (.34,.40,.50,.55,.60,THRESHOLD,.70,.75,.80,.85,.90,.95,.99):
                    coverage.append(dict(method=arm,seed=seed,dataset=ds,**at_threshold(selected,t)))
    methods["digits","fixed"] = {}
    for ds,rows in cases.items():
        if not rows:
            continue
        joined = []
        for r in rows:
            pid = r["pair_id"]
            rule = naive_rule(r["earlier_text"],r["later_text"])
            methods["digits","fixed"][ds,pid] = rule
            first,last = sources[r["earlier_id"]],sources[r["later_id"]]
            item = dict(dataset=ds,pair_id=pid,party=r["party"],reference=r["reference"],category=r["category"],
                        probe=r.get("probe",""),template=r.get("template",""),group_id=r.get("group_id",""),
                        earlier_id=r["earlier_id"],earlier_page=first["page"],later_id=r["later_id"],later_page=last["page"],
                        earlier_source=first["text"],later_source=last["text"],earlier_input=r["earlier_text"],
                        later_input=r["later_text"],digit_rule=rule,deberta=methods["deberta","fixed"][ds,pid],
                        qwen=methods["qwen","fixed"][ds,pid])
            for arm in ("A","B","C"):
                decisions = [methods[arm,seed][ds,pid] for seed in SEEDS]
                item[arm+"_decisions"] = "|".join(decisions)
                item[arm+"_correct"] = decisions.count(r["reference"]) if r["reference"] in LABELS else ""
            joined.append(item)
        examples.extend(joined)
        for (method,seed),lookup in methods.items():
            panel = [dict(r,prediction=lookup[ds,r["pair_id"]]) for r in joined]
            results.append(dict(dataset=ds,method=method,seed=seed,**performance(panel)))
    write(DEST/"temporal_method_predictions.csv",examples)
    write(DEST/"temporal_method_runs.csv",results)
    write(DEST/"threshold_curves.csv",coverage)
    summary = list(summarize_runs(results))
    write(DEST/"temporal_methods.csv",summary)
    return summary,examples


def paired_differences():
    def load(root):
        return {(r["fold"],r["category"],r["template"],r["seed"]):r
                for r in read(root/"behaviour_by_seed.csv")}
    b,c = load(DEST),load(DEST/"model_C")
    if b.keys()!=c.keys():
        raise ValueError("Missing paired seed or template")
    groups = defaultdict(list)
    for key in b:
        if b[key]["triplets"] != c[key]["triplets"]:
            raise ValueError("Mismatched triplet counts")
        for metric in ("correct_switch","preserved_same","all_three_correct"):
            groups[key[:3]+(metric,)].append(float(c[key][metric])-float(b[key][metric]))
    rows = []
    for (fold,family,template,metric),values in sorted(groups.items()):
        rows.append(dict(fold=fold,category=family,template=template,metric=metric,seeds=len(values),
                         mean_C_minus_B=mean(values),sd_C_minus_B=stdev(values),
                         C_higher=sum(x>0 for x in values),tied=sum(x==0 for x in values)))
    write(DEST/"paired_changes.csv",rows)
    return rows

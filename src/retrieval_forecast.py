"""Full-catalogue retrieval and leave-one-transition-out forecast checks."""

from collections import defaultdict
import importlib
from statistics import mean
import numpy as np

from common import OUTPUTS, read, write
from diagnostic_data import DEST, FOLDS

KS = (1, 3, 5, 10)


def bootstrap(rows):
    # Draw whole parties to preserve within-party dependence across queries and years.
    grouped = defaultdict(list)
    for r in rows:
        rank = r["rank"]
        grouped[r["party"]].append([float(0 < rank <= k) for k in KS]+[1/rank if rank else 0.])
    sums = np.array([np.sum(v, axis=0) for v in grouped.values()])
    counts = np.array([len(v) for v in grouped.values()])
    estimates = sums.sum(0)/counts.sum()
    if len(counts) < 2:
        return estimates, [""]*len(estimates), [""]*len(estimates)
    draws = np.random.default_rng(42).integers(len(counts),size=(2000,len(counts)))
    samples = sums[draws].sum(1)/counts[draws].sum(1)[:,None]
    lo,hi = np.quantile(samples,[.025,.975],axis=0)
    return estimates,lo,hi


def retrieval(search, mined):
    groups = defaultdict(set)
    # Preserve all valid earlier IDs, including duplicates. Exact repeats need not be pledges.
    for r in mined:
        if r["category"]=="text_repeat":
            groups["repeat",r["later_id"]].add(r["earlier_id"])
        if r["reference"]=="revised":
            groups["quantity_revision",r["later_id"]].add(r["earlier_id"])
        if r["reference"]=="same":
            groups["weak_same",r["later_id"]].add(r["earlier_id"])
    for r in read(OUTPUTS/"comparison/retrieval_challenge.csv"):
        if r["earlier_ids"]:
            groups["reviewed",r["later_id"]].update(r["earlier_ids"].split("|"))
    # Each party's out-of-party predictions are available for every election.
    passed = {r["statement_id"] for f in read(FOLDS/"folds.csv") if f["held_party"]
              for r in read(FOLDS/f["fold"]/"detector_predictions.csv") if r["prediction"]=="pledge"}
    rows = []
    for (panel,sid),targets in sorted(groups.items()):
        query = search.rows[search.i[sid]]
        pool = search.query(sid)
        for method in ("bm25","dense","fusion"):
            field = method+"_rank"
            best = min((r for r in pool if r["earlier_id"] in targets), key=lambda r:r[field])
            first = search.rows[search.i[best["earlier_id"]]]
            for mode in ("all","lopo_filter"):
                rank = best[field] if mode=="all" or sid in passed else 0
                rows.append(dict(panel=panel,mode=mode,method=method,party=query["party"],year=query["year"],
                    later_id=sid, earlier_ids="|".join(sorted(targets)), closest_id=best["earlier_id"],
                    rank=rank, prefilter_rank=best[field], reciprocal_rank=1/rank if rank else 0,
                    outcome="filtered" if not rank else "hit_at_5" if rank<=5 else "outside_top_5",
                    earlier_document=first["document_id"],earlier_page=first["page"],earlier_text=first["text"],
                    later_document=query["document_id"],later_page=query["page"],later_text=query["text"]))
    write(DEST/"retrieval_queries.csv",rows)
    cohorts = defaultdict(list)
    for r in rows:
        for years in (["all","2024"] if r["year"]=="2024" else ["all"]):
            cohorts[r["panel"], years, r["mode"],r["method"]].append(r)
    stats = []
    for (panel,years,mode,method),group in sorted(cohorts.items()):
        estimate,lower,upper = bootstrap(group)
        for i,metric in enumerate(["hit_at_"+str(k) for k in KS]+["mrr"]):
            stats.append(dict(panel=panel,years=years,mode=mode,method=method,queries=len(group),
                              parties=len({r["party"] for r in group}),metric=metric,estimate=estimate[i],
                              lower_95=lower[i],upper_95=upper[i]))
    write(DEST/"retrieval_metrics.csv",stats)


def forecasts():
    module = importlib.import_module("05_forecast_topics")
    by_group = defaultdict(dict)
    for row in read(OUTPUTS/"pledges/observed_topic_shares.csv"):
        by_group[row["party"],int(row["year"])][row["topic"]] = float(row["share"])
    topics = sorted({t for group in by_group.values() for t in group})
    dist = {k:np.array([v[t] for t in topics]) for k,v in by_group.items()}
    eligible = sorted((p,y) for p,y in dist if (p,y-5) in dist and (p,y-10) in dist)
    history = [k for k in eligible if k[1]<2024]
    grid = [0.,.25,.5,1.]
    def loss(k,a):
        return module.tv(module.predict(dist,*k,a), dist[k])
    rows = []
    for k in eligible:
        train = [x for x in history if x!=k]
        if not train:
            continue
        alpha = min(grid,key=lambda a:mean(loss(x,a) for x in train))
        rows.append(dict(split="historical_holdout" if k[1]<2024 else "2024_backtest",
                         party=k[0],target_year=k[1],training_transitions=len(train),
                         training_keys="|".join(f"{p}-{y}" for p,y in train), selected_alpha=alpha,
                         persistence_tvd=loss(k,0),half_trend_tvd=loss(k,.5),selected_tvd=loss(k,alpha)))
    write(DEST/"forecast_holdouts.csv",rows)

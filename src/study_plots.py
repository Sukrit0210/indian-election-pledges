"""Additional comparisons. Blank values remain missing in the plots."""
from statistics import mean
from common import read
from diagnostic_data import DEST
from diagnostic_plots import plt, save, TEAL, RED, GREY
from shortcut_analysis import METHODS

COLORS = [GREY, TEAL, RED]


def chart(title,ylabel,wide=False):
    fig,ax = plt.subplots(figsize=(9 if wide else 7.7,4.3))
    ax.set_title(title,loc="left",weight="bold",pad=15,fontsize=13)
    ax.set_ylabel(ylabel)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    ax.set_ylim(0,1.06)
    return fig,ax


def grouped(title, labels, series, name):
    fig,ax = chart(title,"Fraction",True)
    for j,(method,values) in enumerate(series.items()):
        x = [i + (j-(len(series)-1)/2)*.24 for i in range(len(labels))]
        ax.bar(x,values,width=.22,color=COLORS[j],label=method)
    ax.set_xticks(range(len(labels)),labels)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,frameon=False)
    save(fig,name)


def extension_plots(summary):
    contrasts = {r["method"]:r for r in summary if r["dataset"]=="contrasts"}
    methods = ("A","B","C")
    def v(m,k):
        x = contrasts[m][k]
        return x if x!="" else float("nan")
    grouped("Training comparison on held-out temporal contrasts",
            ["Macro-F1","Revision precision","Revision recall","Correct switch"],
            {m:[v(m,k) for k in ["macro_f1","revised_precision","revised_recall","correct_switch"]] for m in methods},
            "04_training_comparison")
    grouped("Can models separate a numerical edit from a policy change?",
            ["Digits","A","B","C","DeBERTa","Qwen"],
            {"Equivalent number called same":[v(m,"numeric_equivalence") for m in METHODS],
             "Revision found with unchanged digits":[v(m,"nonnumeric_recall") for m in METHODS]},
            "05_shortcuts")
    fig,ax = chart("Variation across five temporal fits","Contrast macro-F1")
    runs = read(DEST/"temporal_method_runs.csv")
    for i,m in enumerate(methods):
        group = [r for r in runs if r["method"]==m and r["dataset"]=="contrasts"]
        ax.plot([r["seed"] for r in group],[float(r["macro_f1"]) for r in group],marker="o",
                label=m,color=COLORS[i])
    ax.set_xlabel("Training seed")
    ax.legend(ncol=3,frameon=False)
    save(fig,"06_seeds")

    rows = read(DEST/"threshold_curves.csv")
    panels = [p for p in ["mined","reviewed","contrasts"]
              if any(r["dataset"]==p and int(r["scored"]) for r in rows)]
    fig,axes = plt.subplots(1,len(panels),figsize=(4.3*len(panels),4.2),squeeze=False)
    for ax,p in zip(axes[0],panels):
        for i,m in enumerate(methods):
            subset = [r for r in rows if r["dataset"]==p and r["method"]==m]
            points = []
            for t in sorted({r["threshold"] for r in subset},key=float):
                group = [r for r in subset if r["threshold"]==t]
                correct = sum(int(r["correct"]) for r in group)
                answered = sum(int(r["answered"]) for r in group)
                if answered:
                    points.append((mean(float(r["coverage"]) for r in group),correct/answered))
                    if t=="0.65":
                        ax.scatter(*points[-1],marker="D",color=COLORS[i],s=42)
            if points:
                ax.plot(*zip(*points),marker=".",color=COLORS[i],label=m)
        ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel="Coverage",title=p.capitalize())
        ax.grid(alpha=.15)
    axes[0,0].set_ylabel("Agreement among answered pairs")
    axes[0,-1].legend(frameon=False)
    fig.suptitle("Temporal decision thresholds · diamonds mark 0.65",weight="bold",y=1.03)
    save(fig,"07_coverage")

    table = read(DEST/"retrieval_metrics.csv")
    rows = [r for r in table if r["mode"]=="all" and r["years"]=="all" and r["metric"].startswith("hit_")]
    panels = sorted({r["panel"] for r in rows})
    fig,axes = plt.subplots(1,len(panels),figsize=(3.5*len(panels),3.8),squeeze=False)
    for ax,p in zip(axes[0],panels):
        for i,m in enumerate(("bm25","dense","fusion")):
            group = [r for r in rows if r["panel"]==p and r["method"]==m]
            ax.plot([1,3,5,10],[float(r["estimate"]) for r in group],marker="o",label=m,color=COLORS[i])
        ax.set(title=f"{p.replace('_',' ')} (n={group[0]['queries']})",xticks=[1,3,5,10],xlabel="k",ylim=(-.03,1.03))
        ax.grid(alpha=.2)
    axes[0,0].set_ylabel("Hit rate")
    axes[0,-1].legend(frameon=False)
    fig.suptitle("Earlier statement retrieval before pledge filtering",weight="bold",y=1.04)
    save(fig,"08_retrieval")

    rows = read(DEST/"embedding_overlap.csv")
    fig,ax = chart("Source similarity after text screening","Training pairs flagged (%)",True)
    rates = [100*int(r["additional_pairs_at_090"])/int(r["training_pairs"]) for r in rows]
    ax.set_ylim(0,max(1,max(rates)*1.3))
    bars = ax.bar(range(len(rows)),rates,color=TEAL)
    ax.bar_label(bars,fmt="%.1f",padding=3)
    ax.set_xticks(range(len(rows)),[r["fold"].replace("lopo_","").replace("strict_temporal","strict") for r in rows])
    ax.set_xlabel("A source is flagged at cosine similarity ≥ 0.90 to a held-out source.")
    save(fig,"09_embedding_overlap")
    names = {"party_action":"Party","action_bullet":"Bullet","future_policy_action":"Passive",
             "parent_commitment":"Parent","past_record":"Past","descriptive":"Description"}
    rows = [r for r in read(DEST/"held_rule_metrics.csv") if r["status"]=="scored"]
    if rows:
        labels = [names[r["positive_rule"]]+"\n"+names[r["negative_rule"]] for r in rows if r["method"]=="detector"]
        grouped("Pledge F1 against rules excluded from training",labels,
                {m:[float(r["pledge_f1"]) for r in rows if r["method"]==m]
                 for m in ("train_majority","keywords","detector")},"10_rule_holdouts")

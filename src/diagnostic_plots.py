"""Plot agreement and training variability from the saved diagnostic tables."""

import os
from common import CACHE, read
from diagnostic_data import DEST, SEEDS

os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, RED, GREY = "#116b60", "#b84c2d", "#52637a"


def save(fig, name):
    path = DEST / "figures"
    path.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "svg"]:
        fig.savefig(path / f"{name}.{extension}", bbox_inches="tight", dpi=180, metadata={"Date": None})
    plt.close(fig)


def frame(ax, title, xlabel):
    ax.set_title(title, loc="left", pad=13, weight="bold", fontsize=13)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_xlim(0, 100)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()


def figures():
    rows = read(DEST / "detector_baselines.csv")
    labels, values = [], []
    for fold, method, title in [
        ("temporal", "train_majority", "Training majority"), ("temporal", "keywords", "Keywords"),
        ("original", "detector", "Original detector"), ("temporal", "detector", "Screened detector"),
        ("strict_temporal", "detector", "Strict temporal detector"),
    ]:
        r = next(r for r in rows if r["fold"] == fold and r["method"] == method)
        labels.append(title)
        values.append(100*float(r["agreement"]))
    fig, ax = plt.subplots(figsize=(8, 3.3))
    bars = ax.barh(labels, values, height=.6, color=[GREY, GREY, TEAL, TEAL, TEAL])
    ax.bar_label(bars, fmt="%.1f%%", padding=-46, color="white", weight="bold")
    frame(ax, f"Agreement with the {int(r['scored']):,} decisive 2024 rule labels", "Agreement (%)")
    save(fig, "01_detector_agreement")

    rows = read(DEST / "metrics_by_seed.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    families = ["beneficiary", "deadline", "scope", "obligation"]
    for j, (fold, title, colour) in enumerate([
        ("temporal", "Temporal", TEAL), ("strict_temporal", "Strict temporal", RED),
        ("lopo_pooled", "Held-out parties, pooled", GREY),
    ]):
        for i, category in enumerate(families):
            subset = [r for r in rows if r["dataset"] == "controlled" and r["fold"] == fold
                      and r["category"] == category and r["revised_recall"] != ""]
            values = [100*float(r["revised_recall"]) for r in subset]
            if not values:
                continue
            y = i + .22*(j-1)
            ax.scatter(values, [y]*len(values), color=colour, s=24, alpha=.47, clip_on=False)
            ax.scatter(sum(values)/len(values), y, marker="D", color=colour, s=37,
                       label=title if i == 0 else None, clip_on=False)
    ax.set_yticks(range(4), [c.capitalize() for c in families])
    ax.set_ylim(-.55, 3.55)
    frame(ax, "Which controlled revisions does MiniLM detect?", "Revision recall (%)")
    ax.legend(ncol=3, bbox_to_anchor=(.5, -.18), loc="upper center", frameon=False)
    fig.text(.12, -.17, f"Each dot is one of {len(SEEDS)} seeds. Diamonds show means. Identical points overlap.",
             fontsize=9, color=GREY)
    save(fig, "02_revision_recall")

    rows = [r for r in read(DEST / "behaviour_summary.csv") if r["fold"] == "temporal"
            and r["category"] != "all" and r["template"] == "all"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, (field, title, colour) in enumerate([
        ("preserved_same", "Identity and equivalent both called same", TEAL),
        ("correct_switch", "Equivalent called same, change called revised", RED),
    ]):
        values = [100*float(r[field + "_mean"]) for r in rows]
        ax.barh([i + (j-.5)*.34 for i in range(len(rows))], values, height=.3, label=title, color=colour)
    ax.set_yticks(range(len(rows)), [r["category"].capitalize() + f"  (n={r['triplets']})" for r in rows])
    frame(ax, "Does the decision change when the commitment changes?", "Mean pass rate across seeds (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.18), frameon=False)
    save(fig, "03_paired_probes")

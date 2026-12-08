"""Shared split checks and case identifiers for the repeat experiments."""

import hashlib
import json
from pathlib import Path

from common import DATA, OUTPUTS, REVIEW, ROOT, read
from split_audit import Holdout

DEST = OUTPUTS / "diagnostics"
FOLDS = OUTPUTS / "expanded_evaluation"
SEEDS = (1, 7, 21, 42, 99)
THRESHOLD = 0.65


def sources_by_id():
    return {r["statement_id"]: r for r in read(DATA / "quasi_sentences.csv")}


def completed_folds():
    folds = read(FOLDS / "folds.csv")
    done = {r["fold"] for r in read(FOLDS / "run_progress.csv") if r["status"] == "complete"}
    if len(folds) != 8 or len(done) != 8 or {f["fold"] for f in folds} != done:
        raise ValueError("Complete stages 14 and 15 before running diagnostics.")
    return folds


def reviewed_pairs(party):
    # Same deduplication as 09_evaluate.py. This panel is language-model reviewed.
    seen = set()
    for row in read(REVIEW / "test_reference.csv"):
        key = (row["party"], row["earlier_text"].lower().strip(), row["later_text"].lower().strip())
        if key in seen or (party and row["party"] != party):
            continue
        seen.add(key)
        yield dict(row, reference=row["relation"], category="reviewed_pair")


def panels(fold, contrasts):
    path = FOLDS / fold["fold"]
    return {
        "natural": read(path / "natural_pairs.csv"),
        "controlled": read(path / "controlled_pairs.csv"),
        "reviewed": list(reviewed_pairs(fold["held_party"])),
        "contrasts": contrasts,
        "mined": read(DEST / fold["fold"] / "mined.csv"),
    }


def make_holdout(fold, cases, sources):
    path = FOLDS / fold["fold"]
    holdout = Holdout(extra_pairs=[r for rows in cases.values() for r in rows],
                      extra_queries=read(path / "retrieval_queries.csv"), sources=sources)
    holdout.reference_files.extend(["diagnostics/contrasts.csv", "diagnostics/mined.csv"])
    for rows in cases.values():
        for row in rows:
            left, right = sources[row["earlier_id"]], sources[row["later_id"]]
            if left["party"] != right["party"] or right["party"] != row["party"]:
                raise ValueError("Inconsistent party in " + row["pair_id"])
            if fold["held_party"] and right["party"] != fold["held_party"]:
                raise ValueError("Wrong held-out party in " + row["pair_id"])
            if not fold["held_party"] and right["year"] != "2024":
                raise ValueError("Expected a 2024 target in " + row["pair_id"])
    return holdout


def checked_training(fold, cases, sources, arm="B", holdout=None):
    from contrast_sets import check_templates
    path = FOLDS / fold["fold"]
    holdout = holdout or make_holdout(fold, cases, sources)
    training = read(DEST / fold["fold"] / f"train_{arm}.csv")
    check_templates(training)
    eligible = {r["statement_id"] for r in read(path / "eligible_statements.csv")}
    for row in training:
        for sid in [row["source_a"], row["source_b"]]:
            source = sources[sid]
            if (sid not in eligible or source["party"] == fold["held_party"]
                    or int(source["year"]) > int(fold["training_year_max"])):
                raise ValueError(f"Training source outside {path.name}: {sid}")
        if holdout.reason(row):
            raise ValueError(f"Evaluation overlap in {path.name}: {row['source_a']}")
    if {r["label"] for r in training} != {"same", "different", "revised"}:
        raise ValueError("All three training classes are required.")
    return training, holdout


def signature(training, cases):
    """Only resume a fit when the data, model lock and experiment code match."""
    key = hashlib.sha256(json.dumps([training, cases], sort_keys=True).encode())
    for name in ["07_train_cross_encoder.py", "pair_model.py", "18_train_seeds.py",
                 "diagnostic_data.py", "split_audit.py", "contrast_sets.py", "training_design.py"]:
        key.update(Path(__file__).with_name(name).read_bytes())
    key.update((ROOT / "data/models.json").read_bytes())
    key.update((ROOT / "requirements.txt").read_bytes())
    return key.hexdigest()


def valid_result(path, signature_key, seed):
    marker = path.with_suffix(".json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return (isinstance(info, dict) and info.get("inputs") == signature_key and info.get("seed") == seed
            and info.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest())

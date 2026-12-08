"""Repeat MiniLM fine-tuning on frozen splits. Save predictions after each fit."""

import hashlib
import importlib
import json

from common import CACHE, read, write
from diagnostic_data import (DEST, SEEDS, THRESHOLD, checked_training, completed_folds,
                             panels, signature, sources_by_id, valid_result)
from model_files import model_dir
from training_design import arms
from pair_model import LABELS, batch_outputs


def predict(model, tokenizer, cases):
    import torch

    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for dataset, rows in cases.items():
            for start in range(0, len(rows), 16):
                batch = rows[start:start+16]
                texts = [(r["earlier_text"], r["later_text"]) for r in batch]
                if dataset == "contrasts":
                    lengths = tokenizer([a for a, b in texts], [b for a, b in texts],
                                        truncation=False, return_length=True)["length"]
                    if max(lengths) > 256:
                        raise ValueError("An edited contrast would be truncated at 256 tokens.")
                probabilities = batch_outputs(model, tokenizer, texts, device).float().softmax(-1).cpu().tolist()
                for row, probs in zip(batch, probabilities, strict=True):
                    top = probs.index(max(probs))
                    label = LABELS[top] if probs[top] >= THRESHOLD else "unclear"
                    yield dict(dataset=dataset, pair_id=row["pair_id"], party=row["party"],
                               category=row["category"], template=row.get("template", ""),
                               probe=row.get("probe", ""), group_id=row.get("group_id", ""),
                               reference=row["reference"], prediction=label,
                               **{"p_" + name: value for name, value in zip(LABELS, probs, strict=True)})


def fit_one(base, name, seed, training, holdout, cases, path, key):
    trainer = importlib.import_module("07_train_cross_encoder")
    # The trainer creates a fresh model. No fold is initialized from another fit.
    log = CACHE / "repeat_training" / name / "training_pairs.csv"
    model, tokenizer = trainer.run(base, None, training, log, holdout, seed=seed)
    rows = list(predict(model, tokenizer, cases))
    if len(rows) != sum(map(len, cases.values())):
        raise ValueError("Missing predictions")
    temporary = path.with_suffix(".tmp")
    write(temporary, rows)
    temporary.replace(path)
    info = dict(inputs=key, seed=seed, fold=name, epochs=trainer.EPOCHS, threshold=THRESHOLD,
                predictions=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def frozen_key(cases):
    from pathlib import Path
    key = hashlib.sha256(Path(__file__).with_name("13_compare_baselines.py").read_bytes())
    key.update(json.dumps(cases,sort_keys=True).encode())
    return key.hexdigest()


def frozen_comparison(cases):
    """Run each frozen baseline once on exactly the temporal texts."""
    import torch
    module = importlib.import_module("13_compare_baselines")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = frozen_key(cases)
    flat = [(dataset,r) for dataset,rows in cases.items() for r in rows]
    for method,score in [("deberta",module.nli),("qwen",module.llm)]:
        path = DEST / "temporal" / f"{method}.csv"
        if valid_result(path,key,method):
            continue
        print(f"Frozen {method}: {len(flat)} pairs",flush=True)
        predictions = score([r for _,r in flat],device)
        rows = [dict(dataset=ds,pair_id=r["pair_id"],prediction=p)
                for (ds,r),p in zip(flat,predictions,strict=True)]
        write(path,rows)
        path.with_suffix(".json").write_text(json.dumps(dict(inputs=key,seed=method,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())), encoding="utf-8")


def main():
    sources = sources_by_id()
    folds = completed_folds()
    progress = [dict(fold=f["fold"], arm=a, seed=s, status="pending")
                for f in folds for a in arms(f["fold"]) for s in SEEDS]
    base = None
    index = 0
    for fold in folds:
        name = fold["fold"]
        folder = DEST / name
        cases = panels(fold, read(folder / "contrasts.csv"))
        holdout = None
        for arm in arms(name):
            training, holdout = checked_training(fold, cases, sources, arm, holdout)
            key = signature(training, cases)
            for seed in SEEDS:
                (folder / arm).mkdir(parents=True, exist_ok=True)
                row = progress[index]
                index += 1
                path = folder / arm / f"seed_{seed}.csv"
                print(f"[{index}/{len(progress)}] {name}, Model {arm}, seed {seed}", flush=True)
                if valid_result(path, key, seed):
                    print("Reusing verified predictions.", flush=True)
                else:
                    row["status"] = "running"
                    write(DEST / "progress.csv", progress)
                    if base is None:
                        base = model_dir("comparison")
                    fit_one(base, name+"/"+arm, seed, training, holdout, cases, path, key)
                row["status"] = "complete"
                write(DEST / "progress.csv", progress)
        holdout.text_match.cache_clear()
        if name == "temporal":
            frozen_comparison(cases)
    print(f"Verified all {index} fits.", flush=True)


if __name__ == "__main__":
    main()

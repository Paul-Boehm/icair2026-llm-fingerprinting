"""Programmatic leakage check for the cross-validation protocol in classify.py.

Rebuilds the deduplicated bags and the stratified 5-fold splits exactly as classify.py does
(same seeds) and verifies for every fold that

  1. no bag is in both training and test data,
  2. no sequence (truncated to L numbers) of a class that is in the test fold also occurs
     in the training folds of the SAME class (this is what would leak the label).

Identical sequences produced by DIFFERENT models can occur on both sides. They carry no
label information (the same input has different labels) and are only counted and reported.

Usage: python verify_no_leakage.py [--configs 50,1 15,5 25,5]
Writes results/leakage_check.json and exits with an error if check 1 or 2 fails.
"""
import argparse
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from classify import make_bags
from common import OUT, load


def check(df, max_len, bag_size, seed, folds=5):
    _, X, y, _ = make_bags(df, max_len, bag_size, seed, dedupe=True, need_features=False)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    shared_bags = same_class = cross_class = tested = 0
    for tr, te in skf.split(np.zeros(len(y)), y):
        shared_bags += len(set(tr) & set(te))
        train = {}
        for i in tr:
            for row in X[i]:
                train.setdefault(tuple(row), set()).add(int(y[i]))
        for i in te:
            for row in X[i]:
                tested += 1
                labels = train.get(tuple(row))
                if labels:
                    if int(y[i]) in labels:
                        same_class += 1
                    else:
                        cross_class += 1
    return dict(max_len=max_len, bag_size=bag_size, seed=seed, n_bags=len(y), test_sequences=tested,
                shared_bags=shared_bags, same_class_overlap=same_class, cross_class_overlap=cross_class)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["50,1", "15,5", "25,5"])
    a = ap.parse_args()
    df = load()
    rows = []
    for cfg in a.configs:
        L, S = map(int, cfg.split(","))
        for seed in (1000, 1001):
            r = check(df, L, S, seed)
            rows.append(r)
            print(r, flush=True)
    json.dump(rows, open(OUT / "leakage_check.json", "w"), indent=1)
    bad = [r for r in rows if r["shared_bags"] or r["same_class_overlap"]]
    assert not bad, f"leakage found: {bad}"
    print("OK: no bag and no same-class sequence is shared between training and test folds.")

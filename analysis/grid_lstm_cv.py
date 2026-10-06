"""Leak-safe LSTM grid over max_len x bag_size: deduplicated sequences, disjoint bags, stratified 5-fold CV (one repeat, seed 1000)."""
import sys, json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from classify import make_bags, train_lstm
from common import OUT, load

S = int(sys.argv[1])
df = load()
rows = []
for L in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
    _, X, y, classes = make_bags(df, L, S, seed=1000, dedupe=True, need_features=False)
    pred = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1000)
    for tr, te in skf.split(X, y):
        pred[te] = train_lstm(X[tr], y[tr], X[te], 1000, len(classes))
    r = dict(max_len=L, bag_size=S, acc=accuracy_score(y, pred), f1_macro=f1_score(y, pred, average="macro"), n=len(y))
    rows.append(r)
    print(r, flush=True)
    json.dump(rows, open(OUT / f"grid_cv_S{S}.json", "w"))

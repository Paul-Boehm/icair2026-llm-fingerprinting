"""LSTM grid over max_len x bag_size (single stratified 80/20 split, raw regime, like the original heatmap)."""
import sys, json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from classify import make_bags, train_lstm
from common import OUT, load

S = int(sys.argv[1])
df = load()
rows = []
for L in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
    _, X, y, classes = make_bags(df, L, S, seed=1000, dedupe=False, need_features=False)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=1000, stratify=y)
    pred = train_lstm(X[tr], y[tr], X[te], 1000, len(classes))
    r = dict(max_len=L, bag_size=S, acc=accuracy_score(y[te], pred),
             f1_macro=f1_score(y[te], pred, average="macro"), n_test=len(te))
    rows.append(r)
    print(r, flush=True)
    json.dump(rows, open(OUT / f"grid_lstm_S{S}.json", "w"))

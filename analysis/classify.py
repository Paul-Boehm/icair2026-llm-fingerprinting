"""Leak-safe classification on the new dataset.

- Sequences are deduplicated per model on the (truncated) prefix the classifier sees,
  so no identical sequence can be in both train and test.
- Bags are random disjoint groups of `bag_size` unique sequences (re-drawn per repeat).
- Evaluation: stratified 5-fold CV, repeated 2x with different bagging/fold seeds.
  Every bag is tested exactly once per repeat -> pooled accuracy with Wilson 95% CI.

Usage: python classify.py --clf logreg rf lstm --configs 50,1 15,5 [--no-dedupe]
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from statsmodels.stats.proportion import proportion_confint

from common import OUT, load


def recurrence_gaps(seq):
    pos = defaultdict(list)
    for i, v in enumerate(seq):
        pos[v].append(i)
    g = []
    for idx in pos.values():
        g.extend(r - l - 1 for l, r in zip(idx, idx[1:]))
    return g


def seq_features(seq):
    seq = [x for x in seq if 1 <= x <= 10]
    f = []
    for pos in range(10):
        v = seq[pos] if pos < len(seq) else None
        f.extend(float(v == n) for n in range(1, 11))
    f.append(sum(1 for a, b in zip(seq, seq[1:]) if a == b) / max(len(seq) - 1, 1))
    g = recurrence_gaps(seq)
    f.append(float(np.mean(g)) if g else 0.0)
    counts = np.bincount(seq, minlength=11)
    f.extend(counts[1:] / max(len(seq), 1))
    pc = np.zeros((10, 10))
    for a, b in zip(seq, seq[1:]):
        pc[a - 1, b - 1] += 1
    pc /= max(pc.sum(), 1.0)
    f.extend(pc.ravel())
    return np.array(f, dtype=float)


def make_bags(df, max_len, bag_size, seed, dedupe, need_features):
    rng = np.random.default_rng(seed)
    Xs, ys, raw = [], [], []
    for model, g in df.groupby("model_name"):
        prefixes = [tuple(s[:max_len]) for s in g["seq"]]
        if dedupe:
            prefixes = list(dict.fromkeys(prefixes))
        order = rng.permutation(len(prefixes))
        prefixes = [prefixes[i] for i in order]
        n_bags = len(prefixes) // bag_size
        for b in range(n_bags):
            bag = prefixes[b * bag_size:(b + 1) * bag_size]
            raw.append(np.array([list(p) + [0] * (max_len - len(p)) for p in bag]))
            if need_features:
                Xs.append(np.mean([seq_features(list(p)) for p in bag], axis=0))
            ys.append(model)
    y = LabelEncoder().fit(sorted(df.model_name.unique()))
    ys = y.transform(ys)
    return (np.vstack(Xs) if need_features else None), np.stack(raw), ys, y.classes_


def train_lstm(Xtr, ytr, Xte, seed, n_classes, epochs=20, bs=16, lr=1e-3, emb=128, hid=128):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    import os; torch.set_num_threads(int(os.environ.get("LSTM_THREADS", "8")))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(11, emb, padding_idx=0)
            self.lstm = nn.LSTM(emb, hid, batch_first=True)
            self.fc = nn.Linear(hid, n_classes)

        def forward(self, x):
            B, N, L = x.shape
            _, (h, _) = self.lstm(self.emb(x.view(B * N, L)))
            return self.fc(h[-1].view(B, N, -1).mean(1))

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.long)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lossf(net(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
    net.eval()
    preds = []
    with torch.no_grad():
        Xte_t = torch.tensor(Xte, dtype=torch.long)
        for i in range(0, len(Xte_t), 256):
            preds.append(net(Xte_t[i:i + 256]).argmax(1).numpy())
    return np.concatenate(preds)


def evaluate(clf_name, df, max_len, bag_size, dedupe, repeats=2, folds=5):
    tag = f"{clf_name}_L{max_len}_S{bag_size}_{'dedup' if dedupe else 'raw'}"
    per_repeat = []
    fold_accs = []
    all_true, all_pred = None, None
    for rep in range(repeats):
        seed = 1000 + rep
        Xf, Xraw, y, classes = make_bags(df, max_len, bag_size, seed, dedupe, need_features=clf_name != "lstm")
        pred = np.zeros_like(y)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            t0 = time.time()
            if clf_name == "lstm":
                pred[te] = train_lstm(Xraw[tr], y[tr], Xraw[te], seed + k, len(classes))
            else:
                if clf_name == "logreg":
                    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, random_state=seed))
                else:
                    m = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1, max_features="sqrt")
                m.fit(Xf[tr], y[tr])
                pred[te] = m.predict(Xf[te])
            fold_accs.append(accuracy_score(y[te], pred[te]))
            print(f"  [{tag}] rep{rep} fold{k} acc={fold_accs[-1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
        acc = accuracy_score(y, pred)
        lo, hi = proportion_confint(int((pred == y).sum()), len(y), method="wilson")
        per_repeat.append(dict(acc=acc, ci_lo=lo, ci_hi=hi, f1_macro=f1_score(y, pred, average="macro"), n=len(y)))
        if rep == 0:
            all_true, all_pred = y, pred
            class_names = classes

    p, r, f, s = precision_recall_fscore_support(all_true, all_pred, zero_division=0)
    per_class = pd.DataFrame(dict(model=class_names, precision=p, recall=r, f1=f, support=s))
    per_class.to_csv(OUT / f"perclass_{tag}.csv", index=False)
    pd.DataFrame(confusion_matrix(all_true, all_pred), index=class_names, columns=class_names).to_csv(
        OUT / f"confusion_{tag}.csv"
    )
    summ = dict(
        tag=tag, clf=clf_name, max_len=max_len, bag_size=bag_size, dedupe=dedupe,
        n_bags=per_repeat[0]["n"],
        acc_mean=float(np.mean([r["acc"] for r in per_repeat])),
        acc_fold_std=float(np.std(fold_accs, ddof=1)),
        ci95_lo=float(np.mean([r["ci_lo"] for r in per_repeat])),
        ci95_hi=float(np.mean([r["ci_hi"] for r in per_repeat])),
        f1_macro=float(np.mean([r["f1_macro"] for r in per_repeat])),
        repeat_accs=[r["acc"] for r in per_repeat],
    )
    with open(OUT / f"summary_{tag}.json", "w") as fh:
        json.dump(summ, fh, indent=1)
    print(f"DONE {tag}: acc={summ['acc_mean']:.4f} [{summ['ci95_lo']:.4f}, {summ['ci95_hi']:.4f}] "
          f"foldstd={summ['acc_fold_std']:.4f} f1={summ['f1_macro']:.4f} n_bags={summ['n_bags']}", flush=True)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", nargs="+", default=["logreg", "rf"])
    ap.add_argument("--configs", nargs="+", default=["50,1", "15,5"])
    ap.add_argument("--no-dedupe", action="store_true", help="also run without dedup for comparison")
    ap.add_argument("--only-raw", action="store_true")
    a = ap.parse_args()
    df = load()
    modes = [False] if a.only_raw else ([True, False] if a.no_dedupe else [True])
    for cfg in a.configs:
        L, S = map(int, cfg.split(","))
        for clf in a.clf:
            for dd in modes:
                evaluate(clf, df, L, S, dd)

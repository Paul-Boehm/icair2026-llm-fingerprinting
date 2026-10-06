"""Are excluded answers of GPT-3.5 / GPT-5 nano similar to the valid ones?
(1) error breakdown, (2) descriptive statistics on the first 45 numbers, (3) classifier trained on valid data only,
applied to the excluded answers."""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, pearsonr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from classify import seq_features, train_lstm
from common import DATA, OUT, load

L = 45
LOG = [json.loads(l) for l in open(str(DATA.parent / "generation_log.jsonl"), encoding="utf-8") if l.strip()]
df = load()
TARGETS = ["gpt-3.5-turbo-0125", "gpt-5-nano-2025-08-07"]


def lenient(raw):
    return [int(x) for x in re.findall(r"\d+", raw or "")]


rows = []
excluded = {}
for m in TARGETS:
    ex = [e for e in LOG if e["paper_label"] == m and not e["valid"]]
    cat = Counter()
    keep = []
    for e in ex:
        nums = lenient(e["raw_response"])
        n = len(nums)
        oor = any(not (1 <= x <= 10) for x in nums)
        if n == 50 and not oor:
            cat["complete list, rejected only by strict parser (trailing full stop)"] += 1
        elif n < 50:
            cat["too few numbers"] += 1
        elif n > 50:
            cat["too many numbers"] += 1
        else:
            cat["value outside 1-10"] += 1
        if n >= L and not oor:
            keep.append(nums[:L])
    excluded[m] = keep
    tot = len(ex)
    print(f"\n{m}: {tot} excluded ->", {k: f"{v} ({100 * v / tot:.1f}%)" for k, v in cat.items()}, "| usable (>=45 numbers, all 1-10):", len(keep))
    print("   length distribution (lenient):", sorted(Counter(len(lenient(e['raw_response'])) for e in ex).items())[:8])


def stats(seqs):
    seqs = [s[:L] for s in seqs]
    arr = np.array(seqs)
    rho = [pearsonr(s[:-1], s[1:])[0] for s in seqs if len(set(s)) > 1]
    d = np.diff(arr, axis=1)
    return dict(n=len(seqs), median_rho=float(np.median(rho)), rho=rho,
                unique10=100 * float(np.mean([len(set(s[:10])) == 10 for s in seqs])),
                zero_step=100 * float(np.mean(d == 0)), mean_abs_step=float(np.abs(d).mean()),
                first=np.bincount(arr[:, 0], minlength=11)[1:], steps=np.bincount((d + 9).ravel(), minlength=19))


res = {}
print("\n=== valid vs excluded (first 45 numbers) ===")
for m in TARGETS:
    v = stats(df[df.model_name == m]["seq"].tolist())
    x = stats(excluded[m])
    p_rho = mannwhitneyu(v["rho"], x["rho"]).pvalue
    tf = np.vstack([v["first"], x["first"]]); p_first = chi2_contingency(tf[:, tf.sum(0) > 0])[1]
    p_step = chi2_contingency(np.vstack([v["steps"], x["steps"]])[:, np.vstack([v["steps"], x["steps"]]).sum(0) > 0])[1]
    print(f"{m}: valid n={v['n']} vs excluded n={x['n']}")
    print(f"   median rho1 {v['median_rho']:.3f} vs {x['median_rho']:.3f} (Mann-Whitney p={p_rho:.3f}) | first-10 unique {v['unique10']:.1f}% vs {x['unique10']:.1f}% | "
          f"repeat steps {v['zero_step']:.2f}% vs {x['zero_step']:.2f}% | mean |step| {v['mean_abs_step']:.2f} vs {x['mean_abs_step']:.2f}")
    print(f"   first-number distribution chi2-homogeneity p={p_first:.3f} | step-size distribution p={p_step:.3f}")
    res[m] = dict(n_valid=v["n"], n_excl=x["n"], rho_v=v["median_rho"], rho_x=x["median_rho"], p_rho=float(p_rho),
                  u10_v=v["unique10"], u10_x=x["unique10"], p_first=float(p_first), p_step=float(p_step),
                  zero_v=v["zero_step"], zero_x=x["zero_step"], step_v=v["mean_abs_step"], step_x=x["mean_abs_step"])

# classifier trained on valid sequences only (dedup at L), applied to excluded answers
print("\n=== classifier trained on valid sequences, applied to excluded answers ===")
rows_seq, labels = [], []
for m, g in df.groupby("model_name"):
    pref = list(dict.fromkeys(tuple(s[:L]) for s in g["seq"]))
    rows_seq += pref
    labels += [m] * len(pref)
enc = LabelEncoder().fit(sorted(df.model_name.unique()))
y = enc.transform(labels)
X_raw = np.array([list(p) for p in rows_seq])
idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=1000, stratify=y)

Xf = np.array([seq_features(list(p)) for p in rows_seq])
rf = RandomForestClassifier(n_estimators=500, random_state=1000, n_jobs=4, max_features="sqrt").fit(Xf[idx_tr], y[idx_tr])
out = {}
pred_lstm_all = {}
# LSTM: predict held-out valid and excluded in one call (train once)
ex_all = []
ex_lab = []
for m in TARGETS:
    ex_all += excluded[m]
    ex_lab += [enc.transform([m])[0]] * len(excluded[m])
X_test = np.vstack([X_raw[idx_te], np.array(ex_all)])
pred = train_lstm(X_raw[idx_tr][:, None, :], y[idx_tr], X_test[:, None, :], 1000, len(enc.classes_))
p_val, p_ex = pred[:len(idx_te)], pred[len(idx_te):]
Xf_ex = np.array([seq_features(list(s)) for s in ex_all])
prf_val, prf_ex = rf.predict(Xf[idx_te]), rf.predict(Xf_ex)
ex_lab = np.array(ex_lab)
for m in TARGETS:
    k = enc.transform([m])[0]
    te_m = y[idx_te] == k
    ex_m = ex_lab == k
    r = dict(valid_recall_lstm=float((p_val[te_m] == k).mean()), excl_as_own_lstm=float((p_ex[ex_m] == k).mean()),
             valid_recall_rf=float((prf_val[te_m] == k).mean()), excl_as_own_rf=float((prf_ex[ex_m] == k).mean()),
             n_valid_test=int(te_m.sum()), n_excl=int(ex_m.sum()))
    top = Counter(enc.classes_[p] for p in p_ex[ex_m]).most_common(3)
    r["excl_top_assignments_lstm"] = top
    out[m] = r
    print(f"{m}: held-out valid recall LSTM {r['valid_recall_lstm']:.3f} (n={r['n_valid_test']}), excluded assigned to own class {r['excl_as_own_lstm']:.3f} (n={r['n_excl']}) | RF {r['valid_recall_rf']:.3f} vs {r['excl_as_own_rf']:.3f} | top LSTM assignments of excluded: {top}")
json.dump(dict(stats=res, classifier=out), open(OUT / "exclusion_analysis.json", "w"), indent=1)


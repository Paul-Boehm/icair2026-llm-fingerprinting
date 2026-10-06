"""Descriptive statistics on the new dataset (paper sections 3.1-3.5 equivalents)."""
import numpy as np
import pandas as pd
from scipy.stats import chisquare, pearsonr

from common import OUT, load

df = load()
rows = []
for model, g in df.groupby("model_name"):
    seqs = g["seq"].tolist()
    arr = np.array(seqs)

    counts = np.bincount(arr.ravel(), minlength=11)[1:]
    chi2, p = chisquare(counts)

    rhos, ps = [], []
    for s in seqs:
        if len(set(s)) > 1:
            r, pv = pearsonr(s[:-1], s[1:])
            rhos.append(r)
            ps.append(pv)
    med_rho = float(np.median(rhos))
    frac_sig = float(np.mean(np.array(ps) < 0.05))

    first = arr[:, 0]
    fc = np.bincount(first, minlength=11)[1:]
    pref = int(np.argmax(fc) + 1)
    pref_freq = 100 * fc.max() / len(first)

    uniq1 = 100 * np.mean([len(set(s[:10])) == 10 for s in seqs])
    uniq2 = 100 * np.mean([len(set(s[10:20])) == 10 for s in seqs])

    steps = []
    for s in seqs:
        seen = set()
        for i, x in enumerate(s, 1):
            seen.add(x)
            if len(seen) == 10:
                steps.append(i)
                break
    steps_mean = float(np.mean(steps)) if steps else float("nan")

    diffs = np.diff(arr, axis=1).ravel()
    zero_step = 100 * np.mean(diffs == 0)

    rows.append(
        dict(
            model=model,
            chi2=chi2,
            p_value=p,
            median_rho1=med_rho,
            frac_sig_rho=frac_sig,
            pref_first_digit=pref,
            pref_first_freq=pref_freq,
            seq_mean=arr.mean(),
            pct_unique_first10=uniq1,
            pct_unique_next10=uniq2,
            steps_to_full_set=steps_mean,
            n_full_set=len(steps),
            pct_zero_step=zero_step,
            n_unique_seq=g["sequence"].nunique(),
        )
    )

res = pd.DataFrame(rows).sort_values("median_rho1")
res.to_csv(OUT / "descriptive_stats.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(res.round(3).to_string(index=False))

# Shannon entropy per position
ent = {}
for model, g in df.groupby("model_name"):
    arr = np.array(g["seq"].tolist())
    e = []
    for pos in range(arr.shape[1]):
        p = np.bincount(arr[:, pos], minlength=11)[1:] / len(arr)
        p = p[p > 0]
        e.append(-(p * np.log2(p)).sum())
    ent[model] = e
pd.DataFrame(ent).to_csv(OUT / "entropy_per_position.csv", index_label="position0")
e = pd.DataFrame(ent)
print("\nMean entropy (bits) over positions 1-10 / 11-50:")
print(pd.DataFrame({"pos1-10": e.iloc[:10].mean(), "pos11-50": e.iloc[10:].mean()}).round(3))

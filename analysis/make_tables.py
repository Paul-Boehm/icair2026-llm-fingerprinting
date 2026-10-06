"""Builds Tables 1-7 of the paper as CSV files (results/tables/) and as one Markdown file (results/tables/tables.md).

Everything is computed from generation/output/ and from the result files written by
descriptive_stats.py, classify.py and rf_importance.py. Only the release dates and
settings of Table 1 are typed in below (they come from the provider documentation and
from generation/generate_sequences.py).

Usage: python make_tables.py   (run descriptive_stats.py, classify.py and rf_importance.py first)
"""
import json
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from common import OUT, load

TAB = OUT / "tables"
TAB.mkdir(exist_ok=True)

# model_name in the data -> (name in the paper, release date, setting)
META = {
    "gpt-3.5-turbo-0125": ("gpt-3.5-turbo-0125", "Jan 25, 2024", "default"),
    "gpt-5-nano-2025-08-07": ("gpt-5-nano-2025-08-07", "Aug 7, 2025", "reasoning minimal"),
    "gemini-3.8-flash": ("gemini-3.8-flash", "Sep 2, 2026", "default"),
    "deepseek-flash": ("deepseek-v4.1-flash", "Sep 10, 2026", "thinking off"),
    "gpt-5.4-nano": ("gpt-5.4-nano", "Mar 17, 2026", "reasoning none"),
    "deepseek-v4-pro": ("deepseek-v4-pro", "Aug 13, 2026", "thinking off"),
    "gemini-3-flash-preview": ("gemini-3-flash-preview", "Dec 17, 2025", "default"),
    "gpt-5-2025-08-07": ("gpt-5-2025-08-07", "Aug 7, 2025", "reasoning minimal"),
    "gpt-5.4": ("gpt-5.4", "Mar 5, 2026", "reasoning none"),
    "gpt-5.4-mini": ("gpt-5.4-mini", "Mar 17, 2026", "reasoning none"),
    "prng": ("PRNG", "-", "seed 2026"),
}
name = lambda m: META[m][0]


def r(x, n=2):
    """Round half up (the paper's convention); floats are exact for the x.xx5 values that occur here."""
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def pct(count, total):
    return str(Decimal(count * 100) / Decimal(total)).split(".")[0] + "." + str((Decimal(count * 100) / Decimal(total)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)).split(".")[1] + "%"

ds = pd.read_csv(OUT / "descriptive_stats.csv").set_index("model")
gs = pd.read_csv(OUT.parent.parent / "generation" / "output" / "generation_summary.csv").set_index("model_name")
df = load()
tables = {}

# Table 1: model overview, attempts, exclusion rate, chi-squared test
rows = []
for m, row in ds.sort_values("chi2", ascending=False).iterrows():
    rows.append(dict(Model=name(m), Release=META[m][1], Setting=META[m][2], Attempts=int(gs.loc[m, "total_attempts"]),
                     Excl_pct=r(gs.loc[m, "exclusion_rate_pct"], 1), chi2=r(row.chi2),
                     p="<0.001" if row.p_value < 0.001 else r(row.p_value, 3)))
tables["table1_models"] = pd.DataFrame(rows)

# Table 2: lag-1 autocorrelation
t2 = ds.sort_values("median_rho1")[["median_rho1", "frac_sig_rho"]].copy()
t2.index = [name(m) for m in t2.index]
t2.columns = ["Median_rho1", "Fraction_significant"]
tables["table2_autocorrelation"] = t2.map(r).rename_axis("Model").reset_index()

# Table 3: most and second most frequent first number
rows = []
for m in ds.sort_values("pref_first_freq", ascending=False).index:
    g = df[df.model_name == m]
    f = np.bincount([s[0] for s in g.seq], minlength=11)[1:]
    o = np.argsort(-f)
    if m == "prng":
        rows.append(dict(Model="PRNG", Pref_number="-", Freq="uniform", Second_number="-", Second_freq="uniform", Seq_mean=r(ds.loc[m, "seq_mean"])))
    else:
        rows.append(dict(Model=name(m), Pref_number=int(o[0] + 1), Freq=pct(int(f[o[0]]), len(g)), Second_number=int(o[1] + 1),
                         Second_freq=pct(int(f[o[1]]), len(g)), Seq_mean=r(ds.loc[m, "seq_mean"])))
tables["table3_first_number"] = pd.DataFrame(rows)

# Table 4: urn model metrics
t4 = ds.sort_values(["pct_unique_first10", "pct_unique_next10"], ascending=False)[["pct_unique_first10", "pct_unique_next10", "steps_to_full_set"]].copy()
t4.index = [name(m) for m in t4.index]
t4.columns = ["Unique_first10_pct", "Unique_next10_pct", "Steps_to_full_set"]
tables["table4_urn_model"] = t4.map(r).rename_axis("Model").reset_index()

# Table 5: feature baselines vs. LSTM (cross-validated accuracy after deduplication, mean of two repetitions)
rows = []
for L, S, label in [(50, 1, "Single-shot, L = 50"), (15, 5, "Five-shot, L = 15"), (25, 5, "Five-shot, L = 25")]:
    row5 = {"Configuration": label}
    for clf, col in [("logreg", "Logistic_Reg"), ("rf", "Random_Forest"), ("lstm", "LSTM")]:
        f_ = OUT / f"summary_{clf}_L{L}_S{S}_dedup.json"
        row5[col] = r(json.load(open(f_))["acc_mean"], 3) if f_.exists() else None
    rows.append(row5)
tables["table5_baselines"] = pd.DataFrame(rows)

# Table 6: Random Forest importance per feature group
imp = json.load(open(OUT / "rf_group_importance.json"))
labels = {"number_pair_frequency": "Ordered adjacent-pair frequencies", "first_10_numbers": "First ten numbers",
          "number_frequency": "Number frequencies", "average_same_number_distance": "Mean recurrence gap",
          "repetition_coefficient": "Immediate repetition coefficient"}
tables["table6_rf_importance"] = pd.DataFrame([{"Feature_group": lab, "Single_shot_L50": r(imp["L50_S1"][k], 3),
                                                "Five_shot_L25": r(imp["L25_S5"][k], 3)} for k, lab in labels.items()])

# Table 7: per-class precision / recall / F1 of the LSTM (first repetition)
a = pd.read_csv(OUT / "perclass_lstm_L50_S1_dedup.csv").set_index("model")
b = pd.read_csv(OUT / "perclass_lstm_L25_S5_dedup.csv").set_index("model")
rows = []
for m in sorted(META, key=lambda x: name(x).lower()):
    rows.append({"Model": name(m), "Single_prec": a.loc[m, "precision"], "Single_rec": a.loc[m, "recall"], "Single_f1": a.loc[m, "f1"],
                 "Five_prec": b.loc[m, "precision"], "Five_rec": b.loc[m, "recall"], "Five_f1": b.loc[m, "f1"]})
tables["table7_lstm_per_class"] = pd.DataFrame(rows).set_index("Model").map(r).reset_index()

def to_md(t):
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


with open(TAB / "tables.md", "w", encoding="utf8") as md:
    for key, t in tables.items():
        t.to_csv(TAB / f"{key}.csv", index=False)
        md.write(f"## {key}\n\n{to_md(t)}\n\n")
        print(key, t.shape)
print("written to", TAB)


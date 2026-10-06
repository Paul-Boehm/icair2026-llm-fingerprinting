"""Figures for the revised paper. Plot code for sunburst / recurrence gap / first-token /
step-size / entropy is taken from the original AIR_ModelSequencesAnalysis.ipynb, only model
names and ordering were adapted to the new dataset. Extra figures are new."""
import collections
import glob
import json
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Wedge
from scipy.stats import entropy, pearsonr

from common import OUT, load

warnings.filterwarnings("ignore")
FIG = OUT.parent / "figures"
FIG.mkdir(exist_ok=True)

df = load()
df["parsed_seq"] = df["seq"]
MODEL_COLUMN = "model_name"
center_model = "prng"
custom_order = [
    "deepseek-flash", "deepseek-v4-pro",
    "gemini-3-flash-preview", "gemini-3.8-flash",
    "gpt-3.5-turbo-0125", "gpt-5.4-mini",
    "gpt-5.4-nano", "gpt-5.4",
    "gpt-5-nano-2025-08-07", "gpt-5-2025-08-07",
]
all_models = df["model_name"].unique().tolist()
satellite_models = [m for m in custom_order if m in all_models]
n_cols = 2
n_rows = (len(satellite_models) + n_cols - 1) // n_cols


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.eps", format="eps", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ 1. sunburst (original)
def make_sunburst():
    MAX_DEPTH = 5
    CUMULATIVE_THRESHOLD = 0.20
    d = df[df["parsed_seq"].map(len) >= MAX_DEPTH]
    all_nums = set()
    for s in d["parsed_seq"]:
        all_nums.update(s[:MAX_DEPTH])
    cmap = plt.get_cmap("tab20")
    val_to_color = {num: cmap(i % 20) for i, num in enumerate(sorted(all_nums))}

    def get_winning_prefixes(subset):
        seqs = [tuple(x[:MAX_DEPTH]) for x in subset["parsed_seq"]]
        counts = collections.Counter(seqs)
        total = sum(counts.values())
        current_mass = 0.0
        winning = {()}
        for seq, count in counts.most_common():
            current_mass += count / total
            for i in range(1, len(seq) + 1):
                winning.add(seq[:i])
            if current_mass >= CUMULATIVE_THRESHOLD:
                break
        return winning

    def get_wedges(model_name):
        subset = d[d[MODEL_COLUMN] == model_name].copy()
        seqs_all = subset["parsed_seq"].tolist()
        winning = get_winning_prefixes(subset)
        wedges = []

        def build(idxs, depth, a0, a1, path, parent_p):
            if depth >= MAX_DEPTH:
                return
            val_map = {i: seqs_all[i][depth] for i in idxs}
            counts = collections.Counter(val_map.values())
            total = sum(counts.values())
            cur = a0
            for val, count in sorted(counts.items(), key=lambda x: x[0], reverse=True):
                lp = count / total
                ap = parent_p * lp
                ang = (a1 - a0) * lp
                new_path = path + (val,)
                win = new_path in winning
                wedges.append(dict(depth=depth, val=val, start=cur, end=cur + ang,
                                   color=val_to_color.get(val, "grey") if win else "#E0E0E0",
                                   is_winner=win, absolute_prob=ap))
                build([i for i in idxs if val_map[i] == val], depth + 1, cur, cur + ang, new_path, ap)
                cur += ang

        build(list(range(len(subset))), 0, 0, np.pi, (), 1.0)
        return wedges

    def draw(ax, model_name, is_center=False):
        wedges = get_wedges(model_name)
        ax.set_aspect("equal")
        ax.add_patch(Wedge((0, 0), 1, 0, 180, color="lightgray", ec="white"))
        ft = 18 if is_center else 14
        fs = 14 if is_center else 10
        fi = 10 if is_center else 8
        ax.text(0, 0.5, "Start", ha="center", va="center", fontsize=fs, fontweight="bold", color="#333333")
        placed = []
        for w in wedges:
            r_in, r_out = w["depth"] + 1, w["depth"] + 2
            t1, t2 = np.degrees(w["start"]), np.degrees(w["end"])
            ax.add_patch(Wedge((0, 0), r_out, t1, t2, width=1.0, facecolor=w["color"],
                               edgecolor="white", linewidth=0.5))
            mid = np.radians((t1 + t2) / 2)
            md = np.degrees(mid)
            if (t2 - t1) > 3:
                mr = (r_in + r_out) / 2
                rot = md - 90
                if rot < -90:
                    rot += 180
                ax.text(mr * np.cos(mid), mr * np.sin(mid), str(w["val"]), ha="center", va="center",
                        rotation=rot, fontsize=fi, fontweight="bold",
                        color="black" if w["color"] == "#E0E0E0" else "white")
            if w["is_winner"] and w["depth"] == MAX_DEPTH - 1:
                if not any(abs(p - md) < 4.0 for p in placed):
                    placed.append(md)
                    lr = r_out + 0.3
                    rot = md - 90
                    if rot < -90:
                        rot += 180
                    ax.text(lr * np.cos(mid), lr * np.sin(mid), f"{w['absolute_prob']:.1%}", ha="center",
                            va="center", rotation=rot, fontsize=fi, fontweight="bold", color="#333333")
        lim = MAX_DEPTH + 2.5
        ax.set_xlim(-lim, lim)
        ax.set_ylim(0, lim)
        ax.axis("off")
        ax.set_title(model_name, fontsize=ft, y=0.9)

    total_rows = 1 + math.ceil(len(satellite_models) / 2)
    fig = plt.figure(figsize=(20, 6 * total_rows), constrained_layout=True)
    gs = gridspec.GridSpec(total_rows, 2, figure=fig, height_ratios=[1.5] + [1.0] * (total_rows - 1))
    draw(fig.add_subplot(gs[0, :]), center_model, True)
    for i, m in enumerate(satellite_models):
        draw(fig.add_subplot(gs[1 + i // 2, i % 2]), m)
    plt.suptitle("Sequence Generation Analysis: PRNG vs Models", fontsize=24, y=1.01)
    save(fig, "sequence_analysis_sunburst")


# ------------------------------------------------------------------ 2. recurrence gap (original)
def make_recurrence():
    def gaps(seq):
        locs = collections.defaultdict(list)
        for i, n in enumerate(seq):
            locs[n].append(i)
        return [(ix[i + 1] - ix[i]) - 1 for ix in locs.values() for i in range(len(ix) - 1)]

    raw = {m: collections.Counter(g for s in df[df.model_name == m]["parsed_seq"] for g in gaps(s))
           for m in all_models}
    mx = 20
    sat = {}
    for m in satellite_models:
        row = {g: raw[m].get(g, 0) for g in range(mx + 1)}
        row[f">{mx}"] = sum(c for g, c in raw[m].items() if g > mx)
        sat[m] = row
    sdf = pd.DataFrame.from_dict(sat, orient="index")
    ylim = sdf.max().max() * 1.1
    fig = plt.figure(figsize=(16, 4 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig)
    for i, m in enumerate(satellite_models):
        ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
        y = sdf.loc[m].values
        xl = [str(g) for g in range(mx + 1)] + [f">{mx}"]
        xp = range(len(xl))
        ax.bar(xp, y, color=["#4c72b0"] * (len(xp) - 1) + ["#c44e52"], edgecolor="black", alpha=0.8)
        ax.set_ylim(0, ylim)
        ax.set_title(m, fontsize=12, fontweight="bold")
        ax.set_xticks(xp)
        ax.set_xticklabels(xl, rotation=45, fontsize=8)
        if i % n_cols == 0:
            ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for idx in {0, int(np.argmax(y))}:
            ax.annotate(f"{y[idx]}", xy=(idx, y[idx]), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    plt.suptitle(f"Recurrence Gap Distribution (Models): Gaps 0-{mx}", fontsize=16, y=1.01)
    plt.tight_layout()
    save(fig, "recurrence_gap_models")

    mx = 40
    c = raw[center_model]
    row = {g: c.get(g, 0) for g in range(mx + 1)}
    row[f">{mx}"] = sum(v for g, v in c.items() if g > mx)
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(111)
    xl = [str(g) for g in range(mx + 1)] + [f">{mx}"]
    y = list(row.values())
    xp = range(len(xl))
    ax.bar(xp, y, color=["#55a868"] * (len(xp) - 1) + ["#c44e52"], edgecolor="black", alpha=0.8)
    ax.set_title(f"{center_model} (Baseline): Gaps 0-{mx}", fontsize=14, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(xl, rotation=45, fontsize=8)
    ax.set_xlabel("Gap Size")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for idx in {0, int(np.argmax(y))}:
        ax.annotate(f"{y[idx]}", xy=(idx, y[idx]), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    save(fig, "recurrence_gap_truerandom")


# ------------------------------------------------------------------ 3. first-number distribution (original)
def make_first_number():
    def rel(subset):
        first = [s[0] for s in subset["parsed_seq"] if len(s) > 0]
        allv = [n for s in subset["parsed_seq"] for n in s]
        fc, tc = collections.Counter(first), collections.Counter(allv)
        return ([fc.get(i, 0) / len(first) for i in range(1, 11)],
                [tc.get(i, 0) / len(allv) for i in range(1, 11)])

    def plot(ax, name, fd, td):
        x = np.arange(1, 11)
        w = 0.4
        ax.bar(x - w / 2, fd, w, label="First Token", color="#1f77b4", alpha=0.9)
        ax.bar(x + w / 2, td, w, label="All Tokens", color="#ff7f0e", alpha=0.9)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_ylim(0, max(max(fd), max(td)) * 1.25)
        ax.set_yticklabels(["{:,.0%}".format(v) for v in ax.get_yticks()])

    fig = plt.figure(figsize=(16, 4 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig)
    for i, m in enumerate(satellite_models):
        ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
        plot(ax, m, *rel(df[df.model_name == m]))
        if i % n_cols == 0:
            ax.set_ylabel("Rel. Freq")
        if i == 0:
            ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.suptitle("Number Distribution: First Token vs. Total Sequence (Relative Frequency)", fontsize=16, y=1.01)
    plt.tight_layout()
    save(fig, "first_number_distribution_models")

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    plot(ax, center_model + " (Baseline)", *rel(df[df.model_name == center_model]))
    ax.set_ylabel("Rel. Freq")
    ax.set_xlabel("Number (1-10)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    save(fig, "first_number_distribution_truerandom")


# ------------------------------------------------------------------ 4. step size (original)
def make_steps():
    res = {}
    for m in all_models:
        c = collections.Counter()
        for s in df[df.model_name == m]["parsed_seq"]:
            c.update([s[i + 1] - s[i] for i in range(len(s) - 1)])
        res[m] = c

    def plot(ax, name, counts, ylim=None):
        xs = list(range(-9, 10))
        ys = [counts.get(x, 0) for x in xs]
        cols = ["#7f7f7f" if x == 0 else "#d62728" if x < 0 else "#1f77b4" for x in xs]
        ax.bar(xs, ys, color=cols, edgecolor="black", alpha=0.8)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xticks(np.arange(-9, 10, 1))
        ax.set_xticklabels(np.arange(-9, 10, 1), fontsize=7)
        if ylim:
            ax.set_ylim(0, ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    ylim = max(max(res[m].values()) for m in satellite_models) * 1.1
    fig = plt.figure(figsize=(16, 4 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig)
    for i, m in enumerate(satellite_models):
        ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
        plot(ax, m, res[m], ylim)
        if i % n_cols == 0:
            ax.set_ylabel("Frequency")
    plt.suptitle("Step Size Distribution: Downward Steps (Left) vs Upward Jumps (Right)", fontsize=16, y=1.01)
    plt.tight_layout()
    save(fig, "step_size_distribution_models")

    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(111)
    c = res[center_model]
    plot(ax, center_model + " (Baseline)", c, max(c.values()) * 1.1)
    ax.set_xlabel("Step Magnitude (Negative = Down, Positive = Up)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    save(fig, "step_size_distribution_truerandom")


# ------------------------------------------------------------------ 5. entropy (original)
def make_entropy():
    families = {
        "DeepSeek Family": ["deepseek-flash", "deepseek-v4-pro"],
        "Gemini Family": ["gemini-3-flash-preview", "gemini-3.8-flash"],
        "GPT-5.4 Family": ["gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.4"],
        "Remaining Models": ["gpt-3.5-turbo-0125", "gpt-5-nano-2025-08-07", "gpt-5-2025-08-07"],
    }
    D = 50

    def pos_ent(subset):
        out = []
        for d in range(D):
            vals = [s[d] for s in subset["parsed_seq"] if len(s) > d]
            if not vals:
                out.append(0)
                continue
            c = collections.Counter(vals)
            out.append(entropy(np.array([v / len(vals) for v in c.values()]), base=2))
        return out

    results = {m: pos_ent(df[df.model_name == m]) for m in all_models}
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes = axes.flatten()
    for idx, (fam, members) in enumerate(families.items()):
        ax = axes[idx]
        x = np.arange(1, D + 1)
        colors = plt.cm.tab10(np.linspace(0, 1, len(members)))
        for i, m in enumerate(members):
            ax.plot(x, results[m], marker="o", markersize=3, linewidth=2, alpha=0.8, label=m, color=colors[i])
        ax.plot(x, results[center_model], linewidth=3, color="black", linestyle="--",
                label="Baseline (PRNG)", alpha=0.6)
        ax.axhline(y=3.3219, color="grey", linestyle=":", alpha=0.5, label="Max Possible Entropy")
        ax.set_title(fam, fontsize=14, fontweight="bold")
        ax.set_xlabel("Sequence Position")
        ax.set_ylabel("Entropy (Bits)")
        ax.set_ylim(0, 3.5)
        ticks = np.arange(0, D + 1, 5)
        ticks[0] = 1
        ax.set_xticks(ticks)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower left", fontsize=9)
    plt.suptitle(f"Randomness Decay: Shannon Entropy per Sequence Position (Depth 1-{D})", fontsize=20, y=1.02)
    plt.tight_layout()
    save(fig, "shannon_entropy_plot")


# ------------------------------------------------------------------ 6. classification figures
def make_confusions():
    for tag, name in [("lstm_L50_S1_dedup", "confusion_matrix_maxlen50_shotcount1"),
                      ("lstm_L15_S5_dedup", "confusion_matrix_maxlen15_shotcount5")]:
        f = OUT / f"confusion_{tag}.csv"
        if not f.exists():
            continue
        cm = pd.read_csv(f, index_col=0)
        fig = plt.figure(figsize=(10, 8))
        sns.heatmap(cm.values, annot=True, fmt="d", cmap="Blues", xticklabels=cm.columns, yticklabels=cm.index)
        L, S = tag.split("_")[1][1:], tag.split("_")[2][1:]
        plt.title(f"Confusion Matrix (LSTM, leak-safe): MAX_LEN={L}, Shotcount={S}")
        plt.xlabel("Predicted Model")
        plt.ylabel("Actual Model")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        save(fig, name)


def make_grid():
    files = sorted(glob.glob(str(OUT / "grid_lstm_S*.json")))
    rows = [r for f in files for r in json.load(open(f))]
    if not rows:
        return
    g = pd.DataFrame(rows).pivot(index="bag_size", columns="max_len", values="acc").sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    hl = np.full(g.shape, False)
    for i in range(g.shape[0]):
        hl[i, int(np.nanargmax(g.iloc[i].values))] = True
    sns.heatmap(g, annot=True, cmap="Blues", fmt=".3f", ax=ax, cbar=False)
    ax.set_title("Accuracy Heatmap (Row Maxima Highlighted)")
    ax.set_ylabel("Shotcount")
    ax.set_xlabel("Max Sequence Length")
    for t, h in zip(ax.texts, hl.flatten()):
        if h:
            t.set_color("red")
            t.set_weight("bold")
    plt.tight_layout()
    save(fig, "accuracy_heatmap")

    fig, ax = plt.subplots(figsize=(8, 5))
    for s, row in g.iterrows():
        ax.plot(row.index, row.values, marker="o", label=f"{s}-shot")
    ax.set_xlabel("Max Sequence Length")
    ax.set_ylabel("Accuracy")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    ax.set_title("Accuracy vs. Sequence Length by Shot Count (LSTM)")
    save(fig, "accuracy_vs_length")


def make_clf_summary():
    f = OUT / "classification_summary.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, (L, S, title) in zip(axes, [(50, 1, "Single-shot (L=50)"), (15, 5, "Five-shot (L=15)")]):
        sub = d[(d.max_len == L) & (d.bag_size == S)]
        xs = np.arange(3)
        for k, (dd, col, lab) in enumerate([(True, "#1f77b4", "deduplicated (leak-safe)"),
                                            (False, "#ff7f0e", "raw")]):
            s = sub[sub.dedupe == dd].set_index("clf").loc[["logreg", "rf", "lstm"]]
            ax.bar(xs + (k - 0.5) * 0.38, s.acc_mean, 0.38, color=col, label=lab, alpha=0.9,
                   yerr=[s.acc_mean - s.ci95_lo, s.ci95_hi - s.acc_mean], capsize=4)
            for x, v in zip(xs + (k - 0.5) * 0.38, s.acc_mean):
                ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(["LogReg", "Random Forest", "LSTM"])
        ax.set_ylim(0.5, 1.03)
        ax.set_ylabel("Accuracy (5-fold CV, 2 repeats, Wilson 95% CI)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    save(fig, "classifier_comparison")

    fig, ax = plt.subplots(figsize=(12, 5))
    a = pd.read_csv(OUT / "perclass_lstm_L50_S1_dedup.csv").set_index("model")
    b = pd.read_csv(OUT / "perclass_lstm_L15_S5_dedup.csv").set_index("model")
    idx = np.arange(len(a))
    ax.bar(idx - 0.2, a.f1, 0.4, label="Single-shot (L=50)", color="#1f77b4")
    ax.bar(idx + 0.2, b.f1.reindex(a.index), 0.4, label="Five-shot (L=15)", color="#2ca02c")
    ax.set_xticks(idx)
    ax.set_xticklabels(a.index, rotation=45, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    ax.set_title("Per-class F1 (LSTM, deduplicated)")
    plt.tight_layout()
    save(fig, "per_class_f1")


# ------------------------------------------------------------------ 7. additional descriptive figures
def make_autocorr():
    data, labels = [], []
    order = sorted(all_models, key=lambda m: np.median(
        [pearsonr(s[:-1], s[1:])[0] for s in df[df.model_name == m]["parsed_seq"] if len(set(s)) > 1]))
    for m in order:
        r = [pearsonr(s[:-1], s[1:])[0] for s in df[df.model_name == m]["parsed_seq"] if len(set(s)) > 1]
        data.append(r)
        labels.append(m)
    fig, ax = plt.subplots(figsize=(11, 6))
    bp = ax.boxplot(data, vert=False, labels=labels, patch_artist=True, showfliers=False)
    for patch, l in zip(bp["boxes"], labels):
        patch.set_facecolor("#55a868" if l == center_model else "#4c72b0")
        patch.set_alpha(0.8)
    ax.axvline(0, color="black", linestyle=":", alpha=0.6)
    ax.set_xlabel("Lag-1 autocorrelation per sequence")
    ax.set_title("Lag-1 Autocorrelation Distribution per Model")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    save(fig, "autocorrelation_boxplot")


def make_urn():
    rows = []
    for m in all_models:
        seqs = df[df.model_name == m]["parsed_seq"].tolist()
        steps = []
        for s in seqs:
            seen = set()
            for i, x in enumerate(s, 1):
                seen.add(x)
                if len(seen) == 10:
                    steps.append(i)
                    break
        rows.append(dict(model=m,
                         first10=100 * np.mean([len(set(s[:10])) == 10 for s in seqs]),
                         next10=100 * np.mean([len(set(s[10:20])) == 10 for s in seqs]),
                         steps=np.mean(steps)))
    r = pd.DataFrame(rows).sort_values("first10", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    idx = np.arange(len(r))
    axes[0].bar(idx - 0.2, r.first10, 0.4, label="First 10 tokens", color="#1f77b4")
    axes[0].bar(idx + 0.2, r.next10, 0.4, label="Next 10 tokens", color="#ff7f0e")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(r.model, rotation=60, ha="right")
    axes[0].set_ylabel("% of sequences with all 10 digits unique")
    axes[0].legend()
    axes[0].set_title("'Urn model' adherence", fontweight="bold")
    axes[1].bar(idx, r.steps, color=["#55a868" if m == center_model else "#4c72b0" for m in r.model])
    axes[1].axhline(29.29, color="red", linestyle="--", label="Coupon-collector expectation (29.3)")
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels(r.model, rotation=60, ha="right")
    axes[1].set_ylabel("Mean steps until all 10 digits seen")
    axes[1].legend()
    axes[1].set_title("Steps to full digit set", fontweight="bold")
    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    save(fig, "urn_metrics")


def make_transitions():
    models = [center_model] + satellite_models
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    for ax, m in zip(axes.flatten(), models):
        M = np.zeros((10, 10))
        for s in df[df.model_name == m]["parsed_seq"]:
            for a, b in zip(s, s[1:]):
                M[a - 1, b - 1] += 1
        M = M / M.sum(axis=1, keepdims=True)
        sns.heatmap(M, ax=ax, cmap="viridis", vmin=0, vmax=0.4, cbar=False,
                    xticklabels=range(1, 11), yticklabels=range(1, 11))
        ax.set_title(m, fontweight="bold")
        ax.set_xlabel("next")
        ax.set_ylabel("current")
    for ax in axes.flatten()[len(models):]:
        ax.axis("off")
    plt.suptitle("Transition probabilities P(next | current)", fontsize=18, y=1.0)
    plt.tight_layout()
    save(fig, "transition_matrices")


def make_position_heatmaps():
    models = [center_model] + satellite_models
    P = 20
    fig, axes = plt.subplots(3, 4, figsize=(22, 13))
    for ax, m in zip(axes.flatten(), models):
        arr = np.array(df[df.model_name == m]["parsed_seq"].tolist())[:, :P]
        H = np.array([np.bincount(arr[:, p], minlength=11)[1:] / len(arr) for p in range(P)]).T
        sns.heatmap(H, ax=ax, cmap="magma", vmin=0, vmax=0.6, cbar=False,
                    xticklabels=range(1, P + 1), yticklabels=range(1, 11))
        ax.set_title(m, fontweight="bold")
        ax.set_xlabel("position")
        ax.set_ylabel("digit")
    for ax in axes.flatten()[len(models):]:
        ax.axis("off")
    plt.suptitle("P(digit | position) - deterministic onset", fontsize=18, y=1.0)
    plt.tight_layout()
    save(fig, "position_digit_heatmaps")


if __name__ == "__main__":
    import sys
    only = set(sys.argv[1:])
    steps = dict(sunburst=make_sunburst, recurrence=make_recurrence, first=make_first_number, steps=make_steps,
                 entropy=make_entropy, confusion=make_confusions, grid=make_grid, clf=make_clf_summary,
                 autocorr=make_autocorr, urn=make_urn, trans=make_transitions, pos=make_position_heatmaps)
    for k, fn in steps.items():
        if not only or k in only:
            fn()

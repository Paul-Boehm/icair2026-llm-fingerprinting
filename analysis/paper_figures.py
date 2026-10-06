"""Compact, greyscale-safe JPG figures for the ACI (Word) paper. Print is black and white."""
import collections
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import entropy

from common import OUT, load

FIG = OUT.parent / "figures_paper"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Calibri" if any("calibri" in f.name.lower() for f in font_manager.fontManager.ttflist) else "DejaVu Sans",
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6})
W = 15.9 / 2.54  # text width in inches

df = load()
ORDER = ["deepseek-flash", "deepseek-v4-pro", "gemini-3-flash-preview", "gemini-3.8-flash", "gpt-3.5-turbo-0125",
         "gpt-5-2025-08-07", "gpt-5-nano-2025-08-07", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "prng"]
SHORT = ["deepseek-v4.1-flash"] + ORDER[1:-1] + ["PRNG"]  # real API model names
NAME = dict(zip(ORDER, SHORT))
LLMS = [m for m in ORDER if m != "prng"]
OTHERS = [m for m in LLMS if m != "gpt-3.5-turbo-0125"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.jpg", dpi=300, bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)
    print("saved", name)


def seqs(m):
    return df[df.model_name == m]["seq"].tolist()


# ---------------- Figure 1: step size + recurrence gap
def step_dist(m):
    c = collections.Counter()
    for s in seqs(m):
        c.update(s[i + 1] - s[i] for i in range(len(s) - 1))
    tot = sum(c.values())
    return np.array([c.get(x, 0) / tot for x in range(-9, 10)])


def gap_dist(m, maxg=30):
    c = collections.Counter()
    for s in seqs(m):
        loc = collections.defaultdict(list)
        for i, n in enumerate(s):
            loc[n].append(i)
        for ix in loc.values():
            c.update(ix[i + 1] - ix[i] - 1 for i in range(len(ix) - 1))
    tot = sum(c.values())
    return np.array([c.get(g, 0) / tot for g in range(maxg + 1)])


def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    for a, fn, xs, xl in [(ax[0], step_dist, np.arange(-9, 10), "Step size (next minus current number)"),
                          (ax[1], gap_dist, np.arange(0, 31), "Recurrence gap (numbers in between)")]:
        others = np.array([fn(m) for m in OTHERS])
        a.fill_between(xs, others.min(0), others.max(0), color="#c6dbef", label="9 LLMs, range")
        a.plot(xs, others.mean(0), color="#08519c", lw=1.5, marker="s", ms=2.5, label="9 LLMs, mean")
        a.plot(xs, fn("gpt-3.5-turbo-0125"), color="#e6550d", lw=1.1, ls=":", marker="^", ms=2.8, label="gpt-3.5-turbo-0125")
        a.plot(xs, fn("prng"), color="black", lw=1.0, ls="--", marker="o", ms=2.5, mfc="white", label="PRNG")
        a.set_xlabel(xl)
        a.set_ylabel("Relative frequency")
        a.grid(alpha=0.25, lw=0.4)
    ax[0].set_xticks(range(-9, 10, 3))
    ax[1].set_xticks(range(0, 31, 5))
    ax[0].legend(loc="upper center", frameon=False, ncol=1)
    ax[0].set_title("(a) Step sizes", loc="left")
    ax[1].set_title("(b) Recurrence gaps", loc="left")
    plt.tight_layout()
    save(fig, "fig1_steps_gaps")


# ---------------- Figure 2: entropy per position
def fig2():
    fams = {"(a) DeepSeek": ["deepseek-flash", "deepseek-v4-pro"],
            "(b) Gemini": ["gemini-3-flash-preview", "gemini-3.8-flash"],
            "(c) GPT-5.4 family": ["gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano"],
            "(d) GPT-3.5 and GPT-5 family": ["gpt-3.5-turbo-0125", "gpt-5-2025-08-07", "gpt-5-nano-2025-08-07"]}
    styles = [dict(ls="-", marker="o"), dict(ls="-.", marker="s"), dict(ls=":", marker="^")]
    greys = ["#08519c", "#e6550d", "#31a354"]

    def pos_ent(m):
        arr = np.array(seqs(m))
        return [entropy(np.bincount(arr[:, p], minlength=11)[1:] / len(arr), base=2) for p in range(arr.shape[1])]

    fig, axes = plt.subplots(2, 2, figsize=(W, 4.6), sharex=True, sharey=True)
    x = np.arange(1, 51)
    for a, (title, members) in zip(axes.flatten(), fams.items()):
        for m, st, g in zip(members, styles, greys):
            a.plot(x, pos_ent(m), color=g, lw=1.0, ms=2, label=NAME[m], **st)
        a.plot(x, pos_ent("prng"), color="black", lw=0.8, ls="--", label="PRNG")
        a.set_title(title, loc="left")
        a.set_ylim(-0.85, 3.5)
        a.set_yticks([0, 1, 2, 3])
        a.set_xticks([1, 10, 20, 30, 40, 50])
        for c in (10, 20, 30, 40, 50):
            a.axvline(c, color="0.85", lw=0.5, zorder=0)
        a.grid(alpha=0.2, lw=0.4)
        a.legend(loc="lower center", frameon=False, fontsize=5.8, ncol=2, columnspacing=1.0, handlelength=2.2)
    for a in axes[1]:
        a.set_xlabel("Position in sequence")
    for a in axes[:, 0]:
        a.set_ylabel("Entropy (bits)")
    plt.tight_layout()
    save(fig, "fig2_entropy")


# ---------------- Figure 3: transition matrices
def fig3():
    picks = ["prng", "gpt-3.5-turbo-0125", "deepseek-flash", "gemini-3.8-flash", "gpt-5-nano-2025-08-07", "gpt-5.4-mini"]
    titles = NAME
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.3))
    for a, m in zip(axes.flatten(), picks):
        M = np.zeros((10, 10))
        for s in seqs(m):
            for u, v in zip(s, s[1:]):
                M[u - 1, v - 1] += 1
        M /= M.sum(1, keepdims=True)
        im = a.imshow(M, cmap="Blues", vmin=0, vmax=0.4)
        a.set_title(titles[m], loc="left")
        a.set_xticks(range(10))
        a.set_xticklabels(range(1, 11))
        a.set_yticks(range(10))
        a.set_yticklabels(range(1, 11))
    for i, a in enumerate(axes.flatten()):
        if i % 3 == 0:
            a.set_ylabel("Current number")
        else:
            a.set_yticklabels([])
        if i >= 3:
            a.set_xlabel("Next number")
        else:
            a.set_xticklabels([])
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="P(next | current)")
    save(fig, "fig3_transitions")


# ---------------- Figure 4: accuracy grid
def fig4():
    rows = [r for f in glob.glob(str(OUT / "grid_lstm_S*.json")) for r in json.load(open(f))]
    g = pd.DataFrame(rows).pivot(index="bag_size", columns="max_len", values="acc").sort_index()
    fig, a = plt.subplots(figsize=(W * 0.85, 2.4))
    a.imshow(g.values, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]
            top = j == int(np.nanargmax(g.values[i]))
            a.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=5.8, fontweight="bold" if top else "normal",
                   color="red" if top else ("white" if v > 0.86 else "black"),
                   bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92) if top else None)
    a.set_xticks(range(g.shape[1]))
    a.set_xticklabels(g.columns)
    a.set_yticks(range(g.shape[0]))
    a.set_yticklabels(g.index)
    a.set_xlabel("Numbers per sequence (L)")
    a.set_ylabel("Sequences per bag (shots)")
    plt.tight_layout()
    save(fig, "fig4_grid")


# ---------------- Figure 5: confusion matrices
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.6))
    for a, tag, title in zip(axes, ["lstm_L50_S1_dedup", "lstm_L25_S5_dedup"],
                             ["(a) Single-shot, L = 50", "(b) Five-shot, L = 25"]):
        cm = pd.read_csv(OUT / f"confusion_{tag}.csv", index_col=0)
        P = 100 * cm.values / cm.values.sum(1, keepdims=True)
        a.imshow(P, cmap="Blues", vmin=0, vmax=100)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                if P[i, j] >= 1:
                    a.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center", fontsize=5,
                           color="white" if P[i, j] > 55 else "black")
        a.set_xticks(range(11))
        a.set_xticklabels(SHORT, rotation=90, fontsize=5.5)
        a.set_yticks(range(11))
        a.set_yticklabels(SHORT, fontsize=5.5)
        a.set_xlabel("Predicted")
        a.set_ylabel("Actual")
        a.set_title(title, loc="left")
    plt.tight_layout()
    save(fig, "fig5_confusion")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()

"""Leak-safe accuracy grid figure from grid_cv_S*.json."""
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


def save(fig, name):
    fig.savefig(FIG / f"{name}.jpg", dpi=300, bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)
    print("saved", name)


# ---------------- Figure 4: accuracy grid
def fig4():
    rows = [r for f in glob.glob(str(OUT / "grid_cv_S*.json")) for r in json.load(open(f))]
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
    save(fig, "fig4_grid_cv")



fig4()

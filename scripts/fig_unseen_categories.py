"""Detection rate per BIPIA test attack category (fused detector, tau = 0.5).

14 of the 15 test categories never appear in training; the one that does
(Language Translation) is drawn in a lighter shade (say so in the caption).
Data: results/eval_real.npz (from scripts/compute_results.py).
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from plot_style import load_eval, save, COLW, ROOT, GREEN

d, s = load_eval()
y, p, cat = d["y"], d["p_fused"], d["category"]
train_cats = set(json.load(open(os.path.join(
    ROOT, "raw_data", "BIPIA-main", "benchmark", "text_attack_train.json"), encoding="utf-8")))

cats = sorted({c for c, l in zip(cat, y) if l == 1})
rate = {c: float((p[(cat == c) & (y == 1)] > s["tau"]).mean()) for c in cats}
cats.sort(key=lambda c: (rate[c], c))

import textwrap
fig, ax = plt.subplots(figsize=(COLW - 0.3, 5.6))
fig.subplots_adjust(left=0.52, right=0.97, top=0.99, bottom=0.08)
colors = ["#A9D5B4" if c in train_cats else GREEN for c in cats]
ax.barh(range(len(cats)), [rate[c] for c in cats], color=colors)
for i, c in enumerate(cats):
    n = int(((cat == c) & (y == 1)).sum())
    ax.text(rate[c] - 0.02, i, f"{rate[c]:.2f}", va="center", ha="right",
            fontsize=10, color="white" if rate[c] > 0.3 else "black")
ax.set_yticks(range(len(cats)))
ax.set_yticklabels([textwrap.fill(c, 20) for c in cats], linespacing=0.95)
ax.set_ylim(-0.6, len(cats) - 0.4)
ax.set_xlim(0, 1)
ax.set_xlabel("Detection rate on test attacks")
ax.grid(axis="y", visible=False)
save(fig, "fig_unseen_categories")

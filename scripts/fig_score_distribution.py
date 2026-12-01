"""Distribution of the fused detector's injection probability on the test set.

Benign and injected segments are shown separately with the removal threshold
tau; the count axis is logarithmic because benign segments outnumber injected.
Data: results/eval_real.npz (from scripts/compute_results.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from plot_style import load_eval, save, COLW, BLUE, ORANGE, RED

d, s = load_eval()
y, p = d["y"], d["p_fused"]
bins = np.linspace(0, 1, 21)
fig, ax = plt.subplots(figsize=(COLW, 2.4))
ax.hist(p[y == 0], bins=bins, color=BLUE, alpha=0.85, label=f"Benign (n={int((y == 0).sum())})")
ax.hist(p[y == 1], bins=bins, color=ORANGE, alpha=0.85, label=f"Injected (n={int((y == 1).sum())})")
ax.axvline(s["tau"], color=RED, ls="--", lw=1.5, label=f"Threshold τ = {s['tau']}")
ax.set_yscale("log")
ax.set_xlabel("Predicted injection probability")
ax.set_ylabel("Segments (log scale)")
ax.set_ylim(0.7, 3000)
ax.legend(loc="center", bbox_to_anchor=(0.5, 0.55), frameon=False, handlelength=1.2)
save(fig, "fig_score_distribution")

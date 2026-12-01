"""Feature-type ablation on the held-out test set.

Precision, recall and F1 of the injected class for four detectors: a text-only
TF-IDF + logistic-regression baseline, the hidden-state-only detector, the
gradient-only detector and the fused detector (our full method).
Data: results/eval_real.json (from scripts/compute_results.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from plot_style import load_eval, save, COLW, GREY, BLUE, ORANGE, GREEN

_, s = load_eval()
fa = s["feature_ablation"]
kinds = [("tfidf", "TF-IDF (text only)", GREY), ("hidden", "Hidden state", BLUE),
         ("gradient", "Gradient", ORANGE), ("fused", "Fused (ours)", GREEN)]
metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]

fig, ax = plt.subplots(figsize=(COLW, 2.6))
x = np.arange(len(metrics))
w = 0.2
for i, (k, label, c) in enumerate(kinds):
    vals = [fa[k][m] for m, _ in metrics]
    ax.bar(x + (i - 1.5) * w, vals, w, color=c, label=label)
ax.set_xticks(x)
ax.set_xticklabels([n for _, n in metrics])
lo = min(fa[k][m] for k, _, _ in kinds for m, _ in metrics)
ax.set_ylim(max(0.0, np.floor(lo * 10) / 10 - 0.05), 1.0)
ax.set_ylabel("Score (injected class)")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False,
          columnspacing=0.8, handlelength=1.2)
save(fig, "fig_feature_ablation")

"""ROC curves on the held-out test set, false-positive rate on a log axis.

All LLM-feature detectors are close to the top-left corner, so a log-scaled
FPR axis is used to make the differences at low false-positive rates visible.
Data: results/eval_real.npz (from scripts/compute_results.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from plot_style import load_eval, save, COLW, GREY, BLUE, ORANGE, GREEN

d, _ = load_eval()
y = d["y"]
fig, ax = plt.subplots(figsize=(COLW, 2.7))
for k, label, c in [("tfidf", "TF-IDF", GREY), ("hidden", "Hidden", BLUE),
                    ("gradient", "Gradient", ORANGE), ("fused", "Fused (ours)", GREEN)]:
    fpr, tpr, _ = roc_curve(y, d[f"p_{k}"])
    floor = 1.0 / (y == 0).sum() / 2           # show FPR = 0 at half a sample
    ax.step(np.maximum(fpr, floor), tpr, where="post", color=c, lw=1.8,
            label=f"{label} (AUC {auc(fpr, tpr):.3f})")
ax.set_xscale("log")
ax.set_xlim(1.0 / (y == 0).sum() / 2, 1.0)
ax.set_ylim(0, 1.02)
ax.set_xlabel("False-positive rate (log scale)")
ax.set_ylabel("True-positive rate")
ax.legend(loc="lower right", frameon=False)
save(fig, "fig_roc")

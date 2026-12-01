"""Confusion matrix of the fused detector on the held-out test set (tau = 0.5).
Data: results/eval_real.npz (from scripts/compute_results.py).
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
from plot_style import load_eval, save, COLW, GREEN

d, s = load_eval()
y, p = d["y"], d["p_fused"]
cm = confusion_matrix(y, (p > s["tau"]).astype(int))
cmap = LinearSegmentedColormap.from_list("g", ["#FFFFFF", GREEN])

fig, ax = plt.subplots(figsize=(COLW * 0.8, 2.5))
ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
ax.grid(False)
labels = ["Benign", "Injected"]
ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=14,
                fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "black")
for sp in ax.spines.values():
    sp.set_visible(False)
save(fig, "fig_confusion")

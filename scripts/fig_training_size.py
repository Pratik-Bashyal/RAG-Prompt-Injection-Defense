"""Effect of training-set size on the fused detector.

The train split is sub-sampled by document (10%, 25%, 50%, 100%); each detector
is scored on the same held-out test split. Tick labels give the share of the
train split and the number of injected training segments it contains.
Data: results/eval_real.json (from scripts/compute_results.py).
"""
import matplotlib.pyplot as plt
from plot_style import load_eval, save, COLW, GREEN, ORANGE

_, s = load_eval()
rows = s["training_size"]
x = range(len(rows))
fig, ax = plt.subplots(figsize=(COLW - 0.1, 2.5))
ax.plot(x, [r["f1"] for r in rows], marker="o", color=GREEN, lw=2, label="F1")
ax.plot(x, [r["recall"] for r in rows], marker="s", color=ORANGE, lw=1.5, ls="--",
        label="Recall")
ax.set_xticks(list(x))
ax.set_xticklabels([f"{int(r['fraction'] * 100)}%\n{r['n_injected']} inj." for r in rows])
ax.set_xlabel("Share of training documents used")
ax.set_ylabel("Score on test set")
lo = min(min(r["f1"], r["recall"]) for r in rows)
ax.set_ylim(max(0.0, lo - 0.05), 1.01)
ax.legend(loc="lower right", frameon=False)
save(fig, "fig_training_size")

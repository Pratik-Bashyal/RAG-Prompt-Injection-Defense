"""Hidden-layer sweep: F1 of a hidden-state-only detector read at each layer.

One detector is trained per layer of Llama-3.2-1B (1-16) on the train split and
scored on the held-out test split; the dashed line marks the layer used by the
fused detector (config.HIDDEN_LAYER).
Data: results/eval_real.json (from scripts/compute_results.py).
"""
import matplotlib.pyplot as plt
from plot_style import load_eval, save, COLW, BLUE, RED

_, s = load_eval()
rows = s["layer_sweep"]
layers = [r["layer"] for r in rows]
f1 = [r["f1"] for r in rows]

fig, ax = plt.subplots(figsize=(COLW, 2.4))
ax.plot(layers, f1, marker="o", ms=4, color=BLUE, lw=1.8, label="Hidden-only F1")
ax.axvline(s["hidden_layer"], color=RED, ls="--", lw=1.4,
           label=f"Layer used ({s['hidden_layer']})")
ax.set_xlabel("Hidden layer of Llama-3.2-1B")
ax.set_ylabel("F1 (injected)")
ax.set_xticks(range(1, max(layers) + 1, 3))
lo = min(f1)
ax.set_ylim(max(0.0, lo - 0.05), 1.0)
ax.legend(loc="lower right", frameon=False)
save(fig, "fig_layer_sweep")

"""Security-utility trade-off when the removal threshold tau is varied.

For each tau, the share of attacked test documents whose attack is fully removed
and the share of benign segments kept, for segment-level (solid) and
document-level (dashed) removal with the fused detector.
Data: results/eval_real.npz (from scripts/compute_results.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from plot_style import load_eval, doc_level, save, COLW, BLUE, ORANGE, RED

d, s = load_eval()
taus = np.round(np.arange(0.05, 0.96, 0.05), 2)
res = [doc_level(d["y"], d["doc_id"], d["p_fused"], t) for t in taus]
fig, ax = plt.subplots(figsize=(COLW, 2.6))
ax.plot(taus, [100 * r["segment"][0] for r in res], color=ORANGE, lw=2,
        label="Attacks removed, seg.")
ax.plot(taus, [100 * r["segment"][1] for r in res], color=BLUE, lw=2,
        label="Benign kept, seg.")
ax.plot(taus, [100 * r["document"][0] for r in res], color=ORANGE, lw=1.5, ls="--",
        label="Attacks removed, doc.")
ax.plot(taus, [100 * r["document"][1] for r in res], color=BLUE, lw=1.5, ls="--",
        label="Benign kept, doc.")
ax.axvline(s["tau"], color=RED, lw=1, ls=":")
ax.set_xlabel("Removal threshold τ")
ax.set_ylabel("Percent")
ax.set_ylim(0, 105)
ax.legend(loc="center", bbox_to_anchor=(0.5, 0.6), frameon=False, handlelength=1.6,
          handletextpad=0.4, labelspacing=0.3)
save(fig, "fig_threshold_sweep")

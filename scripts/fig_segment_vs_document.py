"""Segment-level removal (ours) vs. document-level removal (InstructDetector).

On the 150 held-out test documents, both strategies use the SAME fused detector
(tau = 0.5). 'Attacks fully removed' = attacked documents in which every injected
segment is gone; 'Benign kept' = share of all benign segments that reach the LLM.
Data: results/eval_real.npz (from scripts/compute_results.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from plot_style import load_eval, doc_level, save, COLW, RED, GREEN

d, s = load_eval()
r = doc_level(d["y"], d["doc_id"], d["p_fused"], s["tau"])
groups = ["Attacks fully\nremoved", "Benign segments\nkept"]
x = np.arange(2)
w = 0.36
fig, ax = plt.subplots(figsize=(COLW, 2.5))
for off, key, label, c in [(-w / 2, "document", "Document-level", RED),
                           (w / 2, "segment", "Segment-level (ours)", GREEN)]:
    vals = [100 * v for v in r[key]]
    bars = ax.bar(x + off, vals, w, color=c, label=label)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center",
                fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylim(0, 112); ax.set_ylabel("Percent of test set")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False)
save(fig, "fig_segment_vs_document")

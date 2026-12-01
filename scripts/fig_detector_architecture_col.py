"""Detector architecture, single-column version for the IEEE report (3.4 in wide).

Same content as fig_detector_architecture.py, drawn top-to-bottom: segment +
forced "Sure" -> Llama-3.2-1B -> forward pass (hidden state, layer 8, 2,048-d)
and backward pass (q/k/v/o gradients, layer 7, 40,960-d) -> hidden and gradient
branches -> concatenation and MLP -> P(injected).
Axis units are inches, so box sizes and 10 pt fonts map 1:1 to the page.
"""
import matplotlib.pyplot as plt
from plot_style import save, NAVY, BLUE, GREEN, ORANGE, RED, PURPLE
from diagram_style import box, arrow

W, H = 3.4, 4.25
fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

cx = W / 2
box(ax, 0.75, 3.8, 1.9, 0.4, "Segment + forced “Sure”", NAVY)
box(ax, 0.45, 3.15, 2.5, 0.4, "Llama-3.2-1B-Instruct (GPU)", BLUE)
arrow(ax, (cx, 3.8), (cx, 3.55))

L, R, cw = 0.05, 1.8, 1.55          # left / right column x, column width
box(ax, L, 2.2, cw, 0.66, "Forward pass\nhidden state\nlayer 8: 2,048", GREEN)
box(ax, R, 2.2, cw, 0.66, "Backward pass\nq,k,v,o gradients\nlayer 7: 40,960", ORANGE)
arrow(ax, (1.1, 3.15), (L + cw / 2, 2.86))
arrow(ax, (2.3, 3.15), (R + cw / 2, 2.86))

box(ax, L, 1.35, cw, 0.55, "Hidden branch\nBatchNorm", GREEN)
box(ax, R, 1.35, cw, 0.55, "Gradient branch\n→ 4,096, ReLU + BN", ORANGE)
arrow(ax, (L + cw / 2, 2.2), (L + cw / 2, 1.9))
arrow(ax, (R + cw / 2, 2.2), (R + cw / 2, 1.9))

box(ax, 0.45, 0.55, 2.5, 0.52, "Concat 6,144 → MLP\n1024-256-64-16-2", PURPLE)
arrow(ax, (L + cw / 2, 1.35), (1.1, 1.07))
arrow(ax, (R + cw / 2, 1.35), (2.3, 1.07))
ax.text(cx, 0.14, "P(injected)", ha="center", va="center", fontsize=10,
        color=RED, fontweight="bold")
arrow(ax, (cx, 0.55), (cx, 0.27))
save(fig, "fig_detector_architecture_col")

"""Detector architecture: Llama-3.2-1B internal states -> dual-branch MLP.

A segment is paired with the forced reply "Sure". The forward pass gives the
last-token hidden state of layer 8 (2,048-d); the backward pass on the "Sure"
loss gives the q/k/v/o weight gradients of layer 7, max-pooled to 40,960-d.
The gradient branch projects to 4,096-d; both branches are batch-normalised,
concatenated (6,144-d) and classified by an MLP (1024-256-64-16-2).
"""
import matplotlib.pyplot as plt
from plot_style import save, NAVY, BLUE, GREEN, ORANGE, RED, PURPLE
from diagram_style import box, arrow

fig, ax = plt.subplots(figsize=(7.16, 2.9))
ax.set_xlim(-0.1, 15.7); ax.set_ylim(0, 6.2); ax.axis("off")

h = 1.75
yT, yB = 3.9, 0.55                      # top / bottom branch rows
box(ax, 0.0, 2.2, 2.35, 1.8, "Segment\n+ forced\n\"Sure\"", NAVY)
box(ax, 2.85, 0.55, 2.15, 5.1, "Llama-\n3.2-1B\n(16 layers,\nGPU)", BLUE)
arrow(ax, (2.35, 3.1), (2.85, 3.1))

PX, PW = 5.5, 3.1
box(ax, PX, yT, PW, h, "Forward pass\nhidden state\nlayer 8: 2,048", GREEN)
box(ax, PX, yB, PW, h, "Backward pass\nq,k,v,o grads\nlayer 7: 40,960", ORANGE)
arrow(ax, (5.0, yT + h / 2), (PX, yT + h / 2))
arrow(ax, (5.0, yB + h / 2), (PX, yB + h / 2))

BX, BW = 9.1, 3.0
box(ax, BX, yT, BW, h, "Hidden branch\nBatchNorm", GREEN)
box(ax, BX, yB, BW, h, "Grad. branch\nLinear → 4,096\nReLU + BN", ORANGE)
arrow(ax, (PX + PW, yT + h / 2), (BX, yT + h / 2))
arrow(ax, (PX + PW, yB + h / 2), (BX, yB + h / 2))

CX, CW = 12.6, 3.0
box(ax, CX, 2.35, CW, 2.45, "Concat\n6,144-d → MLP\n1024-256-\n64-16-2", PURPLE)
arrow(ax, (BX + BW, yT + h / 2), (CX, 4.3))
arrow(ax, (BX + BW, yB + h / 2), (CX, 2.85))
ax.text(CX + CW / 2, 1.25, "P(injected)", ha="center", va="center", fontsize=10,
        color=RED, fontweight="bold")
arrow(ax, (CX + CW / 2, 2.35), (CX + CW / 2, 1.55))
save(fig, "fig_detector_architecture")

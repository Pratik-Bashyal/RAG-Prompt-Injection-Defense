"""System architecture: a RAG pipeline with the segment-level defense module.

An attacker plants an instruction in an untrusted source. The retrieved document
passes through the defense module (load -> split -> LLM features -> MLP detector
-> keep/remove -> reconstruct) before the generator LLM sees it.
"""
import matplotlib.pyplot as plt
from plot_style import save, NAVY, BLUE, GREEN, ORANGE, RED, PURPLE, GREY
from diagram_style import box, arrow

fig, ax = plt.subplots(figsize=(7.16, 3.2))
ax.set_xlim(-0.1, 15.1); ax.set_ylim(-0.55, 6.15); ax.axis("off")

# --- RAG inputs (left) ------------------------------------------------------
LW = 2.2
box(ax, 0.0, 4.2, LW, 1.2, "Untrusted\nsource", GREY)
box(ax, 0.0, 2.4, LW, 1.2, "Retriever", NAVY)
box(ax, 0.0, 0.6, LW, 1.2, "User\nquery", NAVY)
arrow(ax, (LW / 2, 4.2), (LW / 2, 3.6))
arrow(ax, (LW / 2, 1.8), (LW / 2, 2.4))
ax.text(0.0, 5.75, "attacker plants an instruction", ha="left", fontsize=10,
        color=RED, style="italic")

# --- defense module (middle) -----------------------------------------------
MX, MW = 2.75, 9.35
box(ax, MX, 0.45, MW, 5.0, "", "#EEF2F8", edge=BLUE, ls="--")
ax.text(MX + MW / 2, 5.05, "Segment-level defense (ours)", ha="center", fontsize=10,
        color=BLUE, fontweight="bold")
w, h, gap = 2.75, 1.2, 0.35
top, bot = 3.45, 0.8
X = [MX + 0.25, MX + 0.25 + w + gap, MX + 0.25 + 2 * (w + gap)]
box(ax, X[0], top, w, h, "Load\nfile_loader.py", BLUE)
box(ax, X[1], top, w, h, "Split\nsegment.py", GREEN)
box(ax, X[2], top, w, h, "LLM features\nfeatures.py", ORANGE)
box(ax, X[2], bot, w, h, "MLP\ndetector", PURPLE)
box(ax, X[1], bot, w, h, "Keep/remove\npipeline.py", RED)
box(ax, X[0], bot, w, h, "Reconstruct\npipeline.py", BLUE)
arrow(ax, (LW, 3.0), (X[0], top + 0.35))
arrow(ax, (X[0] + w, top + h / 2), (X[1], top + h / 2))
arrow(ax, (X[1] + w, top + h / 2), (X[2], top + h / 2))
xa = X[2] + w / 2
arrow(ax, (xa, top), (xa, bot + h))
ax.text(xa - 0.15, (top + bot + h) / 2, "43,008-d vector", ha="right", va="center",
        fontsize=10, color="#333333", style="italic")
arrow(ax, (X[2], bot + h / 2), (X[1] + w, bot + h / 2))
arrow(ax, (X[1], bot + h / 2), (X[0] + w, bot + h / 2))

# --- generation (right) ----------------------------------------------------
GX, GW = 12.65, 2.35
box(ax, GX, 2.4, GW, 1.2, "Generator\nLLM", NAVY)
box(ax, GX, 4.2, GW, 1.2, "Safe\nanswer", GREEN)
xm = X[0] + w / 2
ax.plot([xm, xm, GX + GW / 2], [bot, 0.05, 0.05], color="#333333", lw=1.4)
arrow(ax, (GX + GW / 2, 0.05), (GX + GW / 2, 2.4))
ax.text((xm + GX) / 2, -0.05, "clean context + user query", ha="center", va="top",
        fontsize=10, color="#333333", style="italic")
arrow(ax, (GX + GW / 2, 3.6), (GX + GW / 2, 4.2))
save(fig, "fig_system_architecture")

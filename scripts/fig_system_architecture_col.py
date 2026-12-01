"""System architecture, single-column version for the IEEE report (3.4 in wide).

Same content as fig_system_architecture.py, drawn top-to-bottom so it fits one
column at 10 pt: the untrusted source and the user query feed the retriever, the
retrieved document passes through the defense module (load -> split -> LLM
features -> MLP detector -> keep/remove -> reconstruct), and the clean context
plus the query go to the generator LLM.
Axis units are inches, so box sizes and 10 pt fonts map 1:1 to the page.
"""
import matplotlib.pyplot as plt
from plot_style import save, NAVY, BLUE, GREEN, ORANGE, RED, PURPLE, GREY
from diagram_style import box, arrow

W, H = 3.4, 5.45
fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

bh = 0.34                         # box height
bx, bw = 0.3, 2.45                # pipeline boxes (inside the module)
C = bx + bw / 2                   # centre line of the pipeline

# --- RAG inputs ---------------------------------------------------------------
box(ax, 0.05, 5.0, 1.5, 0.4, "Untrusted source", GREY)
box(ax, 1.85, 5.0, 1.5, 0.4, "User query", NAVY)
box(ax, C - 0.75, 4.32, 1.5, bh, "Retriever", NAVY)
arrow(ax, (0.8, 5.0), (C - 0.3, 4.32 + bh))
arrow(ax, (2.6, 5.0), (C + 0.3, 4.32 + bh))

# --- defense module (title runs vertically on the right edge) -----------------
mx, my, mw, mh = 0.15, 1.25, 3.2, 2.8
box(ax, mx, my, mw, mh, "", "#EEF2F8", edge=BLUE, ls="--")
ax.text(mx + mw - 0.2, my + mh / 2, "Segment-level defense (ours)", rotation=90,
        ha="center", va="center", fontsize=10, color=BLUE, fontweight="bold")
steps = [("Load · file_loader.py", BLUE), ("Split · segment.py", GREEN),
         ("LLM features · features.py", ORANGE), ("MLP detector", PURPLE),
         ("Keep/remove · pipeline.py", RED), ("Reconstruct · pipeline.py", BLUE)]
step = 0.44
top = my + mh - 0.15 - bh
ys = [top - i * step for i in range(len(steps))]
for (label, col), y in zip(steps, ys):
    box(ax, bx, y, bw, bh, label, col)
for y0, y1 in zip(ys[:-1], ys[1:]):
    arrow(ax, (C, y0), (C, y1 + bh))
arrow(ax, (C, 4.32), (C, ys[0] + bh))

# --- generation ---------------------------------------------------------------
box(ax, C - 0.75, 0.6, 1.5, bh, "Generator LLM", NAVY)
box(ax, C - 0.75, 0.03, 1.5, bh, "Safe answer", GREEN)
arrow(ax, (C, ys[-1]), (C, 0.6 + bh))
arrow(ax, (C, 0.6), (C, 0.03 + bh))
save(fig, "fig_system_architecture_col")

"""Box-and-arrow helpers for the architecture diagrams (drawn, not screenshots)."""
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, text, face, edge=None, tc="white", fs=10, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.12",
                                linewidth=1.3, linestyle=ls,
                                edgecolor=edge or face, facecolor=face))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p1, p2, color="#333333", lw=1.4, ls="-", rad=0.0, label=None,
          lfs=10, loff=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, linestyle=ls, color=color,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + loff[0], (p1[1] + p2[1]) / 2 + loff[1], label,
                ha="center", va="bottom", fontsize=lfs, color=color, style="italic")

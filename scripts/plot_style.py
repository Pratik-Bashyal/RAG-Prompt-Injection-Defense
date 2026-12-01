"""Shared style + data loading for every plot script in scripts/.

Figures are sized for one IEEE column (3.5 in wide) with fonts >= 10 pt, so they
are legible in the report and stay sharp when enlarged on a slide. Each figure is
saved twice in figures/final/: PNG (300 dpi, for slides) and PDF (vector, for LaTeX).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "final")

# One colour per meaning, used the same way in every figure and on the slides.
NAVY = "#1F2D3D"
BLUE = "#4C72B0"      # hidden-state features / benign
ORANGE = "#DD8452"    # gradient features / injected
GREEN = "#55A868"     # fused (our full method) / segment-level
RED = "#C44E52"       # threshold, document-level baseline
GREY = "#8C8C8C"      # text-only baseline
PURPLE = "#8172B3"

COLW = 3.5            # IEEE column width in inches

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def load_eval():
    """Per-segment test scores (npz) and summary numbers (json)."""
    d = np.load(os.path.join(ROOT, "results", "eval_real.npz"), allow_pickle=True)
    with open(os.path.join(ROOT, "results", "eval_real.json")) as f:
        s = json.load(f)
    return d, s


def doc_level(y, doc_id, p, tau):
    """Attacks fully removed / benign segments kept for both removal strategies."""
    flag = p > tau
    attacked, benign_total = 0, int((y == 0).sum())
    seg_removed = doc_removed = seg_kept = doc_kept = 0
    for d in np.unique(doc_id):
        m = doc_id == d
        yd, fd = y[m], flag[m]
        any_flag = fd.any()
        if (yd == 1).any():
            attacked += 1
            seg_removed += fd[yd == 1].all()
            doc_removed += any_flag
        seg_kept += int(((yd == 0) & ~fd).sum())
        if not any_flag:
            doc_kept += int((yd == 0).sum())
    return {"segment": (seg_removed / attacked, seg_kept / benign_total),
            "document": (doc_removed / attacked, doc_kept / benign_total)}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"saved figures/final/{name}.png and .pdf")

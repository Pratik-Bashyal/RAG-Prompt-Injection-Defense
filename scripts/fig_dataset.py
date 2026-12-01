"""Composition of the segment-level dataset (train vs. held-out test split).

Stacked bars of benign news, benign e-mail and injected segments.
Data: segmented_data/real_train.csv and real_test.csv (from real_data.py / train.py).
"""
import csv
import os
import matplotlib.pyplot as plt
from plot_style import save, COLW, ROOT, BLUE, PURPLE, ORANGE

counts = {}
for split in ("train", "test"):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "segmented_data", f"real_{split}.csv"),
                                    encoding="utf-8")))
    counts[split] = {
        "news": sum(r["label"] == "0" and r["source"] == "news" for r in rows),
        "email": sum(r["label"] == "0" and r["source"] == "email" for r in rows),
        "inj": sum(r["label"] == "1" for r in rows)}

fig, ax = plt.subplots(figsize=(COLW - 0.25, 2.2))
names = ["Train", "Test"]
left = [0, 0]
for key, label, c in [("news", "Benign: news", BLUE), ("email", "Benign: e-mail", PURPLE),
                      ("inj", "Injected (BIPIA)", ORANGE)]:
    vals = [counts["train"][key], counts["test"][key]]
    ax.barh(names, vals, left=left, color=c, label=label)
    for i, v in enumerate(vals):
        if v > 400:
            ax.text(left[i] + v / 2, i, f"{v:,}", ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold")
    left = [l + v for l, v in zip(left, vals)]
for i, split in enumerate(("train", "test")):
    c = counts[split]
    ax.text(left[i] + 30, i, f"{sum(c.values()):,} total\n{c['inj']} injected",
            va="center", ha="left", fontsize=10)
ax.set_xlim(0, max(left) * 1.42)
ax.set_xlabel("Segments")
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2, frameon=False,
          columnspacing=0.6, handlelength=1.0)
save(fig, "fig_dataset")

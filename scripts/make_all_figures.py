"""Regenerate every figure in figures/final/ (run scripts/compute_results.py first).

Run from the project root:  .venv\\Scripts\\python.exe scripts\\make_all_figures.py
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SCRIPTS = [
    "fig_system_architecture.py", "fig_detector_architecture.py",
    "fig_system_architecture_col.py", "fig_detector_architecture_col.py", "fig_dataset.py",
    "fig_feature_ablation.py", "fig_roc.py", "fig_confusion.py",
    "fig_score_distribution.py", "fig_layer_sweep.py", "fig_unseen_categories.py",
    "fig_segment_vs_document.py", "fig_threshold_sweep.py", "fig_training_size.py",
]
for s in SCRIPTS:
    runpy.run_path(os.path.join(HERE, s), run_name="__main__")

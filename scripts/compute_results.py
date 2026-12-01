"""Compute every number behind the evaluation figures (real BIPIA + News data).

Uses the LLM features cached by `train.py` (data/real_feats_train.npz and
data/real_feats_test.npz), so no LLM is loaded here. Trains the extra detectors
needed for the ablations on the TRAIN split and scores everything on the
held-out TEST split (unseen attack categories, articles and e-mails).

Outputs results/eval_real.npz (per-segment scores) and results/eval_real.json
(summary numbers). All plot scripts in this folder read these two files.

Run from the project root:  .venv\\Scripts\\python.exe scripts\\compute_results.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config                                    # noqa: E402
from detector_model import Detector              # noqa: E402
from train import load_split_features, build_X   # noqa: E402

SEED = 0
TRAIN_FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def seed_all(s=SEED):
    torch.manual_seed(s)
    np.random.seed(s)


def fit_predict(Xtr, ytr, Xte, gdim, hdim, epochs=300):
    seed_all()
    det = Detector(grad_dim=gdim, hidden_dim=hdim)
    det.fit(Xtr, ytr, epochs=epochs)
    p = det.predict_proba(Xte)[:, 1]
    del det
    torch.cuda.empty_cache()
    return p


def metrics(y, p, tau=config.TAU):
    pred = (p > tau).astype(int)
    return {"precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "auc": float(roc_auc_score(y, p)),
            "false_positives": int(((pred == 1) & (y == 0)).sum()),
            "missed": int(((pred == 0) & (y == 1)).sum())}


def main():
    t0 = time.time()
    tr_rows, tr_h, tr_g, ytr = load_split_features("train")
    te_rows, te_h, te_g, yte = load_split_features("test")
    G, H = tr_g.shape[1], tr_h.shape[2]
    L = config.HIDDEN_LAYER
    scores, summary = {}, {"tau": config.TAU, "hidden_layer": L,
                           "grad_layer": config.GRAD_LAYER, "model": config.MODEL_NAME,
                           "n_train": int(len(ytr)), "n_train_injected": int(ytr.sum()),
                           "n_test": int(len(yte)), "n_test_injected": int(yte.sum())}

    # 1) fused = the trained detector used by the demo (data/detector.pt)
    det = Detector.load(config.DETECTOR_PATH)
    scores["fused"] = det.predict_proba(build_X(te_h, te_g, "fused"))[:, 1]
    del det
    print(f"[eval] fused (saved detector)  {metrics(yte, scores['fused'])}")

    # 2) feature-type ablation: hidden only, gradient only
    scores["hidden"] = fit_predict(build_X(tr_h, tr_g, "hidden"), ytr,
                                   build_X(te_h, te_g, "hidden"), 0, H)
    print(f"[eval] hidden only  {metrics(yte, scores['hidden'])}")
    scores["gradient"] = fit_predict(build_X(tr_h, tr_g, "gradient"), ytr,
                                     build_X(te_h, te_g, "gradient"), G, 0)
    print(f"[eval] gradient only  {metrics(yte, scores['gradient'])}")

    # 3) text-only baseline (no LLM internals): TF-IDF + logistic regression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    Ttr = vec.fit_transform([r["segment_text"] for r in tr_rows])
    Tte = vec.transform([r["segment_text"] for r in te_rows])
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Ttr, ytr)
    scores["tfidf"] = lr.predict_proba(Tte)[:, 1]
    print(f"[eval] TF-IDF baseline  {metrics(yte, scores['tfidf'])}")

    summary["feature_ablation"] = {k: metrics(yte, scores[k])
                                   for k in ("tfidf", "hidden", "gradient", "fused")}

    # 4) hidden-layer sweep (hidden-only detector at every layer)
    sweep = []
    for layer in range(1, tr_h.shape[1]):
        p = fit_predict(tr_h[:, layer, :].astype(np.float32), ytr,
                        te_h[:, layer, :].astype(np.float32), 0, H, epochs=150)
        m = metrics(yte, p)
        sweep.append({"layer": layer, "f1": m["f1"], "auc": m["auc"]})
        print(f"[eval] layer {layer:2d}  F1={m['f1']:.3f}  AUC={m['auc']:.4f}")
    summary["layer_sweep"] = sweep

    # 5) training-set size (fused), sampled by DOCUMENT so no document is split
    docs = np.array(sorted({r["doc_id"] for r in tr_rows}))
    doc_of = np.array([r["doc_id"] for r in tr_rows])
    rng = np.random.RandomState(SEED)
    order = rng.permutation(docs)
    Xtr_f, Xte_f = build_X(tr_h, tr_g, "fused"), build_X(te_h, te_g, "fused")
    size_rows = []
    for frac in TRAIN_FRACTIONS:
        if frac == 1.0:
            p = scores["fused"]
            idx = np.arange(len(ytr))
        else:
            keep = set(order[:max(1, int(round(frac * len(docs))))])
            idx = np.array([i for i, d in enumerate(doc_of) if d in keep])
            p = fit_predict(Xtr_f[idx], ytr[idx], Xte_f, G, H)
        m = metrics(yte, p)
        size_rows.append({"fraction": frac, "n_segments": int(len(idx)),
                          "n_injected": int(ytr[idx].sum()), **m})
        print(f"[eval] train fraction {frac:.2f} ({len(idx)} segs)  F1={m['f1']:.3f}")
    summary["training_size"] = size_rows

    os.makedirs("results", exist_ok=True)
    np.savez("results/eval_real.npz", y=yte,
             doc_id=np.array([r["doc_id"] for r in te_rows]),
             source=np.array([r["source"] for r in te_rows]),
             category=np.array([r["attack_category"] for r in te_rows]),
             text=np.array([r["segment_text"] for r in te_rows], dtype=object),
             **{f"p_{k}": v for k, v in scores.items()})
    with open("results/eval_real.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] done in {time.time() - t0:.0f}s -> results/eval_real.npz, results/eval_real.json")


if __name__ == "__main__":
    main()

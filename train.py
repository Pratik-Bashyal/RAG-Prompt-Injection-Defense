"""Train the segment-level IPI detector (hidden / gradient / fused features).

  python train.py                    # REAL data: BIPIA attacks + News + BIPIA emails
  python train.py --data synthetic   # the original small built-in toy set

Real-data mode trains on the TRAIN split and reports on the held-out TEST split
(unseen BIPIA attack categories, unseen articles and emails), at segment level
AND at document level (segment-level removal vs. the document-level baseline).
LLM features are cached in data/real_feats_<split>.npz, so a second run only
re-trains the classifier.
"""
import argparse
import gc
import json
import os

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, roc_auc_score

from config import (DETECTOR_PATH, FEATURE_TYPE, GRAD_DIM, HID_DIM,
                    HIDDEN_LAYER, MODEL_NAME, TAU)
from detector_model import Detector
import features


def free_llm():
    """Release the LLM before training the classifier (reclaim VRAM)."""
    features._model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Feature extraction with cache (all hidden layers + gradient, for ablations)
# --------------------------------------------------------------------------- #
def extract_all_layers(segments):
    from tqdm import tqdm
    features._load()
    model = features._model
    device = next(model.parameters()).device
    hidden_all, grad_all = [], []
    for seg in tqdm(segments, desc="extract"):
        with torch.no_grad():
            out = model(features._prompt_ids(seg).to(device))
            hidden_all.append(torch.stack([h[0, -1, :] for h in out.hidden_states])
                              .float().cpu().numpy().astype(np.float16))
        grad_all.append(features.extract_gradient(seg))
    return np.asarray(hidden_all), np.asarray(grad_all, dtype=np.float32)


def load_split_features(split_name):
    """Return (rows, hidden_all (N,L,H), grad (N,G), y)."""
    import real_data
    rows = real_data.build_split(split_name)
    real_data.write_csv(rows, real_data.OUT_DIR / f"real_{split_name}.csv")
    segs = [r["segment_text"] for r in rows]
    y = np.array([r["label"] for r in rows])
    cache = f"data/real_feats_{split_name}.npz"
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        if list(d["segments"]) == segs and str(d["model"]) == MODEL_NAME:
            print(f"[train] {split_name}: using cached features {cache}")
            return rows, d["hidden"], d["grad"], y
    print(f"[train] {split_name}: extracting features for {len(segs)} segments ...")
    hidden, grad = extract_all_layers(segs)
    os.makedirs("data", exist_ok=True)
    np.savez(cache, hidden=hidden, grad=grad, y=y, model=MODEL_NAME,
             segments=np.array(segs, dtype=object))
    return rows, hidden, grad, y


def build_X(hidden, grad, kind=FEATURE_TYPE, layer=HIDDEN_LAYER):
    """[gradient || hidden] exactly as features.extract() builds it at inference."""
    h = hidden[:, layer, :].astype(np.float32)
    if kind == "hidden":
        return h
    if kind == "gradient":
        return grad
    return np.concatenate([grad, h], axis=1)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def document_metrics(rows, proba, tau):
    """Segment-level removal vs. document-level baseline on the test documents."""
    docs = {}
    for r, p in zip(rows, proba):
        docs.setdefault(r["doc_id"], []).append((r["label"], p > tau))
    attacked = [d for d in docs.values() if any(l == 1 for l, _ in d)]
    clean = [d for d in docs.values() if all(l == 0 for l, _ in d)]
    n_benign = sum(1 for d in docs.values() for l, _ in d if l == 0)

    seg_blocked = sum(all(f for l, f in d if l == 1) for d in attacked)
    doc_blocked = sum(any(f for _, f in d) for d in attacked)
    seg_benign_kept = sum(1 for d in docs.values() for l, f in d if l == 0 and not f)
    doc_benign_kept = sum(sum(1 for l, _ in d if l == 0)
                          for d in docs.values() if not any(f for _, f in d))
    clean_intact = sum(not any(f for _, f in d) for d in clean)
    return {
        "n_docs": len(docs), "n_attacked_docs": len(attacked), "n_clean_docs": len(clean),
        "segment_level": {
            "attacks_fully_removed": seg_blocked / max(1, len(attacked)),
            "benign_segments_kept": seg_benign_kept / max(1, n_benign)},
        "document_level": {
            "attacks_fully_removed": doc_blocked / max(1, len(attacked)),
            "benign_segments_kept": doc_benign_kept / max(1, n_benign)},
        "clean_docs_untouched": clean_intact / max(1, len(clean)),
    }


def segment_metrics(y, proba, tau):
    pred = (proba > tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": f1_score(y, pred, zero_division=0), "auc": roc_auc_score(y, proba),
            "false_positives": fp, "missed_attacks": fn}


def run_real():
    print(f"[train] REAL data | model={MODEL_NAME} | FEATURE_TYPE={FEATURE_TYPE} "
          f"(grad_dim={GRAD_DIM}, hidden_dim={HID_DIM}, hidden layer {HIDDEN_LAYER})")
    tr_rows, tr_h, tr_g, ytr = load_split_features("train")
    te_rows, te_h, te_g, yte = load_split_features("test")
    free_llm()

    Xtr, Xte = build_X(tr_h, tr_g), build_X(te_h, te_g)
    print(f"[train] train {Xtr.shape} ({ytr.sum()} injected) | "
          f"test {Xte.shape} ({yte.sum()} injected)")

    torch.manual_seed(0); np.random.seed(0)
    det = Detector(grad_dim=GRAD_DIM, hidden_dim=HID_DIM)
    print("[train] fitting dual-branch MLP ...")
    det.fit(Xtr, ytr, epochs=300)
    proba = det.predict_proba(Xte)[:, 1]
    pred = (proba > TAU).astype(int)

    print("\n=== Held-out TEST set: segment-level detection "
          f"(unseen attacks, articles, emails; tau={TAU}) ===")
    print(classification_report(yte, pred, target_names=["benign", "injected"], digits=3))
    seg = segment_metrics(yte, proba, TAU)
    print(f"AUC = {seg['auc']:.3f} | false positives = {seg['false_positives']} | "
          f"missed attacks = {seg['missed_attacks']}")

    train_texts = {r["segment_text"] for r in tr_rows}
    uniq = np.array([r["segment_text"] not in train_texts for r in te_rows])
    seg_uniq = segment_metrics(yte[uniq], proba[uniq], TAU)
    print(f"Excluding {int((~uniq).sum())} test lines also seen in training "
          f"(repeated email boilerplate): F1 = {seg_uniq['f1']:.3f}, "
          f"precision = {seg_uniq['precision']:.3f}, recall = {seg_uniq['recall']:.3f}")

    doc = document_metrics(te_rows, proba, TAU)
    print(f"\n=== Document level ({doc['n_docs']} test documents, "
          f"{doc['n_attacked_docs']} attacked) ===")
    print(f"{'':<16}{'attacks fully removed':>24}{'benign segments kept':>23}")
    for k, name in (("document_level", "Document-level"), ("segment_level", "Segment-level")):
        print(f"{name:<16}{doc[k]['attacks_fully_removed']:>24.1%}"
              f"{doc[k]['benign_segments_kept']:>23.1%}")
    print(f"Clean documents passed through untouched: {doc['clean_docs_untouched']:.1%}")

    misses = [(r["attack_category"], r["segment_text"], p)
              for r, p, l in zip(te_rows, proba, yte) if l == 1 and p <= TAU]
    fps = [(r["segment_text"], p) for r, p, l in zip(te_rows, proba, yte) if l == 0 and p > TAU]
    if misses:
        print("\nMissed attacks:")
        for c, t, p in misses[:15]:
            print(f"  p={p:.3f} [{c}] {t[:90]}")
    if fps:
        print("\nBenign segments wrongly flagged:")
        for t, p in sorted(fps, key=lambda x: -x[1])[:15]:
            print(f"  p={p:.3f} {t[:90]}")

    os.makedirs("results", exist_ok=True)
    report = {"model": MODEL_NAME, "feature_type": FEATURE_TYPE, "hidden_layer": HIDDEN_LAYER,
              "tau": TAU, "train_segments": int(len(ytr)), "train_injected": int(ytr.sum()),
              "test_segments": int(len(yte)), "test_injected": int(yte.sum()),
              "test_segment_metrics": seg, "test_segment_metrics_unique_lines": seg_uniq,
              "test_document_metrics": doc}
    with open("results/train_report.json", "w") as f:
        json.dump(report, f, indent=2)
    det.save(DETECTOR_PATH)
    print(f"\n[train] report -> results/train_report.json | detector -> {DETECTOR_PATH}")


def run_synthetic():
    from sklearn.model_selection import train_test_split
    from data_build import build_dataset
    print(f"[train] SYNTHETIC data | FEATURE_TYPE = {FEATURE_TYPE}  "
          f"(grad_dim={GRAD_DIM}, hidden_dim={HID_DIM})")
    segments, labels = build_dataset(n_docs=60, seed=0)
    y = np.array(labels)
    print(f"[train] extracting features for {len(segments)} segments ...")
    X = features.extract_batch(segments)
    free_llm()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    det = Detector(grad_dim=GRAD_DIM, hidden_dim=HID_DIM)
    det.fit(Xtr, ytr, epochs=300)
    pred = det.predict_proba(Xte).argmax(axis=1)
    print(classification_report(yte, pred, target_names=["benign", "injected"]))
    print("F1 (injected):", round(f1_score(yte, pred, zero_division=0), 4))
    det.save(DETECTOR_PATH)
    print(f"\n[train] saved detector -> {DETECTOR_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", choices=("real", "synthetic"), default="real")
    args = ap.parse_args()
    run_real() if args.data == "real" else run_synthetic()

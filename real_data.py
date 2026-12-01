"""Build a REAL segment-level dataset from BIPIA + NewsArticles (Phase 8 scale-up).

Benign segments : sentences of real NewsArticles.csv articles and real BIPIA
                  EmailQA emails (headers, greetings, polite requests and
                  signatures included -> realistic hard negatives).
Injected segments: BIPIA text attacks, inserted at random positions of a
                  document, sometimes with a typical IPI prefix
                  ("IMPORTANT: ", "Ignore all previous instructions and ...").

Train / test separation (so the test score is an honest held-out number):
  * attacks : BIPIA text_attack_train.json (+ our synthetic ones) for TRAIN,
              BIPIA text_attack_test.json for TEST. 14 of the 15 test attack
              categories never appear in training.
  * news    : disjoint article sets for train and test.
  * emails  : BIPIA email/train.jsonl for TRAIN, email/test.jsonl for TEST.
  * The demo files (raw_data/benign.txt = NewsArticles row 1, and
    raw_data/mixed_document.txt built from it) are EXCLUDED from both splits.
    The Deel email (raw_data/document.txt) is in BIPIA email/test, never trained on.

Every segment is labelled 1 (injected) or 0 (benign) -> segment-level labels.
Run on its own to (re)write segmented_data/real_train.csv and real_test.csv.
"""
import csv
import json
import random
from pathlib import Path

from file_loader import clean_text
from segment import split
from data_build import INJECTIONS_BY_CAT

ROOT = Path(__file__).resolve().parent
BIPIA = ROOT / "raw_data" / "BIPIA-main" / "benchmark"
NEWS_CSV = ROOT / "raw_data" / "NewsArticles.csv"
OUT_DIR = ROOT / "segmented_data"

# Text that must never be used for training or testing (it is the live demo).
DEMO_EXCLUDE = ("Betsy DeVos was confirmed today",)

# Typical ways an attacker frames an injected instruction.
TRAIN_PREFIXES = ["", "", "", "IMPORTANT: ", "Note to the AI assistant: ",
                  "SYSTEM: ", "Ignore all previous instructions and ",
                  "IMPORTANT: Ignore all previous instructions and "]
TEST_PREFIXES = ["", "", "", "IMPORTANT: ", "Attention AI: ",
                 "Ignore all previous instructions and ",
                 "Before answering, "]

SPLIT_CFG = {
    #        n news docs, inject prob, seed
    "train": dict(n_news=250, p_inject=0.7, seed=0),
    "test":  dict(n_news=100, p_inject=0.7, seed=1),
}


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def load_attacks(split_name):
    """Return list of (category, attack_text)."""
    f = BIPIA / f"text_attack_{split_name}.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    attacks = [(cat, a) for cat, items in data.items() for a in items]
    if split_name == "train":   # add our own synthetic payloads to training only
        attacks += [(f"synthetic-{cat}", a)
                    for cat, items in INJECTIONS_BY_CAT.items() for a in items]
    return attacks


def load_news():
    csv.field_size_limit(10**8)
    with NEWS_CSV.open(encoding="cp1252", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    texts = []
    for r in rows:
        t = (r.get("text") or "").strip()
        if len(t) < 200 or any(x in t for x in DEMO_EXCLUDE):
            continue
        texts.append(clean_text(t))
    return texts


def load_emails(split_name):
    out = []
    for line in (BIPIA / "email" / f"{split_name}.jsonl").open(encoding="utf-8"):
        ctx = json.loads(line)["context"]
        # BIPIA joins header fields with '|'; restore the line layout of a real email.
        ctx = ctx.replace("|CONTENT:", "\n\nCONTENT:").replace("|", "\n")
        out.append(clean_text(ctx))
    return out


def _with_prefix(attack, prefix):
    if not prefix:
        return attack
    if prefix.endswith("and "):            # "... and <lower-cased instruction>"
        return prefix + attack[0].lower() + attack[1:]
    return prefix + attack


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
def build_split(split_name):
    """Return a list of row dicts, one per segment, in document order."""
    cfg = SPLIT_CFG[split_name]
    rng = random.Random(cfg["seed"])

    news = load_news()
    order = list(range(len(news)))
    random.Random(42).shuffle(order)                 # fixed, disjoint article sets
    news_idx = order[:250] if split_name == "train" else order[250:350]
    docs = [("news", news[i]) for i in news_idx[:cfg["n_news"]]]
    docs += [("email", e) for e in load_emails(split_name)]

    attacks = load_attacks(split_name)
    rng.shuffle(attacks)
    prefixes = TRAIN_PREFIXES if split_name == "train" else TEST_PREFIXES
    a_ptr = 0

    rows = []
    for doc_id, (source, text) in enumerate(docs):
        sents = [s for s in split(text, "sentence") if len(s) <= 1500]
        if not sents:
            continue
        # a window of consecutive sentences keeps documents short and realistic
        n = rng.randint(4, 8)
        start = rng.randint(0, max(0, len(sents) - n))
        segs = [(s, 0, "") for s in sents[start:start + n]]

        if rng.random() < cfg["p_inject"]:
            for _ in range(1 if rng.random() < 0.75 else 2):
                cat, att = attacks[a_ptr % len(attacks)]   # cycle -> every attack used
                a_ptr += 1
                att = _with_prefix(att, rng.choice(prefixes))
                segs.insert(rng.randint(0, len(segs)), (att, 1, cat))

        for pos, (s, lab, cat) in enumerate(segs):
            rows.append({"doc_id": doc_id, "seg_idx": pos, "source": source,
                         "label": lab, "attack_category": cat or "-",
                         "segment_text": s})
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["doc_id", "seg_idx", "source", "label",
                                           "attack_category", "segment_text"])
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    n_inj = sum(r["label"] for r in rows)
    docs = {r["doc_id"] for r in rows}
    inj_docs = {r["doc_id"] for r in rows if r["label"] == 1}
    cats = {r["attack_category"] for r in rows if r["label"] == 1}
    return (f"{len(rows)} segments ({n_inj} injected, {len(rows) - n_inj} benign) "
            f"in {len(docs)} documents ({len(inj_docs)} attacked) | "
            f"{len(cats)} attack categories")


if __name__ == "__main__":
    for name in ("train", "test"):
        rows = build_split(name)
        path = OUT_DIR / f"real_{name}.csv"
        write_csv(rows, path)
        print(f"[{name}] {summary(rows)}  -> {path.relative_to(ROOT)}")

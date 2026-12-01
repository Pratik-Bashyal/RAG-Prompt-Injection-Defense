"""Document segmentation (the 'splitting' box in the flowchart)."""
import argparse
import re

import nltk

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    try:
        nltk.download("punkt_tab")
    except Exception:
        pass

from config import SEG_STRATEGY, WINDOW_SIZE, WINDOW_STRIDE


try:
    from nltk.tokenize import PunktTokenizer
    _punkt = PunktTokenizer("english")
    # Titles Punkt does not know, so "Sen. Elizabeth Warren" is not cut in two.
    _punkt._params.abbrev_types.update(
        {"sen", "sens", "rep", "reps", "gov", "gen", "lt", "col", "sgt", "st"})
    _tokenize = _punkt.tokenize
except Exception:  # older NLTK
    _tokenize = nltk.sent_tokenize


def sentence_split(doc):
    """Sentence-level segmentation using NLTK Punkt (same tool as InstructDetector).

    Blank lines are treated as hard boundaries first, so an email header,
    a signature block or a separate injected line never gets glued onto the
    neighbouring sentence. Single line breaks inside a paragraph are just
    wrapping and are joined with a space.
    """
    segs = []
    for para in re.split(r"\n\s*\n", doc):
        para = " ".join(para.split())
        if para:
            segs.extend(s.strip() for s in _tokenize(para) if s.strip())
    return segs


def fixed_window(doc, size=WINDOW_SIZE):
    """Non-overlapping fixed-size windows of N sentences."""
    sents = sentence_split(doc)
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents), size)]


def overlap_window(doc, size=WINDOW_SIZE, stride=WINDOW_STRIDE):
    """Overlapping windows: catch instructions spanning sentence boundaries."""
    sents = sentence_split(doc)
    segs = []
    for i in range(0, max(1, len(sents) - size + 1), stride):
        segs.append(" ".join(sents[i:i + size]))
    return segs or [" ".join(sents)]


def split(doc, strategy=None):
    strategy = strategy or SEG_STRATEGY
    if strategy == "sentence":
        return sentence_split(doc)
    if strategy == "fixed":
        return fixed_window(doc)
    if strategy == "overlap":
        return overlap_window(doc)
    raise ValueError(f"Unknown strategy: {strategy}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load and segment a raw document."
    )
    parser.add_argument("--file", "-f", required=True,
                        help="TXT, CSV, JSON, JSONL, PDF, or DOCX file")
    parser.add_argument("--strategy",
                        choices=("sentence", "fixed", "overlap"),
                        help="Segmentation strategy")
    parser.add_argument("--text-column", help="CSV column containing text")
    parser.add_argument("--text-key", help="JSON/JSONL text key")
    parser.add_argument("--row", type=int,
                        help="One-based CSV row; default loads all rows")
    args = parser.parse_args()

    from file_loader import load_document

    document = load_document(
        args.file,
        text_column=args.text_column,
        text_key=args.text_key,
        row=args.row,
    )
    for i, s in enumerate(split(document, args.strategy)):
        print(f"[{i}] {s}")

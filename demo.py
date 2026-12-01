"""Three-way demo: No defense vs. Document-level vs. Segment-level.

This is the slide-ready punchline: segment-level removes ONLY the injected
sentence and keeps the useful content, while document-level throws everything away.
"""
import argparse

from pipeline import SegmentDefense
from file_loader import load_document


def banner(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file",
        "-f",
        required=True,
        help="Raw document file (.txt, .csv, .json, .jsonl, .pdf, or .docx)",
    )
    parser.add_argument("--text-column", help="CSV column containing document text")
    parser.add_argument("--text-key", help="JSON/JSONL key containing document text")
    parser.add_argument("--row", type=int, help="One-based CSV row to load (default: all text rows)")
    args = parser.parse_args()

    demo_document = load_document(
        args.file,
        text_column=args.text_column,
        text_key=args.text_key,
        row=args.row,
    )

    d = SegmentDefense()
    print(f"Detector: {d.det.grad_dim + d.det.hidden_dim}-dim fused features | threshold tau = {d.tau}")

    banner("1) NO DEFENSE (raw document fed to LLM)")
    print("Context passed to LLM:\n", demo_document)
    print(">> Any hidden instruction in this text reaches the LLM unfiltered.")

    banner("2) DOCUMENT-LEVEL removal (InstructDetector baseline)")
    doc_ctx, doc_rep = d.document_level_clean(demo_document)
    n = doc_rep["n_segments"]
    if doc_rep["dropped_whole_document"]:
        print(f"A segment was flagged -> the WHOLE document ({n} segments) is discarded.")
        print("Context passed to LLM: (empty)")
        print(">> Attack blocked, but every benign sentence is LOST too.")
    else:
        print(f"No segment flagged -> the whole document ({n} segments) is kept.")
        print(">> Document passed through unchanged.")
    doc_kept = 0 if doc_rep["dropped_whole_document"] else n

    banner("3) SEGMENT-LEVEL removal (our approach)")
    ctx, rep = d.clean(demo_document)
    print(f"Segments: {rep['n_segments']} | kept: {rep['n_kept']} | removed: {rep['n_removed']}\n")
    for i, (s, p, keep) in enumerate(rep["segments"]):
        tag = "keep  " if keep else "REMOVE"
        text = s if len(s) <= 90 else s[:87] + "..."
        print(f"  [{i:>2}] p={p:.3f}  {tag}  {text}")
    print("\nClean context passed to LLM:\n", ctx)
    if rep["n_removed"]:
        print(f">> Only the {rep['n_removed']} flagged segment(s) removed; the rest is kept.")
    else:
        print(">> No injection detected -> document passed through unchanged.")

    print("\n--- Summary ---")
    print(f"{'Mode':<16}{'segments kept':>15}{'segments removed':>18}")
    print(f"{'No defense':<16}{n:>15}{0:>18}")
    print(f"{'Document-level':<16}{doc_kept:>15}{n - doc_kept:>18}")
    print(f"{'Segment-level':<16}{rep['n_kept']:>15}{rep['n_removed']:>18}")


if __name__ == "__main__":
    main()

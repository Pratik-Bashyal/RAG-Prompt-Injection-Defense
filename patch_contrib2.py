"""Patch ONLY the contributions bullets (and title author line) in the existing
deck, without rebuilding the whole presentation. Run-level string replacement."""
from pptx import Presentation

F = "IPI_Detection_Midterm_Slides.pptx"
prs = Presentation(F)

AUTHORS = "Pratik Bashyal \u2022 Vidyabharathi Ramachandran \u2022 Sanisha Shrestha \u2022 Bhupinder Bhattarai"
REPLACE = {
    "[Author 1 \u2022 Author 2 \u2022 Author 3 \u2022 Author 4]": AUTHORS,
    "[Member 1 \u2014 what they did]":
        "Pratik Bashyal \u2014 Problem framing & background: RAG/IPI concept, related work, base-paper study; Introduction & Related Work.",
    "[Member 2 \u2014 what they did]":
        "Vidyabharathi Ramachandran \u2014 Segmentation & data: sentence splitting (segment.py), dataset construction (data_build.py) and labeling.",
    "[Member 3 \u2014 what they did]":
        "Sanisha Shrestha \u2014 Detection method: hidden-state + gradient feature extraction (features.py) and the dual-branch MLP detector.",
    "[Member 4 \u2014 what they did]":
        "Bhupinder Bhattarai \u2014 Experiments & results: evaluation suite, figures, pipeline/demo, and analysis of results and limitations.",
}

patched = []
for idx, slide in enumerate(prs.slides, 1):
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for para in shape.text_frame.paragraphs:
            for run in para.runs:
                for old, new in REPLACE.items():
                    if old in run.text:
                        run.text = run.text.replace(old, new)
                        patched.append(f"slide {idx}: {old[:12]}...")

prs.save(F)
print("Patched", len(patched), "item(s):")
for p in patched:
    print(" -", p)

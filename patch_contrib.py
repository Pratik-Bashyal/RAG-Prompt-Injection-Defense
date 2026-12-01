"""Patch ONLY the contributions bullets (and title author line) in the existing
deck, without rebuilding the whole presentation."""
from pptx import Presentation

F = "IPI_Detection_Midterm_Slides.pptx"
prs = Presentation(F)

AUTHORS = "Pratik Bashyal \u2022 Vidyabharathi Ramachandran \u2022 Sanisha Shrestha \u2022 Bhupinder Bhattarai"
CONTRIB = [
    "Pratik Bashyal \u2014 Problem framing & background: RAG/IPI concept, related work, base-paper study; Introduction & Related Work.",
    "Vidyabharathi Ramachandran \u2014 Segmentation & data: sentence splitting (segment.py), dataset construction (data_build.py) and labeling.",
    "Sanisha Shrestha \u2014 Detection method: hidden-state + gradient feature extraction (features.py) and the dual-branch MLP detector.",
    "Bhupinder Bhattarai \u2014 Experiments & results: evaluation suite, figures, pipeline/demo, and analysis of results and limitations.",
]

patched = []
for idx, slide in enumerate(prs.slides, 1):
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        tf = shape.text_frame
        full = tf.text
        # Title slide author block
        if "[Author 1" in full:
            para = tf.paragraphs[0]
            rest = full.split("\n", 1)[1] if "\n" in full else ""
            # rebuild first paragraph text, keep remaining lines
            for r in list(para.runs):
                r.text = ""
            if para.runs:
                para.runs[0].text = AUTHORS
            patched.append(f"slide {idx}: authors")
        # Contributions bullets
        if "[Member 1" in full:
            for i, para in enumerate(tf.paragraphs):
                if i < len(CONTRIB) and para.runs:
                    # keep the leading bullet glyph if present
                    prefix = "\u2022  " if para.runs[0].text.strip().startswith("\u2022") else ""
                    para.runs[0].text = prefix + CONTRIB[i]
                    for r in para.runs[1:]:
                        r.text = ""
            patched.append(f"slide {idx}: contributions")

prs.save(F)
print("Patched:", patched if patched else "nothing found")

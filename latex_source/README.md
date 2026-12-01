# latex_source — A5 Final Report (IEEE conference, BibTeX)

Complete draft: all sections, figures, tables, references and the Appendix A GitHub
screenshot (`figures/github_latex_source.png`) are in place. Still to do by hand:
replace `Group XX` in the title of `main.tex`.

## Compile on Overleaf
1. Overleaf → New Project → Upload Project → upload this whole `latex_source` folder as a .zip.
2. Menu → Compiler: **pdfLaTeX**, Main document: **main.tex**.
3. Recompile. `IEEEtran.cls` and `IEEEtran.bst` are built into Overleaf.
4. A harmless warning "caption: Unsupported document class" may appear; captions are set to
   10 pt on purpose (A5 rule: captions ≥ 10 pt).

## Files
| File | Section | A5 rule |
|---|---|---|
| `main.tex` | title (must start "Group XX:"), authors, section order, page breaks | replace XX |
| `sections/00_abstract.tex` | Abstract | 2 paragraphs, ½ column, no citations, 1–2 numbers |
| `sections/01_introduction.tex` | Introduction | 1 page, no subsections, contribution bullets |
| `sections/02_background.tex` | Background | 1.5 pages, subsections, ≥ 2 figures (2 placed) |
| `sections/03_related_work.tex` | Related Work | 1 page, subsections, no figures (optional table) |
| `sections/04_methodology.tex` | Methodology | 1 page, no figures, ≥ 2 tables (3 placed, filled) |
| `sections/05_evaluation.tex` | Evaluation | 3 pages, subsections, ≥ 6 figures (10 placed) |
| `sections/06_discussion.tex` | Discussion | 1 page, incl. 6-month future work |
| `sections/07_conclusion.tex` | Conclusion | 1 paragraph |
| `sections/08_appendix.tex` | Appendix A | GitHub screenshot of this folder, no text |
| `references.bib` | References | IEEE style — verify each entry |
| `figures/*.pdf` | all figures | vector, from `../scripts/`, fonts ≥ 10 pt at their natural size |

Figures are included at their natural size (no scaling) so the 10 pt fonts stay 10 pt:
single-column plots are ≤ 3.5 in wide, the two architecture diagrams are full width.
If a figure is regenerated, copy the new PDF from `../figures/final/` into `figures/`.

## Before submitting
- [ ] Every `\WRITE{...}` replaced (search the PDF for "WRITE")
- [ ] Title starts with the real group number
- [ ] Each section has exactly the required length; every section starts on a new page
- [ ] No bullet lists outside the Introduction
- [ ] Every figure and table referenced in the text (`Fig.~\ref{...}`, `Table~\ref{...}`)
- [ ] References checked against the official sources
- [ ] `latex_source/` pushed to GitHub, screenshot added in Appendix A
- [ ] `scripts/` (plot scripts) pushed to GitHub

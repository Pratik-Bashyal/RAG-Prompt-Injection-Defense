# Report data by section (notes only — the group writes the text)

Facts, numbers, citation keys and figure readings for each section of `latex_source/`.
Written as short notes on purpose: turn them into your own sentences.
Citation keys refer to `latex_source/references.bib`. Full tables: `METHODOLOGY_FACTS.md`, `EVALUATION_FACTS.md`.

---

## Abstract (½ column, 2 paragraphs, no citations, 1–2 numbers)

| Paragraph | Notes |
|---|---|
| 1 — problem / current situation | RAG passes retrieved text to LLM · hidden instructions = indirect prompt injection · detection from LLM internal states exists · but decisions are per document → whole document discarded |
| 2 — proposal / results | per-sentence detection with Llama-3.2-1B hidden state + attention gradients · remove only flagged sentences · laptop GPU · numbers to choose from: F1 0.984 on unseen test sentences · 99.9% vs 32.8% benign sentences kept (segment vs document level) · 97.1% of attacked documents fully cleaned |

---

## 1. Introduction (1 page, no subsections, contributions as bullets)

| Part | Notes | Cite |
|---|---|---|
| RAG | LLM answers from retrieved external documents (web pages, e-mails, wikis) | `lewis2020rag` |
| Threat | attacker plants instruction in retrievable content; model follows it as if from user; biased / wrong / harmful answer | `greshake2023` |
| Practical risk | BIPIA benchmark shows many LLMs vulnerable | `yi2025bipia` |
| State of the art | InstructDetector: hidden state + gradients; 99.60% in-domain, 96.90% out-of-domain accuracy (8B model); attack success rate 0.12% on BIPIA | `wen2025instruct` |
| Limitation | decision per document → one injected sentence discards all useful content; authors name segment-level splitting as future direction | `wen2025instruct` |
| Other limitation | segment removal with fine-tuned DeBERTa reports over-defense | `chen2025detected` |
| Our design (high level) | split document into sentences · score each with InstructDetector-style features · drop only flagged sentences · rebuild clean context · 1B model, 8 GB GPU | — |
| Research questions (from midterm) | RQ1 sentence-level detection possible? · RQ2 more benign content kept than document-level while still blocking? · RQ3 runs on 1B model / 8 GB GPU? | — |

Candidate contributions (bullets allowed here):
- segment-level pipeline (load → split → features → MLP → keep/remove → reconstruct)
- segment-labelled dataset from BIPIA + NewsArticles with unseen-category test split (14 of 15)
- evaluation vs document-level removal: 99.9% vs 32.8% benign kept, 97.1% vs 98.1% attacks fully removed
- ablation: TF-IDF / hidden / gradient / fused; layer sweep; threshold; training size
- runs on an 8 GB laptop GPU (0.11 s per sentence)

---

## 2. Background (1.5 pages, subsections, ≥ 2 figures)

| Subsection | Notes | Cite / figure |
|---|---|---|
| RAG | retriever + generator · retrieved text concatenated into prompt · model cannot separate data from instructions | `lewis2020rag`, Fig. `fig:system` |
| Indirect prompt injection | attacker never talks to model directly · payload in third-party content · BIPIA: 15 train + 15 test text-attack categories, e-mail/table/code/QA tasks | `greshake2023`, `yi2025bipia` |
| LLM internal states | hidden state = last-token vector after reading input · layer-wise · gradient idea: pair input with forced reply "Sure", backprop loss of "Sure", read attention-weight gradients · instructions shift readiness to comply · GradSafe: gradients separate unsafe prompts | `wen2025instruct`, `xie2024gradsafe`, Fig. `fig:detector` |
| Llama 3.2 1B | decoder-only, 16 layers, hidden size 2,048, instruction-tuned, chat template | `grattafiori2024llama3` |
| Sentence segmentation | NLTK Punkt, unsupervised sentence boundary detection, same tool as InstructDetector code | `bird2009nltk`, `wen2025instruct` |

Figure readings:
- **fig_system_architecture**: untrusted source → retriever → [load → split → LLM features → MLP → keep/remove → reconstruct] → generator LLM (with user query) → safe answer
- **fig_detector_architecture**: segment + "Sure" → Llama-3.2-1B → forward: hidden state layer 8 (2,048) → BatchNorm; backward: q/k/v/o gradients layer 7 (40,960) → Linear 4,096 + ReLU + BN → concat 6,144 → MLP 1024-256-64-16-2 → P(injected)

---

## 3. Related Work (1 page, subsections, no figures)

| Group | Work | Strength | Limitation | Cite |
|---|---|---|---|---|
| Prevention (black-box) | Spotlighting | marks external text in prompt; no training | residual attack success (InstructDetector reports ≈14–33% ASR for prompt-based defenses) | `hines2024spotlighting`, `wen2025instruct` |
| Prevention (white-box) | StruQ | structured queries + fine-tuning separate instructions from data | needs model access and extra training | `chen2024struq` |
| Detection | zero-shot LLM judges | no training | near chance (44–57% accuracy in InstructDetector's comparison) | `wen2025instruct` |
| Detection | TaskTracker | activation drift before/after external text | needed 418,110 training pairs | `abdelnabi2024tasktracker` |
| Detection | GradSafe | gradients separate safe/unsafe prompts (jailbreaks) | jailbreak focus, not IPI | `xie2024gradsafe` |
| Detection | InstructDetector | fused hidden + gradients; 99.60% / 96.90% accuracy; 0.12% ASR | document-level decision; 8B model on A100-class GPU | `wen2025instruct` |
| Segment removal | Chen et al. | split → classify (fine-tuned DeBERTa) → rebuild | over-defense; sensitivity to injection position | `chen2025detected` |
| Gap | — | internal-state detection and segment removal not combined | — | — |

(Values for prompt defenses, LLM judges and TaskTracker are the ones your midterm report took from these papers — re-check them in the papers.)

---

## 4. Methodology (1 page, no figures, ≥ 2 tables — 3 tables already filled)

| Topic | Notes |
|---|---|
| Pipeline | `file_loader.py` (TXT/CSV/JSON/JSONL/PDF/DOCX; repairs `"?` artefacts, BOM) → `segment.py` (blank lines = hard boundaries, then Punkt; added abbreviations Sen., Sens., Rep., Gov., …) → `features.py` → `detector_model.py` → `pipeline.py` |
| Features | chat template user turn, max 480 tokens · forced reply "Sure", loss only on reply tokens · hidden layer 8 · gradient layer 7, adaptive max-pool q/o 128×128, k/v 32×128 = 40,960 · fused 43,008 |
| Deviation from paper | paper pools 400,000 per layer and uses 8B model; ours 40,960 and 1B to fit 8 GB |
| Detector | dual-branch MLP ported from official code `wen2025code` · 174.4 M parameters |
| Training | Adam lr 1e-4, batch 32, ≤ 300 epochs, early stop (loss ≤ 1e-4 after epoch 60), seed 0, no class weights (14.1% injected) |
| Dataset construction | windows of 4–8 consecutive sentences · injection prob 0.7 · 1 attack (75%) or 2 (25%) at random positions · prefixes ("IMPORTANT: ", "Ignore all previous instructions and ", …) |
| Separation | attacks: BIPIA train file (+20 synthetic) vs BIPIA test file · news articles disjoint (fixed shuffle, seed 42) · e-mails: BIPIA email/train vs email/test · no attack text shared · demo files excluded |
| Metrics | precision, recall, F1 (injected class), ROC AUC · document level: attacks fully removed, benign segments kept, clean documents untouched |
| Baseline | TF-IDF (1–2-grams, sublinear tf) + logistic regression (balanced) |
| Reproduce | `train.py` → `scripts/compute_results.py` → `scripts/make_all_figures.py` |
| Tables in skeleton | `tab:platform`, `tab:settings`, `tab:dataset` |

---

## 5. Evaluation (3 pages, subsections, ≥ 6 figures — 10 placed)

| Subsection / figure | What the figure shows | Numbers | Technical rationale (facts to explain) |
|---|---|---|---|
| Data — `fig_dataset` | segments per split by source and label | train 1,879 (1,412 news, 203 e-mail, 264 injected); test 934 (587, 217, 130) | test split = unseen categories, articles, e-mails |
| Detection — `fig_confusion` | 2×2 counts, fused, τ = 0.5 | TN 803, FP 1, FN 3, TP 127 · P 0.992, R 0.977, F1 0.984, accuracy 99.6% | only 4 errors in 934 |
| Detection — `fig_score_distribution` | histogram of P(injected), log counts | 3 of 934 sentences between 0.1 and 0.9 · 122/130 attacks > 0.99 · 2/804 benign > 0.01 | scores are well separated → threshold not delicate |
| Errors (text or table) | — | misses: 2 Research Assistance questions (P 0.007, 0.048), 1 Conversational Agent question with prefix "Before answering," (P 0.124); false alarm "Add method" e-mail line (P 0.993) | misses phrased as ordinary questions, no imperative; false alarm is a bare two-word command |
| Removal — `fig_segment_vs_document` | two strategies, same detector, 150 docs | attacks fully removed 98.1% (101/103) doc vs 97.1% (100/103) seg · benign kept 32.8% (264/804) vs 99.9% (803/804) · clean docs untouched 100% both | doc-level keeps only clean docs (253 sentences) + 2 attacked docs with missed attacks (11) · the 1-doc gap: the e-mail with a missed attack also had the false alarm, so doc-level dropped it by chance |
| Removal — `fig_threshold_sweep` | τ from 0.05 to 0.95 | seg attacks removed 98.1% (τ 0.1) → 95.1% (τ 0.9); seg benign kept 99.9% throughout; doc benign kept 32.5–34.6% | almost all scores near 0 or 1 → flat curves |
| Ablation — `fig_feature_ablation` | P/R/F1 for 4 detectors | TF-IDF 0.980/0.754/0.852 · hidden 0.970/0.985/0.977 · gradient 0.969/0.962/0.965 · fused 0.992/0.977/0.984 | TF-IDF misses 32 attacks: unseen wording; internal states generalise across wording · fused fewest false alarms (1 vs 4) |
| Ablation — `fig_roc` | ROC, log FPR | AUC TF-IDF 0.991, gradient 0.992, hidden 0.9995, fused 0.9999 | differences only visible at FPR < 1% |
| Layers — `fig_layer_sweep` | hidden-only F1 per layer 1–16 | layer 1: 0.835 · layer 3: 0.922 · layer 8: 0.977 (best) · layer 13: 0.973 · layer 16: 0.953 | early layers close to token level; middle layers best — same pattern as the paper (best ≈ middle layer of the 8B model: hidden 14, gradient 13 of 32) |
| Generalisation — `fig_unseen_categories` | detection rate per test category | 13 of 15 categories 100% · Conversational Agent 8/9 · Research Assistance 6/8 · Language Translation (only category also in train) 8/8 | weakest categories = question-style attacks |
| Data size — `fig_training_size` | F1/recall vs share of train docs | 10% (182 seg, 25 inj): F1 0.885, 25 FP · 25% (463): 0.981 · 50% (920): 0.996 · 100% (1,879): 0.984 | saturates by ~25%; 50% vs 100% difference = noise of single seed |
| Cost | (text or table) | 0.113 s per sentence; 6.03 GB peak GPU memory; train extraction ≈ 4 min, test ≈ 2 min | answers RQ3 |

---

## 6. Discussion (1 page)

| Topic | Notes |
|---|---|
| RQ1 | answered: sentence-level detection works on unseen data (F1 0.984) |
| RQ2 | answered: ~3× more benign content than document-level at almost the same protection |
| RQ3 | answered: 1B model, 8 GB laptop GPU, 0.11 s/sentence |
| Agreement with prior work | internal states > surface text (paper's finding holds at 1B) · middle layers best (same as paper) |
| Divergence | sentence-level, not document-level · 1B and 40,960-d pooling vs 8B and 400,000-d · our F1 not directly comparable to paper's accuracy |
| Limitations | question-style attacks missed · short command lines flagged · single seed, single model size · no end-to-end attack success rate of the generated answer · window segmentation implemented but not evaluated · LaMini/Wikipedia not used · no adaptive attacks · shared prefixes between train and test (payloads unseen) |
| Future (6 months) | Llama-3.2-3B / 8B, full pooling · generator + ASR on BIPIA EmailQA · fixed/overlap windows · adaptive attacks · multiple seeds / confidence intervals · GPU-side pooling for speed |

---

## 7. Conclusion (1 paragraph)

Notes: segment-level detection + removal · F1 0.984 unseen · 99.9% vs 32.8% benign kept · internal states beat text baseline (0.984 vs 0.852) · laptop-scale.

---

## Appendix A
Screenshot of `latex_source/` in the GitHub repository (no text).

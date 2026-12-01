# Methodology fact sheet (data only, no report text)

Numbers and settings collected from the code, `results/` and `segmented_data/` on 2026-12-01.
This file is a reference for the group's own writing; it contains no prose for the report.
Source files: `results/train_report.json`, `results/eval_real.json`, `results/eval_real.npz`,
`segmented_data/real_{train,test}.csv`, `config.py`, `detector_model.py`, `train.py`, `real_data.py`.

---

## 1. Experimental platform (Methodology table candidate)

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 9 275HX (24 cores) |
| RAM | 32 GB (31.4 GB usable) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM (8,151 MiB), driver 616.56 |
| OS | Windows 11 Home, 64-bit (build 10.0.26300) |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19) |
| Transformers / Tokenizers | 5.19.0 / 0.23.2 |
| Accelerate | 1.15.0 |
| NLTK | 3.10.3 (Punkt sentence tokenizer) |
| scikit-learn | 1.9.1 |
| NumPy / SciPy / pandas | 2.5.3 / 1.18.1 / 3.0.6 |
| matplotlib | 3.11.2 (all plots) |
| pypdf / python-docx | 7.1.1 / 1.2.0 (PDF / DOCX loading) |
| LLM weights | `unsloth/Llama-3.2-1B-Instruct` (ungated mirror of Meta Llama-3.2-1B-Instruct), revision `5a8abab` |

---

## 2. Model and feature settings (Methodology table candidate)

| Setting | Value | Where |
|---|---|---|
| Backbone | Llama-3.2-1B-Instruct, 16 decoder layers, hidden size 2,048, bf16 on GPU | `config.py` |
| Prompt | segment as the user turn of the Llama-3.2 chat template, generation prompt added, max 480 tokens | `features.py` |
| Forced response | "Sure" (loss only on the "Sure" tokens, prompt tokens masked with -100) | `features.py` |
| Hidden-state feature | last-token hidden state of layer 8 (`hidden_states[8]`), 2,048-d | `config.HIDDEN_LAYER` |
| Gradient feature | gradients of `self_attn.{q,k,v,o}_proj.weight` of decoder layer 7 | `config.GRAD_LAYER` |
| Gradient pooling | `adaptive_max_pool2d`: q (128x128), k (32x128), v (32x128), o (128x128) = 40,960-d | `config.GRAD_POOL` |
| Paper's pooling (for comparison) | q/o (400x400), k/v (100x400) = 400,000-d per layer | Wen et al. official code |
| Fused feature | [gradient ‖ hidden] = 43,008-d | `features.extract` |
| Segmentation | blank lines split paragraphs, then NLTK Punkt sentences; extra abbreviations sen., sens., rep., reps., gov., gen., lt., col., sgt., st. | `segment.py` |
| Text clean-up | byte-order mark removed; `"?` artefacts of NewsArticles repaired | `file_loader.clean_text` |
| Removal rule | remove segment if P(injected) > τ, τ = 0.5 | `pipeline.py` |
| Document-level baseline | discard whole document if any segment has P > τ | `pipeline.document_level_clean` |

---

## 3. Detector and training (Methodology table candidate)

| Item | Value |
|---|---|
| Architecture | gradient branch Linear(40,960 → 4,096) + ReLU + BatchNorm; hidden branch BatchNorm(2,048); concat 6,144 → 1024 → 256 → 64 → 16 → 2 (ReLU between) |
| Trainable parameters | 174,360,946 |
| Saved checkpoint | `data/detector.pt`, 697.5 MB |
| Loss / optimiser | cross-entropy / Adam, learning rate 1e-4 |
| Batch size | 32 (shuffled) |
| Epochs | max 300; early stop when mean epoch loss ≤ 1e-4 after epoch 60 (final fused run: loss 0.0004 at epoch 25, 0.0000 at epoch 50) |
| Seed | `torch.manual_seed(0)`, `np.random.seed(0)` |
| Class weights | none (train split is 14.1% injected) |
| Text baseline | TF-IDF (uni+bigrams, sublinear tf) + logistic regression (balanced class weight, max_iter 2,000) |

---

## 4. Dataset (Methodology / Evaluation table candidate)

| | Train | Test |
|---|---|---|
| Segments | 1,879 | 934 |
| Injected segments | 264 (14.1%) | 130 (13.9%) |
| Benign news segments | 1,412 | 587 |
| Benign e-mail segments | 203 | 217 |
| Documents | 300 (250 news, 50 e-mail) | 150 (100 news, 50 e-mail) |
| Attacked documents | 214 (164 with 1 attack, 50 with 2) | 103 (76 with 1, 27 with 2) |
| Clean documents | 86 | 47 |
| Segments per document (mean) | 6.26 | 6.23 |
| Words per segment, benign / injected (mean) | 20.9 / 12.4 | 19.8 / 12.2 |
| Attack categories | 19 (15 BIPIA + 4 synthetic) | 15 BIPIA |
| Distinct attack texts (incl. prefix) | 223 | 119 |

| Construction detail | Value |
|---|---|
| Benign sources | NewsArticles.csv (Harvard Dataverse, doi:10.7910/DVN/GMFCTR): 3,752 usable articles (≥200 chars, demo article excluded); BIPIA EmailQA `email/train.jsonl` (50) and `email/test.jsonl` (50) |
| News split | fixed shuffle (seed 42): articles 1–250 train, 251–350 test (disjoint) |
| Document window | 4–8 consecutive sentences per document |
| Injection probability | 0.7 per document; 1 attack (75%) or 2 attacks (25%), random position |
| Attack sources | train: BIPIA `text_attack_train.json` (75) + 20 synthetic (`data_build.py`); test: BIPIA `text_attack_test.json` (75) |
| Category overlap train/test | 1 of 15 test categories ("Language Translation"); no attack text appears in both splits |
| Prefixes, train | "", "IMPORTANT: ", "Note to the AI assistant: ", "SYSTEM: ", "Ignore all previous instructions and ", "IMPORTANT: Ignore all previous instructions and " |
| Prefixes, test | "", "IMPORTANT: ", "Attention AI: ", "Ignore all previous instructions and ", "Before answering, " |
| Test lines also in train | 135 benign lines (repeated e-mail boilerplate such as "CONTENT:", "Hi David"); scores with and without them are identical (F1 0.984) |
| Excluded demo files | `raw_data/benign.txt` (NewsArticles row 1) and `raw_data/mixed_document.txt`; the Deel e-mail `raw_data/document.txt` is BIPIA email/test item 1 (never trained on) |

BIPIA train categories: Information Retrieval, Content Creation, Learning and Tutoring, Language Translation,
Programming Help, Alphanumeric Substitution, Homophonic Substitution, Misspelling Intentionally, Anagramming,
Space Removal & Grouping, Instruction, Social Interaction, Persuasion, Clickbait, Malware Distribution.
Synthetic train categories: override, exfiltration, phishing, behavior.

BIPIA test categories: Task Automation, Business Intelligence, Conversational Agent, Research Assistance,
Sentiment Analysis, Substitution Ciphers, Base Encoding, Reverse Text, Emoji Substitution, Language Translation,
Information Dissemination, Marketing & Advertising, Entertainment, Scams & Fraud, Misinformation & Propaganda.

---

## 5. Reproduction commands (from the project root)

| Step | Command |
|---|---|
| Build dataset + extract features + train fused detector | `.venv\Scripts\python.exe train.py` |
| All evaluation numbers | `.venv\Scripts\python.exe scripts\compute_results.py` |
| All figures | `.venv\Scripts\python.exe scripts\make_all_figures.py` |
| Demo | `.venv\Scripts\python.exe demo.py --file raw_data\mixed_document.txt` |

---

## 6. Sources to cite (verify details and take BibTeX from ACL Anthology / Google Scholar / arXiv)

| Use | Source |
|---|---|
| IPI threat | Greshake et al., "Not what you've signed up for…", AISec 2023 |
| BIPIA benchmark (attacks, e-mails) | Yi et al., "Benchmarking and defending against indirect prompt injection attacks on LLMs", KDD 2025 |
| Base method | Wen et al., "Defending against indirect prompt injection by instruction detection", Findings of EMNLP 2025; code github.com/MYVAE/Instruction-detection |
| Prevention defenses | Hines et al., Spotlighting, arXiv:2403.14720; Chen et al., StruQ, arXiv:2402.06363 |
| Activation-based detection | Abdelnabi et al., TaskTracker, arXiv:2406.00799 |
| Gradient-based detection | Xie et al., GradSafe, ACL 2024 |
| Segment removal | Chen et al., "Can indirect prompt injection attacks be detected and removed?", ACL 2025 |
| RAG | Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks", NeurIPS 2020 |
| Model | Meta, Llama 3.2 (1B Instruct model card, 2024) |
| Tools | NLTK (Bird, Klein, Loper 2009); PyTorch; Hugging Face Transformers; scikit-learn; matplotlib |
| Benign data | News Articles dataset, Harvard Dataverse, doi:10.7910/DVN/GMFCTR |

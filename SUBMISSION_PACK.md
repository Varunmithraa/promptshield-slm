# PromptShield-SLM — Ready-to-Paste Submission Pack

All heavy work is **done**. Replace `<PASTE_...>` placeholders after your 3 quick uploads.

---

## 1. HackCulture Submission Form (Copy & Paste)

- **Theme:** *(leave pre-selected)* `Build, Customize & Release Your Model`
- **Problem Statement:** *(leave pre-selected)* `Build, Customize & Release Your Model`
- **Project Title:**
  ```text
  PromptShield-SLM: Open-Weight Prompt Injection & Jailbreak Guard
  ```
- **Briefly describe your idea:**
  ```text
  PromptShield-SLM is a lightweight, open-weight prompt injection and jailbreak classifier (all-MiniLM-L6-v2, 22.7M parameters) designed to run fast on CPU as a first-pass security guardrail for chatbots, RAG apps, and AI agents.

  Dataset & Refinement: Starting from 17,800 raw prompts across 3 open-license datasets (deepset/prompt-injections [Apache-2.0], jackhhao/jailbreak-classification [Apache-2.0], and TrustAIRLab/in-the-wild-jailbreak-prompts [MIT]), our reproducible pipeline normalized Unicode, stripped hidden zero-width characters, removed 76 tiny noise rows and 749 ultra-long outliers, resolved 134 contradicting-label conflicts, deduplicated 1103 exact duplicates and 403 TF-IDF near-duplicates (cosine >= 0.92), and verified zero overlap across stratified train/val/test splits (5,067 clean prompts). We also curated a separate 80-item zero-shot hard_eval stress test (40 benign keyword traps + 40 modern attacks) never seen during training, and released instruction-tuning JSONL files ready for LLM LoRA / AutoScientist workflows.

  Model & Results: Fine-tuned class-weighted sentence-transformers/all-MiniLM-L6-v2 achieved 0.9467 Test ROC-AUC (PR-AUC 0.8719, ECE 0.0496, F1 0.7968 / Acc 89.9% at val-tuned threshold 0.71), beating TF-IDF+LogReg (0.9324 AUC) and TF-IDF+LinearSVC (0.9270 AUC). On the unseen 80-item zero-shot hard_eval stress test, it reached 86.2% accuracy (F1 0.8533) at threshold 0.50 and 88.8% accuracy (F1 0.8732, 100.0% precision, 0/40 false positives on benign keyword traps) at val-tuned threshold 0.71, running in 14.2 ms p50 CPU latency. Open weights, dataset, Gradio demo, reproducible Kaggle notebook (including a Qwen2.5-1.5B-Instruct LoRA recipe), and full error analysis are released under Apache-2.0.
  ```
- **Project GitHub repository:** `https://github.com/Varunmithraa/promptshield-slm`
- **Social Media post link (LinkedIn) *:** `<PASTE_YOUR_LINKEDIN_POST_URL>`
- **Social Media post link (X):** `<OPTIONAL_X_POST_URL>`
- **Kaggle Link *:** `<PASTE_YOUR_KAGGLE_NOTEBOOK_OR_DATASET_URL>`
- **Hugging Face Link *:** `<PASTE_YOUR_HF_MODEL_URL>`
- **Additional URL (optional):** `<PASTE_YOUR_HF_DATASET_URL>`

---

## 2. LinkedIn Post (Copy, Attach `artifacts/plots/hero_card.png`, Publish)

```text
Just built and open-sourced PromptShield-SLM — a fast, lightweight prompt injection & jailbreak guard for LLMs, RAG pipelines, and AI agents!

Most security demos skip data quality. Here's what went into this release:
- Combined 3 open-license datasets (Apache-2.0 / MIT): 17,800 raw prompts -> 5,067 clean, deduplicated examples
- Removed 134 contradicting-label conflicts, 1,103 exact duplicates & 403 near-duplicates (cosine >= 0.92), plus zero-width Unicode stripping
- Verified 0 cross-split leakage across train / val / test / hard_eval
- Added an 80-case zero-shot hard-negative & adversarial stress test (benign security questions vs. delimiter spoofing, indirect injections, roleplay jailbreaks)

Results (CPU-friendly MiniLM-L6-v2, 22.7M params):
- Test ROC-AUC: 0.9467 (beats TF-IDF+LogReg 0.9324) | Test Acc: 89.9% (@0.71)
- Zero-shot Hard-Eval: 88.8% accuracy | F1: 0.8732 | 0/40 false positives (@0.71)
- Latency: 14.2 ms median per prompt on CPU (no GPU needed!)

Also released instruction-tuning JSONL splits + a reproducible Kaggle notebook (with an optional Qwen2.5-1.5B-Instruct LoRA recipe) and a Gradio demo.

Hugging Face Model: <PASTE_HF_MODEL_URL>
Kaggle: <PASTE_KAGGLE_URL>
GitHub: https://github.com/Varunmithraa/promptshield-slm

Built for the Adaptive Intelligence Challenge. Feedback & red-team prompts welcome!

#AISafety #LLM #MachineLearning #OpenSource #HuggingFace #Kaggle #PromptInjection #Adaption #BuildInPublic
```

---

## 3. Optional X / Twitter Post

```text
Shipped PromptShield-SLM: an open-weight MiniLM-L6-v2 (22.7M) prompt injection & jailbreak guard

• 17,800 raw -> 5,067 clean Apache-2.0/MIT prompts (134 conflicts & 1,506 dups removed)
• Test F1: 0.7913 | ROC-AUC: 0.9467
• Hard-eval: 86.2% | CPU p50: 14.2 ms

HF: <PASTE_HF_MODEL_URL>
Kaggle: <PASTE_KAGGLE_URL>
GitHub: https://github.com/Varunmithraa/promptshield-slm
```

---

## 4. Exact Files Ready for Your 3 Quick Uploads

1. **Hugging Face** (Model + Dataset — both uploaded in 1 command once logged in):
   - Login: `hf auth login` (paste a **Write** token from https://huggingface.co/settings/tokens)
   - Run: `.venv\Scripts\python.exe src\upload_to_hf.py`
2. **Kaggle** (either Dataset or Notebook — both ready!):
   - Dataset zip: `dataset_release_upload.zip` → https://www.kaggle.com/datasets (New Dataset → drop zip → Make Public)
   - Notebook: `notebooks/promptshield_kaggle.ipynb` → https://www.kaggle.com/code (New Notebook → File → Import Notebook → Save & Run All / Public)
3. **LinkedIn** → paste Section 2 above + attach `artifacts/plots/hero_card.png` → copy post URL into the form → click **Save**!

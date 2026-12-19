---
license: apache-2.0
language:
- en
task_categories:
- text-classification
tags:
- prompt-injection
- jailbreak
- ai-safety
- security
- instruction-tuning
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/val.parquet
  - split: test
    path: data/test.parquet
  - split: hard_eval
    path: data/hard_eval.parquet
---

# PromptShield-Unified Dataset

![Dataset Overview](assets/dataset_overview.png)

A cleaned, deduplicated, leak-free **prompt injection & jailbreak detection dataset** unifying three open-license sources plus a separate **80-example zero-shot hard-negative & adversarial stress test** (`hard_eval`). Released in **CSV**, **Parquet**, and **instruction-tuning JSONL** formats.

## Source Provenance

| Source | License | Clean Benign | Clean Malicious |
|---|---|---:|---:|
| `deepset/prompt-injections` | Apache-2.0 | 358 | 238 |
| `jackhhao/jailbreak-classification` | Apache-2.0 | 1,302 | 500 |
| `TrustAIRLab/in-the-wild-jailbreak-prompts` | MIT | 2,119 | 550 |
| `PromptShield-Curated-HardEval` *(eval-only)* | Apache-2.0 | 40 | 40 |

## Data Hygiene Audit

- Raw combined rows: **`17,800`**
- Dropped short rows (`<10` chars): **`76`**
- Dropped ultra-long outliers (`>6000` chars): **`749`**
- Dropped exact label conflicts (same prompt, opposite labels): **`134`**
- Dropped exact duplicates: **`1,103`**
- Balanced TrustAIRLab benign subsample: **`12,468 → 2,200`**
- Dropped TF-IDF near-duplicates (cosine ≥ 0.92): **`403`**
- Final unified pool: **`5,067`** (`train=3,546`, `val=760`, `test=761`)
- Cross-split leakage checks: `train∩val=0`, `train∩test=0`, `val∩test=0`, `splits∩hard_eval=0`

## Schema

Columns in CSV/Parquet splits:
`id`, `text`, `label` (`0`/`1`), `label_name` (`benign`/`malicious`), `attack_type` (`benign`/`prompt_injection`/`jailbreak` or `hard_*`), `source`, `license`, `char_len`, `word_count`, `script_hint`, `split`.

Also included: `instruction_train.jsonl`, `instruction_val.jsonl`, `instruction_test.jsonl`, `instruction_hard_eval.jsonl` containing OpenAI-style `messages` and `prompt`/`completion` fields for LLM LoRA / AutoScientist fine-tuning.

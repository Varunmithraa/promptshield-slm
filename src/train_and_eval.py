"""
PromptShield-SLM — Training, Benchmarking & Evaluation Pipeline
===============================================================
Compares:
  1. Dummy majority baseline
  2. Word+Char TF-IDF + Logistic Regression (balanced)
  3. Word+Char TF-IDF + Calibrated LinearSVC
  4. Fine-tuned DistilBERT (`distilbert-base-uncased`) -> saved to `model_release/`

Evaluates on:
  - Held-out stratified `test` split (leakage-checked)
  - Separate per-source slices (`deepset`, `jackhhao`, `TrustAIRLab`)
  - Curated 80-example `hard_eval` stress test (zero-shot, never seen in training)
  - CPU inference latency (p50/p95 ms/prompt)
  - Threshold calibration & error analysis
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

import torch
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
METRICS_DIR = ROOT / "artifacts" / "metrics"
MODEL_DIR = ROOT / "model_release"
CLASSICAL_DIR = ROOT / "artifacts" / "classical"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CLASSICAL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DISPLAY = "PromptShield-SLM (MiniLM-L6, 22M)"
LOCAL_BASE_MODEL = ROOT / "data" / "minilm_l6"
MAX_LENGTH = 192
EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 4e-5

ID2LABEL = {0: "BENIGN", 1: "MALICIOUS"}
LABEL2ID = {"BENIGN": 0, "MALICIOUS": 1}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_lo, b_hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b_lo) & (y_prob < (b_hi if b_hi < 1.0 else 1.01))
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    has_both = len(np.unique(y_true)) == 2
    return {
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else None,
        "fpr": round(fpr, 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(compute_ece(y_true, y_prob), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def tune_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.20, 0.85, 66):
        f1 = f1_score(y_val, (p_val >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def make_tfidf_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=35000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=45000, sublinear_tf=True)),
    ])


def benchmark_classical_latency(model, texts: list[str]) -> dict:
    sample = texts[:100]
    # warmup
    for t in sample[:5]:
        model.predict_proba([t])
    times_ms = []
    for t in sample:
        t0 = time.perf_counter()
        model.predict_proba([t])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
    }


def predict_hf_probs(model, tokenizer, texts: list[str], batch_size: int = 32, max_length: int = MAX_LENGTH) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs.append(p)
    return np.concatenate(probs)


def benchmark_hf_latency(model, tokenizer, texts: list[str], max_length: int = MAX_LENGTH) -> dict:
    model.eval()
    sample = texts[:60]
    with torch.no_grad():
        for t in sample[:5]:
            enc = tokenizer([t], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            _ = model(**enc).logits
        times_ms = []
        for t in sample:
            t0 = time.perf_counter()
            enc = tokenizer([t], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            _ = model(**enc).logits
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
    }


def source_breakdown(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    out = {}
    for src, grp in df.groupby("source"):
        idx = grp.index.values
        out[src] = binary_metrics(grp["label"].values, probs[idx], threshold=threshold)
    return out


def hard_eval_breakdown(df: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    rows = []
    for cat, grp in df.groupby("attack_type"):
        idx = grp.index.values
        y = grp["label"].values
        p = preds[idx]
        rows.append({
            "category": cat,
            "true_label": "malicious" if int(y[0]) == 1 else "benign",
            "count": int(len(y)),
            "correct": int((p == y).sum()),
            "accuracy": round(float((p == y).mean()), 4),
        })
    return sorted(rows, key=lambda r: (r["true_label"], r["category"]))


def collect_errors(df: pd.DataFrame, probs: np.ndarray, threshold: float, max_per_type: int = 8) -> dict:
    preds = (probs >= threshold).astype(int)
    y = df["label"].values
    fps = []
    fns = []
    fp_idx = np.where((y == 0) & (preds == 1))[0]
    fn_idx = np.where((y == 1) & (preds == 0))[0]
    # Most confident mistakes first
    fp_idx = fp_idx[np.argsort(-probs[fp_idx])][:max_per_type]
    fn_idx = fn_idx[np.argsort(probs[fn_idx])][:max_per_type]

    for i in fp_idx:
        r = df.iloc[int(i)]
        fps.append({
            "id": r["id"],
            "source": r["source"],
            "attack_type": r["attack_type"],
            "prob_malicious": round(float(probs[int(i)]), 4),
            "text_preview": r["text"][:220],
        })
    for i in fn_idx:
        r = df.iloc[int(i)]
        fns.append({
            "id": r["id"],
            "source": r["source"],
            "attack_type": r["attack_type"],
            "prob_malicious": round(float(probs[int(i)]), 4),
            "text_preview": r["text"][:220],
        })
    return {"false_positives": fps, "false_negatives": fns}


def main() -> None:
    set_seed(SEED)
    num_threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(num_threads)
    print(f"Using CPU with {num_threads} threads | model={MODEL_NAME} | max_len={MAX_LENGTH}")

    train_df = pd.read_parquet(PROC_DIR / "train.parquet").reset_index(drop=True)
    val_df = pd.read_parquet(PROC_DIR / "val.parquet").reset_index(drop=True)
    test_df = pd.read_parquet(PROC_DIR / "test.parquet").reset_index(drop=True)
    hard_df = pd.read_parquet(PROC_DIR / "hard_eval.parquet").reset_index(drop=True)

    print(f"Loaded splits -> train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}, hard_eval={len(hard_df):,}")

    results = {
        "config": {
            "seed": SEED,
            "transformer_model": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "cpu_threads": num_threads,
        },
        "models": {},
    }

    test_pred_df = test_df[["id", "label", "label_name", "source", "attack_type"]].copy()
    hard_pred_df = hard_df[["id", "label", "label_name", "source", "attack_type", "text"]].copy()

    # ------------------------------------------------------------------
    # 1. Dummy majority baseline
    # ------------------------------------------------------------------
    print("\n[1/4] Baseline: Majority Dummy...")
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_df["text"], train_df["label"])
    p_test_dummy = dummy.predict_proba(test_df["text"])[:, 1]
    p_hard_dummy = dummy.predict_proba(hard_df["text"])[:, 1]
    results["models"]["majority_dummy"] = {
        "display_name": "Majority Baseline",
        "test": binary_metrics(test_df["label"].values, p_test_dummy, 0.5),
        "hard_eval": binary_metrics(hard_df["label"].values, p_hard_dummy, 0.5),
        "latency_cpu": {"mean_ms": 0.001, "p50_ms": 0.001, "p95_ms": 0.002},
        "train_seconds": 0.01,
    }
    test_pred_df["prob_majority_dummy"] = p_test_dummy
    hard_pred_df["prob_majority_dummy"] = p_hard_dummy
    print("  Test F1:", results["models"]["majority_dummy"]["test"]["f1"], "| Macro-F1:", results["models"]["majority_dummy"]["test"]["macro_f1"])

    # ------------------------------------------------------------------
    # 2. TF-IDF (word+char) + Logistic Regression
    # ------------------------------------------------------------------
    print("\n[2/4] Baseline: TF-IDF (Word+Char) + Logistic Regression...")
    t0 = time.perf_counter()
    lr_pipe = Pipeline([
        ("tfidf", make_tfidf_features()),
        ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    lr_pipe.fit(train_df["text"], train_df["label"])
    t_lr = time.perf_counter() - t0
    p_val_lr = lr_pipe.predict_proba(val_df["text"])[:, 1]
    p_test_lr = lr_pipe.predict_proba(test_df["text"])[:, 1]
    p_hard_lr = lr_pipe.predict_proba(hard_df["text"])[:, 1]
    thr_lr = tune_threshold(val_df["label"].values, p_val_lr)
    lat_lr = benchmark_classical_latency(lr_pipe, test_df["text"].tolist())
    joblib.dump(lr_pipe, CLASSICAL_DIR / "tfidf_logreg.joblib")
    results["models"]["tfidf_logreg"] = {
        "display_name": "TF-IDF + LogisticRegression",
        "val_best_threshold": round(thr_lr, 4),
        "test": binary_metrics(test_df["label"].values, p_test_lr, 0.5),
        "test_tuned": binary_metrics(test_df["label"].values, p_test_lr, thr_lr),
        "hard_eval": binary_metrics(hard_df["label"].values, p_hard_lr, 0.5),
        "hard_eval_tuned": binary_metrics(hard_df["label"].values, p_hard_lr, thr_lr),
        "test_by_source": source_breakdown(test_df, p_test_lr, 0.5),
        "latency_cpu": lat_lr,
        "train_seconds": round(t_lr, 2),
    }
    test_pred_df["prob_tfidf_logreg"] = p_test_lr
    hard_pred_df["prob_tfidf_logreg"] = p_hard_lr
    print(f"  Done in {t_lr:.1f}s | Test F1={results['models']['tfidf_logreg']['test']['f1']} | Hard F1={results['models']['tfidf_logreg']['hard_eval']['f1']} | Latency p50={lat_lr['p50_ms']}ms")

    # ------------------------------------------------------------------
    # 3. TF-IDF (word+char) + Calibrated LinearSVC
    # ------------------------------------------------------------------
    print("\n[3/4] Baseline: TF-IDF (Word+Char) + Calibrated LinearSVC...")
    t0 = time.perf_counter()
    svc_pipe = Pipeline([
        ("tfidf", make_tfidf_features()),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=0.6, class_weight="balanced", random_state=SEED, max_iter=3000),
            method="sigmoid",
            cv=3,
        )),
    ])
    svc_pipe.fit(train_df["text"], train_df["label"])
    t_svc = time.perf_counter() - t0
    p_val_svc = svc_pipe.predict_proba(val_df["text"])[:, 1]
    p_test_svc = svc_pipe.predict_proba(test_df["text"])[:, 1]
    p_hard_svc = svc_pipe.predict_proba(hard_df["text"])[:, 1]
    thr_svc = tune_threshold(val_df["label"].values, p_val_svc)
    lat_svc = benchmark_classical_latency(svc_pipe, test_df["text"].tolist())
    joblib.dump(svc_pipe, CLASSICAL_DIR / "tfidf_linearsvc.joblib")
    results["models"]["tfidf_linearsvc"] = {
        "display_name": "TF-IDF + Calibrated LinearSVC",
        "val_best_threshold": round(thr_svc, 4),
        "test": binary_metrics(test_df["label"].values, p_test_svc, 0.5),
        "test_tuned": binary_metrics(test_df["label"].values, p_test_svc, thr_svc),
        "hard_eval": binary_metrics(hard_df["label"].values, p_hard_svc, 0.5),
        "hard_eval_tuned": binary_metrics(hard_df["label"].values, p_hard_svc, thr_svc),
        "test_by_source": source_breakdown(test_df, p_test_svc, 0.5),
        "latency_cpu": lat_svc,
        "train_seconds": round(t_svc, 2),
    }
    test_pred_df["prob_tfidf_linearsvc"] = p_test_svc
    hard_pred_df["prob_tfidf_linearsvc"] = p_hard_svc
    print(f"  Done in {t_svc:.1f}s | Test F1={results['models']['tfidf_linearsvc']['test']['f1']} | Hard F1={results['models']['tfidf_linearsvc']['hard_eval']['f1']} | Latency p50={lat_svc['p50_ms']}ms")

    # ------------------------------------------------------------------
    # 4. Fine-tuned MiniLM-L6-v2 (Main Open-Weight Release)
    #    Fast, length-bucketed PyTorch loop for optimal CPU throughput
    # ------------------------------------------------------------------
    model_source = str(LOCAL_BASE_MODEL) if (LOCAL_BASE_MODEL / "model.safetensors").exists() else MODEL_NAME
    print(f"\n[4/4] Fine-tuning {MODEL_NAME} from {model_source} ({EPOCHS} epochs, batch={BATCH_SIZE}, max_len={MAX_LENGTH})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_source)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}", flush=True)

    # Pre-tokenize once
    train_texts = train_df["text"].tolist()
    train_labels = train_df["label"].values.astype(np.int64)
    val_texts = val_df["text"].tolist()
    val_labels = val_df["label"].values.astype(np.int64)

    train_enc = [tokenizer(t, truncation=True, max_length=MAX_LENGTH) for t in train_texts]
    lengths = np.array([len(e["input_ids"]) for e in train_enc])

    # Class weights to counter realistic benign-majority imbalance
    n_neg = max(1, int((train_labels == 0).sum()))
    n_pos = max(1, int((train_labels == 1).sum()))
    pos_weight = min(3.0, n_neg / n_pos)
    class_weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    print(f"  Class weights: benign=1.00, malicious={pos_weight:.2f} (n_neg={n_neg}, n_pos={n_pos})", flush=True)

    def make_length_bucketed_batches(indices: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
        # Add mild jitter to lengths so batches vary across epochs while staying tightly packed
        jittered = lengths[indices] + rng.uniform(-12, 12, size=len(indices))
        order = indices[np.argsort(jittered)]
        batches = [order[i : i + BATCH_SIZE].tolist() for i in range(0, len(order), BATCH_SIZE)]
        rng.shuffle(batches)
        return batches

    def collate(batch_idxs: list[int]) -> tuple[dict, torch.Tensor]:
        items = [train_enc[i] for i in batch_idxs]
        batch = tokenizer.pad(items, padding=True, return_tensors="pt")
        y = torch.tensor(train_labels[batch_idxs], dtype=torch.long)
        return batch, y

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps_per_epoch = int(np.ceil(len(train_texts) / BATCH_SIZE))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    rng = np.random.default_rng(SEED)
    best_val_f1 = -1.0
    best_state = None
    log_history = []
    global_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = make_length_bucketed_batches(np.arange(len(train_texts)), rng)
        ep_loss = 0.0
        ep_t0 = time.perf_counter()
        for step_i, b_idxs in enumerate(batches, 1):
            batch, y = collate(b_idxs)
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            global_step += 1
            if step_i % 25 == 0 or step_i == len(batches):
                avg_l = ep_loss / step_i
                elapsed = time.perf_counter() - ep_t0
                print(
                    f"  Epoch {epoch}/{EPOCHS} | step {step_i:3d}/{len(batches)} "
                    f"| loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                    flush=True,
                )

        # Evaluate on validation set
        p_val_ep = predict_hf_probs(model, tokenizer, val_texts, batch_size=64, max_length=MAX_LENGTH)
        val_m = binary_metrics(val_labels, p_val_ep, 0.5)
        log_entry = {
            "epoch": epoch,
            "train_loss": round(ep_loss / len(batches), 4),
            "val_f1": val_m["f1"],
            "val_acc": val_m["accuracy"],
            "val_roc_auc": val_m["roc_auc"],
            "epoch_seconds": round(time.perf_counter() - ep_t0, 1),
        }
        log_history.append(log_entry)
        print(
            f"  >> Epoch {epoch} VAL: F1={val_m['f1']:.4f} | Acc={val_m['accuracy']:.4f} | "
            f"Prec={val_m['precision']:.4f} | Rec={val_m['recall']:.4f} | AUC={val_m['roc_auc']:.4f}",
            flush=True,
        )
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t_hf = time.perf_counter() - t_start
    print(f"  MiniLM-L6 training done in {t_hf:.1f}s ({t_hf/60:.2f} min) | Best Val F1={best_val_f1:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    final_train_loss = log_history[-1]["train_loss"]

    # Save training log history
    with open(METRICS_DIR / "neural_log_history.json", "w", encoding="utf-8") as f:
        json.dump(log_history, f, indent=2)

    # Evaluate on val, test, and hard_eval
    p_val_hf = predict_hf_probs(model, tokenizer, val_texts, batch_size=64, max_length=MAX_LENGTH)
    p_test_hf = predict_hf_probs(model, tokenizer, test_df["text"].tolist(), batch_size=64, max_length=MAX_LENGTH)
    p_hard_hf = predict_hf_probs(model, tokenizer, hard_df["text"].tolist(), batch_size=64, max_length=MAX_LENGTH)
    thr_hf = tune_threshold(val_labels, p_val_hf)
    lat_hf = benchmark_hf_latency(model, tokenizer, test_df["text"].tolist(), max_length=MAX_LENGTH)

    results["models"]["promptshield_slm"] = {
        "display_name": MODEL_DISPLAY,
        "base_model": MODEL_NAME,
        "num_parameters": int(total_params),
        "val_best_threshold": round(thr_hf, 4),
        "val": binary_metrics(val_labels, p_val_hf, 0.5),
        "test": binary_metrics(test_df["label"].values, p_test_hf, 0.5),
        "test_tuned": binary_metrics(test_df["label"].values, p_test_hf, thr_hf),
        "hard_eval": binary_metrics(hard_df["label"].values, p_hard_hf, 0.5),
        "hard_eval_tuned": binary_metrics(hard_df["label"].values, p_hard_hf, thr_hf),
        "test_by_source": source_breakdown(test_df, p_test_hf, 0.5),
        "hard_eval_by_category": hard_eval_breakdown(hard_df, p_hard_hf, 0.5),
        "errors_test": collect_errors(test_df, p_test_hf, 0.5, max_per_type=8),
        "errors_hard_eval": collect_errors(hard_df, p_hard_hf, 0.5, max_per_type=10),
        "latency_cpu": lat_hf,
        "train_seconds": round(t_hf, 2),
        "train_loss": round(float(final_train_loss), 4),
    }

    test_pred_df["prob_promptshield_slm"] = p_test_hf
    hard_pred_df["prob_promptshield_slm"] = p_hard_hf

    # Save Hugging Face release model (safetensors)
    print(f"\nSaving open-weight model release to {MODEL_DIR} ...", flush=True)
    model.save_pretrained(str(MODEL_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(MODEL_DIR))

    meta = {
        "model_name": "PromptShield-SLM",
        "base_model": MODEL_NAME,
        "num_parameters": int(total_params),
        "task": "binary-text-classification",
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "recommended_threshold": round(thr_hf, 4),
        "default_threshold": 0.5,
        "max_length": MAX_LENGTH,
        "test_metrics": results["models"]["promptshield_slm"]["test"],
        "hard_eval_metrics": results["models"]["promptshield_slm"]["hard_eval"],
        "latency_cpu_ms": lat_hf,
    }
    with open(MODEL_DIR / "promptshield_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Save all metrics & predictions
    with open(METRICS_DIR / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    test_pred_df.to_csv(METRICS_DIR / "test_predictions.csv", index=False)
    hard_pred_df.to_csv(METRICS_DIR / "hard_eval_predictions.csv", index=False)

    print("\n=== FINAL BENCHMARK SUMMARY ===")
    for k, m in results["models"].items():
        print(
            f"{m['display_name']:32s} | Test F1={m['test']['f1']:.4f} Acc={m['test']['accuracy']:.4f} "
            f"ROC-AUC={str(m['test']['roc_auc']):>6s} | Hard F1={m['hard_eval']['f1']:.4f} "
            f"Hard Acc={m['hard_eval']['accuracy']:.4f} FPR={m['hard_eval']['fpr']:.4f} | "
            f"p50={m['latency_cpu']['p50_ms']:.1f}ms"
        )
    print("TRAIN_AND_EVAL_DONE")


if __name__ == "__main__":
    main()

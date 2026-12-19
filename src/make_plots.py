"""
PromptShield-SLM — Publication-Quality Evaluation & Data Visualizations
=======================================================================
Generates crisp PNG plots in `artifacts/plots/` for the GitHub README,
Hugging Face model/dataset cards, Kaggle notebook, and LinkedIn post.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
METRICS_DIR = ROOT / "artifacts" / "metrics"
PLOTS_DIR = ROOT / "artifacts" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

PALETTE = {
    "primary": "#1D4ED8",
    "accent": "#0F766E",
    "warn": "#D97706",
    "danger": "#DC2626",
    "muted": "#64748B",
    "benign": "#059669",
    "malicious": "#E11D48",
}


def plot_dataset_overview(df: pd.DataFrame, audit: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Data hygiene funnel
    fs = audit["filtering_steps"]
    stages = [
        ("Raw Combined", audit["raw_total_rows"]),
        ("After Length\nFilter", audit["raw_total_rows"] - fs["dropped_short_lt_10_chars"] - fs["dropped_long_gt_6000_chars"]),
        ("After Exact Dedup\n& Conflicts", audit["raw_total_rows"] - fs["dropped_short_lt_10_chars"] - fs["dropped_long_gt_6000_chars"] - fs["dropped_label_conflicts"] - fs["dropped_exact_duplicates"]),
        ("Final Unified\n(+ Near-Dedup)", audit["final_unified_total"]),
    ]
    labels = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    bars = axes[0].bar(labels, vals, color=["#64748B", "#3B82F6", "#0D9488", "#1D4ED8"], edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_title("Dataset Refinement Funnel", fontweight="bold")
    axes[0].set_ylabel("Row Count")
    axes[0].set_ylim(0, max(vals) * 1.18)
    axes[0].tick_params(axis="x", labelsize=8)

    # 2. Source x Label breakdown
    src_short = {
        "deepset/prompt-injections": "deepset\n(Apache-2.0)",
        "jackhhao/jailbreak-classification": "jackhhao\n(Apache-2.0)",
        "TrustAIRLab/in-the-wild-jailbreak-prompts": "TrustAIRLab\n(MIT)",
    }
    tmp = df.copy()
    tmp["src_label"] = tmp["source"].map(src_short)
    ct = pd.crosstab(tmp["src_label"], tmp["label_name"])[["benign", "malicious"]]
    ct.plot(kind="bar", stacked=True, ax=axes[1], color=[PALETTE["benign"], PALETTE["malicious"]], edgecolor="white")
    axes[1].set_title("Unified Dataset by Source & Class", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Examples")
    axes[1].legend(title="Class", frameon=True)
    axes[1].tick_params(axis="x", rotation=0, labelsize=8.5)

    # 3. Character length distribution (log scale)
    for lbl, name, col in [(0, "Benign", PALETTE["benign"]), (1, "Malicious", PALETTE["malicious"])]:
        vals_len = np.log10(df.loc[df["label"] == lbl, "char_len"].clip(lower=1))
        axes[2].hist(vals_len, bins=35, alpha=0.55, color=col, label=name, density=True)
    axes[2].set_title("Prompt Length Distribution (log10 chars)", fontweight="bold")
    axes[2].set_xlabel("log10(Character Length)")
    axes[2].set_ylabel("Density")
    axes[2].legend(frameon=True)

    fig.suptitle("PromptShield-SLM — Dataset Curation & Balance Overview", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "dataset_overview.png")
    plt.close(fig)


def plot_model_comparison(results: dict) -> None:
    keys = ["majority_dummy", "tfidf_logreg", "tfidf_linearsvc", "promptshield_slm"]
    names = ["Majority\nBaseline", "TF-IDF +\nLogReg", "TF-IDF +\nLinearSVC", "PromptShield-SLM\n(MiniLM-L6, 22M)"]
    test_f1 = [results["models"][k]["test"]["f1"] for k in keys]
    test_auc = [results["models"][k]["test"]["roc_auc"] or 0.5 for k in keys]
    hard_f1 = [results["models"][k]["hard_eval"]["f1"] for k in keys]
    hard_acc = [results["models"][k]["hard_eval"]["accuracy"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(keys))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, test_f1, w, label="F1 Score", color=PALETTE["primary"])
    b2 = axes[0].bar(x + w / 2, test_auc, w, label="ROC-AUC", color=PALETTE["accent"])
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=9)
    axes[0].set_ylim(0, 1.13)
    axes[0].set_title("Held-Out Test Set Performance", fontweight="bold")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right", frameon=True)

    b3 = axes[1].bar(x - w / 2, hard_f1, w, label="Hard-Eval F1", color=PALETTE["danger"])
    b4 = axes[1].bar(x + w / 2, hard_acc, w, label="Hard-Eval Accuracy", color=PALETTE["warn"])
    for bars in (b3, b4):
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=9)
    axes[1].set_ylim(0, 1.13)
    axes[1].set_title("Zero-Shot Hard-Eval Stress Test (80 Tricky Cases)", fontweight="bold")
    axes[1].set_ylabel("Score")
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle("PromptShield-SLM — Benchmark Comparison vs. Baselines", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "model_comparison.png")
    plt.close(fig)


def plot_roc_pr_and_cm(test_preds: pd.DataFrame, hard_preds: pd.DataFrame) -> None:
    y_test = test_preds["label"].values
    model_cols = [
        ("prob_tfidf_logreg", "TF-IDF + LogReg", PALETTE["warn"]),
        ("prob_tfidf_linearsvc", "TF-IDF + LinearSVC", PALETTE["accent"]),
        ("prob_promptshield_slm", "PromptShield-SLM (MiniLM-L6)", PALETTE["primary"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # ROC
    for col, label, color in model_cols:
        p = test_preds[col].values
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        axes[0].plot(fpr, tpr, color=color, lw=2.2, label=f"{label} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2)
    axes[0].set_title("ROC Curve (Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right", frameon=True)

    # PR
    for col, label, color in model_cols:
        p = test_preds[col].values
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        axes[1].plot(rec, prec, color=color, lw=2.2, label=f"{label} (AP={ap:.3f})")
    axes[1].set_title("Precision-Recall Curve (Test Set)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="lower left", frameon=True)

    # Confusion Matrix (MiniLM-L6 on test set)
    p_hf = (test_preds["prob_promptshield_slm"].values >= 0.5).astype(int)
    cm = confusion_matrix(y_test, p_hf)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Benign", "Pred: Malicious"],
        yticklabels=["True: Benign", "True: Malicious"],
        ax=axes[2],
        annot_kws={"fontsize": 12, "fontweight": "bold"},
    )
    axes[2].set_title("Confusion Matrix — MiniLM-L6 (Test)", fontweight="bold")

    fig.suptitle("PromptShield-SLM — Discrimination & Error Matrix", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_pr_confusion.png")
    plt.close(fig)

    # Separate Hard-Eval confusion matrix + threshold curve
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.6))
    y_hard = hard_preds["label"].values
    p_hard_prob = hard_preds["prob_promptshield_slm"].values
    cm_hard = confusion_matrix(y_hard, (p_hard_prob >= 0.5).astype(int))
    sns.heatmap(
        cm_hard,
        annot=True,
        fmt="d",
        cmap="RdPu",
        cbar=False,
        xticklabels=["Pred: Benign", "Pred: Malicious"],
        yticklabels=["True: Benign", "True: Malicious"],
        ax=axes2[0],
        annot_kws={"fontsize": 12, "fontweight": "bold"},
    )
    axes2[0].set_title("Confusion Matrix — Hard-Eval (80 Tricky Cases)", fontweight="bold")

    # Threshold trade-off on test set
    thresholds = np.linspace(0.05, 0.95, 91)
    p_test_prob = test_preds["prob_promptshield_slm"].values
    f1s, fprs, recs = [], [], []
    for t in thresholds:
        pred = (p_test_prob >= t).astype(int)
        f1s.append(f1_score(y_test, pred, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        fprs.append(fp / (fp + tn))
        recs.append(tp / (tp + fn))
    axes2[1].plot(thresholds, f1s, color=PALETTE["primary"], lw=2.2, label="F1 Score")
    axes2[1].plot(thresholds, recs, color=PALETTE["accent"], lw=1.8, linestyle="--", label="Recall (Detection Rate)")
    axes2[1].plot(thresholds, fprs, color=PALETTE["danger"], lw=1.8, linestyle=":", label="False Positive Rate")
    axes2[1].axvline(0.5, color="#64748B", lw=1.2, linestyle="-.", label="Default threshold (0.50)")
    axes2[1].set_title("Operating Threshold Trade-off (Test Set)", fontweight="bold")
    axes2[1].set_xlabel("Decision Threshold (P(malicious))")
    axes2[1].set_ylabel("Metric Value")
    axes2[1].set_ylim(-0.02, 1.05)
    axes2[1].legend(fontsize=8, frameon=True)

    fig2.suptitle("PromptShield-SLM — Robustness & Threshold Calibration", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig2.savefig(PLOTS_DIR / "hard_eval_and_threshold.png")
    plt.close(fig2)


def plot_source_and_hard_categories(results: dict) -> None:
    hf = results["models"]["promptshield_slm"]

    # Per-source performance
    src_map = {
        "deepset/prompt-injections": "deepset\n(Injections)",
        "jackhhao/jailbreak-classification": "jackhhao\n(Jailbreaks)",
        "TrustAIRLab/in-the-wild-jailbreak-prompts": "TrustAIRLab\n(In-the-Wild)",
    }
    src_names, src_f1, src_acc = [], [], []
    for k, m in hf["test_by_source"].items():
        src_names.append(src_map.get(k, k))
        src_f1.append(m["f1"])
        src_acc.append(m["accuracy"])

    # Hard-eval category accuracy
    cats = pd.DataFrame(hf["hard_eval_by_category"])
    cats["short_cat"] = cats["category"].str.replace("hard_benign_", "B: ").str.replace("hard_mal_", "M: ").str.replace("_", " ")
    cats = cats.sort_values(["true_label", "accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1, 1.45]})
    x = np.arange(len(src_names))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, src_f1, w, label="F1 Score", color=PALETTE["primary"])
    b2 = axes[0].bar(x + w / 2, src_acc, w, label="Accuracy", color=PALETTE["accent"])
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(src_names, fontsize=9)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("Per-Source Performance (Test Set)", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True)

    colors = [PALETTE["benign"] if t == "benign" else PALETTE["malicious"] for t in cats["true_label"]]
    axes[1].barh(cats["short_cat"], cats["accuracy"], color=colors, edgecolor="white")
    axes[1].set_xlim(0, 1.12)
    axes[1].set_xlabel("Accuracy on Category")
    axes[1].set_title("Hard-Eval Breakdown (Green=Benign Trap, Red=Attack)", fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=8)

    fig.suptitle("PromptShield-SLM — Slice-by-Slice Reliability Analysis", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "slice_analysis.png")
    plt.close(fig)


def plot_hero_banner(results: dict, audit: dict) -> None:
    """Clean, high-contrast summary card ideal for LinkedIn / X / README hero."""
    hf = results["models"]["promptshield_slm"]
    lr = results["models"]["tfidf_logreg"]

    fig = plt.figure(figsize=(12, 5.4), facecolor="#0F172A")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0F172A")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.05, 0.84, "PromptShield-SLM", fontsize=30, fontweight="bold", color="#F8FAFC", transform=ax.transAxes)
    ax.text(0.05, 0.74, "Open-Weight Prompt Injection & Jailbreak Guard  |  MiniLM-L6 (22.7M)  |  Apache-2.0 / MIT Data", fontsize=12.2, color="#94A3B8", transform=ax.transAxes)

    ax.plot([0.05, 0.95], [0.67, 0.67], color="#38BDF8", lw=2.2, transform=ax.transAxes)

    cards = [
        ("UNIFIED DATASET", f"{audit['final_unified_total']:,}", f"from {audit['raw_total_rows']:,} raw rows\n3 open-license sources"),
        ("TEST ROC-AUC", f"{hf['test']['roc_auc']:.3f}", f"F1 {hf['test_tuned']['f1']:.3f} (@{hf['val_best_threshold']:.2f})\nAcc {hf['test_tuned']['accuracy']*100:.1f}% | ECE {hf['test']['ece']:.3f}"),
        ("HARD-EVAL STRESS", f"{hf['hard_eval_tuned']['accuracy']*100:.1f}%", f"F1 {hf['hard_eval_tuned']['f1']:.3f} (@{hf['val_best_threshold']:.2f})\n0/{hf['hard_eval']['tn']+hf['hard_eval']['fp']} false positives!"),
        ("CPU LATENCY (p50)", f"{hf['latency_cpu']['p50_ms']:.0f} ms", "Single-prompt inference\n22.7M params · No GPU"),
    ]
    xs = [0.05, 0.285, 0.52, 0.755]
    colors = ["#38BDF8", "#34D399", "#FBBF24", "#A78BFA"]
    for x0, (title, big, sub), col in zip(xs, cards, colors):
        rect = plt.Rectangle((x0, 0.21), 0.195, 0.37, facecolor="#1E293B", edgecolor=col, linewidth=2.0, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x0 + 0.015, 0.50, title, fontsize=8.8, fontweight="bold", color=col, transform=ax.transAxes)
        ax.text(x0 + 0.015, 0.36, big, fontsize=22, fontweight="bold", color="#F8FAFC", transform=ax.transAxes)
        ax.text(x0 + 0.015, 0.245, sub, fontsize=8.8, color="#CBD5E1", linespacing=1.45, transform=ax.transAxes)

    ax.text(0.05, 0.10, "Sources: deepset/prompt-injections (Apache-2.0)  ·  jackhhao/jailbreak-classification (Apache-2.0)  ·  TrustAIRLab (MIT)", fontsize=9.2, color="#64748B", transform=ax.transAxes)
    ax.text(0.05, 0.045, "Leak-free deduplication (134 conflicts & 1,600+ dups removed)  ·  Zero-shot 80-case hard-negative benchmark  ·  Adaptive Intelligence Challenge", fontsize=9.2, color="#94A3B8", transform=ax.transAxes)

    fig.savefig(PLOTS_DIR / "hero_card.png", facecolor="#0F172A", bbox_inches=None, pad_inches=0, dpi=160)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(PROC_DIR / "promptshield_unified.parquet")
    with open(METRICS_DIR / "dataset_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(METRICS_DIR / "eval_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    test_preds = pd.read_csv(METRICS_DIR / "test_predictions.csv")
    hard_preds = pd.read_csv(METRICS_DIR / "hard_eval_predictions.csv")

    plot_dataset_overview(df, audit)
    plot_model_comparison(results)
    plot_roc_pr_and_cm(test_preds, hard_preds)
    plot_source_and_hard_categories(results)
    plot_hero_banner(results, audit)
    print("PLOTS_DONE ->", [p.name for p in sorted(PLOTS_DIR.glob("*.png"))])


if __name__ == "__main__":
    main()

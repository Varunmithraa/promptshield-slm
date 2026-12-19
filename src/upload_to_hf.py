"""
PromptShield-SLM — One-Command Hugging Face Hub Publisher
=======================================================
Uploads BOTH:
  1. Model repo:   <hf_username>/promptshield-slm-distilbert  (open weights + card + plots)
  2. Dataset repo: <hf_username>/promptshield-unified         (CSV/Parquet/JSONL + card + plots)

Usage:
  1. Login once:  .venv\\Scripts\\hf.exe auth login
     (or set HF_TOKEN env var)
  2. Run:         .venv\\Scripts\\python.exe src\\upload_to_hf.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default=None, help="HF username or org (auto-detected if omitted)")
    parser.add_argument("--model-repo", default="promptshield-slm-minilm")
    parser.add_argument("--dataset-repo", default="promptshield-unified")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    me = api.whoami()
    ns = args.namespace or me["name"]

    model_repo_id = f"{ns}/{args.model_repo}"
    dataset_repo_id = f"{ns}/{args.dataset_repo}"

    print(f"[1/2] Publishing MODEL repo -> https://huggingface.co/{model_repo_id}")
    api.create_repo(repo_id=model_repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT / "model_release"),
        repo_id=model_repo_id,
        repo_type="model",
        commit_message="Release PromptShield-SLM (MiniLM-L6, 22.7M) open weights, metrics, and model card",
    )

    print(f"[2/2] Publishing DATASET repo -> https://huggingface.co/{dataset_repo_id}")
    api.create_repo(repo_id=dataset_repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT / "dataset_release"),
        repo_id=dataset_repo_id,
        repo_type="dataset",
        commit_message="Release PromptShield-Unified deduplicated dataset, hard_eval suite, and dataset card",
    )

    print("\n=== HUGGING FACE PUBLISH COMPLETE ===")
    print(f"Model URL:   https://huggingface.co/{model_repo_id}")
    print(f"Dataset URL: https://huggingface.co/{dataset_repo_id}")


if __name__ == "__main__":
    main()

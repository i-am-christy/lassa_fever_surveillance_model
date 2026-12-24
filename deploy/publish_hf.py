#!/usr/bin/env python3
"""Upload the API's model (models/onnx/, from export_onnx.py) to a private Hugging Face repo.

The API downloads it from there at start (HF_MODEL_REPO, HF_TOKEN), so the model does
not need to be in git or in the server image.

Needs a Hugging Face login with a write token:  huggingface-cli login
Usage (from the repo root):
    python deploy/publish_hf.py                          # -> <user>/lassa-ner-afroxlmr-onnx
    python deploy/publish_hf.py --repo another-name
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "onnx"
FILES = ["model.onnx", "model.onnx.data", "tokenizer.json", "labels.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lassa-ner-afroxlmr-onnx")
    ap.add_argument("--public", action="store_true", help="make the model repo public (default: private)")
    args = ap.parse_args()

    missing = [f for f in FILES if not (MODEL / f).exists()]
    assert not missing, f"missing in {MODEL}: {missing}; run src/training/export_onnx.py"
    api = HfApi()
    repo = f"{api.whoami()['name']}/{args.repo}"
    api.create_repo(repo, repo_type="model", private=not args.public, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=MODEL, allow_patterns=FILES,
                      commit_message="AfroXLMR-base relevance + NER model, shrunk for CPU (fp16, ONNX)")
    print(f"uploaded to https://huggingface.co/{repo}")
    print(f"set HF_MODEL_REPO={repo} and HF_TOKEN (a token that can read it) on the server")


if __name__ == "__main__":
    main()

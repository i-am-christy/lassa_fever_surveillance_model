#!/usr/bin/env python3
"""Publish the model and the API to Hugging Face.

1. Uploads models/transformer/model/ to a private model repo (<user>/lassa-ner-afroxlmr).
2. Uploads deploy/ to a Docker Space (<user>/lassa-fever-api), which builds the image
   and downloads the model from the model repo when it starts.
3. Sets the Space's HF_MODEL_REPO variable and HF_TOKEN secret, so it can read the
   private model repo.

Needs a Hugging Face login with a write token:  huggingface-cli login
Usage (from the repo root):
    python deploy/publish_hf.py                     # model + Space
    python deploy/publish_hf.py --skip-model        # code changes only
    python deploy/publish_hf.py --space-token hf_x  # read-only token for the Space instead of yours
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "transformer" / "model"
DEPLOY = ROOT / "deploy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-repo", default="lassa-ner-afroxlmr")
    ap.add_argument("--space", default="lassa-fever-api")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--space-token", help="token the Space uses to read the model (default: your login)")
    args = ap.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    model_repo, space = f"{user}/{args.model_repo}", f"{user}/{args.space}"

    if not args.skip_model:
        assert (MODEL / "weights_fp16.pt").exists(), f"no model in {MODEL}"
        api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=model_repo, folder_path=MODEL, repo_type="model",
                          allow_patterns=["*.json", "weights_fp16.pt"],
                          commit_message="AfroXLMR-base relevance + NER model")
        print("model:", f"https://huggingface.co/{model_repo}")

    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space, "HF_MODEL_REPO", model_repo)
    api.add_space_secret(space, "HF_TOKEN", args.space_token or get_token())
    api.upload_folder(repo_id=space, folder_path=DEPLOY, repo_type="space",
                      allow_patterns=["Dockerfile", "requirements.txt", "app.py", "lassa_infer/*.py"],
                      commit_message="Deploy the API")
    api.upload_file(path_or_fileobj=DEPLOY / "SPACE_README.md", path_in_repo="README.md",
                    repo_id=space, repo_type="space")
    sub = space.replace("/", "-").lower()
    print("space:", f"https://huggingface.co/spaces/{space}")
    print("API:  ", f"https://{sub}.hf.space  (builds for a few minutes first)")


if __name__ == "__main__":
    main()

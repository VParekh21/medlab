"""Deploy (or update) this app as a Hugging Face Space running Docker.

    hf auth login                      # once, with a *write* token from huggingface.co/settings/tokens
    python scripts/hf_space.py         # creates <your-username>/<SPACE> and uploads code + small model files
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
SPACE = "medlab"
CARD = """---
title: MedLab
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Five health + AI projects: pill ID, CDC fall-risk test, more
---

"""
EXTRA = ["data/pills/library.csv", "data/pills/gallery/*.jpg", "data/pills/test/*.jpg", "data/pills/index_*.npy", "data/pills/results*.json", "data/cry/model.pt", "data/cry/ast_clf.joblib", "data/cry/results.json", "data/surgery/demo_*", "data/tug/pose_landmarker_full.task", "data/tug/cdc_tug_test.mp4"]  # untracked files the app needs at runtime (trained models, small datasets)


def files() -> list[str]:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    extra = sorted({str(p.relative_to(ROOT)) for pat in EXTRA for p in ROOT.glob(pat) if p.is_file()})
    return [f for f in tracked if f != "README.md"] + extra


def main() -> None:
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/{SPACE}"
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    fs = files()
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in fs]
    readme = CARD + (ROOT / "README.md").read_text() + f"\n\nSource code: https://github.com/VParekh21/{SPACE}\n"
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode()))
    api.create_commit(repo, repo_type="space", operations=ops, commit_message="Deploy from GitHub main")
    print(f"Uploaded {len(ops)} files -> https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()

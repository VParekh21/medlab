"""Paths and settings. Everything configurable lives in .env (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA = Path(os.getenv("MEDLAB_DATA_DIR", ROOT / "data"))
CACHE = DATA / "cache"
DATA.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# Running on Streamlit Community Cloud (repo mounted under /mount/src), or MEDLAB_CLOUD=1 to test the same limits locally.
CLOUD = str(ROOT).startswith("/mount/src") or env("MEDLAB_CLOUD") == "1"



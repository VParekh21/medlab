"""A tiny disk cache so repeated runs don't re-hit SEC / BLS / Yahoo."""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any, Callable

from .config import CACHE


def _path(ns: str, key: str, ext: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()[:20]
    d = CACHE / ns
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.{ext}"


def cached_json(ns: str, key: str, ttl: float, fn: Callable[[], Any]) -> Any:
    p = _path(ns, key, "json")
    if p.exists() and time.time() - p.stat().st_mtime < ttl:
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    val = fn()
    p.write_text(json.dumps(val))
    return val


def cached_obj(ns: str, key: str, ttl: float, fn: Callable[[], Any]) -> Any:
    p = _path(ns, key, "pkl")
    if p.exists() and time.time() - p.stat().st_mtime < ttl:
        try:
            return pickle.loads(p.read_bytes())
        except Exception:
            pass
    val = fn()
    p.write_bytes(pickle.dumps(val))
    return val


def cached_bytes(ns: str, key: str, ttl: float, fn: Callable[[], bytes]) -> bytes:
    p = _path(ns, key, "bin")
    if p.exists() and time.time() - p.stat().st_mtime < ttl:
        return p.read_bytes()
    val = fn()
    p.write_bytes(val)
    return val


DAY = 86400.0

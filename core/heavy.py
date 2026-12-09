"""Keep at most one large AI model in memory at a time.

The free Streamlit Community Cloud tier gives an app about 1 GB of memory, and with every model loaded at once this app
needs more. A loader decorated with @one_at_a_time drops whichever large model was loaded before it; switching pages
costs a few seconds of reloading from disk instead of a crash.
"""
from __future__ import annotations

import ctypes
import functools
import gc
import sys
import threading

_lock = threading.RLock()
_slot: dict = {}


def _give_back() -> None:
    """Python frees the old model, but glibc keeps the pages; malloc_trim hands them back to the OS (Linux only)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def one_at_a_time(fn):
    @functools.wraps(fn)
    def wrapper(*args):
        key = (fn.__module__, fn.__qualname__, args)
        with _lock:
            if key not in _slot:
                _slot.clear()
                _give_back()
                _slot[key] = fn(*args)
            return _slot[key]

    return wrapper

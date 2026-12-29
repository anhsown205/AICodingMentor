"""Cached .env loader with mtime invalidation and live os.environ precedence."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from dotenv import dotenv_values

_CACHE_LOCK = threading.Lock()
_DOTENV_CACHE: dict[Path, tuple[int | None, dict[str, str | None]]] = {}


def load_env_config(env_file: Path) -> dict[str, str | None]:
    """Read .env values from mtime-based cache and overlay current os.environ."""
    resolved = env_file.resolve()
    try:
        mtime_ns: int | None = resolved.stat().st_mtime_ns
    except OSError:
        mtime_ns = None

    with _CACHE_LOCK:
        cached = _DOTENV_CACHE.get(resolved)
        if cached is not None and cached[0] == mtime_ns:
            base = cached[1]
        else:
            base = dict(dotenv_values(resolved, interpolate=False)) if mtime_ns is not None else {}
            _DOTENV_CACHE[resolved] = (mtime_ns, base)

    return {**base, **os.environ}


def clear_env_cache() -> None:
    with _CACHE_LOCK:
        _DOTENV_CACHE.clear()

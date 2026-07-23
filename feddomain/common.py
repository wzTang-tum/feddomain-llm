"""Small cross-cutting utilities shared by client, server, data and privacy modules."""

from __future__ import annotations

import random

import numpy as np


def set_all_seeds(seed: int) -> None:
    """Seed python/numpy/torch RNGs. Kept separate from torch import so this
    module stays importable in processes that never touch torch (e.g. the
    pure data-partitioning unit tests)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def rng_for(seed: int, purpose: str) -> np.random.Generator:
    """Independent, deterministic RNG stream per purpose (mirrors the seed
    isolation used in the lora-privacy-audit project: data partitioning and
    canary generation must not perturb each other's draws)."""
    # A stable string -> int hash (Python's hash() is salted per-process).
    h = 0
    for ch in purpose:
        h = (h * 131 + ord(ch)) % (2**32)
    return np.random.default_rng((seed + h) % (2**32))

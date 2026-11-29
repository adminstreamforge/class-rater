"""Meaning-based phrase spotting with a small local embedding model (no external API)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .types import Segment

EmbedFn = Callable[[list[str]], np.ndarray]


def _norm(m: np.ndarray) -> np.ndarray:
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)


class SemanticMatcher:
    def __init__(self, embed_fn: EmbedFn, prototypes: dict[str, list[str]],
                 threshold: float | dict[str, float] = 0.78):
        self._embed = embed_fn
        self._proto = {k: _norm(np.asarray(embed_fn(v), dtype=np.float32)) for k, v in prototypes.items()}
        self.threshold = threshold

    def match_indices(self, segments: list[Segment], kind: str, roles: tuple[str, ...] = ("teacher",),
                      t_from: float | None = None, t_to: float | None = None) -> set[int]:
        idx = [i for i, s in enumerate(segments) if s.role in roles and len(s.text.split()) >= 3
               and (t_from is None or s.start >= t_from) and (t_to is None or s.start <= t_to)]
        if not idx:
            return set()
        E = _norm(np.asarray(self._embed([segments[i].text for i in idx]), dtype=np.float32))
        sims = (E @ self._proto[kind].T).max(axis=1)
        cut = self.threshold[kind] if isinstance(self.threshold, dict) else self.threshold
        return {i for i, s in zip(idx, sims) if s >= cut}


def fastembed_fn(model: str = "BAAI/bge-small-en-v1.5") -> EmbedFn:
    from fastembed import TextEmbedding
    te = TextEmbedding(model)
    return lambda texts: np.asarray(list(te.embed(texts)), dtype=np.float32)

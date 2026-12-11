"""Semantic memory: embedding index with a pluggable embedder.

``NumpyVectorIndex`` is a working brute-force cosine index (fine for the
thousands-of-facts scale of this project; upgrade path sqlite-vec/pgvector
keeps the same interface). ``SentenceTransformerEmbedder`` needs the ``[ml]``
extra and loads bge-small-en-v1.5 locally on CPU — free, offline after first
download from HuggingFace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n_texts, dim) float32 matrix, rows L2-normalized."""
        ...


class NumpyVectorIndex:
    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._ids: list[str] = []
        self._vecs: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self._meta: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        return len(self._ids)

    def add(self, ids: Sequence[str], vectors: np.ndarray, metas: Sequence[dict] | None = None) -> None:
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self._dim:
            raise ValueError(f"expected (n, {self._dim}) vectors, got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.where(norms == 0, 1.0, norms)
        self._ids.extend(ids)
        self._vecs = np.vstack([self._vecs, vecs]) if len(ids) else self._vecs
        self._meta.extend(list(metas) if metas is not None else [{} for _ in ids])

    def search(self, query: np.ndarray, k: int = 5) -> list[tuple[str, float, dict[str, Any]]]:
        """Top-k cosine hits as (id, score, metadata)."""
        if self.size == 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = (self._vecs @ q.T).reshape(-1)
        order = np.argsort(-scores)[: max(0, k)]
        return [(self._ids[i], float(scores[i]), self._meta[i]) for i in order]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, ids=np.array(self._ids, dtype=object), vecs=self._vecs,
            meta=np.array([self._meta], dtype=object),
        )

    @classmethod
    def load(cls, path: Path | str) -> "NumpyVectorIndex":
        data = np.load(Path(path), allow_pickle=True)
        meta = list(data["meta"][0]) if "meta" in data else [{} for _ in data["ids"]]
        index = cls(dim=int(data["vecs"].shape[1]))
        index._ids = [str(i) for i in data["ids"]]
        index._vecs = data["vecs"].astype(np.float32)
        index._meta = meta
        return index


class SentenceTransformerEmbedder:
    """Local CPU embedder via sentence-transformers (lazy heavy import).

    Implementation note: keep the model resident per process; embed with
    normalize_embeddings=True so cosine == dot product.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "install the [ml] extra for semantic memory: pip install -e '.[ml]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension() or 384)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(list(texts), normalize_embeddings=True), dtype=np.float32
        )


class HashingEmbedder:
    """Deterministic tiny embedder for tests/CI (NOT for real retrieval)."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                out[row, abs(hash(token)) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)

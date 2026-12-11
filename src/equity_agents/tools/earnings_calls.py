"""Earnings-call excerpt retrieval.

Data note (verified 2026-12): Earnings-22 (Del Rio et al., 2022,
https://arxiv.org/abs/2203.15591; HF mirror
https://huggingface.co/datasets/distil-whisper/earnings22) ships earnings-call
audio with reference transcripts. The older text corpus host
``earningscall.info`` is now a parked domain and is intentionally NOT depended
on. Workflow: place per-ticker transcript text files under
``data/transcripts/<TICKER>.txt`` (converted once from the HF dataset); this
module chunks and retrieves over them. Chunking and retrieval below are fully
working; only the (optional) embedding model needs the [ml] extra.
"""

from __future__ import annotations

from pathlib import Path

from equity_agents.memory.semantic import Embedder, NumpyVectorIndex

DEFAULT_TRANSCRIPT_DIR = Path("data/transcripts")


def chunk_text(text: str, size_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Sliding-window chunks with overlap; deterministic, testable."""
    if size_chars <= 0 or overlap >= size_chars:
        raise ValueError("require size_chars > 0 and overlap < size_chars")
    if not text.strip():
        return []
    chunks: list[str] = []
    step = size_chars - overlap
    for start in range(0, len(text), step):
        piece = text[start : start + size_chars].strip()
        if piece:
            chunks.append(piece)
        if start + size_chars >= len(text):
            break
    return chunks


def load_transcript(
    ticker: str, directory: Path = DEFAULT_TRANSCRIPT_DIR
) -> str | None:
    path = Path(directory) / f"{ticker.strip().upper()}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else None


def retrieve(
    query: str, chunks: list[str], embedder: Embedder, k: int = 4
) -> list[tuple[str, float]]:
    """Cosine top-k retrieval of chunks against a query (works with any Embedder)."""
    if not chunks:
        return []
    index = NumpyVectorIndex(dim=embedder.dim)
    vectors = embedder.embed(chunks)
    index.add([str(i) for i in range(len(chunks))], vectors)
    hits = index.search(embedder.embed([query])[0], k=k)
    return [(chunks[int(i)], score) for i, score, _ in hits]

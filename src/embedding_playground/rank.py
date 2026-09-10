"""Rank documents by cosine similarity to a query."""

from __future__ import annotations

from dataclasses import dataclass

from embedding_playground.docs import DOC_BANK, Doc
from embedding_playground.embed import Embedder, cosine


@dataclass(frozen=True)
class Hit:
    doc: Doc
    score: float
    rank: int


def rank_docs(
    query: str,
    embedder: Embedder,
    docs: tuple[Doc, ...] = DOC_BANK,
    top_k: int | None = None,
) -> list[Hit]:
    qvec = embedder.embed(query)
    scored: list[tuple[Doc, float]] = []
    for doc in docs:
        scored.append((doc, cosine(qvec, embedder.embed(doc.text))))
    # Stable sort: higher score first; ties keep doc-bank order
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    if top_k is not None:
        scored = scored[:top_k]
    return [Hit(doc=d, score=s, rank=i + 1) for i, (d, s) in enumerate(scored)]

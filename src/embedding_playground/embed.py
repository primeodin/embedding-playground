"""Deterministic mock embedder + optional live OpenAI path."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

DIM = 64
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

# Tiny stop list — keep the signal on shop nouns/verbs.
_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "my",
        "you",
        "your",
        "into",
        "them",
        "after",
        "before",
        "until",
        "every",
        "not",
        "off",
        "out",
        "next",
    }
)


def _stem(tok: str) -> str:
    """Ultra-light singularize so brakes↔brake, tires↔tire, lines↔line."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es") and not tok.endswith("ss"):
        # brakes → brake, lines → line, clears → clear
        if tok.endswith("ses") or tok.endswith("zes") or tok.endswith("xes"):
            return tok[:-2]
        return tok[:-1] if not tok.endswith("ches") and not tok.endswith("shes") else tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if tok in _STOP or tok.isdigit():
            continue
        out.append(_stem(tok))
    return out


def _stable_bucket(token: str, dim: int = DIM) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % dim


def mock_embed(text: str, dim: int = DIM) -> list[float]:
    """Bag-of-words + char-bigram hashing into a fixed unit vector.

    Same text → same vector always. No network, no secrets.
    """
    vec = [0.0] * dim
    tokens = tokenize(text)
    for tok in tokens:
        vec[_stable_bucket(tok, dim)] += 1.0
        # char bigrams catch partial overlaps still left after stemming
        padded = f"^{tok}$"
        for i in range(len(padded) - 1):
            bg = padded[i : i + 2]
            vec[_stable_bucket(f"bg:{bg}", dim)] += 0.35
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dim mismatch: {len(a)} vs {len(b)}")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return max(-1.0, min(1.0, dot / (na * nb)))


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class MockEmbedder:
    def embed(self, text: str) -> list[float]:
        return mock_embed(text)


class OpenAIEmbedder:
    """Live OpenAI embeddings — only used when --live is passed."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Use --mock (default) or export a key for --live."
            )

    def embed(self, text: str) -> list[float]:
        import httpx

        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": text},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return list(data["data"][0]["embedding"])

"""CLI: python -m embedding_playground --mock [--json] [--query ...]"""

from __future__ import annotations

import argparse
import json
import sys

from embedding_playground.docs import DEFAULT_QUERY, DOC_BANK
from embedding_playground.embed import MockEmbedder, OpenAIEmbedder
from embedding_playground.rank import rank_docs


def _format_table(hits, query: str, mode: str) -> str:
    lines: list[str] = []
    lines.append(f"[{mode}] nearest neighbors — query: {query!r}")
    lines.append("")
    header = f"{'rank':<4} {'score':>7}  {'id':<10} text"
    lines.append(header)
    lines.append("-" * len(header) + "-" * 40)
    for hit in hits:
        lines.append(
            f"{hit.rank:<4} {hit.score:>7.4f}  {hit.doc.id:<10} {hit.doc.text}"
        )
    lines.append("-" * len(header) + "-" * 40)
    winner = hits[0]
    lines.append(
        f"[{mode}] Winner: {winner.doc.id} ({winner.score:.4f}) — {winner.doc.text}"
    )
    lines.append(
        "Shop note: similar words land near each other — spongy brakes → bleed the lines."
    )
    return "\n".join(lines)


def _format_json(hits, query: str, mode: str) -> str:
    payload = {
        "mode": mode,
        "query": query,
        "hits": [
            {
                "rank": h.rank,
                "score": round(h.score, 6),
                "id": h.doc.id,
                "text": h.doc.text,
            }
            for h in hits
        ],
        "winner": hits[0].doc.id if hits else None,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="embedding_playground",
        description="Day-6: rank shop docs by cosine similarity (mock by default).",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Use deterministic mock embeddings (default).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Call OpenAI embeddings API (needs OPENAI_API_KEY).",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    p.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help=f"Query text (default: {DEFAULT_QUERY!r}).",
    )
    p.add_argument("--top-k", type=int, default=None, help="Limit results to top K.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    use_live = bool(args.live)
    if use_live:
        embedder = OpenAIEmbedder()
        mode = "live"
    else:
        embedder = MockEmbedder()
        mode = "mock"

    hits = rank_docs(args.query, embedder, DOC_BANK, top_k=args.top_k)
    if args.json:
        print(_format_json(hits, args.query, mode))
    else:
        print(_format_table(hits, args.query, mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for embedding-playground — mock path only, no network."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from embedding_playground.docs import DEFAULT_QUERY, DOC_BANK, Doc
from embedding_playground.embed import DIM, MockEmbedder, cosine, mock_embed, tokenize
from embedding_playground.rank import rank_docs


def test_tokenize_stems_and_drops_stops():
    assert tokenize("Bleed the Brake Lines!") == ["bleed", "brake", "line"]


def test_mock_embed_deterministic():
    a = mock_embed("Check tire pressure cold")
    b = mock_embed("Check tire pressure cold")
    assert a == b
    assert len(a) == DIM


def test_mock_embed_brakes_match_brake():
    # stemming: brakes and brake should be close / identical tokens
    assert tokenize("brakes") == tokenize("brake")
    assert mock_embed("brakes") == mock_embed("brake")


def test_mock_embed_different_texts_differ():
    assert mock_embed("brakes") != mock_embed("furnace filter")


def test_mock_embed_unit_norm():
    v = mock_embed("Swap the furnace filter every ninety days.")
    norm = math.sqrt(sum(x * x for x in v))
    assert abs(norm - 1.0) < 1e-9


def test_cosine_identical_is_one():
    v = mock_embed("hello shop")
    assert abs(cosine(v, v) - 1.0) < 1e-9


def test_cosine_bounds():
    a = mock_embed("bleed brake lines fluid")
    b = mock_embed("furnace filter ninety days")
    s = cosine(a, b)
    assert -1.0 <= s <= 1.0


def test_cosine_dim_mismatch_raises():
    with pytest.raises(ValueError, match="dim mismatch"):
        cosine([1.0, 0.0], [1.0])


def test_cosine_orthogonal_near_zero():
    assert abs(cosine([1.0, 0.0], [0.0, 1.0])) < 1e-12


def test_rank_brakes_query_wins():
    hits = rank_docs(DEFAULT_QUERY, MockEmbedder())
    assert hits[0].doc.id == "brakes"
    assert hits[0].rank == 1
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("squeaky door hinge needs oil", "hinge"),
        ("windshield wipers leave streaks on the glass", "wipers"),
    ],
)
def test_rank_new_shop_docs(query, expected):
    hits = rank_docs(query, MockEmbedder())
    assert hits[0].doc.id == expected
    assert hits[0].score > hits[1].score


def test_rank_covers_full_bank():
    hits = rank_docs("anything", MockEmbedder())
    assert len(hits) == len(DOC_BANK)
    assert {h.doc.id for h in hits} == {d.id for d in DOC_BANK}


def test_rank_top_k():
    hits = rank_docs(DEFAULT_QUERY, MockEmbedder(), top_k=3)
    assert len(hits) == 3
    assert [h.rank for h in hits] == [1, 2, 3]


def test_rank_electrical_query():
    hits = rank_docs("breaker tripped after a short in the panel", MockEmbedder())
    assert hits[0].doc.id == "breaker"


def test_rank_drain_query():
    hits = rank_docs("clogged kitchen drain needs a snake", MockEmbedder())
    assert hits[0].doc.id == "drain"


def test_cli_mock_stdout(capsys):
    from embedding_playground.cli import main

    rc = main(["--mock"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[mock] nearest neighbors" in out
    assert "Winner: brakes" in out
    assert "Bleed the brake lines" in out


def test_cli_mock_json(capsys):
    from embedding_playground.cli import main

    rc = main(["--mock", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "mock"
    assert payload["winner"] == "brakes"
    assert payload["hits"][0]["id"] == "brakes"
    assert payload["query"] == DEFAULT_QUERY
    assert len(payload["hits"]) == len(DOC_BANK)


def test_cli_subprocess_mock():
    proc = subprocess.run(
        [sys.executable, "-m", "embedding_playground", "--mock"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Winner: brakes" in proc.stdout
    first = proc.stdout.strip().splitlines()[0]
    assert first.startswith("[mock] nearest neighbors")


def test_doc_bank_size():
    assert 8 <= len(DOC_BANK) <= 12
    ids = [d.id for d in DOC_BANK]
    assert len(ids) == len(set(ids))
    for d in DOC_BANK:
        assert isinstance(d, Doc)
        assert d.text.strip()

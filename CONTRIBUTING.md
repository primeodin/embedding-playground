# Contributing to embedding-playground

Welcome. This repo is a **day-6 teaching embedding playground** — mock vectors, cosine similarity, ranked shop docs. Keep that bar in mind.

## Map (fork → PR)

1. **Fork** this repo on GitHub, then clone your fork:
   ```bash
   git clone https://github.com/<you>/embedding-playground.git
   cd embedding-playground
   ```
2. **Install** in editable mode with test deps:
   ```bash
   pip install -e ".[dev]"
   ```
3. **Prove the wiring** before you change anything:
   ```bash
   pytest
   python -m embedding_playground --mock
   ```
   You want `18 passed` and a table where **brakes** wins (~0.7312). No API key needed.
4. **Branch** for one small change:
   ```bash
   git checkout -b my-first-pr
   ```
5. **Ship** a focused PR back to `primeodin/embedding-playground`:
   - one idea per PR
   - include or update a test when behavior changes
   - say what you ran (`pytest`, `python -m embedding_playground --mock`)

## Add a doc or ranking check

1. Add a `Doc` in `src/embedding_playground/docs.py` with a stable `id`.
2. Or add a ranking assertion in `tests/` for a query that should prefer that doc.
3. Keep `MockEmbedder` sacred — offline tests must keep working without secrets.
4. Update the README expected stdout if the default winner or scores change.

## Good first issues

Scoped tickets (file named in the issue body):

- [#1 — ASCII similarity heatmap](https://github.com/primeodin/embedding-playground/issues/1)
- [#2 — Expand the shop doc bank](https://github.com/primeodin/embedding-playground/issues/2)
- [#3 — Optional 2D scatter of embeddings](https://github.com/primeodin/embedding-playground/issues/3)

Claim one with a comment, ask questions in the thread, then open the PR. Docs count.

## Shop rules

- **Keep it small.** No vector-DB pile-ons, no extra services "while we're here."
- **Mock stays sacred.** Offline tests and `--mock` must keep working without secrets.
- **Teach by running.** Prefer a mock path + a test over a theory dump.
- **Match the voice.** Short, concrete, honest — shop notes, not pitch decks.

## What to skip

Please don't open PRs that:

- add a heavy vector-database / framework stack
- require paid APIs in the default path
- rewrite the README for marketing tone
- bundle unrelated refactors with a feature

Questions? Comment on the issue you're claiming — that thread is the right place.

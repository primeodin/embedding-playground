# Why cosine (not raw dot, not Euclidean) for nearest neighbors

Short shop note. The README already ranks by cosine similarity — this page answers the *debugging* question: when two docs feel equally “about brakes,” why does raw length still scramble the ranking?

## The inheritance rule

`mock_embed` (and most live embedders) **L2-normalize** every vector: length becomes 1.0. After that:

- **cosine(a, b) = dot(a, b)** — same number, same ranking
- Magnitude is no longer a signal — only **direction** (the angle) matters

So the CLI prints cosine on purpose. You are measuring alignment, not “who wrote the longest paragraph.”

## Hand-worked trap (2-D unit vectors)

Tiny arrows on a table. Query `q = (1, 0)`.

| Doc | Vector | Cosine vs `q` | Raw dot vs `q` | Euclidean distance vs `q` |
| --- | --- | ---: | ---: | ---: |
| A — same direction | `(0.8, 0.6)` (unit) | **0.8000** | 0.8000 | 0.6325 |
| B — orthogonal | `(0, 1)` | **0.0000** | 0.0000 | 1.4142 |
| C — opposite | `(-1, 0)` | **-1.0000** | -1.0000 | 2.0000 |
| A′ — **same direction, 10× longer** | `(8, 6)` | **0.8000** | **8.0000** | **9.2195** |

Read the table left → right:

1. Cosine says A and A′ are **equally** similar to `q` (0.8). Correct — same angle.
2. Raw dot says A′ is “ten times more similar” (8.0 vs 0.8). That is document length wearing a similarity costume.
3. Euclidean distance also blows up on A′ (~9.22 vs ~0.63). Long vectors look far away even when they point the same way.

Shop rule: **normalize first, then compare.** Cosine after L2 is the tape measure. Raw dot without normalize is a rusty ruler that stretches with every extra word.

## Why this repo already stays honest

Look at `mock_embed` in `embed.py`:

1. Hash tokens (+ light char bigrams) into a 64-d bag
2. Divide by `sqrt(sum(v*v))` — unit vector, always
3. `cosine()` still divides by norms (safe if someone passes non-unit live vectors)

Default demo query → `brakes` wins on cosine (~0.7312), not because that sentence is longest, but because stemmed tokens (`brake`, `bleed`, `line`) land in shared buckets with the query.

## What to check (in order)

1. **Are both vectors unit?** — If you hack `mock_embed` and skip the normalize, raw dots and Euclidean rankings will drift while “vibes” stay the same.
2. **Did you change the doc bank?** — Longer docs can still change *which* tokens fire; that is real signal. Length alone should not win after normalize.
3. **Only then** blame the hash / stemmer — collisions in 64-d are a teaching feature, not a bug to “fix” by eye.

## Shop tip (with judgment)

**When a longer doc suddenly “wins,” check whether you compared unit vectors.** Safe teaching hack: temporarily comment out the normalize line in a throwaway branch, re-run `--mock`, and watch raw-dot style rankings reward wordy docs. That drill sticks.

Unsafe on a live search stack: ranking by raw dot (or Euclidean) on **unnormalized** embeddings from a model that does not unit-normalize for you. You will systematically prefer long chunks over on-topic short ones — the power-auger version of A′. Prefer cosine (or dot-after-normalize), and keep the doc bank still while you tune the query.

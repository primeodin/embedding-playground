# embedding-playground

> Day-6 of PrimeOdin’s daily public builds — a tiny embedding playground where cosine similarity is something you can see.

**Embed a query. Rank a shop doc bank. Print the nearest neighbors.** That is the whole trick. Shop teaching: similar words land near each other.

## 60-second start

```bash
git clone https://github.com/primeodin/embedding-playground.git
cd embedding-playground
pip install -e ".[dev]"
pytest
python -m embedding_playground --mock
python -m embedding_playground --mock --json
```

**Expected stdout** (deterministic on `--mock` — yours should match):

```text
# pytest
....................                                                     [100%]
20 passed

# mock nearest neighbors
[mock] nearest neighbors — query: 'spongy brakes after a pad change — need to bleed the lines'

rank   score  id         text
---------------------------------------------------------------------
1     0.7312  brakes     Bleed the brake lines until the fluid runs clear.
2     0.6209  tires      Check tire pressure cold, before you roll out.
3     0.5693  drain      Snake the kitchen drain with a hanger, not a power auger.
4     0.4724  washer     Top off the washer fluid before a dusty job site.
5     0.4646  breaker    Reset the breaker after the short clears.
6     0.4570  wipers     Worn wipers leave streaks across the windshield.
7     0.4516  wiring     Tape the wire nuts and tuck them into the box.
8     0.4304  filter     Swap the furnace filter every ninety days.
9     0.4246  hinge      A drop of oil quiets a squeaky door hinge.
10    0.2011  radiator   Tighten the radiator hose clamp before the next drive.
---------------------------------------------------------------------
[mock] Winner: brakes (0.7312) — Bleed the brake lines until the fluid runs clear.
Shop note: similar words land near each other — spongy brakes → bleed the lines.
```

If the winner is not `brakes` or scores drift, the mock, doc bank, or default query changed — open an issue before "fixing" the table by eye.

## Why embeddings matter

A keyword search wants the exact string. An embedding asks: *are these about the same thing?* You turn text into a vector, then compare angles. Cosine similarity is just “how aligned are these two arrows?”

Three mysteries go away once you run this playground yourself:

- why `brakes` and `brake` can meet after a tiny stem — and why stop words like `the` should get out of the way
- why the same text always embeds the same way offline (deterministic mock = testable teaching)
- why ranking by cosine on a frozen doc bank beats vibes when you explain “nearest neighbor”

Deeper shop note: **[why cosine (not raw dot / Euclidean)](docs/why-cosine.md)** — hand-worked 2-D trap where a 10× longer vector looks “more similar” until you normalize.

## The whole loop, in five lines

1. Fix a tiny document bank (shop/garage sentences with stable ids).
2. Embed the query and every doc with the same embedder (mock in tests; live optional).
3. Score each pair with cosine similarity (dot of unit vectors).
4. Sort high → low; print a ranked table (or JSON).
5. Declare the winner — nearest neighbor wins.

```text
Query text
   |
   v
 Embedder (mock hash / optional live) ----+----> query vector
                                          |
 Doc bank  ----> same Embedder -----------+----> doc vectors
                                          |
                                          v
                               cosine · sort · table · winner
```

Shop rule: keep the doc bank still while you tune the query. If you rewrite the docs every time you tweak the embedder, you are debugging the weather, not the math.

## Built-in demo

| Piece | What it does |
| --- | --- |
| **MockEmbedder** | Deterministic bag-of-words + char-bigram hash → 64-d unit vector. No network. |
| **Doc bank** | Ten short shop lines: brakes, breaker, radiator, drain, tires, filter, wiring, washer, hinge, wipers. |
| **Default query** | Spongy brakes / bleed the lines → `brakes` should win. |
| **`--live`** | Optional OpenAI embeddings behind a flag. Needs `OPENAI_API_KEY`. Tests never use it. |

## Shop tip

When a drain is slow, a straightened coat hanger can snag hair near the stopper — but if you feel enamel or hear scraping, stop and call a pro before you score the pipe. Same judgment on embeddings: the mock teaches the shape of the tool; live models are the power auger — useful, not for every demo.

## CLI cheatsheet

```bash
python -m embedding_playground --mock
python -m embedding_playground --mock --json
python -m embedding_playground --mock --query "tripped breaker after a short"
python -m embedding_playground --live   # needs OPENAI_API_KEY
./scripts/smoke.sh
```

## Project layout

```text
src/embedding_playground/
  docs.py      # DOC_BANK + DEFAULT_QUERY
  embed.py     # mock_embed, cosine, MockEmbedder, OpenAIEmbedder
  rank.py      # rank_docs → Hit list
  cli.py       # argparse table / JSON
docs/
  why-cosine.md  # hand-worked cosine vs raw-dot / Euclidean trap
tests/         # pytest — mock path only
scripts/smoke.sh
```

## Good first issues

New to pull requests? Start at [first-commit-ai](https://github.com/primeodin/first-commit-ai), then come back.

- [#1 — ASCII similarity heatmap](https://github.com/primeodin/embedding-playground/issues/1)
- [#3 — Optional 2D scatter of embeddings](https://github.com/primeodin/embedding-playground/issues/3)

**Shipped:** [`docs/why-cosine.md`](docs/why-cosine.md) — hand-worked cosine vs raw-dot / Euclidean trap.

## Daily builds series

Tiny, tested teaching repos — starter → mid. Ship one, read it, then climb:

| Lane | Repo | Why open it |
| --- | --- | --- |
| Starter chat | [first-commit-ai](https://github.com/primeodin/first-commit-ai) | Mock-first chat CLI + pytest |
| Starter RAG | [notes-rag](https://github.com/primeodin/notes-rag) | Retrieve, cite, answer over Markdown notes |
| Starter tokenizer | [tiny-bpe-tokenizer](https://github.com/primeodin/tiny-bpe-tokenizer) | Watch text become token IDs — train, encode, decode |
| Mid tool agent | [tiny-tool-agent](https://github.com/primeodin/tiny-tool-agent) | ReAct: Thought, Action, Observation, Final Answer |
| Mid prompt lab | [prompt-lab](https://github.com/primeodin/prompt-lab) | A/B eval: two prompts, fixed cases, score, winner |
| Starter embeddings (this) | [embedding-playground](https://github.com/primeodin/embedding-playground) | Cosine nearest neighbors you can see |
| Mid vision | [vision-caption-loop](https://github.com/primeodin/vision-caption-loop) | Caption → verify → refine on mock shop scenes |
| Attention mid | [attention-warrior](https://github.com/primeodin/attention-warrior) | Transformer attention you can hold in one hand |
| Shop skills | [mister-jay](https://github.com/primeodin/mister-jay) | Interactive DIY drills — [live](https://primeodin.github.io/mister-jay/) |
| Literacy (Sinhala) | [jay-ai-sinhala](https://github.com/primeodin/jay-ai-sinhala) | Friends 70+ learning GitHub + AI — [live](https://primeodin.github.io/jay-ai-sinhala/) |
| Systems DIY | [camera-selector](https://github.com/primeodin/camera-selector) | NVR/Frigate camera planning — [live](https://primeodin.github.io/camera-selector/) |

Weekday cadence, in order: chat CLI → RAG → tokenizer → tool agent → prompt lab → **embedding playground (this)** → **vision caption loop (shipped)** → memory → shop-skill explainer.

Profile forge: [github.com/primeodin](https://github.com/primeodin)

## License

MIT — see [LICENSE](LICENSE).

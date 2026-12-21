# rrfuse

> **Combine ranked lists without trusting their score scales.** Several
> retrievers over the same items - BM25, a dense embedding, recency - each with
> its own ranking and its own wildly different score range. Averaging their raw
> scores lets the biggest-scale ranker win by accident. rrfuse fuses them *by
> rank* - Reciprocal Rank Fusion, Pareto fusion, calibrated fusion - so the
> result is immune to scale. Pure standard library, deterministic.

```python
from rrfuse import reciprocal_rank_fusion

bm25  = ["d7", "d2", "d9", "d1"]      # best-first rankings from each retriever
dense = ["d2", "d7", "d1", "d5"]
fused = reciprocal_rank_fusion([bm25, dense])   # [(item, score), ...] best-first
```

## Why rank fusion

Hybrid search is only as good as how you merge the rankers. Merge by *score* and
you inherit their scales: a retriever that happens to emit scores in the
thousands drowns out one that emits cosines in `[0, 1]`, no matter which is
actually better. **Reciprocal Rank Fusion** sidesteps this entirely -
`score(x) = Σ_r 1/(k + rank_r(x))` uses only positions, so multiplying any
ranker's scores by a million changes nothing.

## What the honest study shows

`rrfuse demo` - a hidden true quality per item, each ranker a noisy view of it:

**1. Fusion helps** (nDCG@10, three noisy rankers):

| | nDCG@10 |
|---|---|
| **RRF fused** | **0.968** |
| average single ranker | 0.925 |

**2. Scale-invariance - the headline.** Rescale one ranker's scores ×1000:

| method | effect of the rescale |
|---|---|
| **RRF** | nDCG change **0.0000** - completely unaffected |
| naive raw-score CombSUM | nDCG **drops 0.051** - dragged onto the rescaled ranker |

Same rankers, same information - RRF ignores the scale, CombSUM is fooled by it.

**3. Pareto front** - the returned nondominated set contains **no dominated item**
(100% of runs) and includes the truly-best item 95% of the time. Use it when you
want to *see* the tradeoff frontier instead of collapsing to one score.

**4. Null control** - with pure-noise rankers, RRF's nDCG (0.58) doesn't exceed
chance (0.60): fusion combines signal, it doesn't manufacture it.

## Install

```bash
pip install -e .        # pure standard library, no dependencies
rrfuse demo
```

## API

| Symbol | Purpose |
|---|---|
| `reciprocal_rank_fusion(rankings, k=60, weights=None)` | Scale-invariant RRF → `[(item, score), ...]`. |
| `pareto_front(rankings)` | Items nondominated across all rankers' ranks. |
| `borda_fusion`, `combsum`, `combmnz` | Classic fusion baselines (CombSUM/MNZ take scored lists + optional `calibrate`). |
| `calibrate(scores, method)` | `zscore` / `minmax` / `rank` normalization for score fusion. |
| `to_ranking(scored, higher_better)`, `rank_map(ranking)` | Scored list ↔ ranking helpers. |
| `ndcg_at_k(ranking, relevance, k)`, `kendall_tau(a, b)` | Ranking metrics. |
| `validate.run_scenarios()` | The full honest study + control pass/fail. |

## Guarantees (each mapped to a test)

- **RRF is scale-invariant** (rescaling a ranker leaves it unchanged) while
  **raw CombSUM is not** (`RRF`, `OtherFusions`, `Scenarios`).
- **Fusion beats the average single ranker** on noisy views (`Scenarios`).
- **The Pareto front excludes dominated items and surfaces genuine tradeoffs**
  (`Pareto`).
- **Metrics are correct** - nDCG is 1.0 for a perfect order, Kendall-tau spans
  ±1 (`Metrics`); **the null control doesn't fabricate relevance** (`Scenarios`).

## Limitations

- **Rank fusion discards magnitude on purpose.** If a ranker's *scores* carry
  real, calibrated information (e.g. genuine probabilities), RRF throws that away
  - use `combsum`/`combmnz` with a `calibrate` method, and make sure the scores
  deserve the trust.
- **`k` is a knob.** The default 60 (from the RRF paper) damps the very top; a
  smaller `k` weights rank-1 more aggressively.
- **Garbage in, garbage out.** Fusing rankers that all share the same blind spot
  won't fix it - the null control shows fusion can't beat chance from noise.
- **Validated on synthetic Gaussian-noise rankers**; real retrievers have
  structured, correlated errors, so treat the numbers as a guide.

## Attribution & Prior Art

See [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) for foundational rank-fusion references and clean-room implementation notes.

## Related Open-Core & Hosted Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) - MIT pure-stdlib composable Analog `0-100` Epistemic Org Brain generator with `37+` CLI subcommands, bidirectional Markdown/Obsidian vault sync, and zero-dependency STDIO + HTTP `/mcp/v1` MCP server.
- [Interactive Playgrounds](https://amarel-taylor-scott.github.io/playgrounds/) - Browser-based Analog `0-100` Confidence, Signal Strength, and Contention playgrounds.
- [Teleion Labs Policy Contradiction Grader](https://teleionlabs.com/grader) - Evaluate organizational policy contention and continuous `0-100` epistemic grounding.
- [Teleion Labs Hosted Plans & Pricing](https://teleionlabs.com/pricing) - Managed Analog Org Brain and Policy Contradiction Shield tiers.

## License

MIT - see [LICENSE](LICENSE).

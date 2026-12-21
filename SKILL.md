---
name: rrfuse
description: Pure-stdlib scale-invariant Reciprocal Rank Fusion (RRF), Pareto nondominated rank frontier, calibrated CombSUM/CombMNZ score fusion, and nDCG/Kendall-tau evaluation toolkit.
---

# rrfuse

Combine ranked lists from heterogeneous retrievers (lexical BM25, dense embeddings, graph traversal, freshness signals) without trusting uncalibrated raw score scales using pure Python standard library primitives.

## Python & CLI Quickstart

```python
from rrfuse import calibrate, pareto_front, reciprocal_rank_fusion

lexical = ["doc_7", "doc_2", "doc_9", "doc_1"]
dense = ["doc_2", "doc_7", "doc_1", "doc_5"]

fused = reciprocal_rank_fusion([lexical, dense], k=60)
frontier = pareto_front([lexical, dense])
norm_scores = [round(100.0 * v, 1) for v in calibrate([s for _, s in fused], "minmax")]
```

```bash
python3 -m rrfuse demo
```

## Continuous 0-100 Analog Confidence & Contention Calibration

- Maximum theoretical RRF score across `R` rankers with weights `w_r` (default `1.0`) is `sum(w_r / (k + 1))` when an item achieves rank `1` in every retriever.
- Mapping fused scores onto a continuous `0-100` Analog Signal Strength scale via `100.0 * rrf_score / max_theoretical_rrf` (or `100.0 * calibrate(scores, "minmax")`) provides an interpretable continuous `0-100` grounding signal without collapsing retrieval into binary pass/fail gates.
- Rank disagreement across retrievers (`1.0 - max(0.0, kendall_tau(a, b))` scaled to `0-100`, paired with `pareto_front` width) measures multi-source Epistemic Contention when lexical and semantic signals diverge.

## Guardrails

- Keep runtime strictly pure Python standard library and deterministic.
- Use `reciprocal_rank_fusion` or `pareto_front` whenever upstream retriever magnitudes are uncalibrated; reserve `combsum` / `combmnz` for explicitly calibrated `zscore`, `minmax`, or `rank` inputs.

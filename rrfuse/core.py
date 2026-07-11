"""rrfuse — combine ranked lists without trusting their score scales. Pure stdlib.

You have several retrievers over the same items — BM25, a dense embedding, a
recency signal — each with its own ranking and its own wildly different score
scale (BM25 in the tens, cosine in [0,1]). Averaging their raw scores lets the
big-scale ranker win by accident. rrfuse combines them *by rank* instead:

* **Reciprocal Rank Fusion** — ``score(x) = sum_r 1/(k + rank_r(x))``; uses only
  ranks, so it is completely invariant to each ranker's score scale. The robust
  default.
* **Pareto / nondominated fusion** — the items no other item beats on *every*
  ranker; exposes tradeoffs instead of collapsing them.
* **Calibrated score fusion** — bring raw scores onto a common footing
  (z-score / min-max / rank-as-probability) before combining, when the scores
  are actually meaningful.

Also Borda, CombSUM and CombMNZ for comparison, plus nDCG / Kendall-tau metrics.
Deterministic; ties broken by item id for reproducibility.
"""

import math
from typing import Dict, List


def to_ranking(scored, higher_better=True):
    """Turn ``[(item, score), ...]`` into a ranked list of items (best first).
    Ties break by item id for determinism."""
    return [it for it, _ in sorted(
        scored, key=lambda kv: (-kv[1] if higher_better else kv[1], kv[0]))]


def rank_map(ranking):
    """``ranking`` (best-first item list) -> ``{item: 1-based rank}``."""
    return {it: i + 1 for i, it in enumerate(ranking)}


def reciprocal_rank_fusion(rankings: List[List], k=60, weights=None):
    """Reciprocal Rank Fusion of several best-first rankings.

    Returns ``[(item, rrf_score), ...]`` sorted by score desc. ``weights`` (one
    per ranking) let you trust some rankers more. Items missing from a ranking
    simply contribute nothing from it.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match number of rankings")
    scores: Dict[object, float] = {}
    for w, ranking in zip(weights, rankings):
        for i, it in enumerate(ranking):
            scores[it] = scores.get(it, 0.0) + w / (k + i + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def borda_fusion(rankings: List[List]):
    """Borda count: an item in a list of length n at rank r earns ``n - r``
    points, summed across rankings."""
    scores: Dict[object, float] = {}
    for ranking in rankings:
        n = len(ranking)
        for i, it in enumerate(ranking):
            scores[it] = scores.get(it, 0.0) + (n - i)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def combsum(scored_lists, calibrate_method=None):
    """CombSUM: sum each item's scores across lists (optionally calibrated).
    With ``calibrate_method=None`` this uses raw scores — the scale-sensitive
    baseline that rank fusion is meant to beat."""
    prepared = []
    for sl in scored_lists:
        items = [it for it, _ in sl]
        vals = [s for _, s in sl]
        if calibrate_method:
            vals = calibrate(vals, calibrate_method)
        prepared.append(dict(zip(items, vals)))
    keys = set().union(*[set(d) for d in prepared]) if prepared else set()
    scores = {it: sum(d.get(it, 0.0) for d in prepared) for it in keys}
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def combmnz(scored_lists, calibrate_method="minmax"):
    """CombMNZ: CombSUM times the number of lists an item appears in (rewards
    agreement)."""
    prepared = []
    for sl in scored_lists:
        items = [it for it, _ in sl]
        vals = [s for _, s in sl]
        if calibrate_method:
            vals = calibrate(vals, calibrate_method)
        prepared.append(dict(zip(items, vals)))
    keys = set().union(*[set(d) for d in prepared]) if prepared else set()
    scores = {}
    for it in keys:
        hits = sum(1 for d in prepared if it in d)
        scores[it] = hits * sum(d.get(it, 0.0) for d in prepared)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def calibrate(scores, method="zscore"):
    """Normalize a list of raw scores. ``zscore`` (mean 0, sd 1), ``minmax``
    ([0,1]), or ``rank`` (reciprocal-rank pseudo-probability)."""
    xs = list(scores)
    n = len(xs)
    if n == 0:
        return []
    if method == "zscore":
        m = sum(xs) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / n) or 1.0
        return [(x - m) / sd for x in xs]
    if method == "minmax":
        lo, hi = min(xs), max(xs)
        rng = (hi - lo) or 1.0
        return [(x - lo) / rng for x in xs]
    if method == "rank":
        order = sorted(range(n), key=lambda i: -xs[i])
        rr = [0.0] * n
        for r, i in enumerate(order):
            rr[i] = 1.0 / (1 + r)
        return rr
    raise ValueError("method must be zscore, minmax, or rank")


def pareto_front(rankings: List[List]):
    """Items nondominated across all rankers' ranks. Item ``a`` dominates ``b``
    if ``a`` ranks at least as well as ``b`` in every ranker and strictly better
    in at least one. Returns the front (order-stable by best summed rank)."""
    maps = [rank_map(r) for r in rankings]
    items = set().union(*[set(m) for m in maps]) if maps else set()
    worst = 1 + max((len(r) for r in rankings), default=0)
    pos = {it: [m.get(it, worst) for m in maps] for it in items}

    def dominates(a, b):
        pa, pb = pos[a], pos[b]
        return all(x <= y for x, y in zip(pa, pb)) and any(x < y for x, y in zip(pa, pb))

    front = [it for it in items if not any(dominates(o, it) for o in items if o != it)]
    return sorted(front, key=lambda it: (sum(pos[it]), it))


# --------------------------------------------------------------------------- #
# metrics                                                                      #
# --------------------------------------------------------------------------- #

def ndcg_at_k(ranking, relevance, k=10):
    """nDCG@k of a best-first ``ranking`` given ``{item: relevance}``."""
    def dcg(order):
        return sum(relevance.get(it, 0.0) / math.log2(i + 2)
                   for i, it in enumerate(order[:k]))
    ideal = sorted(relevance, key=lambda it: -relevance[it])
    idcg = dcg(ideal)
    return dcg(ranking) / idcg if idcg > 0 else 0.0


def kendall_tau(a, b):
    """Kendall tau between two rankings over the same items (in [-1, 1])."""
    ra, rb = rank_map(a), rank_map(b)
    items = [it for it in a if it in rb]
    n = len(items)
    if n < 2:
        return 1.0
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            x, y = items[i], items[j]
            s = (ra[x] - ra[y]) * (rb[x] - rb[y])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    total = n * (n - 1) / 2
    return (conc - disc) / total if total else 1.0

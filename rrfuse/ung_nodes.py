"""UNG adapter registry for rrfuse (see nodepacker's ADAPTER_SPEC.md).

Pure JSON-in/JSON-out wrappers over :mod:`rrfuse.core`. Fused rankings are
emitted as ``[{"item": ..., "score": ...}]`` to match the port conventions of
UNG's ``workspace.ranking.rrf`` reference node.
"""

from __future__ import annotations

from rrfuse.core import (
    borda_fusion,
    calibrate,
    kendall_tau,
    ndcg_at_k,
    pareto_front,
    reciprocal_rank_fusion,
)


def fuse_rrf(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[dict]:
    """Fuse best-first rankings by reciprocal rank, ignoring raw score scales."""
    fused = reciprocal_rank_fusion(rankings, k=k, weights=weights)
    return [{"item": item, "score": score} for item, score in fused]


def fuse_borda(rankings: list[list[str]]) -> list[dict]:
    """Fuse best-first rankings by Borda count with deterministic tie breaks."""
    return [{"item": item, "score": score} for item, score in borda_fusion(rankings)]


def rank_pareto_front(rankings: list[list[str]]) -> list[str]:
    """Return the items no other item beats on every ranker."""
    return pareto_front(rankings)


def calibrate_scores(scores: list[float], method: str = "zscore") -> list[float]:
    """Normalize raw scores onto a common footing with an explicit method."""
    return calibrate(scores, method=method)


def measure_ndcg(ranking: list[str], relevance: dict, k: int = 10) -> float:
    """Compute nDCG at an explicit cutoff for one best-first ranking."""
    return ndcg_at_k(ranking, relevance, k=k)


def measure_kendall_tau(ranking_a: list[str], ranking_b: list[str]) -> float:
    """Compute Kendall tau agreement between two rankings of the same items."""
    return kendall_tau(ranking_a, ranking_b)


NODES = [
    {
        "fn": fuse_rrf,
        "id": "amarel.rrfuse.fuse-rrf",
        "capabilities": ["ranking.fuse-reciprocal"],
        "summary": (
            "Fuse best-first rankings by reciprocal rank without assuming "
            "comparable score scales."
        ),
        "inputs": [
            {"name": "rankings", "type_id": "amarel.rankings",
             "description": "Best-first ranked item lists, one per ranker."}
        ],
        "outputs": [
            {"name": "ranking", "type_id": "amarel.ranked-results",
             "description": "Fused item/score records, best first."}
        ],
        "parameters": [
            {"name": "k", "value_type": "integer", "default": 60,
             "required": False, "choices": [20, 60],
             "description": "RRF smoothing constant."},
            {"name": "weights", "value_type": "array[number]", "default": None,
             "required": False,
             "description": "Optional per-ranker trust weights (null = equal)."},
        ],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": ["license.mit", "runtime.python", "dependency-free"],
        "failure_modes": [
            {"code": "ranking.weights-length-mismatch", "retryable": False,
             "description": "weights must match the number of rankings."}
        ],
    },
    {
        "fn": fuse_borda,
        "id": "amarel.rrfuse.fuse-borda",
        "capabilities": ["ranking.fuse-borda"],
        "summary": "Fuse best-first rankings by deterministic Borda count.",
        "inputs": [
            {"name": "rankings", "type_id": "amarel.rankings",
             "description": "Best-first ranked item lists, one per ranker."}
        ],
        "outputs": [
            {"name": "ranking", "type_id": "amarel.ranked-results",
             "description": "Fused item/score records, best first."}
        ],
        "parameters": [],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": ["license.mit", "runtime.python", "dependency-free"],
    },
    {
        "fn": rank_pareto_front,
        "id": "amarel.rrfuse.pareto-front",
        "capabilities": ["ranking.pareto-front"],
        "summary": "Expose the nondominated item front across multiple rankers.",
        "inputs": [
            {"name": "rankings", "type_id": "amarel.rankings",
             "description": "Best-first ranked item lists, one per ranker."}
        ],
        "outputs": [
            {"name": "items", "type_id": "amarel.strings",
             "description": "Nondominated items, stable by best summed rank."}
        ],
        "parameters": [],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": ["license.mit", "runtime.python", "dependency-free"],
    },
    {
        "fn": calibrate_scores,
        "id": "amarel.rrfuse.calibrate-scores",
        "capabilities": ["scores.calibrate"],
        "summary": "Normalize raw scores onto a common footing with an explicit method.",
        "inputs": [
            {"name": "scores", "type_id": "amarel.numbers",
             "description": "Raw scores from one ranker."}
        ],
        "outputs": [
            {"name": "scores", "type_id": "amarel.numbers",
             "description": "Calibrated scores in input order."}
        ],
        "parameters": [
            {"name": "method", "value_type": "string", "default": "zscore",
             "required": False, "choices": ["zscore", "minmax", "rank"],
             "description": "Calibration policy."}
        ],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": ["license.mit", "runtime.python", "dependency-free"],
        "failure_modes": [
            {"code": "scores.unknown-method", "retryable": False,
             "description": "method must be zscore, minmax, or rank."}
        ],
    },
    {
        "fn": measure_ndcg,
        "id": "amarel.rrfuse.measure-ndcg",
        "capabilities": ["ranking.measure-ndcg"],
        "summary": "Compute normalized discounted cumulative gain at a declared cutoff.",
        "inputs": [
            {"name": "ranking", "type_id": "amarel.strings",
             "description": "Best-first item ranking to score."},
            {"name": "relevance", "type_id": "amarel.relevance",
             "description": "Item to graded relevance mapping."},
        ],
        "outputs": [
            {"name": "score", "type_id": "amarel.number",
             "description": "nDCG@k in [0, 1]."}
        ],
        "parameters": [
            {"name": "k", "value_type": "integer", "default": 10,
             "required": False, "choices": [5, 10],
             "description": "Rank cutoff."}
        ],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": ["license.mit", "runtime.python", "dependency-free"],
    },
    {
        "fn": measure_kendall_tau,
        "id": "amarel.rrfuse.measure-kendall-tau",
        "capabilities": ["ranking.measure-kendall-tau"],
        "summary": "Compute Kendall tau agreement between two rankings of the same items.",
        "inputs": [
            {"name": "ranking_a", "type_id": "amarel.strings",
             "description": "First best-first ranking."},
            {"name": "ranking_b", "type_id": "amarel.strings",
             "description": "Second best-first ranking."},
        ],
        "outputs": [
            {"name": "score", "type_id": "amarel.number",
             "description": "Kendall tau in [-1, 1]."}
        ],
        "parameters": [],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": ["license.mit", "runtime.python", "dependency-free"],
    },
]

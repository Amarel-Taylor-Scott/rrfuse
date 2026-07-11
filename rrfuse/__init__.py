"""rrfuse — combine ranked lists without trusting their score scales.

    >>> from rrfuse import reciprocal_rank_fusion
    >>> bm25   = ["a", "b", "c", "d"]      # best-first rankings from two retrievers
    >>> dense  = ["b", "a", "d", "c"]
    >>> [it for it, _ in reciprocal_rank_fusion([bm25, dense])][:2]
    ['a', 'b']

Pure standard library, deterministic.
"""

from .core import (
    borda_fusion,
    calibrate,
    combmnz,
    combsum,
    kendall_tau,
    ndcg_at_k,
    pareto_front,
    rank_map,
    reciprocal_rank_fusion,
    to_ranking,
)
from . import validate

__version__ = "0.1.0"

__all__ = [
    "reciprocal_rank_fusion", "borda_fusion", "combsum", "combmnz",
    "pareto_front", "calibrate",
    "to_ranking", "rank_map", "ndcg_at_k", "kendall_tau",
    "validate", "__version__",
]

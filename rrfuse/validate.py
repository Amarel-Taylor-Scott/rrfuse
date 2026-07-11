"""Honest validation against known relevance (pure stdlib).

We build a hidden true quality for each item and give each ranker a noisy view
of it — on a *different score scale*. Then we check:

* **fusion helps** — Reciprocal Rank Fusion of the noisy rankers beats the
  average single ranker (combining views recovers signal);
* **scale-invariance (the headline)** — rescaling one ranker's scores ×1000
  leaves RRF's result *identical*, while naive raw-score CombSUM is dragged onto
  the rescaled ranker and loses quality;
* **Pareto front** — the returned front contains no dominated item and includes
  the truly-best item;
* **null control** — with pure-noise rankers, fusion does not conjure relevance
  above chance.
"""

import random
import statistics

from .core import (
    combsum, ndcg_at_k, pareto_front, rank_map, reciprocal_rank_fusion, to_ranking,
)


def make_problem(seed, N=50, R=3, scales=(1.0, 1.0, 1.0), noises=(0.5, 0.7, 0.9)):
    rng = random.Random(seed)
    latent = {i: rng.gauss(0.0, 1.0) for i in range(N)}
    lo = min(latent.values())
    relevance = {i: latent[i] - lo for i in range(N)}          # nonneg for nDCG
    scored_lists, rankings = [], []
    for r in range(R):
        sl = [(i, scales[r] * latent[i] + noises[r] * rng.gauss(0, 1)) for i in range(N)]
        scored_lists.append(sl)
        rankings.append(to_ranking(sl))
    true_ranking = to_ranking([(i, latent[i]) for i in range(N)])
    return scored_lists, rankings, relevance, true_ranking


def fusion_helps(seeds=40, k=10):
    rrf_n, single_n = [], []
    for s in range(seeds):
        sl, rankings, rel, _ = make_problem(s)
        fused = [it for it, _ in reciprocal_rank_fusion(rankings)]
        rrf_n.append(ndcg_at_k(fused, rel, k))
        single_n.append(statistics.mean(ndcg_at_k(r, rel, k) for r in rankings))
    return {"rrf_ndcg": statistics.mean(rrf_n),
            "avg_single_ndcg": statistics.mean(single_n)}


def scale_invariance(seeds=40, k=10):
    rrf_gap, combsum_drop = [], []
    for s in range(seeds):
        sl, rankings, rel, _ = make_problem(s)
        # baseline (as given) vs ranker index 1 rescaled x1000 more
        sl_scaled = [list(x) for x in sl]
        sl_scaled[1] = [(it, sc * 1000.0) for it, sc in sl[1]]
        rankings_scaled = [to_ranking(x) for x in sl_scaled]

        rrf_base = [it for it, _ in reciprocal_rank_fusion(rankings)]
        rrf_scaled = [it for it, _ in reciprocal_rank_fusion(rankings_scaled)]
        rrf_gap.append(abs(ndcg_at_k(rrf_base, rel, k) - ndcg_at_k(rrf_scaled, rel, k)))

        cs_base = [it for it, _ in combsum(sl)]
        cs_scaled = [it for it, _ in combsum(sl_scaled)]
        combsum_drop.append(ndcg_at_k(cs_base, rel, k) - ndcg_at_k(cs_scaled, rel, k))
    return {"rrf_ndcg_gap": max(rrf_gap),
            "combsum_ndcg_drop": statistics.mean(combsum_drop)}


def pareto_correct(seeds=40):
    no_dominated = 0
    true_best_on_front = 0
    for s in range(seeds):
        sl, rankings, rel, true_ranking = make_problem(s)
        front = pareto_front(rankings)
        maps = [rank_map(r) for r in rankings]
        fset = set(front)

        def dominated(b):
            pb = [m[b] for m in maps]
            for a in fset:
                if a == b:
                    continue
                pa = [m[a] for m in maps]
                if all(x <= y for x, y in zip(pa, pb)) and any(x < y for x, y in zip(pa, pb)):
                    return True
            return False
        no_dominated += int(not any(dominated(b) for b in front))
        true_best_on_front += int(true_ranking[0] in fset)
    return {"no_dominated_rate": no_dominated / seeds,
            "true_best_on_front_rate": true_best_on_front / seeds}


def null_control(seeds=40, k=10):
    """Pure-noise rankers (no relation to truth) -> fusion near chance."""
    rrf_n, chance_n = [], []
    for s in range(seeds):
        rng = random.Random(9000 + s)
        N = 50
        latent = {i: rng.gauss(0, 1) for i in range(N)}
        lo = min(latent.values())
        rel = {i: latent[i] - lo for i in range(N)}
        rankings = []
        for _ in range(3):
            rankings.append(to_ranking([(i, rng.gauss(0, 1)) for i in range(N)]))
        fused = [it for it, _ in reciprocal_rank_fusion(rankings)]
        rrf_n.append(ndcg_at_k(fused, rel, k))
        # chance = a random permutation's expected nDCG (average of the noise rankers)
        chance_n.append(statistics.mean(ndcg_at_k(r, rel, k) for r in rankings))
    return {"rrf_ndcg": statistics.mean(rrf_n),
            "chance_ndcg": statistics.mean(chance_n)}


def run_scenarios():
    fh = fusion_helps()
    si = scale_invariance()
    pc = pareto_correct()
    nl = null_control()
    report = {"fusion_helps": fh, "scale_invariance": si,
              "pareto": pc, "null": nl}
    report["controls"] = {
        "fusion_beats_avg_single": fh["rrf_ndcg"] > fh["avg_single_ndcg"] + 0.02,
        "rrf_scale_invariant": si["rrf_ndcg_gap"] < 1e-9,
        "combsum_is_fooled_by_scale": si["combsum_ndcg_drop"] > 0.05,
        "pareto_front_valid": pc["no_dominated_rate"] >= 0.99 and pc["true_best_on_front_rate"] >= 0.9,
        "null_no_fabricated_relevance": nl["rrf_ndcg"] <= nl["chance_ndcg"] + 0.05,
    }
    report["all_pass"] = all(report["controls"].values())
    return report

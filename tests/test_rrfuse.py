"""rrfuse tests: fusion methods, metrics, Pareto, and the honest scenarios."""

import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rrfuse import (  # noqa: E402
    borda_fusion, calibrate, combsum, kendall_tau, ndcg_at_k, pareto_front,
    rank_map, reciprocal_rank_fusion, to_ranking,
)
from rrfuse import validate  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RRF(unittest.TestCase):
    def test_agreement_rises_to_top(self):
        a = ["x", "y", "z"]
        b = ["x", "z", "y"]
        fused = [it for it, _ in reciprocal_rank_fusion([a, b])]
        self.assertEqual(fused[0], "x")           # top of both -> top of fusion

    def test_scale_invariant(self):
        # RRF depends only on rank order, so the scores' scale is irrelevant
        r1 = to_ranking([("a", 1.0), ("b", 0.5), ("c", 0.1)])
        r2 = to_ranking([("a", 1000.0), ("b", 500.0), ("c", 100.0)])  # same order
        f1 = reciprocal_rank_fusion([r1])
        f2 = reciprocal_rank_fusion([r2])
        self.assertEqual([i for i, _ in f1], [i for i, _ in f2])

    def test_weights_and_bad_weights(self):
        a, b = ["x", "y"], ["y", "x"]
        fused = reciprocal_rank_fusion([a, b], weights=[3.0, 1.0])
        self.assertEqual(fused[0][0], "x")        # heavier ranker wins
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([a, b], weights=[1.0])


class OtherFusions(unittest.TestCase):
    def test_borda(self):
        f = borda_fusion([["a", "b", "c"], ["a", "c", "b"]])
        self.assertEqual(f[0][0], "a")

    def test_combsum_raw_is_scale_sensitive(self):
        # combsum on raw scores is dominated by the large-scale list
        small = [("a", 1.0), ("b", 0.9)]
        big = [("b", 1000.0), ("a", 1.0)]
        fused = [it for it, _ in combsum([small, big])]
        self.assertEqual(fused[0], "b")           # big list dominates

    def test_calibrate_methods(self):
        z = calibrate([1.0, 2.0, 3.0], "zscore")
        self.assertAlmostEqual(sum(z), 0.0, places=9)
        mm = calibrate([1.0, 3.0], "minmax")
        self.assertEqual((min(mm), max(mm)), (0.0, 1.0))
        rk = calibrate([5.0, 1.0, 3.0], "rank")
        self.assertEqual(rk.index(max(rk)), 0)    # highest score -> highest rank-prob
        with self.assertRaises(ValueError):
            calibrate([1.0], "nope")


class Pareto(unittest.TestCase):
    def test_front_excludes_dominated(self):
        # 'a' dominates 'b' (better in both rankers) -> b not on front
        r1 = ["a", "b", "c"]
        r2 = ["a", "b", "c"]
        front = set(pareto_front([r1, r2]))
        self.assertIn("a", front)
        self.assertNotIn("b", front)              # dominated by a

    def test_tradeoff_both_on_front(self):
        r1 = ["a", "b"]      # a best here
        r2 = ["b", "a"]      # b best here
        front = set(pareto_front([r1, r2]))
        self.assertEqual(front, {"a", "b"})       # neither dominates -> both


class Metrics(unittest.TestCase):
    def test_ndcg_perfect_and_worst(self):
        rel = {"a": 3, "b": 2, "c": 1, "d": 0}
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c", "d"], rel, 4), 1.0)
        self.assertLess(ndcg_at_k(["d", "c", "b", "a"], rel, 4), 1.0)

    def test_kendall_tau_bounds(self):
        self.assertAlmostEqual(kendall_tau(["a", "b", "c"], ["a", "b", "c"]), 1.0)
        self.assertAlmostEqual(kendall_tau(["a", "b", "c"], ["c", "b", "a"]), -1.0)

    def test_to_ranking_and_rank_map(self):
        r = to_ranking([("a", 0.1), ("b", 0.9)])
        self.assertEqual(r, ["b", "a"])
        self.assertEqual(rank_map(r), {"b": 1, "a": 2})


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = validate.run_scenarios()

    def test_all_pass(self):
        self.assertTrue(self.r["all_pass"], self.r["controls"])

    def test_scale_invariance_and_combsum_fooled(self):
        si = self.r["scale_invariance"]
        self.assertLess(si["rrf_ndcg_gap"], 1e-9)
        self.assertGreater(si["combsum_ndcg_drop"], 0.05)

    def test_fusion_beats_average(self):
        fh = self.r["fusion_helps"]
        self.assertGreater(fh["rrf_ndcg"], fh["avg_single_ndcg"])


class Cli(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, "-m", "rrfuse"] + args,
                              cwd=REPO, env=env, capture_output=True, text=True)

    def test_demo(self):
        r = self._run(["demo"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ALL CONTROLS PASS", r.stdout)

    def test_help(self):
        r = self._run([])
        self.assertEqual(r.returncode, 0)
        self.assertIn("rrfuse", r.stdout)

    def test_docs_and_hygiene(self):
        from pathlib import Path
        import re

        root = Path(REPO)
        docs = {
            name: (root / name).read_text(encoding="utf-8")
            for name in ("README.md", "SKILL.md", "llms.txt", "ATTRIBUTION_AND_PRIOR_ART.md")
        }
        for url in (
            "https://github.com/Amarel-Taylor-Scott/org-brain-generator",
            "https://amarel-taylor-scott.github.io/playgrounds/",
            "https://teleionlabs.com/grader",
            "https://teleionlabs.com/pricing",
        ):
            self.assertIn(url, docs["README.md"])

        self.assertTrue(docs["SKILL.md"].startswith("---\nname: rrfuse\n"))
        self.assertIn("[ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md)", docs["llms.txt"])
        self.assertIn("Cormack", docs["ATTRIBUTION_AND_PRIOR_ART.md"])

        banned_re = re.compile(
            bytes.fromhex(
                "5c6272756c65626f6f5b6b745d5b612d7a5f5d2a7c5c6272756c655b2d5f205d7061636b733f5c62"
                "7c5c62617070726f7665645c732b283f3a6974656d733f7c72756c65733f7c7265636f7264733f7c"
                "636f6e74726f6c733f7c706f6c6963283f3a797c696573297c736f75726365733f7c616e73776572"
                "733f7c66656564295c627c5c626163746976655c732b76657269666965645c732b72756c65733f5c62"
            ).decode("utf-8"),
            re.IGNORECASE,
        )
        for name, content in docs.items():
            self.assertNotIn("\u2014", content, f"em-dash in {name}")
            self.assertIsNone(banned_re.search(content), f"banned phrase in {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

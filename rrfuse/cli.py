"""rrfuse command-line interface.

``rrfuse demo`` runs the honest validation — fusion beating the average single
ranker, RRF's scale-invariance vs CombSUM getting fooled, Pareto-front validity,
and the null control — and self-checks.
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(args, out=sys.stdout):
    out.write("rrfuse demo — combine ranked lists without trusting their score scales\n\n")
    r = run_scenarios()

    fh = r["fusion_helps"]
    out.write("1. Fusion helps (nDCG@10, 3 noisy rankers):\n")
    out.write("     RRF fused        = %.3f\n" % fh["rrf_ndcg"])
    out.write("     avg single ranker= %.3f\n\n" % fh["avg_single_ndcg"])

    si = r["scale_invariance"]
    out.write("2. Scale-invariance (rescale one ranker x1000):\n")
    out.write("     RRF nDCG change     = %.4f   <- unchanged (rank-based)\n" % si["rrf_ndcg_gap"])
    out.write("     CombSUM nDCG drop   = %.4f   <- FOOLED (dragged onto the big-scale ranker)\n\n"
              % si["combsum_ndcg_drop"])

    pc = r["pareto"]
    out.write("3. Pareto front: no dominated item in %.0f%% of runs; true-best on front in %.0f%%\n\n"
              % (100 * pc["no_dominated_rate"], 100 * pc["true_best_on_front_rate"]))

    nl = r["null"]
    out.write("4. Null control (pure-noise rankers): RRF nDCG %.3f vs chance %.3f (no fabricated relevance)\n"
              % (nl["rrf_ndcg"], nl["chance_ndcg"]))

    out.write("\n  Controls:\n")
    for name, ok in r["controls"].items():
        out.write("    [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    out.write("\n  %s\n" % ("ALL CONTROLS PASS" if r["all_pass"] else "SOME CONTROLS FAILED"))
    return 0 if r["all_pass"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="rrfuse",
        description="Combine ranked lists without trusting their score scales.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the honest validation and self-check")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

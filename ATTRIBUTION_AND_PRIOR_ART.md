# Attribution and Prior Art

`rrfuse` is a clean-room, zero-dependency Python standard-library implementation released under the [MIT License](LICENSE). No third-party source code is copied or vendored.

## Foundational Algorithms and Literature

1. **Reciprocal Rank Fusion (RRF):**
   Gordon V. Cormack, Charles L. A. Clarke, and Stefan Buettcher, *"Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods"*, *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '09)*, 758-759 (2009).
2. **CombSUM and CombMNZ Score Combination:**
   Edward A. Fox and Joseph A. Shaw, *"Combination of Multiple Searches"*, *Proceedings of the Second Text REtrieval Conference (TREC-2)*, NIST Special Publication 500-215, 243-252 (1994).
3. **Positional Borda Aggregation:**
   Jean-Charles de Borda, *"Memoire sur les elections au scrutin"*, *Histoire de l'Academie Royale des Sciences* (1781).
4. **Pareto Nondominated Frontier:**
   Multi-objective dominance filtering following Vilfredo Pareto, *Manuale di Economia Politica* (1906), adapted to discrete rank vectors across retrieval lists.
5. **Normalized Discounted Cumulative Gain (nDCG) & Kendall Rank Correlation:**
   - Kalervo Jarvelin and Jaana Kekalainen, *"Cumulated gain-based evaluation of IR techniques"*, *ACM Transactions on Information Systems (TOIS)*, 20(4), 422-446 (2002).
   - Maurice G. Kendall, *"A New Measure of Rank Correlation"*, *Biometrika*, 30(1/2), 81-93 (1938).

## Clean-Room Implementation Scope

All fusion primitives, score calibrators, evaluation metrics (`rrfuse/core.py`), synthetic control studies (`rrfuse/validate.py`), CLI entry points (`rrfuse/cli.py`), and unit tests (`tests/`) were written from scratch using only the Python standard library.

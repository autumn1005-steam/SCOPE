# SCOPE

SCOPE generates simple undirected graphs from a small visible subset of a target collection. It repairs connectivity at fixed degrees and triangle count, redistributes local closure on realized degree strata, and ranks feasible candidates using spectral features.

## Research code

See [experiments](experiments/README.md) for the current training, generation, evaluation and figure commands. The scripts reuse the public core below. They add verified stage updates, compensating edge switches, a residual spectral ranker and seven comparison methods.

- [Repair and local allocation](experiments/repair.py) · [independent checks and recovery](experiments/guard.py)
- [Candidate walks and ranking](experiments/ranking.py) · [generation entry point](experiments/run_scope.py)
- [Matched evaluation](experiments/evaluate.py) · [paired comparisons](experiments/paired.py)
- [Model overview](experiments/overview.py) · [switch graph enumeration](experiments/figures.py)

Clone the repository to use the current code. The dated archives contain historical releases. No datasets, checkpoints, private training records or manuscript files are required to run the graph enumeration.

## Original core release

This repository contains the SCOPE research artifacts. The public, data-free
core implementation is in [`SCOPE_core_code_public/`](SCOPE_core_code_public/).
It contains source code, path-independent example configurations, and core
regression tests; datasets, checkpoints, generated graphs, private paths, and
credentials are intentionally excluded.

The corresponding archive is
[`SCOPE_core_code_github_clean_20260910.zip`](SCOPE_core_code_github_clean_20260910.zip).
See the package README and `PUBLIC_VERIFICATION.txt` for installation and the
verified CPU test command.

Trials of a reader of Theorems 2 to 5 of `docs/proofs/truncated_regressions.rst`.
They look for errors and prove nothing. Run with the package and this folder on
`PYTHONPATH`.

- `gen.py`: random rows, and the log-likelihood by mpmath.
- `slopes_and_tails.py`: the bounds of Lemmas 17 and 18 against slopes inside them.
- `curvature.py`: the matrices of Lemmas 14 to 16 against second derivatives.
- `cells_cover.py`: whether every point is in some cell, after cuts too.
- `cells_with_the_best_point.py part seconds`, `cells_that_rise_in_b.py`: no cell that
  holds a proven best point may be said to have a slope that is nowhere 0.

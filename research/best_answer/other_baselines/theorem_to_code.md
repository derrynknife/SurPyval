# Each theorem of `docs/proofs/regressions.rst` beside its code

All under `surpyval/univariate/`. Units: the code takes `y` less its mean over its spread, `v = a + b y`, and for the odds the
covariates with the other sign, so that `z = psi(v) + gamma'Z` for both. The page has `v = b y - a`.

| Page | Code |
| --- | --- |
| Theorems 1, 3, 6, 7 (a direction; units looked at once) | `regression/_no_maximum.py`, with `_model_of` choosing the form of the row |
| Theorems 2, 5, with Theorem 6 of the first page | `parametric/fitters/concave.py` (the coordinates in which it is concave), `utils/maximum_proof.py: ceiling, prove` |
| Theorem 8, existence | `regression/_grouped_ages.py: grouped_ages_say`; the coordinates `(r, m)`: `grouped_coordinates` |
| Rows left out, Part 4 | `_baseline_exists.py: _Told.of`; `late=True` keeps the units found failed after all else |
| Theorem 9 | `_no_way_out`: slopes `s`, below 0 running, above 0 found failed, `sum n s = 0`, `sum n s Z = 0`, all later sums `T` below 0 |
| Theorem 11 | `_no_upper_limit`: `e = d - c`, the programme in `gamma, c, d` and the shortfalls, then checked by itself |
| Theorem 12 | `_held_at_first`: the dual's slopes, `T[0] - T[1] = S >= 0`, `T[0] = S + T <= 0`, `T[1] = T < -n1 / kappa` |
| Slopes rounded | `_settled`, a quarter of `_CLEAR`; the inequalities are asked for by a half |
| Lemma 5 | `_baseline_cover.py: Problem._ceilings` (its value), `pulls` (on an arc) |
| Ranges as two rows, `omega` | `Problem.__init__`, `_joined`, `_with_ranges`, `_Ranges` |
| Theorem 13 | `Problem._ceilings` (`G`, `M`), `_top` (the most on a square), `Curve.bends` (the bounds on the second derivatives) |
| Lemma 7 | `_most_conjugate` |
| Theorem 14, on the arc | `Problem.beyond` |
| Theorem 14, by size | `Problem._never_rises` |
| Theorem 14, by order | `Problem._falls_by_order` |
| Theorem 15 | `_wedges`, `_ends` (one direction free), `_hull`, `_cells`, `_quarters`, `cover`; the strict second derivative: `Problem.settles` |
| Lemma 6 | `_baseline_curves.py: _SIDES, _FOURTH`; `certify_curves.py` here for the bounded range |
| "Local maximum" where Theorem 11 holds | `_covered.py: rises_without_limit`, used at the end of the fit in `_fit_skeleton.py` |

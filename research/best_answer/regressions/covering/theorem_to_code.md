# The bounds of `docs/proofs/truncated_regressions.rst` and the lines that compute them

All in `surpyval/utils/covering_laws.py`. A plane is an array over (cell, corner,
row): its values at the points and its slopes along the directions. The weights
`n` come in once, in `Law._summed`.

| statement | code | what could differ |
| --- | --- | --- |
| Lemma 1, 2 | `F * _wide(level) + ...`: the constant only at points (`F`), the slope at both | a constant left in along a direction |
| Lemma 3 (a) | `here > 0`, `above`, `judge(x) < 0` choose the plane 0; never for `exact` | an exact failure given 0 |
| Lemma 4 | `Logistic.setup` (`lead`, `age`, `w`, `logs`), `Logistic.rows` | signs of `w`; `log b` once |
| tangent of zeta | `Logistic.ceilings`, `p`, `q`, `entropy` | the sign of the entropy (`w < 0`) |
| J and its mean | `_stretch` | from the start: `b B - log b` |
| Lemma 5 | `_failing` (f), `_chi`, `_share`, `_log_failing` (g) | the series for a small hazard |
| Lemma 6 | `_HazardPlanes._tangent`; H0 = 0 and 1 in `level` | `a` other than `ran` only as a factor of the whole tangent |
| Lemma 7 (a), (b) | `_range`, `level` (`f`, `v` set to 1, `t0` and 0, 0) | |
| Lemma 7 (c) | `_by_a_line` | the edges to directions; `c` below every `b > 0` |
| Lemma 8 (a) | `_windows`, `below`, `psi`, `first` | the slope `max(-below, 0)` |
| Lemma 8 (b) | `_windows`, `can`, `second`, `rest` | used only if no direction lets H(s, r) grow (`grows`) |
| Lemma 8 (c) | `_range(..., with_it)` | `f <= 1` |
| Lemma 9 | `at_the_best` | rho at the largest `b`, raised for rounding |
| Lemma 10 | `Natural.ceilings` (`window`), `_corners`, `_steepest`, `_log_integral`, `_means` | |
| Lemma 11 | `_normal_hazard` | beyond 5 by the continued fraction |
| Lemma 12 | `Natural._ran` | `I0` at least 0; the pieces of `short` with one `z0` each |
| Lemma 13 | `Natural._fails`, `_normal_between` | the factor T^2 / q (it was left out once) |
| Theorem 1 | `Law._summed`, `_Search._highest` | |

In `covering_proof.py` (and the laws' `above`, `slope_ranges`, `tails`):

| statement | code | what could differ |
| --- | --- | --- |
| Theorem 2, first cells | `_Search.start`: `ways` leave out `shift` (the point o), `points` do not; no side on `b = 0` | the side left out is the one whose last step is in `b` |
| Theorem 2, cuts | `_Search.cut`, `_Cells.between` | `g > 0` |
| Lemma 14 | `Logistic.above`, `_spread` | `many` is the weight times `w` |
| Lemma 15 | `Hazard.above` | which end of f, y, J'' for which sign |
| Lemma 16 | `Natural.above` | `less / more` for the window, `more / less` for the range |
| Theorem 3 | `_around`, `maximum_proof.ceiling` | |
| Theorem 4 | `run`, `_done` (`near`: edge cells not below the fit), `below`, `cover` | cells with a corner on `b = 0` count as edge |
| Theorem 5 | `_Search(none=True)`, `_level` | |
| Lemma 17 | `slope_ranges`, `_sloping` | rows from the start under the normal: no bounds |
| Lemma 18 | `tails`, `_runs`, `_zones`, `_positive` | |

Two faults that the row check caught before any of this was in use: the factor
T^2 / q of Lemma 13, and the constant that goes with `f log b` in Lemma 8 (c).

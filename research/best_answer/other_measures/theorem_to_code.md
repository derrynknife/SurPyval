# From the theorems to the code

The page is `docs/proofs/other_measures.rst`. One row for each number that a
claim rests on: the theorem, the line of code, and what could differ. Paths are
under `surpyval/univariate/`; `fitters/` is `parametric/fitters/`.

| Theorem | What is computed | Where | What could differ |
|---|---|---|---|
| 1 | `n mean(e)^2 + (sum (X - mean) e)^2 / sum (X - mean)^2` | `fitters/plot_proof.py`, `above_the_least` | `n` is the number of plotted points, not of units; no weights |
| 3 | `R`, a quarter of the piece times the change of the slope | `_Paper.ceilings`, `R` | its plain length: no mean is taken from it, though `A` and `B` are about theirs |
| 3 | the least length and the least angle on the line | `_Paper.ceilings`, `least`, `top`, `turn` | the least length over all of the piece, not at its ends; `k` from 0 to 1, or without end in the last piece |
| 3, last piece | the moves of the other ages | `_Paper.ceilings`, `rest` | absolute, before means are taken; 0 at the first age |
| 2 and "none" | `N(0) + 2 d2 U^2 + 4 d1 U V < 0` | `_Paper.falls` | `d1`, `d2` plain lengths; `U`, `V` about the mean at 0, plus them |
| 4, 5 | the moments and the offset | `fitters/moments_proof.py` | variance by `n`, not `n - 1`; repeated units counted |
| 6, 7, 8 | the made-up rows | `fitters/spacings_proof.py`, `as_data`, `spacings_of` | a tie of `m` adds `m - 1` densities; counts of censored units |
| 7.3 | one failure and every unit at its age | `_one_age`, `_ANY_CHANCE` | only families with any chance of failure at any age |
| 9 | the distance from the best Uniform | `_prove_uniform` | `N + 1` widths for `N` failures |
| 10, kink | the share of the unit at the offset | `_on_a_kink` | the count of units at that age; the share between 0 and 1 |
| 11 | a tied first failure | `fitters/offset_spacings.py`, `_no_answer` | only if no unit was found failed before it |
| 13 | tangent and chord of each age | `_Offsets._between` | convex above the middle age, concave below it: the two change places |
| 13 | widths and slopes, by their chords | `_Offsets.piece`, `width`, `slope` | both convex, so the chord is above |
| 13 | the highest value over the place | `_Offsets.above`, `placed`, `_best_place` | the place is the lower end of the range |
| 13 | what is added inside the piece | `_Offsets.ceiling`, `with_push` | every multiple at least 0 |
| 13 | the units that a piece can reach | `_Offsets.piece`, `after` | counted as 0, their most |
| 14, 15 | the triangle and the slope beside the best | `_Offsets.slope_at_the_best` | the sign of the step back in `t`; the most over the corners and over both functions of a row left open |
| 14 | "none" | `_Offsets.falls`, `_search` | `b` times the slope, against -1e-9 for each unit |
| 16.1, 16.3 | level points, one point above 0 | `fitters/squares_proof.py`, `best_exists` | chances level or at 0 only to rounding are "not known" |
| 16.4 | `A < times B` | `best_exists`, `_BEATS_A_STEP` | on the log of the age for the LogNormal and LogLogistic; `B` is the step from the last point at 0 |
| 16.4 | the step's sum of squares | `best_exists`, `step` | weights are the number of points at an age, plus `rest` |
| 18.1 | the least with each chance in a range | `_Plane.least` | both ends of every range |
| 18.2 | the matrix below the second derivative | `_Plane.bends`, `_CHANGE` | the factor 2; the moves `D` over half the sides |
| 18.3 | the fall inside the valley | `_valley` | half of `slope' H^-1 slope` |
| two ages | the member through both points | `_through_both` | the inverse of each law |
| 19 | half of `r' A^-1 r` | `regression/_measure_proof.py`, `quadratic_gap` | the half |
| 21 | 0.51 `U' H^-1 U` | `gehan_gap` | the smoothing is a covariance, in the covariates' units |
| 22 | groups | `regression/cox_aalen/cox_aalen.py`, `additive_groups` | as many distinct rows as columns, the constant among them |
| 23 | the primal less the dual | `level_gaps`, `_dual` | the model's own coefficients, not only a refit's |
| 24 | the root of a piece | `root_beside` | the sign: `beta` is minus the slope of the page |
| 25 | the fit in a window, by the planes of the likelihood | `fitters/spacings_proof.py`, `prove_in_window` | the condition on the middles of the rows is not used by the code |
| 26 | the ceiling with one number | `fitters/squares_proof.py`, `_along` | `z` is `log(rate)` and a constant, with `b` 1 or 2 |
| all | which theorem a claim names | `_other_theorems.py` | a window, an offset, a held value: each asked for |

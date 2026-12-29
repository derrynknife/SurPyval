# truncated_regressions.rst in Lean

So far: Lemmas 1 to 16 and Theorems 1 to 5, which is all that a "verified" rests on. The theorems are in the namespace `Surpyval.TruncatedRegressions`,
in files that begin `TruncatedRegressions`; the table gives the rest of each name. A cell is `Cell` (points `P`, directions `D`, as many as one likes), a plane is its
values at the points and its slopes along the directions, and `IsCeiling c M g π π'` says that the plane is a ceiling of `g` on the part of the cell in `M`, a set
such as `b > 0`. What a row adds is `rowTerm`, made from the law's distribution function `F` and density `f`; `lawLik` is the sum.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | The tangent plane of a concave function is a ceiling. | | `tangent_is_ceiling` | `Cells` | |
| Lemma 2 | For a convex closed function the values at the points and the steepest slopes are a ceiling; the steepest slope is the same from any point. | | `corners_are_ceiling`, `steepest_everywhere` | `Cells` | |
| Lemma 3 | A row that is not an exact failure adds at most 0; a mix of two ceilings is a ceiling. | Any row | `range_adds_at_most_zero`, `mix_is_ceiling` | `Rows`, `Cells` | |
| `J_AB` | It is convex, its slope is the mean, its steepest slope is `B`. | | `J_convex`, `J_slopes`, `J_steepest` | `Rows` | |
| Lemma 4 | What a row adds under the logistic law, with `log b` 0 or 1 times. | Any row | `logistic_row` | `Logistic` | |
| Its ceilings | Those of `-ζ` (every `p` from 0 to 1), `ζ`, `J`, `-J` and `log b`. | | `zeta_is_largest`, `neg_zeta_ceiling`, `zeta_ceiling`, `J_ceiling`, `neg_J_ceiling`, `log_ceiling` | `Logistic` | That the slope along a direction with `b` still is a whole number times `μ`, which is about rounding. |
| The row, smallest value | It is `[μ + b s] - H_ls + [g(t_se)] - [g(t_lr)]`. | Any row; and `b = 0` with a constant hazard | `smallest_row`, `hazIn_constant` | `Smallest` | |
| Lemma 5 | `g` and `χ` rise and are concave, with their bounds. | | `smallest_lemma5` | `Smallest` | |
| Lemma 6 | The tangent of minus the hazard, and the slope from the point with `H0 = 1`. | | `hazard_tangent`, `hazard_tangent_slope` | `Smallest` | |
| Lemma 7 | The three ceilings of a range. | | `range_tangent`, `range_ceiling`, `range_ceiling_from_edge` | `Smallest` | |
| Lemma 8 | The three ceilings of a window with an end. | | `window_tangent`, `window_ceiling`, `window_split`, `hazard_corner_ceiling`, `window_logs` | `Window` | |
| Lemma 9 | An exact failure on a cell whose directions leave `b` alone. | | `exact_failure_held`, `exact_failure_held_concave` | `Window` | |
| The row, normal | It is the log of an integral of `e^-(q v²/2 + μ v)` over the range less that over the window. | Any row | `normal_row` | `NormalRows` | |
| Lemma 10 | `I_AB` is convex and closed, with its gradient and steepest slope; the ceilings of a range and a window. | | `logWhole_convex`, `logWhole_closed`, `logWhole_gradient`, `logWhole_steepest`, `normal_range_ceiling`, `normal_window_ceiling` | `Normal`, `NormalRows` | |
| Lemma 11 | The normal hazard is convex, rises, and `h - z h' > 0`. | | `normal_hazard` | `NormalRows` | |
| Lemma 12 | A unit that ran from `l` to `s`. | A window without an end | `ran_on`, `ran_on_ceiling` | `NormalHazard` | |
| Lemma 13 | A unit that failed between `s` and `e`. | A window without an end | `failed_between`, `capK_eq`, `capK_ceiling`, `capSlope_level`, `capK_steepest` | `NormalHazard` | For `s = -∞` that the slope used is the *steepest*; the ceiling, which is what a proof uses, holds there too. The bound by trapezoids where the two ends are close. |
| Theorem 1 | Ceilings of the rows, times the weights, add up to one of the log-likelihood. | Any rows and weights above 0; each law by its own ceilings above | `likelihood_ceiling`, `le_of_ceiling` | `Rows`, `Cells` | |
| Theorem 2 | The cells cover the half-space, and a cut leaves nothing out. | Any number of coefficients; `b` free or held | `cells_cover`, `cells_cover_held`, `cut_points`, `cut_ways`, `cut_point_way` | `Cover` | |
| Formula (1) | A square over an interval, with any `0 < ε < 1`. | | `square_between` | `Near` | |
| Lemma 14 | Logistic: how far the second slope can move on the ellipsoid. | Any row | `ellipsoid_moves`, `ellipsoid_ends`, `zeta_bend`, `log_bend`, `varIn_falls` | `Near` | |
| Lemma 15 | Smallest value: the same. | Any row | `hazard_bend`, `hazard_bend_bound`, `range_bend`, `hazard_within`, `range_bend_bound` | `NearLaws` | |
| Lemma 16 | Normal: the same, as a covariance matrix. | Any row | `normal_bend`, `normal_bend_bound` | `NearLaws` | |
| Theorem 3 | With every second slope below 0 the log-likelihood is strictly concave there, and a mix of tangents whose slopes cancel bounds it. | | `concave_next_to_fit`, `tangent_mix_bound` | `Cells` | That a matrix has no eigenvalue at or above 0 is written as: its form is below 0 in every direction. |
| Theorem 4 | (1) A fit is short by at most the gap. (2) There is a best answer. | Any function on the half-space | `verified_gap`, `verified_exists` | `Cells` | |
| Theorem 5 | There is none. | The same | `no_highest_of_cells` | `Cells` | |

## Read this first

- The laws are written in the page's own coordinates: `(k, b)` for the logistic law, `(μ, b)` with `μ = x'k + log b` for the smallest value's, and `(b x'k, b²)` for the
  normal. `smallest_row` and `normal_row` say that the row in those is what `rowTerm` makes of the law.
- Lemmas 14 to 16 are about second slopes along any one line through the point, for one row. The sum over the rows, with the weights, is what Theorem 3 asks for as `N`.
- The computer's own arithmetic is not in Lean. The package raises each plane by a share for rounding (`Law._summed`), and the integrals of the normal law are sums there.

## Tried against the package

`surpyval/utils/covering_laws.py`, with data of every kind of row (exact, found failed, still running, between two ages; windows with no, one or two ends):

- What a row adds, as Lean has it, against `rows` of `Logistic`, `Hazard` and `Natural`: 300 numbers for each law, the same to 4e-15.
- The planes of `ceilings` against the log-likelihood at random members of random cells, half of them with a direction: 10,680 places in 450 samples, none above its plane.
- The matrix of `above` against the second derivative at random places of the ellipsoid: 2,230 places, none above it.

The way that `covering_proof.py` starts its cells and cuts them was read next to Theorem 2, and is the one that `cells_cover` and the three cuts have.

## What was found wrong on the page

Nothing so far.

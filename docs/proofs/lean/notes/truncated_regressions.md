# truncated_regressions.rst in Lean

Read: READY at 404c768fe

All lemmas, theorems and corollaries of the page. Those about the smallest value's law with windows, from Theorem 14 on, are for the Weibull regression `WeibullPH`, in the namespace `Surpyval` (see "Read this first"); the
others are in the namespace `Surpyval.TruncatedRegressions`,
in files that begin `TruncatedRegressions`; the table gives the rest of each name, or the whole name of a file with another beginning (marked `*`). A cell is `Cell` (points `P`, directions `D`, as many as one likes), a plane is its
values at the points and its slopes along the directions, and `IsCeiling c M g π π'` says that the plane is a ceiling of `g` on the part of the cell in `M`, a set
such as `b > 0`. What a row adds is `rowTerm`, made from the law's distribution function `F` and density `f`; `lawLik` is the sum.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | The tangent plane of a concave function is a ceiling. | | `tangent_is_ceiling` | `Cells` | |
| Lemma 2 | For a convex closed function the values at the points and the steepest slopes are a ceiling; the steepest slope is the same from any point. | | `corners_are_ceiling`, `steepest_everywhere` | `Cells` | |
| Lemma 3 | A row that is not an exact failure adds at most 0; a mix of two ceilings is a ceiling. | Any row | `range_adds_at_most_zero`, `mix_is_ceiling` | `Rows`, `Cells` | |
| `J_AB` | It is convex, its slope is the mean, its steepest slope is `B`. | | `J_convex`, `J_slopes`, `J_steepest` | `Rows` | |
| Lemma 4 | What a row adds under the logistic law, with `log b` 0 or 1 times. | Any row | `logistic_row` | `Logistic` | |
| Its ceilings | Those of `-ζ` (every `p` from 0 to 1), `ζ`, `J`, `-J` and `log b`. | | `zeta_is_largest`, `neg_zeta_ceiling`, `zeta_ceiling`, `J_ceiling`, `neg_J_ceiling`, `log_shape_ceiling` | `Logistic` | That the slope along a direction with `b` still is a whole number times `μ`, which is about rounding. |
| The row, smallest value | It is `[μ + b s] - H_ls + [g(t_se)] - [g(t_lr)]`. | Any row; and an Exponential, `b = 0` with a hazard constant in the age `v` | `smallest_row`; `exponential_row` | `Smallest`, `Held` | |
| Lemma 5 | `g` and `χ` rise and are concave, with their bounds. | | `smallest_lemma5` | `Smallest` | |
| Lemma 6 | The tangent of minus the hazard, and the slope from the point with `H0 = 1`. | `b > 0`, any entry; and any `b`, 0 included, with a finite entry | `hazard_tangent`, `hazard_tangent_slope`; `hazard_tangent_any` | `Smallest`, `Held` | |
| Lemma 7 | The three ceilings of a range. | | `range_tangent`, `range_ceiling`, `range_ceiling_from_edge` | `Smallest` | |
| Lemma 8 | The three ceilings of a window with an end. | `b > 0`, any entry, any start of the range, `-∞` too; and any `b`, 0 included, with a finite entry | `window_tangent`, `window_ceiling`, `window_split`, `hazard_corner_ceiling`, `hazard_corner_ceiling_start`, `window_logs`; `window_tangent_any`, `window_split_any` | `Window`, `Held` | |
| Lemma 9 | An exact failure on a cell whose directions leave `b` alone. | `b > 0`, any entry; and any `b`, 0 included, with a finite entry | `exact_failure_held`, `exact_failure_held_concave`; `exact_failure_held_any` | `Window`, `Held` | |
| The row, normal | It is the log of an integral of `e^-(q v²/2 + μ v)` over the range less that over the window. | Any row | `normal_row` | `NormalRows` | |
| Lemma 10 | `I_AB` is convex and closed (strictly convex too), with its gradient and steepest slope; the ceilings of a range and a window. | | `logWhole_convex`, `logWhole_strict`, `logWhole_closed`, `logWhole_gradient`, `logWhole_steepest`, `normal_range_ceiling`, `normal_window_ceiling` | `Normal`, `OnePeak`, `NormalRows` | |
| Lemma 11 | The normal hazard is convex, rises, and `h - z h' > 0`. | | `normal_hazard` | `NormalRows` | |
| Lemma 12 | A unit that ran from `l` to `s`. | A window without an end; late entry or none | `ran_on`, `ran_on_ceiling`; `ran_on_start`, `ran_on_start_numbers`, `ran_on_start_line` | `NormalHazard`, `Held` | |
| Lemma 13 | A unit that failed between `s` and `e`. | A window without an end | `failed_between`, `capK_eq`, `capK_ceiling`, `capSlope_level`, `capK_steepest` | `NormalHazard` | For `s = -∞` that the slope used is the *steepest*; the ceiling, which is what a proof uses, holds there too. The bound by trapezoids where the two ends are close. |
| Theorem 1 | Ceilings of the rows, times the weights, add up to one of the log-likelihood. | Any rows and weights above 0, each law on cells in its own coordinates | `likelihood_ceiling` (logistic, `(k, b)`), `small_likelihood_ceiling`, `normal_likelihood_ceiling`, `exponential_likelihood`, `coordinates_reach_all`, `le_of_ceiling` | `Rows`, `Held`, `Cells` | |
| Theorem 2 | The cells cover the half-space, and a cut leaves nothing out. | Any number of coefficients; `b` free or held | `cells_cover`, `cells_cover_held`, `cut_points`, `cut_ways`, `cut_point_way` | `Cover` | |
| Formula (1) | A square over an interval, with any `0 < ε < 1`. | | `square_between` | `Near` | |
| Lemma 14 | Logistic: how far the second slope can move on the ellipsoid. | Any row | `ellipsoid_moves`, `ellipsoid_ends`, `zeta_bend`, `log_bend`, `varIn_falls` | `Near` | |
| Lemma 15 | Smallest value: the same. | Any row with `b > 0`; and an Exponential, `b` held at 0, from a finite age | `hazard_bend`, `hazard_bend_bound`, `range_bend`, `hazard_within`, `range_bend_bound`; `exponential_bend` | `NearLaws`, `Held` | |
| Lemma 16 | Normal: the same, as a covariance matrix. | Any row | `normal_bend`, `normal_bend_bound` | `NearLaws` | |
| Theorem 3 | With every second slope below 0 the log-likelihood is strictly concave there, and a mix of tangents whose slopes cancel bounds it. | | `concave_next_to_fit`, `tangent_mix_bound` | `Cells` | That a matrix has no eigenvalue at or above 0 is written as: its form is below 0 in every direction. |
| Theorem 4 | (1) A fit is short by at most the gap. (2) There is a best answer. | (1) any function, (2) any continuous one, on `b > 0` or on any set of parameters, such as all `k` with `b` held; the log-likelihoods are continuous | `verified_gap`, `verified_exists`; `verified_gap_any`, `verified_exists_any`; `likelihood_continuous`, `exponential_likelihood` | `Cells`, `Held` | |
| Theorem 5 | There is none. | Any function, on the same sets | `no_highest_of_cells`; `no_highest_of_cells_any` | `Cells`, `Held` | |
| Lemma 17 | The slopes of a row as sums of parts, and between which numbers each part is on a cell. | Any row, the three laws, an Exponential too; ages at least 0 where the page asks it; the least `b` of a cell may be 0 | `logistic_slopes`, `logistic_parts`; `smallest_slopes`, `smallest_parts`, `start_least`, `exponential_slope`; `normal_slopes`, `normal_means_fall`, `means_finite`, `ran_on_slopes` | `Slopes` | |
| Lemma 18 | The slopes far out, by groups. | Logistic and smallest value, as there | `logistic_tail_up`, `logistic_tail_down`, `oneLess_between`, `smallest_tail`, `smallest_slope_tail`, `slope_by_groups` | `Tails` | |
| After Lemma 18 | The two criteria by which a slope is above 0 all over a cell, and the finitely many numbers that decide the second with one covariate. | | `above_by_one_group`, `above_by_sides`, `stretch_above`, `beyond_above` | `Tails` | |
| Theorem 6 | (a) A rule that explains every row and an exact failure: no upper limit; a rule with room and no exact failure: as near to 0 as one likes. (b) A mix of the covariates that pushes no unit against its row: it rises for ever. No best answer. | Any rows and windows, the three laws | `no_limit_if_rule`, `none_if_rule_with_room`, `rises_along`, `none_if_one_way` | `None` | |
| Lemma 19 | An exact failure adds at most `C + log(1 + b) + log(1 + abs(z_s))`. | The three laws | `exact_adds_at_most` | `Bounds` | |
| Theorem 7 | Three things that are enough for a best answer. | Any rows and windows, the three laws | `best_of_three`, `level_compact` | `Enough` | |
| Corollary 1 | Exact both ways: there is one exactly if no rule explains every row. | The same, with units without a window that tell the covariates apart | `best_iff_no_rule` | `Enough` | |
| Corollary 2 | Late entry only. | The three laws | `best_late_entry` | `Enough` | |
| Corollary 3 | No windows: exact both ways. | The three laws | `regression_best_iff_no_windows` | `Enough` | |
| Theorem 8 | With the shape held 1 of Theorem 7 is enough, and without windows it is exact. | Any shape held above 0 and any of the three laws; an Exponential is `smallF` with 1 | `held_best_of_one`, `held_none_if_one_way`, `held_best_iff` | `Enough` | |
| Theorem 9 | Zero-inflated: a sum of two log-likelihoods without a common parameter, best exactly if both are, and the first is concave. | Any of the three laws and links | `zero_splits`, `zero_best_iff`, `zero_short_by`, `binary_concave` | `Zeros` | |
| Theorem 10 | A point with the slope 0 is higher than every other: (a) smallest value, failures and running units with late entry; (b) normal, failures in any windows; (c) no windows. | As there | `one_peak_followed`, `one_peak_normal`, `one_peak_no_windows`, `one_peak` | `OnePeak`, `Climb` | |
| Corollary 13 | With the shape held the log-likelihood of (a) is strictly concave. | Any shape held above 0 | `one_peak_held` | `OnePeak` | |
| Theorem 11 | Exactly when there is a best answer: no mix as in Theorem 6 (b), no rule, and a rise from the best law at the edge, if there is one. | (a) smallest value, failures and running units with late entry; an Exponential, by the first alone; (b) normal, failures in any windows | `late_best_iff`, `late_edge_is_the_limit`, `exponential_late_best_iff`; `normal_edge_best_iff`, `edge_is_the_limit`, `edgeRise_is_the_slope` | `EdgeSmall`, `LateBest`; `Edge`, `EdgeNormal`, `EdgeBest` | |
| Theorem 12 | There are regressions with a covariate whose likelihood has more than one peak. | For each of the three laws, and as many peaks as one likes: units found failed and units still running, whole counts, some in windows shut at both ends | `more_peaks`, `more_peaks_three_laws` | `Pins`, `MorePeaks` | (Other data than the page's.) |
| Theorem 13 | A climb goes to the best answer. | The kinds of Theorem 10 with 1 to 3 of Theorem 7, or as under Theorem 11; any smooth parameters | `climb_to_best_of_three`, `climb_arrives`; `late_climb_arrives`, `normal_climb_arrives` | `Climb`, `LateBest`, `EdgeBest` | |
| Theorem 14 | No flat way and no window with an upper end: there is a best answer if no rule explains every row and no mix is as in Theorem 6 (b), and with a failure at a known age only then. | Weibull, any rows | `ph_best_of_no_way`; that there is none with such a mix: `none_if_oneSided_any` | `EveryLimit`*, `LateEntryAny`* | |
| Corollary 4 | One unit watched from the start that failed at a known age is enough for that. | Weibull | `ph_best_iff_one_from_start` | `LateEntryAny`* | (With a range from an age after the start in its place: `ph_best_of_no_way`.) |
| Corollary 5 | Units in groups: when there is no flat way. | Weibull | `flat_way_of_groups` | `Curve` | |
| Theorem 15 (a) | Every unit came late: at the shape 0 the log-likelihood is strictly concave with one highest point, and there is a best answer exactly if some regression reaches it. | Weibull | `edge_strictly_concave`, `edge_one_best`, `ph_best_iff_reaches_edge` | `Even`, `LateEntryAny`* | |
| Theorem 15 (b), (c) | A slope above 0 there is enough, and is not needed. | Weibull; the page's sample | `ph_best_of_rises`, `edge_falls_yet_best` | `LateEntryAny`*, `LateSample` | |
| Theorem 16 | No rare way and no flat way, any windows. | Weibull | `ph_best_of_no_way` | `EveryLimit`* | |
| Corollary 6 | Groups with a unit each that is not right truncated. | Weibull | `groups_best_iff_no_rule` | `Groups`* | |
| Theorem 17 | Groups, any windows: the curve has a highest point, and there is a best answer exactly if the middles are as they should be there. | Weibull | `shapeBest_highest`, `groups_best_iff`, `shapeBest_groups` | `Groups`* | |
| Corollary 7 | One sample of right truncated failures: a sum above 0 is enough, and is not needed. | Weibull; the page's sample | `right_only_best`, `right_only_not_needed` | `RightOnly` | |
| Corollary 8 | The same as Theorem 17 with the shape held. | Weibull | `best_at_shape_iff` | `Groups`* | |
| Lemma 20 | The way behind a sequence. | | `way_behind` | `EveryLimit`* | |
| Theorem 18 | Every limit, smallest value: (a), (b), (c), and finitely many ways. | Weibull, any rows, full rank | `way_is_limit`, `runs_off_to_a_way`, `ph_best_iff_reaches_every_limit`, `finitely_many_ways` | `EveryLimit`* | |
| Corollary 9 | Units in groups, whenever they came; the curve falls to minus infinity; with late entry it goes to its value at the shape 0. | Weibull | `groups_best_iff_any`; `curveAt_falls` (any covariates), `shapeBest_to_zero`, `curveAt_continuous`, `curveAt_highest`, `late_groups_best_iff` | `EveryLimit`*, `Curve` | |
| Corollary 10 (a), (b) | One covariate that is a number: when there is no rare way; the three limits, and the two curves that decide. | Weibull; in (b) every unit was alive at some age and its window has an upper end, which is a little more than the page's failures | `line_no_rare_way`, `line_best_iff_no_rule`; `line_rare_limits`, `line_best_iff` | `Line` | |
| Corollary 10 (c) | Two signs that are enough, and are not needed. | Weibull; the page's sample | `line_best_of_next`, `line_best_of_all_rare`, `line_sign_not_needed` | `Line`, `Middle` | |
| Corollary 11 (a), (b) | A rule and no failure at a known age: none if the rule has room; without windows none, but for one kind of data, and then never a single one. | Weibull | `none_if_rule_loose`; `rule_no_windows_none`, `rule_tight_never_single`, `rule_tight_example` | `EveryLimit`*, `Rule` | |
| Corollary 11 (c) | With late entry there can be one. | Weibull; the page's two samples | `rule_yet_best`, `rule_yet_best_covariate` | `RuleBest` | |
| Theorem 19 | The logistic law's limits, of the tail ways, the flat way and the steep ways: (a) each is reached, (b) the log-likelihood runs off to nothing higher, (c) there is a best answer exactly if some regression reaches them all. | Any rows, full rank | `logistic_limits_reached`, `logistic_runs_off`, `logistic_best_iff_reaches` | `WayRows`, `FlatRows`, `Steep`, `EveryLogistic` | |
| Theorem 20 | The same for the normal law, with the exponential and the steep ways. | Any rows, full rank, no mix as in Theorem 6 (b) | `normal_limits_reached`, `normal_runs_off`, `normal_best_iff_reaches` | `NormalFar`, `NormalRates`, `Steep`, `EveryNormal` | |
| Corollary 12 | Two groups of ten failures at known ages, and neither the LogNormal nor the LogLogistic has a best answer. | The page's data | `takeover_lognormal_none`, `takeover_loglogistic_none`, `takeover_data` | `Takeover` | |
| Theorem 21 | With late entry only: `K` groups, a best answer and `K` peaks at least. | Weibull, for every `K` | `group_peaks`, from `bump_flat`, `bump_line`, `bump_up` | `Bump`, `GroupPeaks` | |
| Lemma 21 | The corners are enough, and how many equalities they have. | Rare, flat and steep ways of the Weibull; tail ways of the logistic law; steep ways of the logistic and the normal law | `corners_enough`, `corner_vectors`, `corner_vectors_cone`; `rare_corners_enough`, `flat_corners_enough`, `steep_corners_enough`; `tail_corners_enough`, `logistic_rule_corners_enough`, `normal_rule_corners_enough`; and `..._vectors` for each | `Corners`, `CornersPH`, `CornersLaws` | |

## Read this first

- From Theorem 14 to Corollary 11, and in Theorem 21, the rows are those of `WeibullPH` (`PHRow`): ages from 0 on, "watched from the start" is a window from the age 0, and the shape is `b`. A Gumbel regression on ages of any sign has
  the same likelihood, but for a constant, as the Weibull on their exponentials. That step is not written in Lean.
- Theorem 12 is proven with other data than the page's, those of Theorem 8 of `counting_peaks.rst` and a second group of two units, and says more: for each of the three laws there is no limit to the number of peaks.
- In Theorems 12 and 21 a peak is told by a closed strip of shapes: a parameter inside it is as high as any other of the strip, and higher than all at its two ends. The strips do not meet. `more_peaks_three_laws` has them as local maxima.
- In Theorem 21 the group has 7.73 units found failed and 4.5 running, where the page has 10 and a number between 4 and 5. The first is chosen so that the slope at the shape 0 is exactly 0, and no such number has to be looked for.
- In the first sign of Corollary 10 (c) Lean asks that the curve of the end is highest at a rate above 0, where the page asks `G > 0` for the end's covariate. That the second gives the first is the step of `best_at_shape_iff`.
- In Lemma 21 a bound on the limits of the corners is a bound on those of all ways, for every bound: that is what "the least upper bound is the same" says. For the rare and the tail ways it holds at each shape by itself.
- The laws are written in the page's own coordinates: `(k, b)` for the logistic law, `(μ, b)` with `μ = x'k + log b` for the smallest value's, and `(b x'k, b²)` for the
  normal. `smallest_row` and `normal_row` say that the row in those is what `rowTerm` makes of the law.
- An Exponential is there twice, as on the page: with `v` the age and `b` held at 0 for the ceilings (`expTerm`), and with `v` the log age and `b` held at 1 for the theorems about the rows.
- In Lemma 10 "the largest value on the ages" is the least upper bound over the ages between the two ends (`IsLUB`), the same number.
- `normal_bend_bound` asks that the integrals of the upper matrix are finite, for the lower one too. Where they are not, the page's upper matrix says nothing.
- In Lemma 17 the bounds of a slope are the sums of those of its parts; adding them up is left to the reader. On a cell that goes on for ever in `b` the largest numbers are the plain ones: `p ≤ 1`
  and a mean at most the end of its stretch (`J_slopes`).
- In Theorem 11 "the laws at the edge" are `lateSum` at `b = 0` and `normalSum` at `q = 0`. That these are the limits of the log-likelihood, and that `lateRise` and `edgeRise` are its slopes there, are
  theorems too (`late_edge_is_the_limit`, `late_slope`, `edge_is_the_limit`, `edgeRise_is_the_slope`). For the normal law `EdgeLaw` says that the law has a finite integral in every window.
- In Theorems 19 and 20 "not above the least upper bound of the limits" is: not above any number that no limit is above. So with no way at all the log-likelihood can only fall to minus infinity.
  The share under `e^(b v)` is in closed form (`expShare`, by `e^(b v)` at the ends), that under `e^(-b v)` is the same with the ages turned round (`turned`), and the share under `e^(-H v)` is
  the row of the normal law at `q = 0` (`normalRow`).
- "Rule", "starts inside" and "ends inside" are `Agrees`, `StartsInside` and `EndsInside`: an exact failure always starts inside its window, and ends inside it unless it is at its end.
- The three laws are one in Theorems 6 to 9: a law whose log density has a slope that falls strictly, is 0 at 0 (`Peaked`) and is at most `1 + abs(z)` (`Tame`). `small_tame`, `logis_tame` and
  `norm_tame` say that the three are such.
- "One in front" of the covariates is asked for only where it is used: some mix of the covariates is 1 for every row (Theorem 10 (a), Corollary 13), or there is one covariate at least (Corollary 1).
- Lemmas 14 to 16 are about second slopes along any one line through the point, for one row. The sum over the rows, with the weights, is what Theorem 3 asks for as `N`.
- The computer's own arithmetic is not in Lean. The package raises each plane by a share for rounding (`Law._summed`), and the integrals of the normal law are sums there.

## Tried against the package

`surpyval/utils/covering_laws.py`, with data of every kind of row (exact, found failed, still running, between two ages; windows with no, one or two ends):

- What a row adds, as Lean has it, against `rows` of `Logistic`, `Hazard` and `Natural`: 300 numbers for each law, the same to 4e-15; and 400 rows of an Exponential, with `b = 0`, to 1e-15.
- The planes of `ceilings` against the log-likelihood at random members of random cells, half of them with a direction: 10,680 places in 450 samples, none above its plane.
- The slopes of the logistic law, as Lean has them, against `slopes`: 400 rows, the same to 4e-16. `slope_ranges` of the three laws at random places of random cells: 155,860 bounds, no
  slope outside; and `tails` for the logistic and the smallest value's law, 4,380 numbers `c_g`, none outside.
- The matrix of `above` against the second derivative at random places of the ellipsoid: 2,230 places, none above it.

- The page's examples, with the package's Weibull: Corollary 11 (c) -3.3924 and -7.193, Theorem 15 (c) -5.811, Corollary 7 32.331, Corollary 10 (c) -14.974, as on the page. On the data of Corollary 12 `LogNormalAFT.fit` refuses, as there is no
  finite maximum, and `AFT(LogLogistic).fit` warns that its search ran off.

The way that `covering_proof.py` starts its cells and cuts them was read next to Theorem 2, and is the one that `cells_cover` and the three cuts have.

## What was found wrong on the page

No theorem is false. Two sentences could be better:

- After Theorem 12: "How many there can be for the smallest value's and the normal law is not known." There is no limit: Theorem 21 has it for the smallest value's law with as many groups, and Theorem 8 of `counting_peaks.rst` for both laws on
  one sample. `more_peaks` proves it with two groups. The bullet on the number of peaks in "What is open" names only the smallest value's law as not bounded; the normal law is not bounded either.
- Theorem 6 (a), second half ("comes as near to 0"), should say that no row is an exact failure, as its proof does: one at the very end of its window agrees with a later time, with room, and what it adds has no upper limit.

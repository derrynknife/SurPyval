# degradation_joint.rst in Lean

Read: READY at 23bd42e1a, and what the code does under Theorem 16 at a25ec8634 (since 23bd42e1a the files of the joint models changed only in that helpers are lemmas), but for what is later and not yet read: Theorem 8 both happen, Theorem 9 `wiener_two_best`, Theorem 11 convergence and the fit in hand, and Theorem 26 convergence and in plain words.

Files `SurpyvalProofs/Degradation*.lean`, each with the namespace `Surpyval.<File>`. `ι` is the set of rows, `Fin q → ℝ` a point of
the stresses or of their coefficients, `⬝ᵥ` their product.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | A continuous function that every way out sends to infinity has a least value, and what is as low as a place is closed and bounded | closed and open sets | `least_on_closed`, `least_on_open`, `least_of_ways_out` | DegradationLimits | |
| Lemma 2 | A sum of `T` exponentials has at most `T - 1` zeros | any | `exponentials_zeros` | DegradationLimits | |
| Lemma 3 | `rho` is convex, falls, its slope rises from -1 to -1/2, `rho v + v / 2` falls to `log sqrt(2 pi)` | any shape | `gamma_rho_hasDerivAt`, `gamma_rho_slope_rises`, `gamma_rho_slope_left`, `gamma_rho_slope_right`, `gamma_rho_convex`, `gamma_rho_falls`, `gamma_rho_stirling`, `gamma_rho_ge`, `gamma_rho_left` | DegradationGammaShape | |
| Lemma 4 | The negative log-likelihood of a gamma process in its parts, each but one at least 0 | any stresses, increments of 0 | `gamma_in_parts`, `gamma_parts_nonneg` | DegradationGamma | |
| Lemma 5 | The chance of a small gamma increment falls at a known rate | any shape | `gamma_chance_small` | DegradationGammaChance | |
| Theorem 1 | A gamma process has a best answer if and only if the data are not noise-free and have no standstill | any stresses that span, increments of 0 | `gamma_best_iff`; without a limit `gamma_no_limit_if_noise_free`; `gamma_none_if_standstill`; in plain words `gamma_plain_best_iff` | DegradationGammaBest, DegradationGammaExists, DegradationGammaPlain | |
| Theorem 2 (a) | One peak at most, and no other point with a slope of 0 | no stress, no increment of 0 | `gamma_plain_one_flat`, `gamma_plain_one_peak` | DegradationGammaPlain | |
| Theorem 2 (b) | With one covariate there can be two peaks, and two that are equally good | the increments 1, 4, 1 over the times 1, 6000, 1 at the stresses -1, 0, 1 | `gamma_two_peaks` | DegradationGammaPeaks | the numbers of the page's own example, which are a computation; those of Lean are other data, on which two answers are the best |
| Theorem 3 | A climb converges to the best answer from any start | no stress, no increment of 0, rates not all the same | `gamma_climb_arrives`; Theorem P4 on any space `climb_arrives` | DegradationClimb | the climb is in `(log alpha, log beta)` |
| Theorem 4 | A ceiling of what other parameters can gain | no stress, no increment of 0 | `gamma_plain_ceiling`, `gamma_plain_entropy_pos` | DegradationGammaPlain | |
| Theorem 5 | The floor over a simplex, from its corners | any stresses, no increment of 0 | `gamma_cover_whole`; its parts `gamma_entropy_floor`, `gamma_cover_simplex`; the cost with the best rate `gamma_cover_cost` | DegradationGammaFar, DegradationGammaFloor, DegradationGammaCover | |
| Theorem 6 | The floor outside a simplex, from its boundary | any stresses, no increment of 0 | `gamma_cover_outside` | DegradationGammaFar | |
| Theorem 7 | The floor over a triangle and outside a box | increments of 0, no stress | `gamma_zero_part_convex`, `gamma_rest_convex`, `gamma_zeros_triangle`, `gamma_zeros_outside` | DegradationGammaZeros | |
| Lemma 6 | The best drift and variance at each `g`; none if `S = 0` | any stresses | `wiener_best_at_clock`, `wiener_no_limit_if_exact` | DegradationWiener | |
| Theorem 8 | When a Wiener process has a best answer | any stresses that span | `wiener_none_if_exact`, `wiener_none_if_unbalanced`, `wiener_best_if_balanced`, `wiener_best_iff` | DegradationWienerExists | |
| Theorem 9 | One peak without stress; with one covariate at most `M / 2`, and there can be two, and two that are equally good | no stress; one covariate | `wiener_one_peak`, `wiener_peaks_le`, `wiener_two_peaks`, `wiener_two_best` | DegradationWienerPeaks, DegradationWienerTie | the page's number 21.8926, a computation: Lean says that there is such a number between 12 and 60 |
| Theorem 8, the text under it: both happen in (c) | In (c) there can be a best answer and there can be none | the increments 1/10, 1, 0 at the stresses 0, 1, -1, and 1/10, 1, 1, 0 at 0, 1, 2, -3 | `wiener_both_happen` | DegradationWienerBoth | |
| Theorem 10 | The floor over a simplex and outside one | any stresses | `uPart_convex`, `hPart_convex`, `wiener_cover_simplex`, `wiener_cover_outside` | DegradationCovers | |
| Theorem 11 (a) | The log-likelihood of a destructive test is concave in `(a, c, b)` | exact, at least, at most; Normal, LogNormal (through the logs), Logistic, Gumbel, GumbelLEV: `breaks_responses` | `breaks_concave` | DegradationBreaks | |
| Theorem 11 (b) | With an exact row there is a best answer if and only if no direction is free, and only one | the same, two times or more | `breaks_best_iff`, `breaks_best_unique`, `breaks_none_if_free`; in plain words `breaks_exact_off_path` | DegradationBreaksBest, DegradationBreaks | |
| Theorem 11 (c) | With none, if and only if besides the slope in `b` at the best point with `b = 0` is above 0 | the same | `breaks_censored_best_iff`, `breaks_censored_unique`, `breaks_slope_in_b` | DegradationBreaksBest | |
| Theorem 11, the text under it | Fewer than three rows never have a single best answer | the same | `breaks_two_rows` | DegradationBreaksBest | |
| Theorem 11, all at one time | All units broken at one time, or all readings censored at levels on one path: a best answer is never the only one | the same | `breaks_never_single` | DegradationBreaksBest | |
| Theorem 11, peaks and convergence | One peak at most; a climb with `b > 0` converges, with no exact row from any start above the best with `b = 0` | the same | one best answer: `breaks_best_unique`, `breaks_censored_unique`; `breaks_climb_arrives`, `breaks_censored_climb_arrives`, by Theorem P4 on an open set, `climb_arrives_in` | DegradationBreaksBest, DegradationBreaksClimb, DegradationClimb | |
| Theorem 11, the fit in hand | Theorems P5 and P6 with `d = 3` | the same | `breaks_ceiling` (Theorem P5) | DegradationBreaksClimb | Theorem P6 is `fit_gap` of FirstPageCeiling, for any concave function and any number of parameters; it needs `breaks_concave` alone |
| Theorem 12 (a) | A path through every exact reading, on the right side of the others, leaves none | Weibull, LogLogistic | `positive_none_if_path` | DegradationPositive | |
| Theorem 12 (b) | Exact readings on no one path, at two times or more, and none "at most" outside them: there is one | the same | `positive_best_inside` | DegradationPositiveBest | |
| Theorem 12 (c) | With two times in all there is one peak at most | the same, with an exact reading | `positive_two_one_peak` | DegradationPositiveTwo | |
| Theorem 26 (a) | A closed path that explains every row leaves none | Weibull, LogLogistic, any exact reading | `positive_none_if_explained`, `positive_no_limit_if_explained` | DegradationPositive | |
| Theorem 26 (b) | Nor is there one where the path can turn about the exact readings | the same | `positive_none_if_turns` | DegradationPositive | |
| Theorem 26 (c) | Else, without an open end, there is one | the same | `positive_best_without_end`; what is left at the edges `positive_edges` | DegradationPositiveBest | |
| Theorem 26 (d) | With open ends each `M_e` is reached, once, and there is one if and only if some path does as well as every `M_e` | the same | `positive_side_best`, `positive_best_iff` | DegradationPositiveSide, DegradationPositiveEnds | |
| Theorem 26 (e) | The slope `D_e` at the greatest `M_e` that is enough; with three times and both ends open it is above 0 | the same | `positive_weibull_if_rises`, `positive_loglogistic_if_rises`, `positive_loglogistic_at_one`, `positive_three_both_open`; that slope is what it is called: `endSlope_is` | DegradationPositiveEnds | |
| Theorem 26 (f) | With three times none if `D_e ≤ 0` | the same | `positive_three_none` | DegradationPositiveEnds | |
| Theorem 26, the text under it: no exact reading | A closed path strictly on the right side of every row leaves none | the same, no exact reading | `positive_none_if_all_censored` | DegradationPositive | |
| Theorem 26, the text under it: convergence | A climb converges where (b) and (c) of Theorem 12 hold | the same, two times in all, an exact reading, a best answer | `positive_two_climb_arrives` | DegradationBreaksClimb | the climb is in `(a, c, b)` with `a + c φ = -b log α`, which is the page's `(-b log α₁, -b log α₂, b)` but for a linear change |
| Theorem 26, in plain words | The short rule for three times and a Weibull response | the same, a best line for the readings at the other two times | `positive_three_rule`; one half for a LogLogistic response as well: `positive_three_rule_none` | DegradationPositiveRule | |
| Theorem 13 | There is always a best path that is linear in its parameters; the only one exactly where the columns are independent, for the four paths with as many different times as parameters | linear, logarithmic, Lloyd-Lipow, quadratic | `linear_path_best`, `linear_path_only_iff`, `linear_path_times`, `powers_independent_iff` | DegradationLinearPaths | |
| Theorem 14 | A best exponential path, at most `m (m - 1) / 2` peaks, and two can be equally good; the same for a power path | readings above 0, any number at a time | `exp_path_best`, `exp_path_peaks`, `exp_path_two_best`, `power_path` | DegradationExpPaths | the numbers of the example (1.0028 at 2.87, and the peak at 0), which are a computation |
| Theorem 15, Michaelis-Menten | A best path where one is below both limits; there can be none; at most `2 m - 3` peaks, `(3 m - 4) / 2` with readings above 0 | times above 0 | `mm_path_best`, `mm_path_none`, `mm_path_peaks`, `mm_path_peaks_pos` | DegradationCurvedPaths, DegradationCurvedPeaks | |
| Theorem 15, offset exponential | The same with its three limits; none where the middle one of three readings is the highest or the lowest; at most `(m² (m + 1) + 2 m - 2) / 4` peaks | any times | `offset_path_best`, `offset_path_none`, `offset_path_peaks` | DegradationOffset, DegradationOffsetPeaks | |
| Theorem 16 | The angle between the readings and the path turns at no more than `Λ` | the four paths | `angle_exp_path`, `angle_power_path`, `angle_mm_path`, `angle_offset_path`; the general step `angle_lipschitz`; the least squares `least_squares_angle` | DegradationAngleRates, DegradationAngles | |
| Under Theorem 16, what the code does | Beyond the cells the angle is next to that of a limit; no path has a sum of squares below `‖y‖² sin² m`, so none is more than `n log(here / sin m)` better; and there is a best path where the limits are farther | the four paths, `y` less its mean for the offset one | the ends `exp_path_end`, `offset_path_end`, `mm_path_end_low`, `mm_path_end_high`; the cover `exp_path_cover`, `power_path_cover`, `mm_path_cover`, `offset_path_cover`; the gap `path_gap`; a best path `exp_path_best_by_ends`, `mm_path_best_by_ends`, `offset_path_best_by_ends` | DegradationPathCover | the arithmetic of the computer (rounding) in the angles at the middles; the ends and the best path of a power path are those of the exponential one in `log x` |
| Theorem 17 | The restricted likelihood has a highest point over `s > 0` and all covariances | any designs with independent columns, `z` that span | `reml_best`; with `R = 0` there is no limit: `reml_no_limit` | DegradationRemlExists, DegradationRemlNone | |
| Theorem 18 | None where a marker is without noise | any joint model: several markers, links, failure modes, a proportional hazard or a clock, late entry and right truncation, any correlations | `joint_none_without_noise` | DegradationJointNoise | |
| Theorem 19 (a) | None where the hazard's covariates separate the items | several modes, no late entry nor truncation | `joint_none_separated` | DegradationJointSeparation | it asks that the likelihood is finite at the parameters in hand; where the rows settle (Lemma 7) it always is |
| Theorem 19 (b) | None where one law puts every failure at its own age | several modes, late entry and right truncation | `joint_none_one_law` | DegradationJointOneLaw | |
| Theorem 19, two stages | (a) and (b) for the lives, each given one path | the same | `joint_two_stage_none_separated`, `joint_two_stage_none_one_law` | DegradationJointSeparation, DegradationJointOneLaw | |
| Lemma 7 | What a life adds is at most a multiple of 1 and the sizes of the path parameters for a failure at a known age, and at most 1 else | several modes, both ways | `joint_life_le`; a row with a continuous slope is as it asks: `smooth_settles` | DegradationJointDensity | |
| Theorem 20 | With the lifetime's parameters held in a bounded set the others cannot run off, and there is a best answer | several markers and modes, no late entry nor truncation | `joint_marker_held`, `joint_best_held` | DegradationJointRunOff, DegradationJointHeld | |
| Theorem 21 | A peak that is seen through a known error is one | any | `peak_seen_through_an_error` | DegradationLimits | |
| Theorem 22 | None where the last one seen failed, `2 k > n` | one mode, a proportional hazard, a link on the value, late entry and right truncation | `joint_none_last_failed` | DegradationJointLastFailure | |
| Theorem 23 | None where more items failed at one age than speak against it | one mode, both ways, `β = 1` | `joint_none_ties` | DegradationJointTies | |
| Theorem 24 | A way to the threshold on which the likelihood stays above a number above 0 | one mode, a proportional hazard | `joint_threshold_never_out`, `thresholdWay_held` | DegradationJointNeverOut | |
| Theorem 25 | None where all known ages of failure are one | as Theorem 22 | `joint_none_one_age` | DegradationJointOneAge | |

**Definitions, and what they are in the package.** `gammaLogLik` is the density of `Gamma(alpha dtau, beta)` for an increment above 0 and
the chance of at most `d` for another (`_gamma_neg_ll`); `wienerLogLik` has the variance `v = sigma^2` (`_wiener_neg_ll`); `breakLogLik` is that of a
response with the location `beta0 + beta1 phi` and the scale `sigma`, and `posLik` that of a response with the scale `beta0 + beta1 phi` and the
shape `b` (`DestructiveDegradation._neg_ll`). In Theorems 5 and 6 "greatest" and "least" are any numbers at least, or at most, as great; the simplex is any
set of corners, or any set with a boundary. Theorem 26's `M_e` is the log-likelihood of the rows at other times on the paths `m |phi - phi_e|`, which is what
the page's sample of the `u_i`, less the logs, is. A *peak* is a place that is no worse than all near it (`IsLocalMax`) in the theorems of the
gamma process, of a destructive test and of Theorem 14, and one that is better than all others near it for a Wiener process (`IsWienerPeak`) and in Theorem 15
(`IsFitPeak`, `IsOffPeak`): `Q` can be level, and on some data every `b` of a Michaelis-Menten path is as good. `remlCost` is twice `neg_reml` of
`population._reml_pieces`: the logs of the determinants of the covariances and of the information, and the squares about the best fixed effects.

**The joint models.** `jointLikelihood` (DegradationJointModel) is the product over the items of `jointSeen / jointChance`: the integral over the item's
varying path parameters, normal with the mean `B z` and the covariance `𝒟` (`multivariateGaussian`), of the normal density of its readings times what its life
adds, over the chance of being in the data. It is a number of `[0, ∞]`. An item whose right truncation is before its entry is not ruled out: it is in no data. A reading holds its marker, its rows and its value; a life is a failure at a known age, one in an interval (each by a known
failure mode or not), or still running; what the hazard follows is given by the rows of each link at every age, whatever the link is. The marker's centre is left out: it is a
change of the scale. In Theorems 22 to 25 the link `l₀` has the rows `1` and `t` in the start and the slope (`Straight`), and everything else that varies, is read or is followed is as it likes: it
is given a variance as near 0 as is needed, or no coefficient. "No upper limit" is over covariances that are not singular (`Inside`), so the closed set has none either; Theorem 18's are the unit
matrix, so it is as true with `random_effects="diagonal"`. `Steady` (measurable, bounded up to every age) is so for the value, the slope and the area of a polynomial or a spline, with weights or a lag; not for the
value of a Lloyd-Lipow path, which only Theorems 18 and 19 (b) allow. In Theorem 20 `𝓜` can be any items whose readings determine their paths, and `R_l > 0` and "determine `C_l`" are said without the least
squares (`Noisy`, `FixesShared`): the two are the same. "Goes to 0" is said with `ε` and `R`, uniformly over the lifetime's parameters in the bounded set. The proof is another than the page's: by single coordinates
of the paths, without the determinants.

**Tried against the package**, with a few lines of Python:

- on 400 random samples of 2 to 8 increments with none to two covariates the log-likelihoods of the gamma and the Wiener process are those of the
  package to 3.3e-15 and 4.0e-16 (relative);
- on 600 of the seven responses that of a destructive test is the package's to 1.0e-11 or better;
- on 585 small samples of the gamma process, half of them noise-free or with a standstill on purpose, the package never says other than Theorem 1: it proves
  the 262 and the 174 that it settles, and leaves open 149 that the theorem settles;
- on 1355 destructive samples with whole numbers the package's answer for a Normal response is that of Theorem 11 (b) each time, and for a Weibull one that of
  Theorem 26 (a) to (c) each time (1247 samples; 108 have an open end);
- on 300 random populations `remlCost` is twice the package's `neg_reml` to 7.6e-15; `Λ` of Theorem 16 is `_Curve.speed` of `_path_proof.py`, read side by side;
- on 24 random joint models of 14 items (both ways, links on the value, the slope and the area, two failure modes, late entry, right truncation, intervals) at random parameters `jointLikelihood`, by
  quadrature of its own, is the package's log-likelihood to 2.1e-8 at worst and 2.2e-12 at the middle one.

**Found wrong on the page:** Theorem 12 (c) asked for no exact reading. Without one there can be a whole curve of highest points: "at least 5" and
"at most 5" at one time, "at least 3" and "at most 3" at the other. The page now says "and an exact reading". No answer of the package rests on it
(`_destructive_proof.py` has the condition).
Two sentences by Theorem 19 said a little more than is so: in (a) the item with a number below 0 must have been seen past the age 0 (the package takes no other), and with several failure modes the likelihood of a joint
model is a product only given the paths. The theorem holds with several modes all the same, and that is what is proven.

**General lemmas that another page could use:** for joint models and other integrals over normal laws `multivariateGaussian_eq_map` (a normal law with the covariance `A Aᵀ`), `near_paths`, `two_then_rest`, `gauss_square`, and `combination`
(a linear function that is 0 where others are is a combination of them, DegradationJointMarginal); `cum_hasDerivAt` and `part_le_one` for a hazard that need not be continuous; `solved_of_nearly_solved` (finitely many linear inequalities that can be met as nearly as one likes can be
met) and `least_multiple_of_norm` (DegradationInequalities); `climb_arrives` (Theorem P4 for any smooth function whose good places are compact, DegradationClimb);
`log_integral_convex` (DegradationGammaZeros); `tangent_below`, `no_lower_beyond`, `meets_boundary` (DegradationCovers); `rises_somewhere` and `part_le`, by which every
law with a log-concave density falls at least like an exponential (DegradationBreaks); `highest_of_bound` (DegradationPositiveSide); and for the gamma function
`gap_gt`, `gap_lt`, `mul_gap_anti` (`1/2 < k (log k - psi k) < 1`, and it falls) and `psi_slope_gt` (DegradationGammaShape).

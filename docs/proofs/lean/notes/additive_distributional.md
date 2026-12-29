# additive_distributional.rst

Read: READY at efe78cd7c

Names begin with the model: `additive_…`, `line_…`, `exponential_…`, `rayleigh_…`, `window_exponential_…`, `excess_…`, `spread_…`, `stress_…`. Definitions of the additive hazard: `AdditiveDefinitions.lean`
(failures and units still running, watched from 0), `AdditiveLines.lean` (every row without a window that ends, for a hazard that is a line) and `AdditiveWindows.lean` (any row in any window, Exponential);
of `ExcessHazard`: `ExcessRates.lean`.

Everywhere: the page says that the log-likelihood is minus infinity where a failure has the hazard 0. Lean's `log 0` is 0, so the theorems speak of the points at which it is a number (`Finite`), and "highest" is
"highest among those". That is the same.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The table of the laws | The facts of `G` and `g` that the proofs use. | Weibull, Gumbel, LogLogistic, Logistic, LogNormal, Normal | `Law.facts_logistic`, `Law.facts_normal`, `Law.g_pos`, `Law.g_mono` | `AdditiveLaws` | |
| Theorem A1 | If the late units can be cancelled and some coefficients add to every failure before `A` and take from none, the log-likelihood has no upper limit. | Failures and units still running; late ages below `e A` for a LogLogistic and `e² A` for a LogNormal | `additive_no_limit` | `AdditiveNoLimit` | |
| Theorem A2 | The same if some failures lose, but the late failures gain at least as much. | The same; Weibull and Gumbel | `additive_no_limit_paired` | `AdditiveNoLimit` | |
| Lemma A1 | With a rising hazard the bound that Theorem A1 asks after `A` holds; the hazard of a log-concave density rises. | Any baseline | `additive_rising_after`, `additive_rising_logConcave` | `AdditiveMoreLaws` | |
| More baselines | Theorem A1 for any baseline with a path that gathers at `A`; such paths. | A GumbelLEV and any other law of a place and a spread with a log-concave density; a Gompertz | `additive_no_limit_path`; `gumbelLEV_gathers`, `placed_gathers`, `gompertz_gathers` | `AdditiveNoLimit`; `AdditiveMoreLaws` | The Gamma, the Beta, the BirnbaumSaunders, the InverseGaussian, the three that hold a Weibull or a LogLogistic, and Theorem A2 for a Gompertz |
| Theorem A3 | There is a highest point if one balance holds a failure and another is all later; for a Weibull or a Gumbel, if a unit of that is also seen as late as the last failure. | As in A1; the six laws, and a Gamma | `additive_best_exists`; `additive_gamma_best_exists` | `AdditiveBestExists` (step 1, 4 and 5: `AdditiveBalance`); `AdditiveGammaBest` (step 3: `AdditiveGamma`) | |
| Theorem A4 | In groups, a Weibull and a Gumbel have a highest point if two units of group 0 failed at different ages and no other group was all seen at one age. | As in A1 | `additive_best_in_groups` | `AdditiveGroups` | |
| Theorem A11 | Theorem A1 with units found failed, intervals and windows. | Every row, every window; the six laws, and any baseline that gathers evenly | `additive_no_limit_laws`; `additive_no_limit_looked` | `AdditiveIntervalsLaws`; `AdditiveIntervals` | As in "More baselines" |
| Theorem A5 | An Exponential always has a best answer with `λ ≥ 0`, and a Rayleigh exactly if no coefficients take from every unit its age. Every peak is one. | Failures and units still running, watched from the start | `additive_exponential_best_exists`, `additive_rayleigh_best_iff`; peaks: `line_top_is_best` | `AdditiveLinesWords`, `AdditiveLinesBest` | |
| Lemma A2 | In the support no unit's hazard over the time alive is below 0, and the log-likelihood is concave. | Every row without a window that ends | `lines_not_below`, `lines_concave` | `AdditiveLines`, `AdditiveLinesBest` | |
| Theorem A12 | There is a best answer exactly if no change that can be made for ever costs no unit anything and makes some failure likelier. Every peak is a best answer, and all give each failure the same hazard. | The same; any parameters held | `additive_line_best_iff`, `line_top_is_best`, `line_best_same` | `AdditiveLinesBest` | |
| Theorem A13 | The same in words: (a) for an Exponential, (b) for a Rayleigh, (c) when every best answer has `λ > 0`. | The same, nothing held | `additive_exponential_none_iff`, `additive_exponential_best_if_watched`; `additive_rayleigh_best_if`; `line_best_is_member` | `AdditiveLinesWords` | |
| Theorem A14 | Points, slopes and weights that are level give a number by which no member is higher than the fit. | As in A12 | `line_gap` | `AdditiveLinesGap` | |
| Below A14 | Weights that solve the level equations nearly have some next to them that solve them. | Any matrices | `level_near` | `AdditiveLinesGap` | That the estimate of the rounding is a bound (the page says that it is not). |
| Theorem A15 | With an Exponential baseline the log-likelihood is concave where every hazard is above 0. | Every row, every window | `window_exponential_concave`, `window_exponential_top` | `AdditiveWindows` | |
| Theorem A16 | With groups there is a best answer with every hazard above 0 exactly if in each group some unit was seen alive for a time, and some unit whose window does not end is known to have failed or `M_g > 0`. Only one. | Every row, every window; covariates that name groups | `window_exponential_groups_iff`, `window_exponential_groups_one` | `AdditiveWindows` | |
| Theorem A6 | Numbers that balance give a ceiling over all coefficients, at every baseline. It touches. | As in A1; any baseline | `additive_ceiling`, `ceiling_touches` | `AdditiveCeiling` | |
| Theorem A7 | Over a box of places and spreads that ceiling is at most the largest of four numbers. | The same; the six laws | `additive_ceiling_box` | `AdditiveCeiling` | |
| Theorem A8 | Far off: (1) a ceiling for all `a ≤ A`; (2) and (3) from `A` on the ceiling falls. | The same | `additive_ceiling_left`; `additive_ceiling_right_exp`; `additive_ceiling_right` | `AdditiveCeilingFar` | |
| "What the code works out" | If both far regions and the boxes of a strip are done, no fit in it is above the level; numbers that balance nearly are as good as some that balance. | The same | `strip_nowhere_above`, `near_balance` | `AdditiveStrips` | The rounding of the sums |
| Theorem A9 | If the strips cover the spreads and their ends are below the fit there is a peak between, at most the level above it. | The same | `additive_peak_checked`, from the numbers of the code; `additive_peak_there`, from ceilings | `AdditiveStrips`; `AdditivePeak` | The rounding of the sums |
| Theorem A10 | Where the matrix of second derivatives is near minus the unit matrix all over a box there is exactly one point of slope 0, a peak, near the fit. | Any function | `additive_one_peak_in_box` | `AdditiveEnclosure` | That the ranges of `utils/enclosures.py` hold the values |
| Lemma E1 | At any coefficients an interval's part is concave in its rate and has one best rate, 0 exactly if its slope at 0 is not above 0. | All | `excess_rate_best` | `ExcessRates` | |
| Theorem E2 | In a settled interval a rate of 0 is best at every coefficient; if all are settled, no excess anywhere is best. | All | `excess_settled`, `excess_settled_all` | `ExcessRates` | |
| Theorem E3 | Without covariates there is a best answer, each interval's own; with one interval and groups there is one exactly if the slope is above 0 in every group or in none. | All | `excess_no_covariates`, `excess_groups_iff` | `ExcessNoBest` | |
| Theorem E4 | Covariates that separate leave no best answer. | All | `excess_separated` | `ExcessNoBest` | |
| Theorem E5 | `Q` is concave, not below the log-likelihood, and is it near the fit; so tangent planes are ceilings. | Every event outside the settled intervals has `p = 0` or `p D ≥ 1` | `excess_over_concave`, `excess_below_over`, `excess_over_is_it`, `excess_gap` | `ExcessConcave` | |
| Theorem E6 | A ceiling over a range of coefficients, also as the code sums it; and how each upper limit is bounded. | One covariate | `excess_ceiling_range`, `excess_ceiling_range_sum`, `excess_limit_bound` | `ExcessCurve` | |
| Theorem E7 | The two limits; a best answer if the curve is above both somewhere, none if it is below one everywhere. | One covariate | `excess_limits`, `excess_best_if_above`, `excess_none_if_below` | `ExcessLimits` | |
| Theorem E8 | Far off: a ceiling, and when the curve is not above its limit. | One covariate; the other side is `flip D` | `excess_far_ceiling`, `excess_far_below` | `ExcessLimits` | |
| Theorem D1 | With groups the log-likelihood is a product of one to a group, and an answer is best exactly if it is best in each. | Failures, units still running and found failed; the seven laws of a place and a spread | `spread_groups`, `spread_groups_best_iff` | `SpreadModel` | |
| Theorem D2 | There is a best answer if for no direction a place goes through all failures on its upper side. With the spread's coefficients given there is one peak. | The same; a covariate on the spread at least | `spread_best_exists`, `spread_one_peak` | `SpreadBest` | |
| Theorem D3 | There is no upper limit if some direction has all its failures at one place. | The same | `spread_no_limit` | `SpreadModel` | |
| Theorem D4 | A ceiling at every value of the spread's coefficients. | The same | `spread_ceiling` | `SpreadCeiling` | |
| Theorem D5 | Over a box it is at most its largest value at the corners. | The same | `spread_ceiling_box` | `SpreadCeiling` | |
| Theorem D6 | The same for a Normal and a LogNormal, from sums of squares. | Failures alone | `spread_normal_box`, `spread_normal_curve` | `SpreadNormal` | |
| "The fit in hand" of `Distributional` | Far off there is a ceiling that falls; if the boxes and the faces of the cube of directions are done with a level, no answer is above it. | As in D2 | `spread_far`, `spread_falls`, `spread_normal_far`; `spread_verified`, `spread_exists_checked` | `SpreadCovered`, `SpreadNormal` | The rounding; that numbers `q` level but for a rounding cost no more than the code counts; that a search for `ψ` found the top |
| Theorem L1 | A ceiling at every `t`. | Failures, units still running and found failed; one stress; the seven laws, `b` searched or 1 | `stress_ceiling`, `stress_ceiling_held` | `StressLine` | |
| Theorem L2 | Over a range of `t`, also up to 0 and 1. | The same | `stress_range`, `stress_range_low`, `stress_range_high` | `StressLine` | |
| Theorem L3 | There is a best answer if the ceilings at the two ends are below some answer, and ranges with `K > 0` cover the rest. | The same | `stress_best_from_ceilings` | `StressBest` | |
| Theorem L4 | There is one if the data hold the line at both ends, and no line goes through every failure. | The same | `stress_best_from_data` | `StressBest` | |
| "The fit in hand" of `AcceleratedLife` | If every range is done with a level, no answer is above it. | The same | `stress_verified`, `stress_exists_checked` | `StressCovered` | The rounding; the same of `s` that are level but for a rounding |

**Tried against the package**, with random samples in a few lines of Python: `AddData.logLik` and `InSupport` against `neg_ll` of the additive hazards models of the six laws, 1,200 samples (`nan` exactly outside of the
support, else equal to 1e-14); `AdditiveLines.logLik` and `InSupport` on failures, units still running, found failed and intervals with late entry, Exponential and Rayleigh, 3,000 samples (the same); `expoLik` with windows that end,
1,734 samples; `ExData.logLik` against `nll_at` of `ExcessHazard`, 500 samples; the Gamma baseline, 400 samples; `lookedLik` and `LookedFinite` with failures, units still running, found failed and in intervals, with windows of every kind and
some units at 0, the six laws, 3,000 samples: 2,352 in the support of both with the same value to 1e-12, 497 outside for both, 5 inside for the package alone. There an interval begins at the age of entry, and the package asks nothing of the hazard at that age. Lean's `LookedFinite`
does, so that the points of Theorem A11 satisfy more than is asked. `SpreadModel.lik` against `Distributional`, the seven laws, 420 samples, and `StressLine.lifeLik` against `AcceleratedLife` with a Weibull, an Exponential and a LogNormal, 300 samples (5e-15).

**What the page has that is stronger than needed**: Theorem A5 asks for an Exponential that no combination of the covariates is the same in every row; there is a best answer without that. In Theorem A9 any margin does
in the place of 1e-6. Theorem D3 holds for `d = 0` too, Theorem D6 without its condition on the box, and Theorem L3 without `K > 0` for an Exponential. In Theorem A11 the start of a window need not be before that of the row.
For a Gamma in Theorem A3 neither Stirling's formula nor the chance of being above the mean is needed. And the lemma below Theorem A14 needs no fixed point: the matrix is inverted.

**What no theorem can say**: that the library's `exp`, `log` and `log_ndtr` are right to the share that the code allows; the estimate of the rounding below Theorem A14; that a slope which the code cannot tell from 0 is not below 0 (below
Theorem E4); the numbers of the examples of `ExcessHazard` with two peaks, and with a peak below a limit.

# Notes: docs/proofs/frailty.rst in Lean

Read: READY at 715a0f760

The page in the version of `claude/merge-5`. A law of the frailty is a measure on the line; the data of a fit are
its atoms and failures (`Data`). *Every law* means any probability law above 0.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The likelihood | The Weibull and Exponential, one cause or several, and Cox with Breslow's ties are of the general form | all failures and running units | `weibull_atom`, `weibull_failure`, `weibull_level`, `exponential_atom`, `exponential_level`, `breslow_level`, `breslow_separates_iff` | `FrailtyModels` | |
| Lemma 1 | What a group adds falls off at both ends, evenly over a bounded range of the variance | any group | `tails_of_moments`; `gamma_tails`, `lognormal_tails`, `invGauss_tails`, `stable_tails` | `FrailtyTails`, `FrailtyGamma`, `FrailtyLognormal`, `FrailtyInvGaussBest`, `FrailtyStable` | |
| Theorem 1 | Where a direction separates one step along it is better, from any parameters, at every law | failures and running units | `frailty_none_if_separated` | `FrailtyNone` | |
| Theorem 2 | Where none does there is a best answer over each compact set of variances (each range, each one variance) | failures and running units | `frailty_exists_best`, `good_bounded`; `gamma_best_bounded`, `lognormal_best_bounded`, `invGauss_best_bounded`, `stable_best_bounded` | `FrailtyExists`; `FrailtyGamma`, `FrailtyLognormal`, `FrailtyInvGaussBest`, `FrailtyStable` | |
| Lemma 2 | Without a gathering direction `A` is bounded above | failures and running units | `gathered_bounded` (`limit_system` for Farkas' lemma) | `FrailtyEnd` | |
| Theorem 3 | Without either kind of direction there is a best answer over all variances | failures and running units | `gamma_best`, `lognormal_best`, `stable_best` | `FrailtyEnd`, `FrailtyStable` | |
| Theorem 4 | With a gathering direction, a rising shape for every cause with a failure, and more failures than groups with one, the likelihood has no upper limit | failures and running units, with a level | `frailty_unbounded` | `FrailtyUnbounded` | |
| Theorem 5 | The inverse Gaussian needs no more than that no direction separates | failures and running units, with a level | `invGauss_best` | `FrailtyInvGaussAll` | |
| Theorem 6 | With one group every fit with a frailty is lower than one without | failures and running units, with a level; the four laws | `frailty_one_group` | `FrailtyOneGroup` | |
| Theorem 7 | At one variance the log-likelihood is strictly concave: one best answer, no other peak, no other place with a slope of 0 | failures and running units | `gamma_strict`, `lognormal_strict`, `invGauss_strict`, `frailty_one_best` | `FrailtyConcave` | |
| After Theorem 7 | The positive stable: concave in `log H` for one failure; for two exactly at `α ≤ 1 / 2`, with the second derivative of the page | one group | `stable_one_concave`, `stable_two_bend`, `stable_two_concave_iff` | `FrailtyStableBend` | More than two failures, which rests on a theorem of Simon (2011) |
| Prékopa's theorem | The inequality of Prékopa and Leindler on the line, which Theorems 7 and 15 use | | `prekopa_leindler` | `FrailtyPrekopa` | |
| Theorem 15 | With units inspected the log-likelihood at one variance is concave | failures, running, found between two ages, found failed | `gamma_inspected`, `lognormal_inspected`, `invGauss_inspected` | `FrailtyInspected` | |
| Theorem 8 | Where no direction separates a climb at one variance converges to the best parameters from any start | failures and running units | `gamma_climb`, `lognormal_climb`, `invGauss_climb`; the climb is `FirstPageClimb.IsClimb` | `FrailtyClimb` | |
| Theorem 9 | The best at `1 / ν` is a concave `C(ν)` plus a convex `P(ν)`, with the functions of the table | failures and running units, with a level | `gamma_split`, `gammaC_concave`, `gammaP_convex`; the other two laws by `frailty_split` | `FrailtyLevels`, `FrailtyCeiling` | |
| The second pair | The inverse Gaussian in `μ = ν²`: `G √μ`, concave, and a convex rest from `μ = 0` on, and the Corollary for it | failures and running units, with a level | `half_split`, `halfP_convex`, `half_ceiling` | `FrailtyHalf` | |
| Tangent planes | A concave function lies below any planes that touch it, whose slopes have 0 inside their simplex | any function | `FirstPageCeiling.ceiling_of_slopes`, for any number of points | `FirstPageCeiling` | |
| Theorem 9a | The same for any baseline and any likelihood of a group given its frailty | any, units inspected among them | `frailty_split`, `gamma_mixes`, `lognormal_mixes`, `invGauss_mixes`, `concaveOn_gamma`, `gamma_any_baseline` | `FrailtyCeiling`, `FrailtyLevels`, `FrailtyAnyBaseline` | |
| Corollary | Bounds at two variances and one tangent bound every variance between | as Theorems 9 and 9a | `frailty_corollary`, `frailty_ceiling`, `gamma_ceiling`, `cox_ceiling` | `FrailtyCeiling`, `FrailtyLevels`, `FrailtyCoxFit` | |
| Lemma 3 | A bound on a concave function from one point near its top | any function | `near_line`, `near_falloff`, `frailty_near` | `FrailtyNear` | |
| The number `R` | `R = 2 max(max abs(v · y), abs(v_b) / b)` will do for the gamma's braces | failures and running units | `gamma_falloff` | `FrailtyNear` | |
| `R` for the Cox fit | The same for the brackets of Theorem 11, and the length of a row by blocks without the inverse | as Theorem 11 | `cox_falloff`, `row_length`, `row_by_blocks` | `FrailtyCoxNear` | |
| Theorem 10 (a) | The end where the variance has no bound | failures and running units | `gamma_end`, `gamma_end_sharp`, `lognormal_end` | `FrailtyEnds` | |
| Theorem 10 (b) | The end next to a variance of 0 | any that is concave in the parameters | `frailty_near_zero` | `FrailtyEnds` | |
| The numbers `F` and `q` | (b) with the bounds of the page for each law, and the gamma's second majorant | failures and running units | `gamma_near_zero`, `invGauss_near_zero`, `lognormal_near_zero`, `lognormal_slope`, `gamma_majorant` | `FrailtyNearZero`, `FrailtyNearZeroLognormal` | |
| Breslow's ties | With the best jumps the likelihood is the criterion of Theorem 11, plus a constant | Cox, Breslow | `breslow_le`, `breslow_ge` | `FrailtyModels` | |
| Theorem 11 | The Cox criterion: concave in `(β, ω)`; `P` convex, falling, at most 0; `C` concave, rising to 0; the two forms agree; when there is a best answer | Cox, Breslow or Efron, strata and late entry in the risk sets | `coxP_concave`, `coxSup_facts`, `coxC_facts`, `cox_forms_agree`, `cox_best`, `cox_none_if_separated` | `FrailtyCox`, `FrailtyCoxFit` | |
| Theorem 12 | A bound on `P` next to a variance of 0, and that it is convex | as Theorem 11 | `cox_near_zero`, `cox_near_zero_convex` | `FrailtyCoxFit` | |
| After Theorem 12 | What the bound leaves is at most `∑ r² / ν`; its slope at a variance of 0; where that is below 0 no small variance is better; `P(0)` without the units of the groups that have no failure | as Theorem 11 | `near_zero_left`, `slope_near_zero`, `none_is_better`, `PL_without` | `FrailtyCoxNear` | |
| Theorem 13 | The Laplace criterion of one random intercept: at each `s` one best point; and a highest value at a finite `s`, if some failure has units of two groups at risk | Cox, Breslow or Efron, strata and late entry in the risk sets | `laplace_best`, `best_exists_unique`; `PL_along` and `slope_along` for the matrix, minus the second derivative | `FrailtyLaplace`, `FrailtyLaplaceBest` | |
| Theorem 13a | Where a combination of the covariates separates there is no fit, with any penalty and random effects of any kind | Cox, Breslow or Efron, strata and late entry in the risk sets | `cox_none_if_separated`, `cox_none_any_effects` | `FrailtyCox`, `FrailtyAnyBaseline` | |
| Theorem 14 | For every `K` there are `2 K` groups with `K` peaks over the variance, each a peak over all parameters | groups of failures, Exponential; gamma, lognormal, inverse Gaussian | `any_number_of_peaks`; `group_limit` for the limit | `FrailtyPeaks`, `FrailtyPeaksLimit` | (The computed table before it) |
| Theorem 16 (a) | With units inspected, where a direction separates one step along it is better | failures, running, inspected | `inspected_none_if_separated` | `FrailtyInspectedBest` | |
| Theorem 16 (b) | Where none does, and for a Weibull the data say something of the shape, there is a best answer over each compact set of variances | the same | `inspected_exists_best`, `gamma_inspected_best`, `lognormal_inspected_best`, `invGauss_inspected_best` | `FrailtyInspectedBest` | |
| Theorem 17 | Without a gathering direction, and with a held group, there is one over all variances | the same | `gamma_inspected_all`, `lognormal_inspected_all` | `FrailtyInspectedEnd` | |
| Theorem 17a | With a failure in every held group only a direction with a rising shape counts | the same | `gamma_inspected_failures`, `lognormal_inspected_failures` | `FrailtyInspectedEnd` | |
| The end as a number | From a variance on the log-likelihood is at most the log of the largest density for each held group, plus the highest of the shapes and the logs of the `J_g`; that is concave in the parameters, and the same along moves that shift each held group | the same; gamma, lognormal | `gamma_end_number`, `lognormal_end_number`, `logLik_le_heldSum`, `heldSum_concave`, `heldSum_moves` | `FrailtyInspectedCover` | |
| Theorem 18 | The inverse Gaussian needs no more than a unit in each group that is not one found failed | the same, with a level | `invGauss_inspected_all` | `FrailtyInspectedInvGauss` | |
| Theorem 19 | Next to a variance of 0 a group's part is Taylor's polynomial of the third order, within the fourth moment times a bound of the fourth derivative | any smooth likelihood given the frailty, those of units inspected among them | `gamma_taylor`, `invGauss_taylor`, `lognormal_taylor`; the moments `gamma_around`, `invGauss_around`, `normal_around` | `FrailtyTaylor`, `FrailtyCentral` | |
| The numbers `M` | For all frailties at once: 24 times the coefficient of `t^4` in the product of the units' series, in the frailty and in its log | the same | `fourth_everywhere`, `product_sized`, `unit_sized_u`, `unit_sized_w` | `FrailtyTaylorAll` | |
| Theorem 19a | The same with the fourth derivative near 1 only | failures, running, inspected | `gamma_taylor_near`, `lognormal_taylor_near`; `gamma_eighth`, `gamma_strays`, `normal_eighth`, `normal_strays` | `FrailtyTaylor`, `FrailtyCentral` | |
| The numbers `M_r` | The bound of the fourth derivative from those of the log, their values by the cumulants of a unit's `τ`, and the bounds of these | the same | `fourth_near`, `group_logs`, `logs_exp`, `cumulant_bounds`, `cum_bounds` | `FrailtyTaylorNumbers`, `FrailtyCumulants` | |
| The slope at 0 | The second derivative at a frailty of 1, by the mean and the variance of each `τ` | the same | `slope_at_none` | `FrailtyTaylorNumbers` | |
| How it is used | With tangent planes about the best without a frailty, no variance up to `θ₁` is better; the numbers at `θ₁` serve for all below | the same | `inspected_near_none`, `gamma_share`, `lognormal_share`, `gammaRest_rises`, `lognormalRest_rises`, `code_radius` | `FrailtyTaylorUsed` | |
| The bounds on `B` | Each hazard is highest and lowest over the simplex at a corner, the likelihood lowest at one; the mean and the variance of `τ` rise with its ends; so the second and the third derivative lie between the numbers of the code | the same | `hazard_corner`, `lik_corner`, `mean_rises`, `var_rises`, `second_within`, `third_within` | `FrailtyTaylorCorners` | |
| Why the regions cover everything | Ceilings next to a variance of 0, over finitely many pieces, and at the end, all at most `T`: then nothing is above `T` at any variance | any log-likelihood with the split of Theorem 9; units inspected | `regions_cover`, `inspected_cover` | `FrailtyInspectedCover` | |
| The trapezoid rule | Its error over the whole line, for a function analytic in a strip (Trefethen and Weideman) | | `trapezoid_error` | `FrailtyTrapezoid` | |
| Lemma 4 | With the step of the page the rule is off by less than `3 exp (-45)`, and `10^-18` for `D + 1` and `D + 2` | failures and running units, lognormal | `lognormal_rule_exact` | `FrailtyRuleExact` | |
| After Lemma 4 | Where the sum is cut off, and what that loses | the same | `ends_exact` (`right_end`, `left_end`) | `FrailtyRuleEnds` | |
| Lemma 5 | The same with units inspected, and what is lost where the sum is cut off | failures, running, inspected; gamma, lognormal | `gamma_rule`, `lognormal_rule`, `ends_inspected` (`tilt_le` for Brascamp and Lieb, `cut_off`) | `FrailtyRuleInspected`, `FrailtyRule`, `FrailtyTilt` | |
| After Lemma 5 | The integrals of the slopes in `φ`: Lemma 5 with one more in `m`, and `x₀` for the lognormal; and where `f` has fallen by `50 + x₀` or `50 + T` each of them has fallen by 50 | the same | `lik_slope`, `gamma_slope_rule`, `lognormal_slope_rule`, `top_moves`, `slope_ends` | `FrailtyRuleSlopes` | |
| Lemma 6 | A group watched from its entries is one of the kind above with another hazard and variance | gamma, inverse Gaussian | `gamma_shifts`, `invGauss_shifts` | `FrailtyLate` | |
| Theorem 20 | Where no direction escapes there is a best answer over each range of the variance | late entry by groups, one cause | `gamma_late_bounded`, `invGauss_late_bounded` | `FrailtyLateBest` | |
| After Theorem 20 | For an Exponential without covariates one group watched from the start is enough; a direction that escapes with a rising shape gathers | the same | `exponential_escapes`, `escapes_rising` | `FrailtyLateEdge` | |
| Theorem 21 | With no gathering direction too, over all variances | the same, gamma, with a failure | `gamma_late_best` | `FrailtyLateBest` | |
| Theorem 22 | Where every group entered late the log-likelihood has a finite limit as the level goes up, and may rise to it | the same | `gamma_every_late` | `FrailtyLateEdge` | (The example, which is computed) |
| Theorem 23 (a) | Along a way that meets the conditions the log-likelihood tends to a number, and along any other to `-∞` | several causes, gamma, late entry by groups | `ways_limit` | `FrailtyWays` | |
| Theorem 23 (b) | The ways are a cone of linear inequalities, made by finitely many rays; the condition on the late entries goes over to them | the same | `cone_forms`, `ways_rays`, `late_of_sum` (`minkowski_weyl` for Minkowski and Weyl) | `FrailtyRays`, `FrailtyCone` | |
| Theorem 23 (c) | The limit along a way is not above that along one of its rays | the same | `ways_sup`, `grows_on_ray` | `FrailtyRays` | |
| Theorem 24 | The incidence where the hazards at some covariates grow | several Weibull or Exponential causes, any law | `incidence_limit` | `FrailtyIncidence` | |

The theorems on failures and running units are on any such data, so also for a Weibull for one cause beside an
Exponential for another; `FrailtyModels` writes the tie out for causes that are all of one kind.

The positive stable law is taken as any law with `E[exp(-s u)] = exp(-s^α)`; that there is one is not shown.

## Tried against the package

`research/lean/check_frailty.py` writes the definitions out in Python. At the package's own fits of random samples the
log-likelihoods agree to 1e-13: Weibull with the gamma, lognormal and inverse Gaussian, with and without units
inspected, Weibull and Exponential with late entry by groups, and the Cox criterion with Breslow's and Efron's ties.
The Laplace criterion of one random intercept agrees to 2e-8, the best effects being those of a general minimiser there. The lognormal differs by up to 6e-10 at a variance of
1.4, from the 30 Gauss-Hermite nodes of its fit, as the page says.

## Found on the page

Nothing false. Theorem 23 (b) said less than its proof: in a group with a failure and no late entry the proof takes
`G_g = 0`, which is what is left there of the condition on `A'_g`. The page now says it.

Theorem 13 is for data in which no coefficient is aliased, as Theorem 11: with one that is there are many best points.

# Notes: docs/proofs/frailty.rst in Lean

The page in the version of `claude/merge-5`. A law of the frailty is a measure on the line; the data of a fit are
its atoms and failures (`Data`). *Every law* means any probability law above 0.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The likelihood | The Weibull and Exponential, one cause or several, and Cox with Breslow's ties are of the general form | all failures and running units | `weibull_atom`, `weibull_failure`, `weibull_level`, `exponential_atom`, `exponential_level`, `breslow_level`, `breslow_separates_iff` | `FrailtyModels` | |
| Lemma 1 | What a group adds falls off at both ends, evenly over a bounded range of the variance | any group | `tails_of_moments`; `gamma_tails`, `lognormal_tails`, `invGauss_tails`, `stable_tails` | `FrailtyTails`, `FrailtyGamma`, `FrailtyLognormal`, `FrailtyInvGaussBest`, `FrailtyStable` | |
| Theorem 1 | Where a direction separates one step along it is better, from any parameters, at every law | failures and running units | `frailty_none_if_separated` | `FrailtyNone` | |
| Theorem 2 | Where none does there is a best answer over each compact set of variances (each range, each one variance) | failures and running units | `frailty_exists_best`, `good_bounded`; `gamma_best_bounded`, `lognormal_best_bounded`, `invGauss_best_bounded`, `stable_best_bounded` | `FrailtyExists` and the files of the laws | |
| Lemma 2 | Without a gathering direction `A` is bounded above | failures and running units | `gathered_bounded` (`limit_system` for Farkas' lemma) | `FrailtyEnd` | |
| Theorem 3 | Without either kind of direction there is a best answer over all variances | failures and running units | `gamma_best`, `lognormal_best`, `stable_best` | `FrailtyEnd`, `FrailtyStable` | |
| Theorem 5 | The inverse Gaussian needs no more than that no direction separates | failures and running units, with a level | `invGauss_best` | `FrailtyInvGaussAll` | |
| Theorem 7 | At one variance the log-likelihood is strictly concave: one best answer, no other peak, no other place with a slope of 0 | failures and running units | `gamma_strict`, `lognormal_strict`, `invGauss_strict`, `frailty_one_best` | `FrailtyConcave` | The text after it, on the positive stable |
| Prékopa's theorem | The inequality of Prékopa and Leindler on the line, which Theorems 7 and 15 use | | `prekopa_leindler` | `FrailtyPrekopa` | |
| Theorem 15 | With units inspected the log-likelihood at one variance is concave | failures, running, found between two ages, found failed | `gamma_inspected`, `lognormal_inspected`, `invGauss_inspected` | `FrailtyInspected` | |
| Theorem 9 | The best at `1 / ν` is a concave `C(ν)` plus a convex `P(ν)`, with the functions of the table | failures and running units, with a level | `gamma_split`, `gammaC_concave`, `gammaP_convex`; the other two laws by `frailty_split` | `FrailtyLevels`, `FrailtyCeiling` | The second pair for the inverse Gaussian, in `ν²`, but for its form (`mass_half`) |
| Theorem 9a | The same for any baseline and any likelihood of a group given its frailty | any, units inspected among them | `frailty_split`, `gamma_mixes`, `lognormal_mixes`, `invGauss_mixes`, `concaveOn_gamma`, `gamma_split_any`, `gammaP'_convex` | `FrailtyCeiling`, `FrailtyLevels` | |
| Corollary | Bounds at two variances and one tangent bound every variance between | as Theorems 9 and 9a | `frailty_corollary`, `frailty_ceiling`, `gamma_ceiling`, `cox_ceiling` | `FrailtyCeiling`, `FrailtyLevels`, `FrailtyCoxFit` | |
| Lemma 3 | A bound on a concave function from one point near its top | any function | `near_line`, `near_falloff`, `frailty_near` | `FrailtyNear` | |
| The number `R` | `R = 2 max(max abs(v · y), abs(v_b) / b)` will do for the gamma's braces | failures and running units | `gamma_falloff` | `FrailtyNear` | The same for the brackets of Theorem 11 |
| Theorem 10 (a) | The end where the variance has no bound | failures and running units | `gamma_end`, `gamma_end_sharp`, `lognormal_end` | `FrailtyEnds` | |
| Theorem 10 (b) | The end next to a variance of 0 | any that is concave in the parameters | `frailty_near_zero` | `FrailtyEnds` | |
| The numbers `F` and `q` | (b) with the bounds of the page for each law, and the gamma's second majorant | failures and running units | `gamma_near_zero`, `invGauss_near_zero`, `lognormal_near_zero`, `lognormal_slope`, `gamma_majorant` | `FrailtyNearZero`, `FrailtyNearZeroLognormal` | |
| Breslow's ties | With the best jumps the likelihood is the criterion of Theorem 11, plus a constant | Cox, Breslow | `breslow_le`, `breslow_ge` | `FrailtyModels` | |
| Theorem 11 | The Cox criterion: concave in `(β, ω)`; `P` convex, falling, at most 0; `C` concave, rising to 0; the two forms agree; when there is a best answer | Cox, Breslow or Efron, strata and late entry in the risk sets | `coxP_concave`, `coxSup_facts`, `coxC_facts`, `cox_forms_agree`, `cox_best`, `cox_none_if_separated` | `FrailtyCox`, `FrailtyCoxFit` | |
| Theorem 12 | A bound on `P` next to a variance of 0, and that it is convex | as Theorem 11 | `cox_near_zero`, `cox_near_zero_convex` | `FrailtyCoxFit` | The remarks after it |
| Theorem 13a | Where a combination of the covariates separates there is no fit, with any penalty on the effects | Cox, Breslow or Efron | `cox_none_if_separated`, `cox_no_fit_if_separated` | `FrailtyCox` | Several random effects are any `ω`-penalty only where they enter by one effect a unit's group |
| Theorem 16 (a) | With units inspected, where a direction separates one step along it is better | failures, running, inspected | `inspected_none_if_separated` | `FrailtyInspectedBest` | |
| Theorem 16 (b) | Where none does, and for a Weibull the data say something of the shape, there is a best answer over each compact set of variances | the same | `inspected_exists_best`, `gamma_inspected_best`, `lognormal_inspected_best`, `invGauss_inspected_best` | `FrailtyInspectedBest` | |
| Theorem 17 | Without a gathering direction, and with a held group, there is one over all variances | the same | `gamma_inspected_all`, `lognormal_inspected_all` | `FrailtyInspectedEnd` | |
| Theorem 17a | With a failure in every held group only a direction with a rising shape counts | the same | `gamma_inspected_failures`, `lognormal_inspected_failures` | `FrailtyInspectedEnd` | |
| Theorem 18 | The inverse Gaussian needs no more than a unit in each group that is not one found failed | the same, with a level | `invGauss_inspected_all` | `FrailtyInspectedInvGauss` | |
| Theorems 4, 6, 8, 13, 14, 19, 19a, 20, 21, 22, 23, 24; Lemmas 4, 5, 6 | | | *not yet* | | |

The positive stable law is taken as any law with `E[exp(-s u)] = exp(-s^α)`; that there is one is not shown.

## Tried against the package

`research/lean/check_frailty.py` writes the definitions out in Python. At the package's own fits of random samples the
log-likelihoods agree to 1e-13: Weibull with the gamma, lognormal and inverse Gaussian, with and without units
inspected, and the Cox criterion with Breslow's and Efron's ties. The lognormal differs by up to 6e-10 at a variance of
1.4, from the 30 Gauss-Hermite nodes of its fit, as the page says.

## Found on the page

Nothing false so far.

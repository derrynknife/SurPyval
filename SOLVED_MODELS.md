# Solved models and machine-checked proofs

A sheet to look things up on: which fits SurPyval **solves**, on which data, and what of the mathematics is **proven**, that is,
checked by [Lean](https://lean-lang.org). For users the same is told in
[What Is Proven](docs/What%20Is%20Proven.rst); every model and kind of data, solved or not, is in the
[Proof Record](docs/Proof%20Record.rst).

*Solved* means worked out by a method of its own, without a general search. *Proven* is said only of what Lean has checked. The
rest is written out on the page named, and can be wrong. *Last checked against the code on 31 December 2026.*

**Data**

- *Failures*: at known ages. *Running*: still running (right censored). *Found failed*: failed by an age (left censored).
  *Ranges*: failed between two ages. *Any censoring*: any mix of the four.
- *Late entry*: under watch from some age on (`tl`). *Windows*: any `tl` and `tr`, of each unit's own.
- Counts (`n`) are always taken. Weights (`w`) that differ, a fixed parameter, an offset and a limited failure population go
  to the search, but for what is said below. Zeros (`zi=True`) are taken by the Weibull, Gompertz, LogNormal and LogLogistic.

**In Lean**

- **Yes**: proven. The theorems that the method rests on are checked. What the package's code does, and its rounding, is not in Lean.
- **Part**: what is named is proven, and nothing else.
- **No**: not proven. The mathematics is on the page, and Lean has not checked it.

## Fits: one distribution, maximum likelihood

| Model | Solved for | Worked out in | In Lean | Lean theorems |
| --- | --- | --- | --- | --- |
| Weibull | Failures | [weibull_direct_late](docs/proofs/weibull_direct_late.rst), [weibull_one_way](docs/proofs/weibull_one_way.rst) | Part: all but the last steps that the code takes (note 1) | `complete_best_iff`, `complete_best_unique`, `newton_from_above`, `shape_bounds` |
| Weibull | Failures, running | the same | Part: the same (note 1) | `running_best_iff`, `running_best_exists_iff`, `one_way`, `one_way_any`, `stop_bound` |
| Weibull | Failures, running; late entry | [weibull_direct_late](docs/proofs/weibull_direct_late.rst) | Part: the same, and how far off the shape is, but not how much likelihood that is (note 1) | `late_shape_iff`, `late_look_start`, `late_look_late`, `late_steps_start`, `late_steps_late`, `late_search_start`, `late_search_late` |
| Gompertz | Failures, running; late entry | [weibull_direct_late](docs/proofs/weibull_direct_late.rst) | Part: one best answer at most, when there is one, one look, and Newton's steps from a near shape; not the search for a near one, nor the last steps that the code takes | `gompertz_best_iff`, `gompertz_one_best`, `gompertz_best_exists_iff`, `gompertz_look`, `gompertz_steps` |
| Gumbel | Failures, running; late entry | [weibull_direct_late](docs/proofs/weibull_direct_late.rst) | Part: without late entry, one best answer at most and when there is one (note 2). The method not: it is a Weibull's on `exp(age)`, and that step is on paper | `family_best_iff`, `family_only_peak` |
| GumbelLEV | Failures, found failed; right truncation (`tr`) | the same, with the ages turned round | Part: the same, without truncation (note 2) | the same |
| Normal, LogNormal | Any censoring, no windows | [normal_direct](docs/proofs/normal_direct.rst) | Part: one best answer at most and when there is one (note 2); not the method | the same |
| Normal, LogNormal | Failures in any windows; failures and running with late entry | [normal_direct_any](docs/proofs/normal_direct_any.rst) | Part: when a LogNormal has a best answer with late entry | `lognormal_best_iff_from_start`, `lognormal_best_iff_late` |
| Logistic, LogLogistic | Any censoring, no windows | [logistic_solved](docs/proofs/logistic_solved.rst) | Yes, but for how fast the last steps are | `logistic_one_best`, `logistic_best_iff`, `logistic_best_iff_looked`, `logistic_newton`, `logistic_verified`, and `loglogistic_...` |
| Gamma | Failures, running | [gamma_direct](docs/proofs/gamma_direct.rst) | No | |
| Uniform | Any censoring, any windows, weights | [uniform_any](docs/proofs/uniform_any.rst) | No | |
| LogNormal with an offset | A failure at a known age, any censoring, no windows | [offsets_mixtures](docs/proofs/offsets_mixtures.rst) | No | |

- **Note 1.** The code takes Halley's steps at the end. Lean has Newton's from there, and Halley's only from much nearer and without late entry. The
  answer does not rest on the steps: the last look at the data says how far off the shape is, and that is in Lean. The steps
  of `weibull_one_way` are another way to the same shape, for data without late entry; the tests hold the one to the other.
- **Note 2.** The first page of proofs is in Lean for eight families, on any censoring with any weights and without windows: when there is a
  best answer (`family_best_iff`, `family_looked_iff`), one peak at most (`family_only_peak`), a climb gets to it (`family_climb`), and how much
  better any other parameters can be than a fit in hand (`family_gap`). So a *searched* fit of these families, one with weights that differ
  say, is proven to be the best where it says `"verified"`.
- **A LogNormal with an offset** has no best answer: its likelihood grows without end as the offset closes on the first
  failure. What is solved for is the highest ordinary peak seen. That no other is higher is not shown.
- **Plain formulas**: the Exponential on failures and running units, late entry or not; the Normal, the LogNormal and the
  InverseGaussian on failures.

## Fits: the best of several peaks, `fit(..., solve=True)`

| Model | Solved for | Worked out in | In Lean | Lean theorems |
| --- | --- | --- | --- | --- |
| Weibull | Any censoring, any windows, weights | [solved_many_peaks](docs/proofs/solved_many_peaks.rst) | Part: every ceiling that the method uses, and that no shape is left out | `ceiling_over_strip`, `ceiling_small_shapes`, `ceiling_large_shapes`, `ceiling_from_worse_rows`, `walk_covers` |
| Weibull with an offset | Any censoring, no windows; or failures and running with late entry. With a failure first at a known age: the best with a shape of 1 or more | [offsets_mixtures](docs/proofs/offsets_mixtures.rst) | Yes: the rule by which all peaks are found, how high each can be, and that no other is then better | `offset_peaks_found`, `offset_fit_within_gap`, `any_shape_fit_within`, `late_peaks_found`, `late_fit_within` |
| Gompertz | Any censoring, any windows, weights | [solved_gompertz](docs/proofs/solved_gompertz.rst) | Part: the ceilings | `gompertz_ceiling_over_strip`, `gompertz_ceiling_steep_down`, `gompertz_is_weibull` |
| Gumbel, GumbelLEV | Any censoring, any windows, weights | [solved_many_peaks](docs/proofs/solved_many_peaks.rst) | No | |
| ExpoWeibull, GeneralizedGamma | Any censoring, no windows, where there is a best answer clearly above the simpler laws | [larger_families](docs/proofs/larger_families.rst) | No | |

It gives up after about half a minute, and where nothing is above the best law that the family only comes near to, the fit is
that of the search. The model says which it was.

## Fits: with covariates, maximum likelihood

| Model | Solved for | Worked out in | In Lean | Lean theorems |
| --- | --- | --- | --- | --- |
| `WeibullPH`, `WeibullAFT` | Any censoring, no windows, weights | [weibull_direct_regressions](docs/proofs/weibull_direct_regressions.rst) | Yes: one best answer at most, the steps, and one look. For `WeibullPH` also exactly when there is one. Units that were all only found failed or running are searched for | `weibull_regression_convex`, `weibull_regression_newton`, `weibull_regression_look`, `weibull_aft_...`; `ph_best_iff_no_windows`, `ph_best_iff_only_censored` |
| `AFT(LogLogistic)`, `PO(LogLogistic)`, `LogisticPO` | Any censoring, no windows, weights | [logistic_solved](docs/proofs/logistic_solved.rst) | Yes, but for how fast the last steps are | as for the Logistic, and `logisticPO_...`, `loglogisticPO_...`, `loglogisticAFT_lik_eq` |

## Fits: product spacing and moments

| Model | Way | Solved for | Worked out in | In Lean | Lean theorems |
| --- | --- | --- | --- | --- | --- |
| Weibull | `how="MPS"` | Failures, running, found failed, intervals; no windows | [direct_moments_and_spacings](docs/proofs/direct_moments_and_spacings.rst) | Yes: exactly when there is a best answer, that there is only one, and a climb with halved steps. Not how far off the last step is, nor how fast the steps are | `spacings_best_iff`, `spacings_one_failure_exists_iff`, `spacings_only_peak`, `spacings_climb_on_line` |
| Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic | `how="MPS"` | The same | [direct_moments_and_spacings](docs/proofs/direct_moments_and_spacings.rst) | No | |
| Weibull | `how="MOM"` | Failures | [direct_moments_and_spacings](docs/proofs/direct_moments_and_spacings.rst) | Yes, but for rounding | `moments_fit_iff`, `five_steps_sample` |
| LogLogistic | `how="MOM"` | Failures | [direct_moments_and_spacings](docs/proofs/direct_moments_and_spacings.rst) | No | |
| `WeibullPH`, `WeibullAFT` | `how="MOM"`, `how="MPS"` | Failures | [regressions_by_moments](docs/proofs/regressions_by_moments.rst) | No | |
| `LogNormalAFT`, `AFT(LogLogistic)` | `how="MOM"`, `how="MPS"` | Failures | [regressions_by_moments_two_laws](docs/proofs/regressions_by_moments_two_laws.rst) | No | |

In the regressions by spacings the baseline is the best one for the coefficients found; other coefficients can do better.
The moments of a Gamma, a LogNormal, a Uniform and a Beta have plain formulas.

## Likelihood-ratio bounds

| Model | Solved for | Worked out in | In Lean |
| --- | --- | --- | --- |
| Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic | Any censoring with a unit known to have failed at an age or between two, no windows; parameters, `sf`, `ff`, `Hf`, quantiles | [direct_lr_bounds](docs/proofs/direct_lr_bounds.rst) | No |
| Weibull without an offset or a parameter held | Any censoring, any windows; `alpha`, `beta`, `sf`, `ff`, `Hf`, quantiles | [truncated_bounds](docs/proofs/truncated_bounds.rst) | No |
| Their accelerated life regressions; `WeibullPH`, `GumbelPH`, `LogisticPO`, `PO(LogLogistic)`; proportional hazards and accelerated life of the Exponential and the Rayleigh | The same, and the coefficients | [direct_lr_bounds](docs/proofs/direct_lr_bounds.rst) | No |

## Other models with proofs in Lean

These are not about a solved fit. The full list, with every statement and what is left out, is in
[docs/proofs/lean/README.md](docs/proofs/lean/README.md).

| Model | What is checked | Lean theorems |
| --- | --- | --- |
| Weibull, LogNormal, LogLogistic, DiscreteWeibull, Normal, Logistic, Gumbel, GumbelLEV; any censoring, any weights, no windows | One peak at most, a peak is the best answer, exactly when there is one, a climb gets to it, and how much better anything can be than a fit in hand | `family_only_peak`, `family_best_iff`, `family_looked_iff`, `family_climb`, `family_gap` |
| Weibull, any data | The peaks are those of one curve in the shape; there is no limit to how many; how to count them | `peaks_of_curve`, `many_peaks`, `peaks_counted_page`, `peaks_by_rings` |
| Exponential, Rayleigh, any data | One peak at most | `one_scale_top` |
| `WeibullPH` with windows | When there is a best answer | `ph_best_iff_from_start`, `ph_best_iff_late`, `ph_best_iff_reaches_every_limit` |
| LogLogistic and Logistic, one entry age for all | One peak at most, and it is the best answer | `loglogistic_flat_best`, `loglogistic_top_best` |
| Several causes with one Weibull shape | One best answer at most | `causes_one_best`, `causes_best_iff` |
| Kaplan-Meier | The best of all distributions, and exactly when there is one | `kaplan_meier_iff`, `kaplan_meier_best` |
| Nelson-Aalen, Fleming-Harrington | What each of them does best, their order, and what ties do | `nelson_aalen_poisson`, `fleming_harrington_pulled_apart` |
| Turnbull with `turnbull_estimator="Kaplan-Meier"` (not the default), no truncation | There is a best answer, how much more likely any other curve can be, and that the EM brings the likelihood to the best | `exists_setBest`, `ceiling`, `turnbull_unique`, `em_rate` |
| Aalen-Johansen (competing risks) | The best of all distributions of age and cause | `aalen_johansen_iff`, `aalen_johansen_best` |
| Mean function from panel counts | There is a best one, and how far off a fit can be | `exists_panelBest`, `panel_ceiling`, `isotonic_panelBest` |
| Probability plots | One line is the best by least squares, and it rises; when an offset has a best value, and how much better than the fit's any other can be | `line_best`, `ray_best`, `offset_best_iff_first`, `offset_best_iff_before`, `offset_fit_within`, `offset_none` |

## Not solved

Everything else is searched for: mixtures, additive hazards, frailty, joint and recurrent models, the Beta, the offsets of
other distributions, and other regressions. Many of these fits are checked after the search, and the
[Proof Record](docs/Proof%20Record.rst) says which. How the highest peak of a mixture of Weibulls could be found is worked out in
[mixture_highest_peak](docs/proofs/mixture_highest_peak.rst); no fit does so yet.

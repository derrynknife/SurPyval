# Solved models and machine-checked proofs

A sheet to look things up on: which fits SurPyval **solves**, on which data, and what of the mathematics is **proven**, that is,
checked by [Lean](https://lean-lang.org). For users the same is told in
[What Is Proven](docs/What%20Is%20Proven.rst); every model and kind of data, solved or not, is in the
[Proof Record](docs/Proof%20Record.rst).

*Solved* means worked out by a method of its own, without a general search. *Proven* is said only of what Lean has checked. The
rest is written out on the page named, and can be wrong. *Last checked against the code on 29 December 2026.*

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
| Weibull | Failures | [weibull_direct_late](docs/proofs/weibull_direct_late.rst), [weibull_one_way](docs/proofs/weibull_one_way.rst) | Yes (note 1) | `complete_best_iff`, `complete_best_unique`, `late_search_start`, `late_last_steps_start`, `stop_bound` |
| Weibull | Failures, running | the same | Yes (note 1) | `running_best_iff`, `running_best_exists_iff`, `late_search_start`, `late_last_steps_start`, `stop_bound` |
| Weibull | Failures, running; late entry | [weibull_direct_late](docs/proofs/weibull_direct_late.rst) | Yes (note 1) | `best_iff_from_start`, `best_iff_late`, `top_is_best_followed`, `late_search_start`, `late_search_late`, `late_last_steps_start`, `late_last_steps_late`, `late_lost_start`, `late_lost_late` |
| Gompertz | Failures, running; late entry | [weibull_direct_late](docs/proofs/weibull_direct_late.rst) | Yes | `gompertz_best_exists_iff`, `gompertz_top_is_best`, `gompertz_search`, `gompertz_last_steps`, `gompertz_lost` |
| Gumbel | Failures, running; late entry | [weibull_direct_late](docs/proofs/weibull_direct_late.rst) | Yes | `gumbel_exists_start`, `gumbel_exists_late`, `gumbel_top_is_best`, `search_tail`, `search_within`, `steps_tail`, `steps_within`, `gumbel_look_start`, `gumbel_look_late`, `gumbel_stop_bound` |
| GumbelLEV | Failures, found failed; right truncation (`tr`) | the same, with the ages turned round | Yes | the same, and `lev_is_gumbel`, `lev_stop_bound` |
| Normal, LogNormal | Any censoring, no windows | [normal_direct](docs/proofs/normal_direct.rst) | Yes (note 2) | `normal_failures_best`, `normal_newton`, `normal_verified`, `normal_verified_far`, and `lognormal_...`; `family_best_iff`, `family_only_peak` |
| Normal, LogNormal | Failures in any windows; failures and running with late entry | [normal_direct_any](docs/proofs/normal_direct_any.rst) | Part: for failures in any windows the steps and one look; when a LogNormal has a best answer with late entry | `normal_win_climb`, `normal_win_verified`, and `lognormal_...`; `lognormal_best_iff_from_start`, `lognormal_best_iff_late` |
| Logistic, LogLogistic | Any censoring, no windows | [logistic_solved](docs/proofs/logistic_solved.rst) | Yes, but for how fast the last steps are | `logistic_one_best`, `logistic_best_iff`, `logistic_best_iff_looked`, `logistic_newton`, `logistic_verified`, and `loglogistic_...` |
| Gamma | Failures, running | [gamma_direct](docs/proofs/gamma_direct.rst) | Yes, but that the twelve places and weights in the code are those of the rule | `gamma_failed_one_best`, `gamma_failed_steps`, `gamma_running_best_iff`, `gamma_one_peak`, `gamma_climb_arrives`, `gamma_one_look` |
| Uniform | Any censoring, any windows, weights | [uniform_any](docs/proofs/uniform_any.rst) | Part: for failures all of it. Else when there is a best answer, but for a failure at the end of its own window and for ranges with windows that one age alone explains; and every ceiling, but not that the search leaves no Uniform out | `failures_best`, `failures_one_age_none`, `no_windows_one_best`, `running_first_best`, `best_iff_above_limits`, `uniform_ceiling`, `corner_ceiling_both`, `uniform_below_tangent` |
| LogNormal with an offset | A failure at a known age, any censoring, no windows | [offsets_mixtures](docs/proofs/offsets_mixtures.rst) | Part: that there is no best answer, and that there is a peak between a rise and a fall | `offset_no_best_answer`, `lognormal_peak_between` |

- **Note 1.** Where nobody entered late the last look says how far off the shape is by the rule of `weibull_one_way` (`stop_bound`). That
  page has another way to the same shape; the tests hold the one to the other.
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
| Weibull | Any censoring, any windows, weights | [solved_many_peaks](docs/proofs/solved_many_peaks.rst) | Yes: every ceiling that the method uses, that no shape is left out, and that the method ends | `weibull_solved`, `method_ends`, `ceiling_over_strip`, `ceiling_small_shapes`, `ceiling_large_shapes`, `ceiling_from_worse_rows`, `walk_covers` |
| Gompertz | The same | [solved_gompertz](docs/proofs/solved_gompertz.rst) | Yes | `gomp_solved`, `gomp_ceiling`, `gompertz_ceiling_over_strip`, `gompertz_ceiling_steep_down`, `gompertz_is_weibull` |
| Gumbel, GumbelLEV | The same | [solved_many_peaks](docs/proofs/solved_many_peaks.rst) | Yes | `line_right_and_ends`, `line_ceilings` |
| ExpoWeibull, GeneralizedGamma | Any censoring, no windows, where there is a best answer clearly above the simpler laws | [larger_families](docs/proofs/larger_families.rst) | Part: when there is a best answer, and every ceiling that the method uses; not that its numbers are right | `gg_best_iff`, `ew_best_iff`, `ggamma_ceiling`, `ggamma_exists`, `expow_ceiling`, `expow_exists` |

It gives up after about half a minute, and where nothing is above the best law that the family only comes near to, the fit is
that of the search. The model says which it was.

## Fits: with covariates, maximum likelihood

| Model | Solved for | Worked out in | In Lean | Lean theorems |
| --- | --- | --- | --- | --- |
| `WeibullPH`, `WeibullAFT` | Any censoring, no windows, weights | [weibull_direct_regressions](docs/proofs/weibull_direct_regressions.rst) | Yes: exactly when there is a best answer, one peak at most, the steps, and one look. Units that were all only found failed or running are searched for | `model_best_iff`, `model_flat_best`, `weibull_regression_newton`, `weibull_regression_look`, `weibull_aft_...` |
| `AFT(LogLogistic)`, `PO(LogLogistic)`, `LogisticPO` | Any censoring, no windows, weights | [logistic_solved](docs/proofs/logistic_solved.rst) | Yes, but for how fast the last steps are | as for the Logistic, and `logisticPO_...`, `loglogisticPO_...`, `loglogisticAFT_lik_eq`; `model_flat_best` |

## Fits: product spacing and moments

| Model | Way | Solved for | Worked out in | In Lean |
| --- | --- | --- | --- | --- |
| Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic | `how="MPS"` | Failures, running, found failed; no windows | [direct_moments_and_spacings](docs/proofs/direct_moments_and_spacings.rst) | Yes, but for the condition where all failures are one unit, or none: `spacings_newton`, `spacings_one_best`, and `fit_gap` |
| Weibull, LogLogistic | `how="MOM"` | Failures | [direct_moments_and_spacings](docs/proofs/direct_moments_and_spacings.rst) | Yes: `weibull_moment_steps`, `loglogistic_moment_steps`, `weibull_one_member`, `loglogistic_one_member` |
| `WeibullPH`, `WeibullAFT` | `how="MOM"`, `how="MPS"` | Failures | [regressions_by_moments](docs/proofs/regressions_by_moments.rst) | Yes: `moments_one_answer`, `moments_newton_arrives`, `moments_off_rows`, `moments_one_shape`; for the spacings `moments_spacings_iff`, `moments_spacings_steps`, but not how far from the best a fit is |
| `LogNormalAFT`, `AFT(LogLogistic)` | `how="MOM"`, `how="MPS"` | Failures | [regressions_by_moments_two_laws](docs/proofs/regressions_by_moments_two_laws.rst) | Yes: `two_laws_lognormal_moments_one`, `two_laws_one_regression`, `two_laws_four_steps`; for the spacings `two_laws_spacings_one`, but not how far from the best a fit is |

In the regressions by spacings the baseline is the best one for the coefficients found; other coefficients can do better.
The other distributions have plain formulas for their moments; that one member has them is proven for each (`gamma_one_member` and its like).

## Likelihood-ratio bounds

| Model | Solved for | Worked out in | In Lean |
| --- | --- | --- | --- |
| Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic | Any censoring with a unit known to have failed at an age or between two, no windows; parameters, `sf`, `ff`, `Hf`, quantiles | [direct_lr_bounds](docs/proofs/direct_lr_bounds.rst) | Yes: `members_page_closed_bounded`, `reach_encloses`, `reach_ratio`, `quantile_ends` |
| Their accelerated life regressions; `WeibullPH`, `GumbelPH`, `LogisticPO`, `PO(LogLogistic)`; proportional hazards and accelerated life of the Exponential and the Rayleigh | The same, and the coefficients | [direct_lr_bounds](docs/proofs/direct_lr_bounds.rst) | Yes: `members_page_closed_bounded`, `reach_encloses`, `reach_ratio`, `quantile_ends` |

## Other models with proofs in Lean

These are not about a solved fit. The full list, with every statement and what is left out, is in
[docs/proofs/lean/README.md](docs/proofs/lean/README.md).

| Model | What is checked | Lean theorems |
| --- | --- | --- |
| Weibull, LogNormal, LogLogistic, DiscreteWeibull, Normal, Logistic, Gumbel, GumbelLEV; any censoring, any weights, no windows | One peak at most, a peak is the best answer, exactly when there is one, a climb gets to it, and how much better anything can be than a fit in hand | `family_only_peak`, `family_best_iff`, `family_looked_iff`, `family_climb`, `family_gap` |
| Weibull, any data | The peaks are those of one curve in the shape; there is no limit to how many; how to count them | `peaks_of_curve`, `many_peaks`, `peaks_counted_page` |
| Exponential, Rayleigh, any data | One peak at most | `one_scale_top` |
| `WeibullPH` with windows | When there is a best answer | `ph_best_iff_from_start`, `ph_best_iff_late`, `ph_best_iff_reaches_every_limit` |
| LogLogistic and Logistic, one entry age for all | One peak at most, and it is the best answer | `loglogistic_flat_best`, `loglogistic_top_best` |
| Several causes with one Weibull shape | One best answer at most | `causes_one_best`, `causes_best_iff` |
| Kaplan-Meier | The best of all distributions, and exactly when there is one | `kaplan_meier_iff`, `kaplan_meier_best` |
| Nelson-Aalen, Fleming-Harrington | What each of them does best, their order, and what ties do | `nelson_aalen_poisson`, `fleming_harrington_pulled_apart` |
| Turnbull with `turnbull_estimator="Kaplan-Meier"` (not the default), no truncation | There is a best answer, how much more likely any other curve can be, and that the EM brings the likelihood to the best | `exists_setBest`, `ceiling`, `turnbull_unique`, `em_rate` |
| Aalen-Johansen (competing risks) | The best of all distributions of age and cause | `aalen_johansen_iff`, `aalen_johansen_best` |
| Mean function from panel counts | There is a best one, and how far off a fit can be | `exists_panelBest`, `panel_ceiling`, `isotonic_panelBest` |
| `GumbelPH`, `LogNormalAFT`, `PH(DiscreteWeibull)`; the Exponential, the Rayleigh and the Geometric with covariates; `PH(Gompertz)`; by groups `NormalAFT`, `LogisticAFT`, `GumbelAFT`, `AFT(GumbelLEV)` | Exactly when there is a best answer, one peak at most, a climb gets to it, and how much better anything can be than a fit in hand | `model_best_iff`, `held_model_best_iff`, `gompertzPH_best_iff`, `group_aft_best_iff`, `regression_ceiling` |
| Turnbull with late entry, or with failures alone in any windows | Every peak is a best answer, and how much more likely any other curve can be | `one_sided_top_best`, `one_sided_ceiling`, `exact_top_best`, `exact_ceiling` |
| Panel counts with covariates | Exactly when the best answers are a bounded set, every peak is one, and how far off a fit can be | `slopes_bounded_iff`, `slopes_peak_best`, `slopes_fit_in_hand` |
| `ParametricCompetingRisks`, units found failed or between two ages | What is enough for a best answer, data that have none, and ceilings | `causes_best_of_alone`, `causes_none_one_age`, `causes_ceiling`, `ratio_range_above`, `near_fit_verified` |
| `PanelMultiState`, `ParametricMultiState`, constant rates | What is enough for best rates, data that have none, any number of peaks with a way back, and ceilings | `visits_final_best_iff`, `visits_no_return_best_exists`, `two_way_best_iff`, `two_way_many_peaks`, `intervals_best_exists`, `reached_best_exists` |
| NegativeBinomial, BetaGeometric, any windows | Exactly when there is a best answer, and ceilings | `negBin_window_best_iff`, `negBin_window_cover`, `betaGeo_window_best_iff`, `betaGeo_window_cover` |
| `PromotionTime` | When there is a best answer; for a Gamma, LogNormal, Rayleigh or InverseGaussian one peak | `promotion_gamma_exists`, `promotion_one_peak`, `promotion_weibull_best`, `promotion_weibull_cover` |
| Copulas, given the margins | Exactly when there is a best answer (a Gaussian of more than two series: what is enough), and data with two peaks | `clayton_best_iff`, `gumbel_best_iff`, `frank_best_iff`, `joe_best_iff`, `gauss_best_iff`, `amh_best`, `six`, `four_c_clayton` |
| Copulas of two series and their margins together | What is enough for a best answer | `fourteen_clayton`, `fourteen_gauss` and the like |
| The search by boxes of `model.maximum_check()` | That its ranges hold every value, and what "proven" states | `ranges_hold_value`, `covered`, `proven_states` |
| `MultiState` | There is always a best answer, and the fit is one | `exists_aalen_johansen_states`, `aalen_johansen_states_best` |
| Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV; Gamma, Beta; any truncation | Four things that are enough for a best answer, and data that have none | `families_four_things`, `families_no_best_of_one_time`, `families_touch`, `no_best_of_flat`, `gamma_beta_four_things` |
| A limited share (`lfp=True`), no windows | Which data have a best answer, for the Gamma and the Beta too; on failures and running units one peak, for the Normal, LogNormal, Exponential, Rayleigh, Gamma, Beta and InverseGaussian | `limited_share_best_iff`, `limited_share_gamma_best`, `limited_share_beta_best`, `limited_share_step_iff`, `limited_share_only_peak`, `limited_share_gap` |
| `WeibullPH`, `WeibullAFT`, `GumbelPH`, `LogNormalAFT`, `AFT(LogLogistic)`, `LogisticPO` with windows | Three things that are enough for a best answer, data that have none, and that a fit shown to be the best by a cover of the parameters is so | `best_of_three`, `none_if_one_way`, `verified_gap` |
| The other proportional odds and proportional hazards models | What is enough for a best answer, and when there is none | `odds_model_best`, `haz_model_best`, `haz_model_no_limit`, `model_separated` |
| `CoxPH`, any ties, strata, late entry, weights; by cause, `FineGray`, recurrent events, matched sets, case-cohort samples | Exactly when there is a best answer, when it is the only one, and how far off a fit can be | `cox_best_answers`, `fits_by_cause`, `fits_fine_gray`, `samples_case_cohort`, `subcohort_answers`, `ceiling_rows`, `exact_fit_in_hand` |
| Poisson, Geometric, NegativeBinomial, BetaGeometric, Hypoexponential of two stages | When there is a best answer, and a ceiling by which a fit is shown to be it | `poisson_one_best`, `geometric_one_best`, `negBin_best_iff`, `negBin_verified`, `betaGeo_best_iff`, `betaGeo_ceiling`, `two_stages_best`, `two_stages_ceiling` |
| `ExponentialAH`, `AH(Rayleigh)`; other additive hazards | When there is a best answer; for the first two that every peak is one, and how far off a fit can be; data with no upper limit | `additive_line_best_iff`, `line_top_is_best`, `line_gap`, `additive_best_exists`, `additive_no_limit` |
| Renewal and imperfect repair with a Weibull life (G1, Kijima I and II, ARA) | Exactly when there is a best answer | `repair_g1_best`, `repair_kijima_weibull`, `repair_ara_weibull` |
| Gamma and Wiener processes, destructive degradation | Exactly when there is a best answer, and how far off a fit can be | `gamma_best_iff`, `wiener_best_iff`, `breaks_best_iff`, `gamma_cover_whole`, `wiener_cover_simplex` |
| Recurrent events with a gamma, log-normal or inverse Gaussian frailty | What is enough for a best answer, and a ceiling | `recurrent_shared_best`, `recurrent_invGauss_iff`, `recurrent_ceiling_of_slopes` |
| A shared frailty with a Weibull or an Exponential baseline; `CoxFrailty` | What is enough for a best answer, and ceilings | `gamma_best`, `lognormal_best`, `invGauss_best`, `stable_best`, `cox_best`, `gamma_split`, `gamma_end` |
| Equivalent time scales, service ageing | When there is a best answer, and that a cover of the parameters shows a fit to be it | `two_clocks_best_iff`, `service_exponential`, `equivalence_cover_all`, `equivalence_cover_best` |
| Offsets; mixtures | When there is no best answer; when there is one for an Exponential, a Rayleigh and a Gompertz; any number of peaks | `offset_no_best_answer`, `exponential_offset_one_peak`, `gompertz_offset_first`, `mixture_no_best`, `mixture_ceiling` |
| Probability plots | One line is the best by least squares, and it rises; when an offset has a best value | `line_best`, `ray_best`, `offset_best_iff_first`, `offset_best_iff_before` |

## Not solved

Everything else is searched for: mixtures, additive hazards, frailty, joint and recurrent models, the Beta, the offsets of
other distributions, and other regressions. Many of these fits are checked after the search, and the
[Proof Record](docs/Proof%20Record.rst) says which. How the highest peak of a mixture of Weibulls could be found is worked out in
[mixture_highest_peak](docs/proofs/mixture_highest_peak.rst); no fit does so yet.

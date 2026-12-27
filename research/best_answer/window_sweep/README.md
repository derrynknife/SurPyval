# Is a censored life read inside its own truncation window?

`docs/Conventions.rst`: a left-censored row with a finite `tl` is the
interval `(tl, x]`, a right-censored row with a finite `tr` is `(x, tr]`.
So the same data, once with the flags `c=-1` / `c=1` and once as `c=2` on
that interval (the windows the same), must have the same log-likelihood at
the same parameters and the same fit. No reference value is needed.

Run on the commit 689446449; the differences were run on 0.36 too, and are
the same there. Data have exact, left-, right- and interval-censored rows,
seeds fixed first. **L**: `c=-1` with `tl`; **R**: `c=1` with `tr`.

Run: `PYTHONPATH=<checkout>:. python -P -W ignore s1.py`. `sweep.py` has the
data and the comparison, `s*.py` the sweep (some take a part name, see the
end of each file), `c*.py` the single checks below, `results.txt` one line
per comparison (calls made wrongly the first time left out; c16 and c19 make
them again).

## Differs

| Function | L | R | By how much | Script |
|---|---|---|---|---|
| `Equivalence`, every distribution | read as `(-inf, x]` | refuses `tr` | Weibull alpha 7.88 for 8.48, neg_ll 69.25 for 72.95 | s2, c1 |
| `ServiceAgeing`, every distribution | read as `(-inf, x]` | refuses `tr` | Weibull alpha 29.4 for 15.2, beta 0.70 for 1.41; neg_ll -122.96 for 4.93 on six units | s2, c1 |
| `WeibullJointPH`, `WeibullJointAFT`, joint and two-stage | holds | read as `(x, inf)` | alpha 16.48 for 12.71 (joint), 16.50 for 12.99 (two-stage); 12.93 by hand | s7, c5-c7 |
| `aic_c`, `bic` of every parametric fit, regression, spline, mixture | holds | row not counted as a failure | 38.22 for 34.62, 31.44 for 32.38 on eight units; likelihood and `aic` equal | c2-c4, s9 |
| `Turnbull` bounds (`cb`), its three estimators | holds | row gives no event to the variance | (0.028, 0.554) for (0.034, 0.536) on eight units; estimate equal | c3, c4 |
| `SurvivalTree`, `RandomSurvivalForest` | holds | row not counted by `min_leaf_failures`, nor for a Weibull leaf | a real split not made, sf(8) 0.629 for 0.008 and 0.895; a leaf with one exact failure is Exponential, not Weibull: sf(8) 0.929 for 0.965 | c12, c14 |
| `diagnose` of a PH regression, step test | cut at another age | cut at another age | statistic 0.0035 for 0.115 (L), 0.27 for 1.01 (R); no likelihood wrong | s5, c2 |

Not faults: `Beta4` (no finite maximum, or none verified, and the fit says
so) stops at another point; likelihood at the same parameters equal
(c8, c10). Promotion-time cure on data without cured units: a run-off, the
likelihood equal; with cured units it holds (s4). Bootstrap bounds differ by
the order of the rows in the draw; the refits of the same resamples agree to
1e-9 (c16). `get_plot_data` lists the censored times differently.

## Holds (L and R unless said)

- Distributions by MLE, all of them, with `offset`, `lfp`, `zi`, `hr`,
  `fixed` and their pairs; MPP with the Turnbull positions; one common
  window; `Hypoexponential`, `CustomDistribution`, `Discretize`,
  `MixtureModel`, `fit_best`'s fits. MPS with one common window (by its code:
  it has no interval form to compare with).
- PH, AFT, PO, AH and Distributional, 8 laws each; with weights, centred,
  fixed and penalised; `MixtureCure`, `PromotionTimeCure`, `PromotionTime`,
  `ZeroInflated`; `AcceleratedLife`, 6 life models by 3 laws.
- `RoystonParmar`, `RoystonParmarPH`, `RoystonParmarPO`; `CoxPH`;
  `IntervalCoxPH` (L); parametric frailty (L).
- `Turnbull`'s estimate; trees and forests apart from the counts above.
- `ParametricCompetingRisks` (L) and its regression (also unknown causes);
  `ParametricMultiState` and its regression (L); joint models (L).
- `CoxPH` of competing risks, the unknown cause counted (see below);
  `penalty_path` of PH and AFT.
- `fit_bayes` of the distributions, PH, AFT, PO, competing risks and
  Royston-Parmar; `log_likelihood_fn`.
- `surpyval.torch` likelihoods and mixture; `surpyval.pymc` likelihood,
  mixture and PH.
- Of fitted models: Wald and likelihood-ratio bounds, `bound_check`,
  `likelihood_contour`, `diagnose` of distributions and AFT, `pit_values`,
  standard errors, saving, `fit_from_df`, `SurpyvalData`.
- Recurrent, a count since the item's entry (L): HPP, Crow-AMSAA, Duane,
  Cox-Lewis, Goel-Okumoto, Musa-Okumoto, inflection S, Rayleigh, delayed S
  (both within the search's 4e-5), spline NHPP, proportional intensity.

- A whole group, or every row, censored with its window: the refusals and
  the fits are the same in both forms (c15).

## Refuses, with a true message

MOM; MSE with truncation; MPS with a window per row; MPP with other plotting
positions; `Uniform`; `ExactEventTime`; Kaplan-Meier, Nelson-Aalen,
Fleming-Harrington; the discrete-time regressions; `CoxAalen`,
`AalenAdditive`, `ProportionalOdds`, `CoxMixedEffects`; `CompetingRisks`,
`FineGray`, the cause-specific PH and frailty fits; frailty with `tr`; the
fits of time-varying covariates; the log-rank tests, `interval_logrank`,
`life_table`, `person_years`, pseudo-observations; `BivariateTurnbull`;
renewal and cause-specific recurrent fits; `fit_bayes` of `CoxPH` and
frailty; `coverage_check`; `ParametricCompetingRisks` with `tr`.

A message that could say more: `ParametricMultiState` (and its regression)
with a unit running at `x` and a finite `tr` says "its spells do not reach
that state by then: correct its cut-off or its spells". By the convention
the unit got there in `(x, tr]`, and that interval is fitted.

`CoxPH` with causes `e` takes a `c=1` row with a finite `tr` as a failure of
unknown cause without a word; as an interval it asks for
`masked='include'`. The numbers are the same (c20).

No `tl` / `tr` argument, so no question: `AdditiveHazards`, `BuckleyJames`,
`RankAFT`, `QuantileRegression`, `CoxFrailty`, `ExcessHazard`,
`RelativeSurvival`, the degradation fits. Copulas were left out: known, and
being mended.

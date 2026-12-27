# Is a censored life read inside its own truncation window?

The convention (docs/Conventions.rst): a left-censored row with a finite
`tl` is `(tl, x]`, and a right-censored row with a finite `tr` is `(x, tr]`.

The test needs no reference. The same lives are given twice: once as `c=-1`
with `tl` (or `c=1` with `tr`), and once as `c=2` on that interval. The
log-likelihood, the parameters and the curve have to be the same. `L` is the
first, `R` the second with other rows truncated too, `S` the second with
only the censored rows truncated. Run on 689446449 (the three differences
also on 0.36), seed `[2437, 0]`, 36 lives, 10 of them censored.

## Differs

| Fit | Data | -log L, censored | -log L, as intervals | Where |
|---|---|---|---|---|
| `EquivalenceFitter` (`WeibullEquivalence`) | `c=-1`, `tl` | 69.075 (alpha 5.46, beta 1.29) | 75.732 (7.07, 1.71), as `Weibull.fit` | `univariate/equivalence.py:861` |
| `ServiceAgeingFitter` (`WeibullServiceAgeing`) | `c=-1`, `tl` | 68.943 (5.94, 1.03, b 0.052) | 75.695 (6.65, 1.86, b -0.020) | `univariate/_service_data.py:352` |
| `WeibullJointPH` (20 items) | `c=1`, `tr` | -25.85, alpha 1.5e281, "unverified" | -16.36, alpha 10.4 | `univariate/joint/_likelihood.py` |
| `WeibullJointAFT` (20 items) | `c=1`, `tr` | -25.77, alpha 5.1e8, "unverified" | -16.37, alpha 10.1 | the same |

The first two take `F(x) / S(tl)` where `(F(x) - F(tl)) / S(tl)` is meant:
a "chance" that can be above 1. The joint models take `S(x) / F(tr)` where
`(S(x) - S(tr)) / F(tr)` is meant, which has no upper limit as the scale
grows. With `c=-1` and `tl` the joint models hold.

## Holds

| Fit | Data | Largest difference |
|---|---|---|
| `Turnbull`, its three estimators | L, R | 1e-14 in `sf` |
| `CoxPH` | L, S | 2e-16 |
| `CoxPH` with causes | L; S with `masked="include"` | 0 |
| `IntervalCoxPH` | L | 6e-17 |
| `ParametricCompetingRisks`, `fit` and `fit_bayes` | L | 4e-14 |
| `ParametricCompetingRisksRegression.fit` | L | 4e-16 |
| `ParametricMultiState.fit`, `ParametricMultiStateRegression.fit`, two states | L | 0 |
| `WeibullJointPH`, `WeibullJointAFT` | L | 0 |
| `bayes.log_likelihood_fn`, every continuous distribution, at three sets of parameters | L, R, S | none in 171 comparisons |
| `fit_bayes` of 69 distributions and parametric regressions | L, R | 2e-4 in `sf` (the search of an additive hazards fit) |
| `pymc`: `log_likelihood` (10 distributions, 4 regressions), `censored_likelihood`, `mixture_log_likelihood`, `mixture_likelihood`, `pooled_likelihood`; `nhpp_log_likelihood` with a count `c=-1` | L, R, S | 0 |
| `torch`: `nll` (10 distributions), and with `mixture=` | L, R, S | 0 |
| `RandomSurvivalForest`, `SurvivalTree` (with a seed), three kinds of leaf | L, R, S | 2e-6 |
| Recurrent events, a count with `c=-1` since a late entry: `HPP`, `CrowAMSAA`, `Duane`, `CoxLewis`, `SplineNHPP`, the software growth models, `ProportionalIntensityHPP`, `ProportionalIntensityNHPP` | L | 4e-5, the search's |

## Refuses, and what it says is true

`KaplanMeier`, `NelsonAalen`, `FlemingHarrington`, the log-rank tests,
`life_table`, `person_years`, the pseudo-observations, `BivariateTurnbull`;
`ProportionalOdds`, `AalenAdditive`, `CoxAalen`, `CoxPH.fit_bayes`,
`DiscreteTimeRegression`; `CompetingRisks` (either with `tl`),
`CompetingRisksProportionalHazards`, `FineGray`, `CompetingRisksFrailty`,
`DiscreteTimeCompetingRisks`, `ParametricCompetingRisksRegression.fit_bayes`;
`MultiState`, `MultiStateProportionalHazards`, `DiscreteTimeMultiState` and the
Bayesian multi-state fits; `ParametricMultiState` with `tr` and a unit still
running at its last row. The panel and degradation fits take neither argument.

## Seen beside it

- `CoxPH.fit` with `tr` alone can refuse with a reason that is not of the
  data. No row of these two has an entry (`tl`):

  ```python
  import surpyval as sp

  sp.CoxPH.fit([1, 2], [0, 1], tr=[1.5, 3])
  # ValueError: The likelihood of these truncated data has no maximum: no
  # unit at risk is known to survive past some time before a later entry, so
  # the baseline there is not determined. Drop the rows that enter after that
  # gap, or fit a parametric PH model (e.g. WeibullPH) instead.
  ```

  The text is in `univariate/regression/proportional_hazards/cox_npmle.py:789`.
- `bayes.log_likelihood_fn` of `Uniform` and `Beta4` ends in a bare
  `TypeError` ("only 0-dimensional arrays can be converted ...").
- With causes, a row with `c=1` and a finite `tr` is counted as a failure of
  an unknown cause without `masked="include"`, which the same row as `c=2`
  asks for.

## Not looked at

`GeneralizedF.fit_bayes`, `GeneralizedGamma.fit_bayes` and `Beta.fit_bayes`
with `tr` gave no answer in two minutes (their likelihood is in the 171); the
paths through a data frame; more than one marker or cause in a joint model;
`gray_test`.

## The scripts

`own.py np,cox,cr`, `states_and_joint.py ms`, `joint.py`, `bayes.py ll`,
`bayes.py fit 0 Weibull`, `samplers.py` and `pooled_and_regression.py` (PyMC
and PyTorch installed), `trees_clocks_events.py`, `the_two_clocks.py`, each
from this folder. They are working scripts, not tests.

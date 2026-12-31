<img src="docs/_static/logo.png" alt="surpyval logo" width="500"/>

# SurPyval - Survival Analysis in Python

[![actions](https://github.com/derrynknife/SurPyval/actions/workflows/actions.yml/badge.svg)](https://github.com/derrynknife/SurPyval/actions/workflows/actions.yml)
[![PyPI version](https://img.shields.io/pypi/v/surpyval)](https://pypi.org/project/surpyval/)
[![Python Version](https://img.shields.io/pypi/pyversions/surpyval)](https://pypi.org/project/surpyval/)
[![Documentation Status](https://readthedocs.org/projects/surpyval/badge/?version=latest)](https://surpyval.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.03484/status.svg)](https://doi.org/10.21105/joss.03484)

SurPyval is a Python package for survival analysis: the statistics of how long it takes for an event to happen. The event can be the failure of a bearing, the relapse or death of a patient, the default of a loan or the end of a customer's subscription, and the "time" can be hours, cycles, kilometres or weeks. It is for anyone with time-to-event data: engineers, clinicians and medical statisticians, economists and data scientists alike.

So why another survival analysis package? The intent was to mimic the scipy API as closely as possible, with a simple `.fit()` method for any type of distribution (parametric or non-parametric). SurPyval takes an arbitrary combination of observed, censored and truncated data. And it offers several parametric estimation methods, so an analyst has another way to estimate the parameters when one method fails. The parametric methods available are Maximum Likelihood Estimation (MLE), Probability Plotting (MPP), Mean Square Error (MSE), Method of Moments (MOM), and Maximum Product of Spacing (MPS). SurPyval can, for each type of estimator, take the following types of input data:

| Method | Para/Non-Para | Observed | Censored | Truncated |
| ------ | ---- |-----|------|------|
| **MLE** | Parametric | Yes | Yes | Yes |
| **MPP** | Parametric | Yes | Yes | Limited |
| **MSE** | Parametric | Yes | Yes | No |
| **MOM** | Parametric | Yes | No | No |
| **MPS** | Parametric | Yes | Yes | Limited |
| **Kaplan-Meier** | Non-Parametric | Yes | Right only | Left only |
| **Nelson-Aalen** | Non-Parametric | Yes | Right only | Left only |
| **Fleming-Harrington** | Non-Parametric | Yes | Right only | Left only |
| **Turnbull** (EM, or EM-ICM without truncation) | Non-Parametric | Yes | Yes | Yes |

SurPyval also offers many different distributions for users, and because of the flexible implementation adding new distributions is easy. Further, the power of SurPyval lay in the robust parameter estimation, as such, some distributions, those that are supported on the half real line, can be offset to make a three- or four-parameter version. The currently available distributions are:

| Distribution  | Offsetable |
| ------------- | ---- |
| **Weibull**   | Yes |
| **Normal**    | No |
| **LogNormal** | Yes |
| **Gamma**     | Yes |
| **Generalised gamma** (Prentice, as flexsurv) | Yes |
| **Generalised F** (Prentice, as flexsurv) | Yes |
| **Gompertz** (a negative shape allowed: a plateau) | Yes |
| **Inverse Gaussian** | Yes |
| **Birnbaum-Saunders** (fatigue-life) | Yes |
| **Beta**      | No |
| **Beta (4 parameter)** | No |
| **Uniform**   | No |
| **Exponential** | Yes |
| **Exponentiated Weibull** | Yes |
| **Rayleigh**  | Yes |
| **Gumbel** (and **GumbelLEV**) | No |
| **Logistic**  | No |
| **LogLogistic** | Yes |

Discrete distributions: **Poisson**, **Geometric**, **NegativeBinomial**,
**DiscreteWeibull**, **BetaGeometric**, **Bernoulli** and **Binomial** (with
a number of trials per row); any
continuous distribution can be discretised with `Discretize`. Any of them can
be combined in a `MixtureModel` (with standard errors and bounds),
and custom distributions are supported.

This project grew out of a reliability engineering project, where parameters have long been estimated from a probability plot. SurPyval continues that tradition: any parametric distribution can have its estimate plotted on a probability plot, which gives an analyst in any field a sense of how well the parametric distribution fits against the non-parametric estimate. Alongside the tools an engineer expects (probability plots, offsets, B-lives, accelerated life tests, repairable systems, degradation) are those of biostatistics and econometrics (Kaplan-Meier, Cox regression, competing risks, frailty, predictive metrics).

Different fields name the same ideas differently: a *failure* is an *event*, a *unit* is a *subject*, *reliability* is *survival* and a *suspension* is a *right censored* observation. The API has one name for each (`c` for the censoring flag, `sf` for the survival function), and the documentation's [glossary](https://surpyval.readthedocs.io/en/latest/Glossary.html) maps the vocabularies to each other.

## What SurPyval is, and is not

SurPyval is a statistics package for time-to-event data. It is not a machine-learning framework, a Bayesian sampler or a deep-learning framework. It has survival trees and forests, penalised fits and prediction scores because they are statistical models and measures; it has no tuning, pipeline or cross-validation tooling, and no boosting. It does Bayesian fits by closed form, grid and the Laplace approximation; sampling goes through PyMC (`surpyval.pymc`). It has no networks or training loops; `surpyval.torch` gives its likelihood as a loss to people who train their own.

# The Model Landscape

SurPyval's models can be placed on a set of orthogonal axes. The table below
cross-tabulates four of those axes &mdash; the **time scale** (continuous-time
durations vs discrete-time trials), **event recurrence**, **competing
events**, and **covariates** &mdash; against the **estimation** axis, and fills
each cell with what can be used to implement it. The discrete-time models are
single-event, not recurrent: `Bernoulli` is a single trial and `Binomial` is
the sum of `n` such trials &mdash; neither is a recurrent-event process.
A `&mdash;` marks a combination that is
either not applicable (e.g. semiparametric estimation requires covariates) or
not yet built.

| Time | Recurrence | Events | Covariates | Parametric | Semi-/Nonparametric |
| --- | --- | --- | --- | --- | --- |
| Continuous time | Single event | Single | Without | `Weibull`, `Exponential`, `LogNormal`, `Gamma`, &hellip; | `KaplanMeier`, `NelsonAalen`, `FlemingHarrington`, `Turnbull` |
| Continuous time | Single event | Single | With | `WeibullPH`, `WeibullAFT`, `WeibullPO`, `WeibullAH` (every distribution), `AcceleratedLife` with `surpyval.life_models`, `RoystonParmar`, `WeibullFrailty` | `CoxPH`, `CoxAalen`, `ProportionalOdds`, `AdditiveHazards`, `BuckleyJames`, `RankAFT`, `QuantileRegression`, `CoxFrailty`, `CoxMixedEffects`; survival trees and forests (`surpyval.ml`) |
| Continuous time | Single event | Competing | Without | `ParametricCompetingRisks` | `CompetingRisks` (CIF, with confidence bounds) |
| Continuous time | Single event | Competing | With | `ParametricCompetingRisksRegression` (a parametric regression per cause) | `FineGray`, `CompetingRisksProportionalHazards` (with standard errors and `summary()`) |
| Continuous time | Recurrent | Single | Without | `HPP`; NHPP: `CrowAMSAA` (with growth projection), `Duane`, `CoxLewis`, `SplineNHPP` (a spline, for a rate that falls and rises again); renewal, with each unit's next failure: `GeneralizedRenewal`, `GeneralizedOneRenewal`, `ARA`, `ARI` | `NonParametricCounting` (MCF), `TerminalMCF` (with a terminal event), either compared between two groups by `mcf_diff` |
| Continuous time | Recurrent | Single | With | `ProportionalIntensityHPP`, `ProportionalIntensityNHPP`; imperfect repair: `ProportionalIntensityRenewal`, `ProportionalIntensityARA`, `ProportionalIntensityARI`, `ProportionalIntensityG1Renewal` | `AndersenGill`, `PrenticeWilliamsPeterson`, `WeiLinWeissfeld`, `RecurrentCoxFrailty`, `GhoshLin` (with a terminal event); counts at inspections: `PanelCountRegression` |
| Continuous time | Recurrent | Competing | Without | `CauseSpecificNHPP` | `CauseSpecificMCF`; counts at inspections: `CauseSpecificPanelCountMCF` |
| Continuous time | Recurrent | Competing | With | `CauseSpecificProportionalIntensity` (each failure mode its own baseline and coefficients), `CauseSpecificFrailty` (with a frailty of the item on every mode) | `CauseSpecificAndersenGill`; counts at inspections: `CauseSpecificPanelCountRegression` |
| Discrete time | Single event | Single | Without | `Bernoulli` (single trial), `Binomial` (`n` trials, or a number per row) | &mdash; |
| Discrete time | Single event | Single | With | `BinomialRegression` (failures out of demands, or worked / did not work; logit, probit or cloglog link), `DiscreteTimeRegression` (lives counted in cycles or periods) | &mdash; |

Beyond these axes: the dependence between two lifetimes with copulas
(`surpyval.multivariate`: Gaussian, Student-t, Clayton, Frank, Gumbel, Joe
and AMH, with rotations, standard errors and confidence bounds), degradation
and remaining useful life (`DegradationAnalysis`, `WienerProcess`,
`GammaProcess`, `DestructiveDegradation`; the Wiener and gamma processes
with standard errors, bounds and AIC), and `surpyval.forecast`, the
expected failures of units in service with prediction intervals, from a
univariate, regression or repairable-system model. The parametric regression
models have `qf`, `cs` and `quantile_cb`, with Wald, likelihood-ratio and
bootstrap bounds, and the semi-parametric and frailty regressions have `qf`.
An offset model's bounds can be bootstrapped (`method="bootstrap"`) to take
in the offset's uncertainty. Units that move between several states
(healthy, ill, dead; working, degraded, failed) have multi-state models
(`surpyval.multistate`): Aalen-Johansen transition and state occupation
probabilities (`MultiState`) and a Cox model of each transition
(`MultiStateProportionalHazards`), with standard errors and bounds.

# Install and Quick Intro

SurPyval can be installed via pip using the PyPI [repository](https://pypi.org/project/surpyval/)

```bash
pip install surpyval
```

The 50-digit check of a likelihood-ratio bound found far from the estimate
needs mpmath, an optional extra: `pip install surpyval[precision]`.

If you're familiar with survival analysis, and Weibull plotting, the following is a quick start. If you are new to the subject, start with [Survival Analysis from Scratch](https://surpyval.readthedocs.io/en/latest/Survival%20Analysis%20from%20Scratch.html) in the documentation.

```python
import numpy as np
from surpyval import Weibull
from surpyval.datasets import load_bofors_steel

# Fetch some data that comes with SurPyval: how many of 389 specimens of
# steel had yielded by each strength, but not by the one before
data = load_bofors_steel()

xr = data['x']
xl = data['x'].shift(fill_value=-np.inf)
n = data['n']

model = Weibull.fit(xl=xl, xr=xr, n=n, offset=True)
model.plot(heuristic="Turnbull");
```

![Weibull Data and Distribution](docs/images/weibull_plot_ranges.png)

# Documentation

SurPyval is well documented, and improving, at the main [documentation](https://surpyval.readthedocs.io/en/latest/).

# Design Principles

Every model in SurPyval keeps the same rules, so what you learn about one holds for the others:

- **Inputs.** One data format everywhere (`x`, `c`, `n`, `t`, `tl`, `tr`). Invalid input raises a `ValueError` that says how to fix it. Missing values go `nan` in, `nan` out. Row order, time units and counts-versus-repeated-rows never change an answer.
- **Outputs.** Results keep the shape of the query. The functions of a model agree with each other (`sf + ff = 1`, `Hf = -log(sf)`, ...). Probabilities stay in [0, 1] and are monotone in time. Behaviour outside the data is defined and documented.
- **Estimation.** A fit returns the optimum it claims, or says it could not. Every way of fitting a model (`fit`, `fit_from_df`, formulas) gives the same answer. Defaults are the statistically best standard choice and the same everywhere. Conventions follow R's `survival` and the other established references.
- **Uncertainty.** Intervals achieve their stated coverage and behave consistently across confidence levels and one- or two-sided bounds.
- **Behaviour.** One seed rule. Every model round-trips through JSON. Names and defaults are consistent across families. Defaults stay simple; a method for harder cases is added as an option, not a replacement. Warnings are useful and never raw numpy noise. Every public item has a runnable example.

Each principle is enforced by tests, most as properties checked against every registered model. The [Design Principles](https://surpyval.readthedocs.io/en/latest/Design%20Principles.html) page lists them in full, with the tests that check each one and the open issues where a model does not yet comply.

# Development
## Issues
Questions, bug reports and suggestions are welcome as GitHub issues.

## Dependencies
```pip install -r requirements_dev.txt```

## Testing
Run the testing suite by simply executing:
```bash
pytest
```
or use coverage to get a coverage report:
```bash
coverage run -m pytest  # Run pytest under coverage's watch
coverage report         # Print coverage report
coverage html           # Make a html coverage report (really useful), open htmlcov/index.html
```

## Pre-commit
- Pip install `pre-commit` (it's in `requirements_dev.txt` anyways)
- Run `pre-commit install` which sets up the git hook scripts
- If you'd like, run `pre-commit run --all-files` to run the hooks on all files
- When you go to commit, it will only proceed after all the hooks succeed


# Related

[Reliafy](https://reliafy.com) is a hosted, browser-based app built on SurPyval, for fitting life distributions, regression and recurrent-event models to censored data without writing code.

# Contact

Email [derryn](mailto:derryn.knife@gmail.com) if you want any features or to see how SurPyval can be used for you.


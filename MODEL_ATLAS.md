# Model Atlas — the survival/reliability modelling landscape

> **Status: reference, not a roadmap.** This is an "atlas" of the space of
> models SurPyval covers or *could* cover, not a planned refactor or a
> commitment. Most cells now hold a model; the ones that do not are listed
> under "Gaps", "Observation schemes" and "Remaining gaps" below, and the
> ones struck for good under "Struck". Keep it as a map for placing new
> models consistently and for seeing what the full landscape looks like; do
> not treat a gap as work that is scheduled. Last brought up to date on
> 25 Dec 2026, against the code that becomes 0.36.

The atlas holds models: tests between groups, test plans, adjusted curves and
forecasts have no place on it. Every model is fully specified by picking one
value on each of the orthogonal axes below.

## The axes

```
1. Outcome dimension       # how many event-time series are modelled jointly
   ├── univariate          # one series per unit; units treated as independent
   │                       #   replicates (the usual case)
   └── multivariate        # several correlated series modelled jointly
                           #   (clustered / paired / parallel units); the
                           #   dependence is specified via frailty or a copula

2. Event recurrence        # how many events within one series (orthogonal to dim)
   ├── single_event        # at most one event per series
   └── recurrent           # repeated events over time within a series

3. Competing events        # branching: how many event types compete out of a state
   ├── single              # one possible event type
   └── competing           # several mutually-exclusive event types

4. State structure         # the shape of the state graph
   ├── terminal            # every event leads to an absorbing state; the
   │                       #   process ends at the first event
   │                       #   (single + terminal = "single risk",
   │                       #    competing + terminal = "competing risks")
   └── multi_state         # transient intermediate states with onward and/or
                           #   reversible transitions (illness-death,
                           #   progressive); each transient state has its own
                           #   single-vs-competing exits (axis 3)

5. Covariates
   ├── without_covariates
   └── with_covariates     # regression

6. Time scale              # nature of the time axis itself
   ├── continuous          # absolutely-continuous failure time
   └── discrete            # discrete/grouped time, or binary outcome
                           #   (revealed by Bernoulli; also success-run,
                           #   period/grouped data)

7. Estimation
   ├── parametric          # fully specified distribution / intensity
   ├── semiparametric      # parametric covariate effect + nonparametric
   │                       #   baseline (Cox PH, Fine–Gray, CRPH)
   └── nonparametric       # no distributional assumption (KM, NA, MCF, CIF)
```

## Dependencies and how existing models classify

- **`recurrent` does *not* imply `multivariate`** — the two axes are
  orthogonal. A single repairable system with repeated failures is *univariate
  recurrent* (one counting process — MCF, NHPP, …); `multivariate` is reserved
  for *several correlated series* modelled jointly. All four combinations of
  univariate/multivariate × single_event/recurrent are valid.
- `semiparametric` only co-occurs with `with_covariates` (it is the
  nonparametric-baseline-plus-covariate-effect combination).
- **Branching (axis 3) and state structure (axis 4) are independent — that is
  the split.** Classic survival is `single` + `terminal`; classic competing
  risks is `competing` + `terminal`. `multi_state` is *not* "more competing
  risks": it is a separate generalization (transient intermediate states), and
  each transient state independently has its own single-vs-competing exits. So
  multistate composes with axis 3 rather than sitting at the top of a single
  ladder.
- A `recurrent` process is the self-returning special case (a transient state
  that loops back to at-risk), so the `terminal` / `multi_state` distinction
  mainly refines `single_event` processes; recurrent rows are marked
  `recurrent` in the state column below.

Worked classifications:

| Model | dim | recurrence | events | states | covariates | time | estimation |
|-------|-----|-----------|--------|--------|------------|------|------------|
| Weibull, Exponential, … (every built-in continuous distribution, `Hypoexponential`'s sum of exponential stages among them; `RoystonParmar`, a spline for the log cumulative hazard or odds; `ExactEventTime`, an event at a known time; `FixedEventProbability`) | univariate | single_event | single | terminal | none | continuous | parametric |
| MixtureModel (a finite mixture of one distribution) | univariate | single_event | single | terminal | none | continuous | parametric |
| weibayes (a bound on a Weibull scale, the shape given) | univariate | single_event | single | terminal | none | continuous | parametric |
| life_table (deaths and withdrawals counted by interval), landmark_kaplan_meier (the units at risk at a landmark) | univariate | single_event | single | terminal | none | continuous | nonparametric |
| person_years (events and time at risk by cell, with rates and rate ratios) | univariate | single_event | single | terminal | none | continuous | parametric (a constant rate per cell) |
| pooled_rate (a rate or a probability that varies between sources: gamma-Poisson, beta-binomial) | univariate | single_event | single | terminal | none | continuous/discrete | parametric |
| KaplanMeier, NelsonAalen, FlemingHarrington, Turnbull | univariate | single_event | single | terminal | none | continuous | nonparametric |
| WeibullPH/AFT/PO/AH (every continuous distribution), AcceleratedLife, RoystonParmarPH, RoystonParmarPO, Distributional (covariates on every parameter) | univariate | single_event | single | terminal | with | continuous | parametric |
| CoxPH, CoxAalen, ProportionalOdds, AdditiveHazards, BuckleyJames, RankAFT | univariate | single_event | single | terminal | with | continuous | semiparametric |
| AalenAdditive (every effect a function of time) | univariate | single_event | single | terminal | with | continuous | nonparametric |
| pseudo_regression (a generalised linear model of jackknife pseudo-values of the survival, the restricted mean or a cumulative incidence) | univariate | single_event | single/competing | terminal | with | continuous | semiparametric |
| CoxPH.fit_case_cohort (Cox regression of case-cohort and nested case-control samples: Prentice, Self-Prentice, Lin-Ying, Barlow and Borgan's weights) | univariate | single_event | single | terminal | with | continuous | semiparametric |
| QuantileRegression (censored quantile regression: a coefficient vector per quantile of the log time, Peng-Huang or Portnoy) | univariate | single_event | single | terminal | with | continuous | semiparametric |
| IntervalCoxPH (Cox PH for interval-censored data: NPMLE baseline on the Turnbull intervals, fitted jointly with the coefficients) | univariate | single_event | single | terminal | with | continuous | semiparametric |
| MixtureCure (a fraction that never fails; covariates on that fraction and on the life of the rest) | univariate | single_event | single | terminal | with | continuous | parametric |
| PromotionTimeCure (non-mixture cure: a bounded cumulative hazard, its cured fraction `exp(-theta)`; covariates on `theta` and on the life) | univariate | single_event | single | terminal | with | continuous | parametric |
| PromotionTime(F0) (the one-sample promotion-time distribution `exp(-theta F0(t))`, for nine F0; with an Exponential F0 it would be a Gompertz, so `Gompertz` is the one to use) | univariate | single_event | single | terminal | none | continuous | parametric |
| Equivalence (one life on two clocks, `x1 + k x2`, `k` estimated; covariates, if any, speed both clocks alike) | univariate | single_event | single | terminal | none/with | continuous | parametric |
| ServiceAgeing (a life that ages faster the longer since its last service, `exp(b s)` or `1 + (s / theta)^p`; a service resets the rate, not the age) | univariate | single_event | single | terminal | none (each item's service times) | continuous | parametric |
| RelativeSurvival (net survival beyond a rate table's population hazards: Pohar Perme, Ederer II) | univariate | single_event | single (the cause not recorded) | terminal | none | continuous | nonparametric |
| ExcessHazard (population hazard plus `lambda_0(t) exp(beta'Z)`, piecewise-constant baseline) | univariate | single_event | single (the cause not recorded) | terminal | with | continuous | parametric |
| ZeroInflated (a fraction dead on arrival, failing at time 0; covariates on that fraction and on the life of the rest) | univariate | single_event | single | terminal | with | continuous | parametric |
| Survival trees and forests (`surpyval.ml`: log-rank, deviance and conditional-inference splits, or extremely randomised random cuts; parametric or step leaves; minimal depth, partial dependence and ICE curves, permutation importance overall or by horizon) | univariate | single_event | single | terminal | with | continuous | nonparametric |
| Survival trees and forests grown with causes (`e=`: cause-specific or Gray splits, a cumulative incidence per leaf) | univariate | single_event | competing | terminal | with | continuous | nonparametric |
| LandmarkCox (a Cox model of the units at risk at each landmark) | univariate | single_event | single | terminal | with (as known at the landmark) | continuous | semiparametric |
| JointPH, JointAFT (a reading's path with random effects, and a Weibull hazard that follows it; several readings, each with its own path and effect; a hazard, or in `JointAFT` a rate of ageing, per failure mode with event types, with one reading or several) | univariate | single_event | single/competing | terminal | with | continuous | parametric |
| ParametricCompetingRisks | univariate | single_event | competing | terminal | none | continuous | parametric |
| CompetingRisks (CIF) | univariate | single_event | competing | terminal | none | continuous | nonparametric |
| ParametricCompetingRisksRegression | univariate | single_event | competing | terminal | with | continuous | parametric |
| CoxPH with causes (`e=`: a Cox model for each cause, for interval-censored and right-truncated rows too) | univariate | single_event | competing | terminal | with | continuous | semiparametric |
| Fine–Gray, CRPH | univariate | single_event | competing | terminal | with | continuous | semiparametric |
| NonParametricCounting (MCF) | univariate | recurrent | single | recurrent | none | continuous | nonparametric |
| TerminalMCF (Ghosh and Lin's mean of recurrent events ended by a terminal event) | univariate | recurrent | single | recurrent + terminal | none | continuous | nonparametric |
| GhoshLin (proportional means of recurrent events ended by a terminal event) | univariate | recurrent | single | recurrent + terminal | with | continuous | semiparametric |
| HPP/NHPP (Crow-AMSAA, Duane, Cox-Lewis; a restricted cubic spline for the log cumulative intensity, `SplineNHPP`; software reliability growth: Goel-Okumoto, Yamada delayed S-shaped, inflection S-shaped, Musa-Okumoto; the Rayleigh defect model over development phases; any of them on testing effort in place of time, or with a change point in its rates, for one system where the change's time is estimated) | univariate | recurrent | single | recurrent | none | continuous | parametric |
| Jelinski-Moranda (a whole number of faults, each found at one rate; one test campaign) | univariate | recurrent | single | recurrent | none | continuous | parametric |
| Littlewood-Verrall (exponential gaps with gamma rates that fall on average; one test campaign) | univariate | recurrent | single | recurrent | none | continuous | parametric |
| Renewal: GeneralizedRenewal, GeneralizedOneRenewal, ARA, ARI | univariate | recurrent | single | recurrent | none | continuous | parametric |
| ProportionalIntensityRenewal (Kijima I and II), ProportionalIntensityARA, ProportionalIntensityARI, ProportionalIntensityG1Renewal: imperfect repair with covariates fixed for each item | univariate | recurrent | single | recurrent | with | continuous | parametric |
| ProportionalIntensity HPP/NHPP | univariate | recurrent | single | recurrent | with | continuous | parametric |
| AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld (robust bounds on the scaled cumulative baseline; simulation of histories from the step baselines for the first two, refused for the third) | univariate | recurrent | single | recurrent | with | continuous | semiparametric |
| CauseSpecificMCF | univariate | recurrent | competing | recurrent | none | continuous | nonparametric |
| CauseSpecificNHPP | univariate | recurrent | competing | recurrent | none | continuous | parametric |
| CauseSpecificProportionalIntensity | univariate | recurrent | competing | recurrent | with | continuous | parametric |
| CauseSpecificAndersenGill (an Andersen-Gill model per failure mode; robust bounds per mode and on the total, simulation of marked histories) | univariate | recurrent | competing | recurrent | with | continuous | semiparametric |
| PanelCountMCF (counts at inspections, no event times) | univariate | recurrent | single | recurrent | none | continuous | nonparametric |
| PanelCountRegression (proportional means, panel counts) | univariate | recurrent | single | recurrent | with | continuous | semiparametric |
| CauseSpecificPanelCountMCF (panel counts by failure mode) | univariate | recurrent | competing | recurrent | none | continuous | nonparametric |
| CauseSpecificPanelCountRegression (the same, a coefficient vector per mode) | univariate | recurrent | competing | recurrent | with | continuous | semiparametric |
| Lives in whole counts: Geometric, DiscreteWeibull, NegativeBinomial, BetaGeometric, Poisson, and any continuous distribution through Discretize | univariate | single_event | single | terminal | none | discrete | parametric |
| Bernoulli, Binomial, success-run | univariate | single_event | single | terminal | none | discrete | parametric |
| Binomial regression: failures out of demands, logit, probit or cloglog link, with Firth's penalty (`BinomialRegression`) | univariate | single_event | single | terminal | with | discrete | parametric |
| Lives in whole counts with covariates: `PH` and `PO` on a discrete baseline (`PH(DiscreteWeibull)`), each failure by the probability of its count | univariate | single_event | single | terminal | with | discrete | parametric |
| Discrete-time hazard regression: lives in whole counts, hazard per count with a cloglog, logit or probit link, free, constant (geometric) or log baseline (`DiscreteTimeRegression`); covariates that change over the counts (`fit_tvc`) | univariate | single_event | single | terminal | with | discrete | semiparametric (parametric with a constant or log baseline) |
| Discrete-time competing-risks regression: grouped proportional hazards (cloglog) or the baseline-category logit, all causes fitted together, each with a free, constant or log baseline, covariates fixed or changing (`DiscreteTimeCompetingRisks`, `fit_tvc`) | univariate | single_event | competing | terminal | with | discrete | semiparametric (parametric with a constant or log baseline) |
| DiscreteTimeMultiState (one discrete-time competing-risks regression per state left; forward or reset clock, states with a way back) | univariate | single_event | single/competing | multi_state | none/with | discrete | semiparametric (parametric with a constant or log baseline) |
| Discrete reliability growth: Crow-AMSAA discrete, Lloyd-Lipow, Gompertz, modified Gompertz (successes and trials by stage) | univariate | recurrent | single | recurrent | none | discrete | parametric |
| Maturity projections: AMPM, AMPM-Stein (failure modes with fix-effectiveness factors) | univariate | recurrent | single | recurrent | none | continuous | parametric |
| Maturity projection: discrete AMPM-Stein (modes behind one-shot failures) | univariate | recurrent | single | recurrent | none | discrete | parametric |
| MultiState (Aalen–Johansen) | univariate | single_event | single/competing | multi_state | none | continuous | nonparametric |
| MultiStateProportionalHazards (Cox per transition) | univariate | single_event | single/competing | multi_state | with | continuous | semiparametric |
| ParametricMultiState (a distribution per transition) | univariate | single_event | single/competing | multi_state | none | continuous | parametric |
| ParametricMultiStateRegression (a parametric regression per transition) | univariate | single_event | single/competing | multi_state | with | continuous | parametric |
| ParametricMultiState / ParametricMultiStateRegression with `clock="reset"` (semi-Markov: hazards of the time in the state) | univariate | single_event | single/competing | multi_state | none/with | continuous | parametric |
| PanelMultiState, PanelMultiStateRegression (a Markov model of states seen only at visits: the moves interval censored) | univariate | single_event | single/competing | multi_state | none/with | continuous | parametric |
| ParametricPanelMultiState, ParametricPanelMultiStateRegression (a distribution or a parametric regression per transition, on the time since the start or in the state, for states seen only at visits) | univariate | single_event | single/competing | multi_state | none/with | continuous | parametric |
| PanelMultiState, PanelMultiStateRegression with `misclassification=` (a hidden Markov model: a visit can record the wrong state; covariates on the rates, the misclassification and the initial probabilities) | univariate | single_event | single/competing | multi_state | none/with | continuous | parametric |
| MultiStateProportionalHazards with `clock="reset"` (semi-Markov Cox: a Cox model per transition on the time in the state; exact occupation probabilities, bootstrap bounds) | univariate | single_event | single/competing | multi_state | with | continuous | semiparametric |

Most models SurPyval ships are `univariate`. Four kinds of `multivariate`
model exist:

- **Copulas** (`surpyval.multivariate`: Independence, Gaussian, Student-t,
  Clayton, Frank, Gumbel, Joe and AMH, with rotations) glue univariate margins
  together with a dependence parameter, with full censoring/truncation support
  in the joint likelihood, standard errors and confidence bounds; the margins
  may be parametric or non-parametric (rank-based covariance, or the case
  bootstrap). `CopulaRegression` gives two lifetimes covariates, on each margin
  and on the dependence. More than two lifetimes: Clayton, Gumbel, Frank and
  Joe take three to ten series with one parameter for every pair; the Gaussian
  and Student-t copulas take a correlation matrix of three or more series, with
  any number of them censored in a row (up to 15, or 14 for the Student-t) and
  with truncation; C- and D-vines of bivariate pair-copulas take censoring in
  any series (in closed form at the vine's ends, by quadrature elsewhere, up to
  two censored series away from the ends in a row) and no truncation.
- **Shared frailty** for clustered single-event data with covariates
  (`CoxFrailty`, and `WeibullFrailty` and the other parametric frailty
  baselines): a random effect per cluster, the random-effect dual of an
  Archimedean copula. `CompetingRisksFrailty` shares one between the causes,
  and the repairable-system models have theirs (the table below).
  `CoxFrailty` and the parametric frailty regressions
  take a gamma, log-normal, inverse-Gaussian or positive-stable frailty.
  `CoxMixedEffects` (R's `coxme`) generalises the log-normal one to several
  Gaussian random-effect terms: nested and crossed grouping factors and
  correlated random slopes.
- **Non-parametric joint survival** (`Dabrowska`): the joint survival of
  two right-censored lifetimes with no dependence family chosen, the
  two-dimensional Kaplan-Meier (Dabrowska, 1988), with Prentice and Cai's
  (1992) and, for common censoring, Lin and Ying's (1993) estimators as
  `estimator=` options, and Kendall's tau from the estimate; right
  censoring only. `BivariateTurnbull` is the maximum likelihood estimate
  for any censoring, with the range of values the data leave open.
- **Joint frailty of recurrent and terminal events** (`JointFrailty`):
  each item's own frailty acts on its recurrent intensity and, raised to
  a power `alpha`, on the hazard of a terminal event that ends its
  history (scrapping, death), so the two series are dependent. The frailty
  is gamma or log-normal and is per item, not shared by a group of items.

| Model | dim | recurrence | events | states | covariates | time | estimation |
|-------|-----|-----------|--------|--------|------------|------|------------|
| Bivariate copulas (Gaussian, Student-t, Clayton, Frank, Gumbel, Joe, AMH) | multivariate | single_event | single | terminal | none | continuous | parametric |
| CopulaRegression (two series; PH, AFT or PO margins joined by a one-parameter copula, whose parameter can follow covariates) | multivariate | single_event | single | terminal | with | continuous | parametric |
| Gaussian and Student-t copulas of three or more series (a correlation matrix; censored and truncated rows) | multivariate, more than two series | single_event | single | terminal | none | continuous | parametric |
| Clayton, Gumbel, Frank and Joe copulas of three to ten series (exchangeable: one parameter for every pair, positive dependence; any censoring and truncation in closed form) | multivariate, more than two series | single_event | single | terminal | none | continuous | parametric |
| Vine copulas (C- and D-vines of bivariate pair-copulas; censoring in any series: in closed form at the vine's ends, by quadrature elsewhere, a row with up to two censored series away from the ends) | multivariate, more than two series | single_event | single | terminal | none | continuous | parametric |
| WeibullFrailty (and other parametric baselines) | multivariate (clustered) | single_event | single | terminal | with | continuous | parametric |
| CompetingRisksFrailty (a parametric PH model per cause, one gamma frailty per group on every cause) | multivariate (clustered) | single_event | competing | terminal | with | continuous | parametric |
| CauseSpecificFrailty (a parametric intensity per event type, one gamma frailty per item on every type) | multivariate (clustered) | recurrent | competing | recurrent | with/without | continuous | parametric |
| CoxFrailty | multivariate (clustered) | single_event | single | terminal | with | continuous | semiparametric |
| RecurrentCoxFrailty (the Andersen-Gill model with a gamma or log-normal frailty per item, or per cluster of items) | multivariate (clustered) | recurrent | single | recurrent | with | continuous | semiparametric |
| JointFrailty (recurrent events and a dependent terminal event, a frailty per item; Weibull baselines, or a spline, `SplineNHPP`, for the recurrent events) | multivariate (two series per item) | recurrent | single | recurrent + terminal | none/with | continuous | parametric |
| Shared-frailty Poisson process (`frailty=` on CrowAMSAA, Duane, CoxLewis, SplineNHPP, the software growth models and ProportionalIntensityNHPP, not on HPP; a gamma or log-normal frailty per item or cluster of items, or with `nested=True` a gamma one per item within its cluster's) | multivariate (clustered) | recurrent | single | recurrent | none / with | continuous | parametric |
| CoxMixedEffects (nested, crossed, random slopes) | multivariate (clustered) | single_event | single | terminal | with | continuous | semiparametric |
| Dabrowska (non-parametric joint survival of two right-censored lifetimes, no copula chosen; also Prentice-Cai and Lin-Ying) | multivariate (two series) | single_event | single | terminal | none | continuous | nonparametric |
| BivariateTurnbull (non-parametric joint survival of two lifetimes with any censoring, no copula chosen) | multivariate (two series) | single_event | single | terminal | none | continuous | nonparametric |

One shipped capability sits deliberately *outside* the axes:
`surpyval.degradation` (pseudo-failure-time degradation analysis) is not itself
an event-time model but a **data bridge** — it converts repeated degradation
measurements into per-unit (possibly right-censored) failure times by
extrapolating a fitted degradation path to a failure threshold, then hands
those times to an ordinary univariate parametric fitter. A path is one of
the named shapes or a natural cubic spline (`SplinePath`, for a reading
that bends where no formula says it should), and a unit still running
after its last reading is right censored at the time it was last known to
be running (`censored_units=`). The life model it
produces classifies as univariate / single_event / single / terminal /
parametric; the degradation stage itself is least-squares regression on
measurements, not survival modelling. The stochastic degradation *processes*
`WienerProcess` and `GammaProcess` are genuine models: each implies a
first-passage (failure) time distribution, univariate / single_event /
single / terminal / parametric, with standard errors, bounds and AIC.
`DestructiveDegradation` fits destructive degradation tests.
The joint models (`JointPH`, `JointAFT`) model the measurements and the failure
times *together*: each item's marker follows a degradation path with random
effects, and the hazard is Weibull proportional hazards in the path's current
value (or, in `JointAFT` / `WeibullJointAFT`, the path speeds up the item's
ageing: an accelerated failure time part on the Weibull). Their event-time part
classifies as univariate / single_event / single / terminal / with covariates
(each in the hazard, the path or both) / continuous / parametric, with every
censoring type and left and right truncation, and with the failures' event
types a hazard for each failure mode (competing risks: single becomes
competing); one item's dynamic prediction given its readings so far is
`JointModel.predict`, with its quantiles and mean (`qf`, `mean`). The path may
be a spline, with bends common to the fleet or varying between items; and there
may be several readings (markers) per item, each with its own path, noise and
effect, their random effects correlated across the markers (`JointPH(Weibull,
{name: path_model, ...})`), with failure modes too (each mode its own baseline
and effect of each marker). Landmarking (`landmark`, `LandmarkCox`) gives
dynamic predictions without a model of the covariates' paths: a Cox model of
the units at risk at each landmark, by their covariates known then; it
classifies as univariate / single_event / single / terminal / with covariates
(time-varying, as known at the landmark) / continuous / semiparametric.

## How far the gaps are closed

The gaps as they were listed on 23 Dec 2026, and what has been built since.
Of the 15 cells, 2 are closed, 11 have their main model with extensions left,
and 2 are not started. What is left of each is under "Gaps" below.

| Gap on 23 Dec 2026 | State | Built |
|--------------------|-------|-------|
| Panel counts by failure mode | closed | `CauseSpecificPanelCountMCF`, `CauseSpecificPanelCountRegression` |
| Covariates on the misclassification and initial probabilities of the hidden panel models | closed | `PanelMultiStateRegression` |
| Copulas for more than two lifetimes | main model | Clayton, Gumbel, Frank and Joe for three to ten series |
| Copulas with covariates | main model | `CopulaRegression` |
| Joint survival of two lifetimes beyond right censoring | main model | `BivariateTurnbull` |
| Frailty with competing risks or multi-state models | main model | `CompetingRisksFrailty`; none for multi-state |
| Shared frailty for repairable systems, beyond those built | main model | `CauseSpecificFrailty`, `RecurrentCoxFrailty`, and a frailty per item within its cluster's (`nested=True`) |
| Imperfect repair with covariates | main model | `ProportionalIntensityRenewal`, `ProportionalIntensityARA`, `ProportionalIntensityARI`, `ProportionalIntensityG1Renewal` |
| The mean of recurrent events ended by a terminal event | main model | `TerminalMCF`, `GhoshLin`, and `mcf_diff` with a terminal event |
| Regression on a discrete baseline | main model | `PH` and `PO` |
| Discrete-time regression: covariates over time, competing causes | main model | `DiscreteTimeRegression.fit_tvc`, `DiscreteTimeCompetingRisks` |
| Discrete-time multi-state; discrete growth with covariates | main model | `DiscreteTimeMultiState`; none for growth |
| Joint models: a combined health index; a marker with recurrent events | not started | |
| Trees and forests beyond single events and competing risks | not started | |
| Bayesian fits of the copulas, joint models, discrete-time, degradation path and panel models, and of the semi-parametric models other than Cox | main model | `DegradationAnalysis` (three of its paths), `ParametricPanelMultiState`, `ParametricPanelMultiStateRegression`; none for the copulas, the joint models, discrete time or the other semi-parametric models |

Gaps outside the cells were built as well: delayed entry and interval
censoring in the parametric frailties (`CoxFrailty` still takes neither),
interval censoring in `ParametricCompetingRisksRegression`, covariates in the
two-clock fits (`Equivalence`), a spline intensity for repairable systems
(`SplineNHPP`), Bayesian fits of `GeneralizedOneRenewal`, `JelinskiMoranda`
and `LittlewoodVerrall`, and the group penalty (`penalty_groups=`). The gaps
on the latent structure, the effect scale and smooth effects, under "Gaps on
the other dimensions", are not started, nor are the smaller ones under
"Remaining gaps".

## Gaps

Cells of the axes with nothing built yet, or only part:

| Gap | Cell |
|-----|------|
| Copulas for more than two lifetimes beyond the Gaussian, Student-t, exchangeable Archimedean and C-/D-vines: vines with rows censored in more than two series away from the ends or with truncation, nested Archimedean, a survival (180-degree) version of the Archimedean | multivariate, more than two series |
| Copulas with covariates for more than two series, vines, the Student-t copula or semi-parametric or additive-hazards margins, and bounds on one life given the other's, which has an estimate but no bound (`CopulaRegression` takes two series with PH, AFT or PO margins) | multivariate / single_event / with |
| The joint survival of two lifetimes with no copula chosen, for truncated data (`Dabrowska` takes right censoring, `BivariateTurnbull` any censoring, and neither takes truncation) | multivariate / single_event / none / nonparametric |
| Frailty with competing risks beyond one gamma frailty shared by the causes (`CompetingRisksFrailty`): another frailty distribution, a loading for each cause, correlated frailties, interval-censored rows; frailty in multi-state models | multivariate (clustered) / competing or multi_state / with |
| Shared frailty and correlated series for repairable systems, beyond one gamma frailty shared by the event types (`CauseSpecificFrailty`): a random effect per type with its own correlation (which could be negative), a spline baseline for it; nested frailties other than gamma | multivariate / recurrent |
| Imperfect repair with covariates on the repair parameter, or covariates that change over time | univariate / recurrent / with / parametric |
| The mean of recurrent events with a terminal event (`TerminalMCF`, `GhoshLin`, `mcf_diff`): delayed entry and covariates that change over time in the regression, censoring that depends on covariates, a joint test of more than two groups | univariate / recurrent + terminal / nonparametric and semiparametric |
| Joint models: a combined health index of several readings (built: the several-marker model, each marker its own path and effect, correlated random effects, with or without failure modes); readings known as a range (below a limit) with more than three varying parameters, by Laplace's approximation or in the two-stage fit; a marker modelled with recurrent events | univariate / with / parametric |
| An additive hazards, accelerated failure time, accelerated life, shared-frailty, cure or `Distributional` regression on a discrete baseline (refused by name; `PH` and `PO` fit one by the probability of each count), and competing-risks and multi-state fits of `PH` and `PO` on one. A Bayesian fit of `PH` on one is refused too, but the same model is `WeibullPH.fit_bayes` with each count given as an interval | univariate / single_event / with / discrete |
| Discrete-time regression with interval-censored counts, right truncation, weights or a Bayesian fit, and with masked causes where causes compete (`DiscreteTimeRegression` and `DiscreteTimeCompetingRisks` take exact and right-censored counts, with delayed entry) | univariate / single_event / with / discrete |
| Discrete-time multi-state models of states seen only at some counts (a panel), with effects shared by transitions or misclassified states (`DiscreteTimeMultiState` takes moves recorded at every count); discrete reliability growth with covariates | multi_state / discrete; recurrent / with / discrete |
| Non-parametric models with covariates (trees and forests) beyond single events and competing risks | multi_state or recurrent / with / nonparametric |
| Bayesian inference of the semi-parametric models other than Cox (the step-baseline fits refuse it, naming the parametric fits that have it), of the copulas, the joint models and discrete-time regression, and of the parametric models listed under "The inference axis" as without one | the inference axis |

Not gaps, by choice: discrete time without covariates has no separate
non-parametric estimator (for single trials it is the observed
proportion).

## Observation schemes

Which data a model takes is a dimension of its own, and the one with the
most gaps. A blank is a refusal, most of which name what to use instead, or
an argument the fit does not have. "Left, interval" is `c = -1` and
`c = 2`; `tl` is delayed entry, `tr` right truncation and `w` sampling
weights. Every model here takes exact and right-censored rows. Those of one
event per unit also take counts `n`; the recurrent models take one event a
row. Checked by fitting each, or one of its family (`Weibull`,
`DiscreteWeibull` and `Geometric` for the distributions), and by seeing that
the data given changed the fit, 25 Dec 2026.

| Model | left, interval | `tl` | `tr` | `w` |
|-------|----------------|------|------|-----|
| *One event per unit, no covariates* | | | | |
| The distributions, `PromotionTime`, Turnbull | yes | yes | yes | yes |
| MixtureModel, RoystonParmar | yes | yes | yes | |
| KaplanMeier, NelsonAalen, FlemingHarrington | | yes | | yes |
| ServiceAgeing | yes | yes | | |
| RelativeSurvival | | | | |
| *One event per unit, covariates* | | | | |
| Parametric PH, AFT, PO, AH (`PH` and `PO` on a discrete baseline too); AcceleratedLife; RoystonParmarPH; Distributional, the cure models and ZeroInflated | yes | yes | yes | yes |
| CoxPH | yes | yes | yes | yes |
| IntervalCoxPH | yes | yes | | |
| CoxAalen, ProportionalOdds | | yes | | |
| AalenAdditive | | yes | | yes |
| AdditiveHazards, BuckleyJames, RankAFT, QuantileRegression, ExcessHazard | | | | |
| Equivalence (`tl` with each unit's entry reading on both clocks) | yes | yes | | |
| DiscreteTimeRegression | | yes | | |
| JointPH, JointAFT | yes | yes | yes | |
| SurvivalTree, RandomSurvivalForest, grown without causes | yes | yes | yes | |
| *Competing risks* | | | | |
| CompetingRisks | yes | yes | | yes |
| ParametricCompetingRisks | yes | yes | | |
| FineGray, CompetingRisksProportionalHazards | | yes | | yes |
| ParametricCompetingRisksRegression (left and interval censoring: PH, AFT, PO and accelerated life) | yes | yes | | |
| CoxPH with causes (`e=`) | yes | yes | yes | yes |
| DiscreteTimeCompetingRisks | | yes | | |
| SurvivalTree, RandomSurvivalForest, grown with causes (`tl`: not with Gray's split) | | yes | | |
| *Several series, clusters* | | | | |
| WeibullFrailty and the other parametric frailties (left and interval censoring: not positive stable) | yes | yes | | |
| CompetingRisksFrailty, CoxMixedEffects | | yes | | |
| CoxFrailty | | | | |
| Copulas of a named family, CopulaRegression | yes | yes | yes | |
| Vine, BivariateTurnbull | yes | | | |
| Dabrowska | | | | |
| *States* (a stay still going on is the censored row) | | | | |
| MultiState, MultiStateProportionalHazards | | yes | | |
| ParametricMultiState, ParametricMultiStateRegression (`tr`: on the forward clock, with every transition continuous) | | yes | yes | |
| *Recurrent events* ("interval": events counted between two ages) | | | | |
| HPP, the NHPPs, ProportionalIntensityHPP, ProportionalIntensityNHPP | yes | yes | yes | |
| NonParametricCounting, CauseSpecificMCF | | yes | | |
| GeneralizedRenewal, GeneralizedOneRenewal, ARA, ARI, and the four with covariates | | yes | | |
| CauseSpecificNHPP, CauseSpecificProportionalIntensity, CauseSpecificFrailty | | yes | | |
| AndersenGill, PrenticeWilliamsPeterson, CauseSpecificAndersenGill (`tl`: by the rows of `fit_tvc`) | | yes | | |
| WeiLinWeissfeld | | | | |
| RecurrentCoxFrailty, JointFrailty, TerminalMCF | | yes | | |
| GhoshLin | | | | |

States seen only at visits are for the panel multi-state models, and events
only counted at visits for the panel counts: their data are of that kind and
no other.

`CoxPH.fit(e=)` and `ParametricCompetingRisksRegression` are the regressions
for interval-censored rows with causes.

The blank most likely to be met: delayed entry for `CoxFrailty`, which the
parametric frailties take.

## Gaps on the other dimensions

Dimensions that are not axes of a model's cell, but on which a model has a
value:

- **Covariates over time.** `fit_tvc` is on `CoxPH`, the parametric PH, AFT, PO
  and AH families (PH and PO on a discrete baseline too),
  `DiscreteTimeRegression`, `DiscreteTimeCompetingRisks`, `AndersenGill`,
  `PrenticeWilliamsPeterson`, `CauseSpecificAndersenGill`,
  `RecurrentCoxFrailty` and the proportional-intensity HPP and NHPP,
  cause-specific too. `ParametricMultiStateRegression` takes
  `time_varying_covariates=`, `DiscreteTimeMultiState` and
  `MultiStateProportionalHazards` take a stay split into rows at the change,
  the panel multi-state regressions take each visit's covariates and hold them
  until the next, and the joint and landmark models are for a covariate that is
  itself read on the item. The other recurrent regressions (imperfect repair,
  `GhoshLin`, `WeiLinWeissfeld`, the panel counts, `JointFrailty`,
  `CauseSpecificFrailty`) take covariates fixed for each item. The accelerated
  life, single-event frailty, continuous-time competing-risks, Royston-Parmar,
  cure and `Distributional` regressions, the other semi-parametric models and
  the trees have none that change.
- **Clock.** No recurrent model takes two clocks, and the two-clock fits
  (`Equivalence`) take covariates that are fixed for each unit only.
- **Latent structure.** No model has a frailty and a cured fraction
  together, and `MixtureModel` takes no covariates.
- **Effect scale.** Recurrent events have effects on the intensity or the
  mean, multiplicative; none is additive or accelerates the clock. No model
  regresses the mean residual life.
- **Smooth effects.** Regression splines (`bs()`, `cr()` in a formula) work;
  penalised splines, whose flexibility is estimated, are not built.

## Struck

In the landscape, and not to be built (`DECISIONS.md` has the reasons):

- regular vines beyond the C- and D-vines;
- non-convex penalties (SCAD, MCP);
- component-wise likelihood boosting of a Cox or AFT model (struck
  25 Dec 2026): a penalised fit answers the same question, and SurPyval has
  four penalties (ridge, lasso, elastic net and group lasso);
- more kinds of forest, such as oblique splits (on a combination of
  covariates);
- more built-in distributions: `CustomDistribution` covers them;
- a hidden Markov model whose outcome is a measurement (msm's `hmodel`): the
  panel models' hidden states are misclassified states only.

## The inference axis

- **Inference paradigm** — frequentist or Bayesian. Every model is fitted
  by a frequentist estimator. These also have a Bayesian fit, `fit_bayes`:
  - the continuous distributions (`surpyval.bayes`): any censoring and
    truncation, the offset, limited-failure and zero-inflated forms, priors
    on the parameters or on quantities such as a B-life. Not `Beta4`,
    `Uniform` or `Hypoexponential`, nor the distributions of counts, of
    which only the `Bernoulli` has one;
  - the parametric proportional hazards, accelerated failure time,
    proportional odds, additive hazards and accelerated life regressions
    (priors on the coefficients, the baseline and a life model's
    parameters), on a continuous baseline;
  - the regressions with covariates on every parameter (`Distributional`,
    and the mixture-cure, promotion-time cure and zero-inflated models);
  - the Royston-Parmar splines (`RoystonParmar`, `RoystonParmarPH`,
    `RoystonParmarPO`), the knots fixed from the data;
  - `CoxPH`, with a piecewise-constant baseline and gamma priors on its
    heights: Cox's model in the limit;
  - the parametric shared-frailty regressions (`WeibullFrailty`,
    `Frailty(dist, family=...)`), with a posterior for the frailty's `theta`;
  - the parametric competing-risks and multi-state models with and without
    covariates (a Bayesian fit per cause or transition, composed), and
    `ParametricPanelMultiState` and its regression, for states seen only at
    visits (one posterior over every transition);
  - the recurrent-event models: `HPP`, the NHPPs and the software growth
    models, `ProportionalIntensityHPP` and `ProportionalIntensityNHPP`,
    `CauseSpecificNHPP`, the repair models without covariates
    (`GeneralizedRenewal`, `GeneralizedOneRenewal`, `ARA`, `ARI`),
    `JelinskiMoranda` and `LittlewoodVerrall`;
  - the degradation processes (`WienerProcess`, `GammaProcess`) and
    `DegradationAnalysis`, for its `linear`, `logarithmic` and `lloyd-lipow`
    paths and no stress.

  A model without one refuses `fit_bayes` by name, with why and what to use.
  Three kinds have none for a reason of principle or cost: the other
  semi-parametric and the non-parametric models (a baseline or a curve that
  is not a finite set of parameters, or an estimating equation that is not a
  likelihood), `MixtureModel` (its components can swap names; PyMC takes it),
  and the trees. For the rest none has been written: the copulas and vines,
  the joint models, the discrete-time models, `CompetingRisksFrailty` and
  `CauseSpecificFrailty`, `SplineNHPP`, the repair models with covariates,
  `CauseSpecificProportionalIntensity`, `Equivalence`, `ServiceAgeing`,
  `BinomialRegression`, `ExcessHazard`, `DestructiveDegradation`, the
  discrete growth models and `PanelMultiState` (the same model is
  `ParametricPanelMultiState` with exponential transitions). The table in
  `docs/Bayesian Fitting with SurPyval.rst` lists every family.
- **Bounds.** A model aims to offer every kind of confidence bound: Wald,
  likelihood-ratio, bootstrap and BCa. A kind it lacks is refused with the
  reason. `docs/Bounds Matrix.rst` has every model and bound. The gaps,
  where the bound could exist and is not built:
  - Wald bounds on the curves of `BuckleyJames`, `RankAFT` and
    `CompetingRisksProportionalHazards` with a Cox model per cause, on the
    state probabilities of `MultiStateProportionalHazards` with
    `clock="reset"`, and on the mean curves of the panel counts (the
    bootstrap has them all);
  - likelihood-ratio bounds of `WeibullAH`'s kin on the `Gamma`, `Gumbel`,
    `LogNormal`, `Logistic` and `Normal` baselines (the `Exponential`,
    `Rayleigh`, `Weibull` and `Gompertz` have them, without right
    truncation), and on the curves of `CoxFrailty`, `CoxMixedEffects`,
    `ProportionalOdds` and `RecurrentCoxFrailty`;
  - the survival of one life given the other's in `CopulaRegression`
    (`sf_given_failure`, `sf_given_survival`), the mean life in
    `CompetingRisksFrailty`, and the chance of ever failing from a cause in
    `DiscreteTimeCompetingRisks` with a `log` baseline (elsewhere it is the
    bound of the incidence at infinity);
  - simultaneous bands by the likelihood ratio for `KaplanMeier`,
    `NelsonAalen` and `FlemingHarrington`.

  Where a bound that is offered can fall short is in
  `docs/Trusting a Bound.rst`, "Known limits".
- **The engines.** SurPyval has no sampler of its own, by decision. A
  posterior is computed in closed form where a conjugate pair exists, on
  a self-checking grid for one to three free parameters, and by the
  Laplace approximation for any number (a normal at the posterior's peak,
  checked against the exact posterior by its Pareto k and optionally
  reweighted by importance sampling). Two have an exact calculation of their
  own: `JelinskiMoranda` (a sum over the faults) and `DegradationAnalysis`
  (a lattice). An exact posterior of a larger
  model goes through PyMC (`surpyval.pymc`): SurPyval's likelihood of a
  distribution, of a PH, AFT or accelerated-life regression, of a mixture
  (`mixture_likelihood`) or of a power-law NHPP (`nhpp_likelihood`) as a term
  of a PyMC model, groups sharing one population (hierarchical, partial
  pooling: `pooled_likelihood`), and the draws brought back as a SurPyval
  model. A new Bayesian model is placed by asking which engine can carry
  it; one that needs a sampler belongs behind the PyMC bridge, not in a
  new engine.
- **Networks.** Likewise there are no networks or training loops:
  `surpyval.torch` gives the same censored and truncated likelihood as a
  loss, of one distribution a row or a mixture, to people who train their
  own.

## Remaining gaps (as of 25 Dec 2026)

What an analyst coming from lifelines, R's survival ecosystem or the
commercial reliability tools would look for and not find. It adds, to the
cells in "Gaps" above, the things that sit on one axis's *values* (which
distributions, which estimators, which measures) rather than in an empty
cell. A map of what is absent, in rough order of how often it is asked for
within each group; not a plan.

**Parametric, no covariates (which distributions).**

- None among the common two- to four-parameter lifetime families: the
  generalised gamma, the Gompertz, the generalised F, the inverse
  Gaussian and the Birnbaum-Saunders are built in.
- The piecewise exponential likewise: a custom distribution, by choice.

**Recurrent, parametric (reliability growth).**

- No gap left. Built: Duane, Crow-AMSAA, Crow
  Extended, the AMSAA-Crow projection, the maturity projections (AMPM,
  AMPM-Stein and ADPM-Stein in their many-modes and finite-number-of-modes
  forms, with the Stein models' method-of-moments estimates,
  MIL-HDBK-189C section 6.3.4 to 6.3.6, with parametric bootstrap
  bounds), the discrete growth models
  (Crow-AMSAA discrete, Lloyd-Lipow, Gompertz, modified Gompertz) and the
  planning curves (`surpyval.test_planning`: the idealised curve,
  PM2-Continuous and PM2-Discrete).

**Recurrent, non-parametric (the MCF).**

- A simultaneous band over all ages, for one MCF or for the difference of two:
  `mcf_cb` and `MCFDiffResult.diff_cb` are pointwise, by default from the
  jackknife variance with Student's t. Whether two MCFs differ anywhere is
  answered by `mcf_diff`'s test.

**Semi-parametric, with covariates.**

- The sparse group lasso. Built: ridge, lasso, elastic net, the adaptive
  lasso (`penalty_path(..., adaptive=True)`), the group lasso
  (`penalty_groups=`), screening, iterated too (`sure_screening(...,
  iterate=True)`), and stability selection (`stability_selection`).
- The group lasso for models other than `CoxPH` and the parametric PH, AFT,
  PO and Royston-Parmar regressions: the parametric frailties, `FineGray`,
  `CompetingRisksProportionalHazards`, `Distributional` and its kin,
  `AdditiveHazards`, `ProportionalOdds` and `ProportionalIntensityHPP` have
  ridge, lasso and elastic net only.
- Any penalty for the parametric additive hazards and accelerated life
  regressions, the discrete-time regressions, `IntervalCoxPH`,
  `ProportionalIntensityNHPP` and the Cox models of recurrent events.
  `AalenAdditive` has ridge alone.

**Trees and forests (`surpyval.ml`).**

- No gap left for single events but the one under "Struck". Built: minimal
  depth, partial dependence and ICE curves, importance by horizon, and
  extremely randomised (random-cut) trees.
- Trees grown with causes (`e=`) that take left- or interval-censored rows,
  or that stop by the conditional-inference test (`selection="ctree"`).
- Bayesian additive regression trees need a sampler: out of scope.

**Measures of a prediction (`surpyval.metrics`, `diagnostics`).**

- Built: D-calibration (`d_calibration`), conformal lower bounds on
  one unit's survival time (`conformal_lower_bound`), Gönen and Heller's
  concordance for a Cox model (`gonen_heller_concordance`) and Royston and
  Sauerbrei's D and R²_D (`royston_d`).
- Decision-curve (net benefit) analysis is out of scope, as IDI and NRI
  are.

**Bridges (`surpyval.torch`, `surpyval.pymc`).**

- No gap left. Built: the Cox partial likelihood and a discrete-time
  hazard likelihood as losses (`cox_nll`, `discrete_time_nll`). Sampling
  goes through PyMC alone: a bridge to Stan or NumPyro is out of scope
  (`log_likelihood_fn` and `from_draws` work with any sampler a user
  wires up).

**Test planning and data.**

- Langlie's test, 3pod and a Robbins-Monro-Joseph phase for sensitivity
  (go/no-go) tests. Built: durations from a pair of date columns
  (`dates_to_durations`); Polars and Arrow DataFrames in the
  `fit_from_df` methods; sensitivity (go/no-go) tests
  (`surpyval.test_planning`: the probit and logit fits of the threshold
  stress, the up-and-down (Bruceton) test with Dixon and Mood's
  estimates, and Neyer's D-optimal test).

Out of scope, so not gaps: tuning, pipelines and general cross-validation
tooling; boosted trees; networks and training loops; a sampler, or a
bridge to one other than PyMC; physics of
failure;
stress-strength interference (a calculation on two fitted models, done in
the packages that use SurPyval's models).

## An axis across the others

- **Effect type** — fixed or random effects (frailty). Frailty is both the
  *clustered* kind of `multivariate` data and a random-effect modality of the
  covariate axis. It is built for single events, for competing risks
  (`CompetingRisksFrailty`), for repairable systems (a frailty per item or
  cluster of items, or one within the other, on the Poisson-process models),
  and per item in the joint model of recurrent and terminal events
  (`JointFrailty`); it is not built for multi-state models. (Shared-frailty
  models coincide with Archimedean copulas — a reason the
  multivariate-dependence machinery could be framed as `none / frailty /
  copula`.)

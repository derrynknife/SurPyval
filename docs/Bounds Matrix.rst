.. This page is written by scripts/bounds_matrix.py from
   docs/_data/bounds_matrix.json; do not edit it by hand.

Bounds Matrix
=============

Generated from ``dev`` at commit ``25004a3c`` on 2026-12-17 by ``scripts/bounds_matrix.py`` (the data: ``docs/_data/bounds_matrix.json``).

Every model of the conformance registry, every bound function it declares and every kind of bound, as the code answered when each was called on the registry's own fit of the model: the default level, two-sided, a function at the middle time of the case's query (every time of it where the middle gives no finite number); param_cb of every parameter; a summary with the first argument tuple, the bootstraps at 5 replicates (seeded), and a limit of 60 s a call. The design rule is the one in :doc:`Design Principles` and ``CLAUDE.md`` (every bound): a model aims to offer every kind of bound, and a kind it lacks is refused with a ``ValueError`` that says why and what to use instead. Where the registry's declarations (``registry_bound_methods.py`` and each case's swept bounds) and the calls disagree, the calls are what is shown, and the disagreement is listed.

Legend
------

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Symbol
     - Meaning
   * - ●
     - offered by every case and target
   * - ◐
     - offered by some cases or targets, not others
   * - ○
     - refused by design: a ValueError with a reason of its own
   * - ◌
     - refused as not built: check_bound_method's generic reason
   * - ⊘
     - not feasible: refused, and a decision in DECISIONS.md closes it
   * - ?
     - unexplained: another exception, no finite number, or method= ignored (see the list below)
   * - ⧗
     - still running at the time limit
   * - r
     - (after a symbol) a test checks it against an independent reference
   * - c
     - (after a symbol) a calibration study measures its coverage
   * - ·
     - not a kind this function takes

The kinds are grouped as the six of the bounds work: **Wald** (``wald``; the non-parametric estimates' transforms, ``bound_type=`` and ``variance=``, are Wald bounds and are listed with each row), **likelihood ratio** (``lr``; an empirical likelihood for a non-parametric estimate), **exact** (``exact``, and ``pivotal``, a pivot's exact distribution), **bootstrap** (``bootstrap``, the case bootstrap, and ``parametric_bootstrap``), **BCa** (``bca``) and **Bayesian credible** (a Bayesian fit's ``*_cri``, and the Jeffreys interval, the equal-tailed interval of the posterior under the Jeffreys prior). The simultaneous bands' ``hall-wellner`` and ``nair`` are columns of their own, as the survey's band column.

Totals
------

Cells, one per case, bound function and target, and kind:

.. list-table::
   :header-rows: 1

   * - State
     - wald
     - lr
     - exact
     - bootstrap
     - bca
     - credible
     - band
     - other
     - all
   * - not feasible
     - 21
     - 107
     - 0
     - 5
     - 0
     - 0
     - 0
     - 0
     - 133
   * - offered (coverage study)
     - 109
     - 211
     - 4
     - 2
     - 0
     - 0
     - 0
     - 0
     - 326
   * - offered (no independent reference found)
     - 1006
     - 1016
     - 32
     - 1698
     - 1392
     - 118
     - 0
     - 18
     - 5280
   * - offered (reference-tested)
     - 494
     - 185
     - 9
     - 102
     - 0
     - 4
     - 18
     - 0
     - 812
   * - refused (by design)
     - 42
     - 101
     - 292
     - 9
     - 0
     - 0
     - 0
     - 0
     - 444
   * - refused (not built)
     - 0
     - 0
     - 1346
     - 1541
     - 273
     - 0
     - 0
     - 0
     - 3160
   * - slow
     - 0
     - 42
     - 0
     - 4
     - 14
     - 0
     - 0
     - 0
     - 60
   * - unexplained
     - 11
     - 21
     - 0
     - 5
     - 4
     - 0
     - 0
     - 0
     - 41

Gaps: 74; refusals that do not name the argument, the reason or an alternative: 0; offered with no independent reference found: 647; unexplained cells: 42; still running at the limit: 60; disagreements with the registry: 41.

The matrix
----------

A row is a model class, one of its bound functions (with its targets, ``on=``) and the registry cases of that class for which the function's cells read the same; cases that read differently get rows of their own.

Parametric univariate
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - pivotal
     - boot
     - p-boot
     - BCa
     - Jeffreys
     - Cases
   * - EquivalenceModel
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence
   * - EquivalenceModel
     - cb_at_usage
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence
   * - EquivalenceModel
     - param_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence
   * - EquivalenceModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - WeibullEquivalence
   * - EquivalenceModel
     - quantile_cb_at_usage
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence
   * - InstantlyOccurs
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - InstantlyOccurs
   * - MixtureModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - MixtureModel
   * - MixtureModel
     - param_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - MixtureModel
   * - MixtureModel
     - quantile_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - MixtureModel
   * - NeverOccurs
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - NeverOccurs
   * - Parametric
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ExactEventTime
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta, BetaGeometric, BirnbaumSaunders, ConformanceGompertz, DiscreteWeibull (+12 more)
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ⊘
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●r
     - ○
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Exponential
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●c
     - ◐
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[complete], Gumbel[complete], LogNormal[complete], Weibull[complete]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[lfp], Exponential[offset], Exponential[zi], Gumbel, LogNormal[lfp] (+8 more)
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●r
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Gamma, LogLogistic
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ?
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Gamma[offset]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●c
     - ◌
     - ·
     - ◐⧗
     - ◌
     - ◐⧗
     - ·
     - GeneralizedF
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●r
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - LogNormal, Normal, Weibull
   * - Parametric
     - cb (sf, ff, Hf)
     - ○
     - ○
     - ○
     - ●
     - ●
     - ○
     - ●
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ○
     - ●c
     - ◐r
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Uniform
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ?
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Weibull[offset]
   * - Parametric
     - cs_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta, BetaGeometric, BirnbaumSaunders, ConformanceGompertz, DiscreteWeibull (+22 more)
   * - Parametric
     - cs_cb
     - ●
     - ⊘
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - cs_cb
     - ●
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential, Exponential[lfp], Exponential[offset], Exponential[zi], LogNormal[lfp] (+7 more)
   * - Parametric
     - cs_cb
     - ●
     - ●
     - ●
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[complete]
   * - Parametric
     - cs_cb
     - ●
     - ?
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Gamma[offset]
   * - Parametric
     - cs_cb
     - ●r
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Uniform, Weibull
   * - Parametric
     - cs_cb
     - ●
     - ?
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Weibull[offset]
   * - Parametric
     - mean_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta, BetaGeometric, BirnbaumSaunders, ConformanceGompertz, DiscreteWeibull (+14 more)
   * - Parametric
     - mean_cb
     - ●
     - ⊘
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - mean_cb
     - ●r
     - ●r
     - ○
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Exponential, Weibull
   * - Parametric
     - mean_cb
     - ●
     - ●
     - ●
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[complete]
   * - Parametric
     - mean_cb
     - ●
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[lfp], Exponential[offset], Exponential[zi], Gumbel, Gumbel[complete] (+12 more)
   * - Parametric
     - mean_cb
     - ●
     - ?
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Gamma[offset]
   * - Parametric
     - mean_cb
     - ●r
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - LogLogistic
   * - Parametric
     - mean_cb
     - ●r
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - LogNormal
   * - Parametric
     - mean_cb
     - ○
     - ●
     - ●
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Uniform
   * - Parametric
     - mean_cb
     - ●
     - ?
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Weibull[offset]
   * - Parametric
     - mrl_cb
     - ●
     - ⧗
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta, BetaGeometric, ExpoWeibull, GeneralizedF, GeneralizedGamma
   * - Parametric
     - mrl_cb
     - ●
     - ⊘
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - mrl_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - BirnbaumSaunders, ConformanceGompertz, DiscreteWeibull, Discretize(Weibull), Gamma (+17 more)
   * - Parametric
     - mrl_cb
     - ●
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential, Exponential[lfp], Exponential[offset], Exponential[zi], LogNormal[lfp] (+6 more)
   * - Parametric
     - mrl_cb
     - ●
     - ●
     - ●
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[complete]
   * - Parametric
     - mrl_cb
     - ●
     - ?
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Gamma[offset]
   * - Parametric
     - mrl_cb
     - ●
     - ⧗
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - LogNormal[offset]
   * - Parametric
     - mrl_cb
     - ○
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Uniform
   * - Parametric
     - mrl_cb
     - ●r
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Weibull
   * - Parametric
     - mrl_cb
     - ●
     - ?
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Weibull[offset]
   * - Parametric
     - param_cb
     - ●
     - ●r
     - ●r
     - ·
     - ●
     - ◌
     - ●
     - ●
     - Bernoulli, Binomial, FixedEventProbability
   * - Parametric
     - param_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta, BetaGeometric, BirnbaumSaunders, ConformanceGompertz, DiscreteWeibull (+6 more)
   * - Parametric
     - param_cb
     - ?
     - ⊘
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - param_cb
     - ●r
     - ●r
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ExpoWeibull, Gamma, Geometric, LogLogistic, Logistic
   * - Parametric
     - param_cb
     - ●r
     - ●r
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential, Gumbel, LogNormal, Normal, Poisson (+1 more)
   * - Parametric
     - param_cb
     - ●c
     - ●
     - ●c
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[complete], Gumbel[complete], LogNormal[complete], Weibull[complete]
   * - Parametric
     - param_cb
     - ●c
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[lfp], Exponential[offset], Exponential[zi], LogNormal[lfp], LogNormal[offset] (+6 more)
   * - Parametric
     - param_cb
     - ●c
     - ●r
     - ◌
     - ·
     - ?
     - ◌
     - ?
     - ·
     - GeneralizedF
   * - Parametric
     - param_cb
     - ●c
     - ●r
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - GeneralizedGamma, Gompertz, NegativeBinomial
   * - Parametric
     - param_cb
     - ●r
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - GumbelLEV
   * - Parametric
     - param_cb
     - ○
     - ○
     - ○
     - ●
     - ●
     - ◌
     - ●
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - Parametric
     - param_cb
     - ●r
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Rayleigh
   * - Parametric
     - param_cb
     - ○
     - ●r
     - ●r
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Uniform
   * - Parametric
     - quantile_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta, BetaGeometric, BirnbaumSaunders, ConformanceGompertz, DiscreteWeibull (+7 more)
   * - Parametric
     - quantile_cb
     - ●
     - ⊘
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - quantile_cb
     - ●
     - ●r
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ExpoWeibull, Gamma, GeneralizedF, GeneralizedGamma, Geometric (+2 more)
   * - Parametric
     - quantile_cb
     - ●r
     - ●r
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential, LogNormal, Weibull
   * - Parametric
     - quantile_cb
     - ●
     - ●
     - ●
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[complete], Gumbel[complete], LogNormal[complete], Weibull[complete]
   * - Parametric
     - quantile_cb
     - ●
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Exponential[lfp], Exponential[offset], Exponential[zi], Gumbel, LogNormal[lfp] (+7 more)
   * - Parametric
     - quantile_cb
     - ●
     - ?
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Gamma[offset]
   * - Parametric
     - quantile_cb
     - ●r
     - ●r
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - LogLogistic
   * - Parametric
     - quantile_cb
     - ○
     - ○
     - ○
     - ●
     - ●
     - ○
     - ●
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - Parametric
     - quantile_cb
     - ●
     - ●r
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Normal, Poisson
   * - Parametric
     - quantile_cb
     - ○
     - ●
     - ●r
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Uniform
   * - Parametric
     - quantile_cb
     - ●
     - ?
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - Weibull[offset]
   * - Parametric
     - rmst_cb
     - ●r
     - ●r
     - ◌
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Beta, BirnbaumSaunders, ConformanceGompertz, Gamma, Gamma[lfp] (+15 more)
   * - Parametric
     - rmst_cb
     - ●r
     - ⊘
     - ◌
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Beta4
   * - Parametric
     - rmst_cb
     - ●r
     - ⧗
     - ◌
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - ExpoWeibull, GeneralizedF, GeneralizedGamma
   * - Parametric
     - rmst_cb
     - ●r
     - ●r
     - ○
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Exponential, Exponential[lfp], Exponential[offset], Exponential[zi], LogNormal[lfp] (+6 more)
   * - Parametric
     - rmst_cb
     - ●r
     - ●r
     - ●
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Exponential[complete]
   * - Parametric
     - rmst_cb
     - ●r
     - ?
     - ◌
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Gamma[offset]
   * - Parametric
     - rmst_cb
     - ○
     - ●r
     - ◌
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Uniform
   * - Parametric
     - rmst_cb
     - ●r
     - ?
     - ○
     - ·
     - ●r
     - ◌
     - ●
     - ·
     - Weibull[offset]

Regression
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - Cases
   * - DiscreteTimeRegressionModel
     - cb (sf, ff, Hf, hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - DiscreteTimeRegression, DiscreteTimeRegression[logit,constant]
   * - DiscreteTimeRegressionModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ◌
     - DiscreteTimeRegression
   * - DiscreteTimeRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - DiscreteTimeRegression[logit,constant]
   * - DistributionalRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - DistributionalRegressionModel
     - cs_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - DistributionalRegressionModel
     - mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+15 more)
   * - DistributionalRegressionModel
     - mean_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - GammaZeroInflated, LogLogisticZeroInflated
   * - DistributionalRegressionModel
     - mean_cb
     - ●r
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - WeibullMixtureCure
   * - DistributionalRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialDistributional, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional, GammaMixtureCure (+13 more)
   * - DistributionalRegressionModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialMixtureCure, WeibullMixtureCure
   * - DistributionalRegressionModel
     - param_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - LogLogisticPromotionTimeCure, LogNormalPromotionTimeCure, WeibullPromotionTimeCure
   * - DistributionalRegressionModel
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialDistributional, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional, GammaMixtureCure (+16 more)
   * - DistributionalRegressionModel
     - quantile_cb
     - ●r
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialMixtureCure, WeibullMixtureCure
   * - DistributionalRegressionModel
     - rmst_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - ExcessHazard
     - cb (sf, ff, Hf)
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExcessHazard
   * - ExcessHazard
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExcessHazard
   * - FrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty[inverse_gaussian], WeibullFrailty[lognormal] (+1 more)
   * - FrailtyModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - WeibullFrailty
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT (+29 more)
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - LogNormalAFT, WeibullAH, WeibullPH, WeibullPO
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - WeibullAFT
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ●
     - WeibullAL[Exponential]
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - WeibullAL[Linear], WeibullAL[Power]
   * - ParametricRegressionModel
     - cs_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT (+36 more)
   * - ParametricRegressionModel
     - cs_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - WeibullPH
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT (+29 more)
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - GammaAH, RoystonParmarPH, RoystonParmarPO
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ○
     - ◌
     - ?
     - ◌
     - ?
     - GumbelAH, LogisticAH, NormalAH
   * - ParametricRegressionModel
     - mean_cb
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ●
     - WeibullAL[Exponential], WeibullAL[Power]
   * - ParametricRegressionModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPO, GammaAH, GammaPH (+25 more)
   * - ParametricRegressionModel
     - param_cb
     - ●r
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialPH, GammaAFT, GumbelPH, LogNormalAFT, LogNormalPH (+7 more)
   * - ParametricRegressionModel
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT (+34 more)
   * - ParametricRegressionModel
     - quantile_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - WeibullAFT
   * - ParametricRegressionModel
     - quantile_cb
     - ●r
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - WeibullAL[Exponential]
   * - ParametricRegressionModel
     - quantile_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - WeibullPH
   * - ParametricRegressionModel
     - rmst_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPO, GammaAFT, GammaAH (+29 more)
   * - ParametricRegressionModel
     - rmst_cb
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ●
     - ExponentialPH, WeibullPH
   * - ParametricRegressionModel
     - rmst_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - LogNormalAFT, WeibullAFT, WeibullAL[Exponential], WeibullAL[Power]
   * - ParametricRegressionModel
     - rmst_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - RoystonParmarPH, RoystonParmarPO
   * - RoystonParmarModel
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - RoystonParmar

Non-parametric
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - H-W band
     - Nair band
     - Cases
   * - NonParametric
     - band (sf, ff, Hf)
     - ○
     - ○
     - ◌
     - ●r
     - ◌
     - ◌
     - ●r
     - ●r
     - FlemingHarrington, KaplanMeier, NelsonAalen
   * - NonParametric
     - cb (sf, ff, Hf)
     - ●r
     - ●c
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington
   * - NonParametric
     - cb (sf, ff, Hf)
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - KaplanMeier
   * - NonParametric
     - cb (sf, ff, Hf)
     - ●r
     - ●c
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - NelsonAalen
   * - NonParametric
     - cb (sf, ff, Hf)
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - cs_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, KaplanMeier, NelsonAalen
   * - NonParametric
     - cs_cb
     - ○
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - mean_cb
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - mean_cb
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - KaplanMeier
   * - NonParametric
     - mean_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - median_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - median_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - KaplanMeier
   * - NonParametric
     - median_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - quantile_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - quantile_cb
     - ●r
     - ●
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - KaplanMeier
   * - NonParametric
     - quantile_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - rmst
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - rmst
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - KaplanMeier
   * - NonParametric
     - rmst
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - RelativeSurvival
     - cb (sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - RelativeSurvival

Semi-parametric
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - Cases
   * - AalenAdditiveModel
     - cb (sf, ff, Hf)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - AalenAdditive
   * - AdditiveHazardsModel
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - AdditiveHazards
   * - BuckleyJamesModel
     - param_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - BuckleyJames
   * - CoxAalenModel
     - cb (sf, ff, Hf)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - CoxAalen
   * - CoxAalenModel
     - param_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - CoxAalen
   * - CoxFrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxFrailty, CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable]
   * - CoxMixedEffectsModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxMixedEffects
   * - CoxNPMLEModel
     - cb (sf, ff, Hf)
     - ⊘
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CoxPH[interval]
   * - CoxNPMLEModel
     - cb (sf, ff, Hf, cif)
     - ⊘
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CoxPH[interval, causes]
   * - CoxNPMLEModel
     - cb (sf, ff, Hf)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CoxPH[right-truncated]
   * - CoxNPMLEModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - CoxPH[interval], CoxPH[interval, causes]
   * - CoxNPMLEModel
     - param_cb
     - ?
     - ?
     - ◌
     - ?
     - ◌
     - ◌
     - CoxPH[right-truncated]
   * - IntervalCoxPHModel
     - cb (sf, ff, Hf)
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - IntervalCoxPH
   * - IntervalCoxPHModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - IntervalCoxPH
   * - LandmarkCox
     - cb (sf, ff, Hf)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - LandmarkCox
   * - ProportionalOddsModel
     - param_cb
     - ●c
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ProportionalOdds
   * - QuantileRegressionModel
     - cb (sf, ff, Hf)
     - ⊘
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - QuantileRegression, QuantileRegression[portnoy]
   * - QuantileRegressionModel
     - param_cb
     - ⊘
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - QuantileRegression, QuantileRegression[portnoy]
   * - QuantileRegressionModel
     - quantile_cb
     - ⊘
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - QuantileRegression, QuantileRegression[portnoy]
   * - RankAFTModel
     - param_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - RankAFT, RankAFT[logrank]
   * - SemiParametricRegressionModel
     - cb (sf, ff, Hf)
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CoxPH, CoxPH[strata]

Recurrent
~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - Cases
   * - CauseSpecificAndersenGill
     - cif_cb
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CauseSpecificAndersenGill
   * - CauseSpecificAndersenGill
     - total_cif_cb
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CauseSpecificAndersenGill
   * - CauseSpecificMCF
     - mcf_cb
     - ●
     - ○
     - ◌
     - ●r
     - ◌
     - ◌
     - CauseSpecificMCF
   * - CauseSpecificNHPP
     - cif_cb
     - ●r
     - ●
     - ○
     - ●
     - ●
     - ●
     - CauseSpecificNHPP
   * - CauseSpecificNHPP
     - cif_cb
     - ●r
     - ●
     - ●
     - ●
     - ●
     - ●
     - CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - iif_cb
     - ●r
     - ●
     - ●
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - mtbf_cb
     - ●r
     - ●
     - ●
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - total_cif_cb
     - ●r
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - total_iif_cb
     - ●r
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - total_mtbf_cb
     - ●r
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificProportionalIntensity
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificProportionalIntensity
   * - CauseSpecificProportionalIntensity
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificProportionalIntensity
   * - CauseSpecificProportionalIntensity
     - mtbf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificProportionalIntensity
   * - CauseSpecificProportionalIntensity
     - total_cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificProportionalIntensity
   * - CauseSpecificProportionalIntensity
     - total_iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificProportionalIntensity
   * - CauseSpecificProportionalIntensity
     - total_mtbf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificProportionalIntensity
   * - JelinskiMorandaModel
     - current_rate_cb
     - ●
     - ●r
     - ◌
     - ⊘
     - ●
     - ◌
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - mtbf_cb
     - ●
     - ●r
     - ◌
     - ⊘
     - ●
     - ◌
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ⊘
     - ●
     - ◌
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - remaining_faults_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ◌
     - JelinskiMoranda
   * - JointFrailtyModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - JointFrailtyModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - JointFrailtyModel
     - mcf_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - JointFrailtyModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - JointFrailtyModel
     - sf_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - LittlewoodVerrallModel
     - param_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●r
     - ◌
     - LittlewoodVerrall
   * - NonParametricCounting
     - mcf_cb
     - ●r
     - ○
     - ◌
     - ●r
     - ◌
     - ◌
     - NonParametricCounting
   * - PanelCountMCF
     - mcf_cb
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - PanelCountMCF
   * - PanelCountRegression
     - mcf_cb
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - PanelCountRegression
   * - PanelCountRegression
     - param_cb
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - PanelCountRegression
   * - ParametricRecurrenceModel
     - cif_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, EffortClock, InflectionS, RayleighDefects, YamadaDelayedS
   * - ParametricRecurrenceModel
     - cif_cb
     - ●c
     - ●
     - ○
     - ●
     - ●
     - ●
     - CoxLewis, Duane, GoelOkumoto, MusaOkumoto
   * - ParametricRecurrenceModel
     - cif_cb
     - ●r
     - ●
     - ○
     - ●
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - cif_cb
     - ●r
     - ●
     - ●
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - expected_events_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, EffortClock (+6 more)
   * - ParametricRecurrenceModel
     - iif_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, EffortClock, InflectionS, RayleighDefects, YamadaDelayedS
   * - ParametricRecurrenceModel
     - iif_cb
     - ●c
     - ●
     - ○
     - ●
     - ●
     - ●
     - CoxLewis, Duane, GoelOkumoto, MusaOkumoto
   * - ParametricRecurrenceModel
     - iif_cb
     - ●r
     - ●
     - ●
     - ●
     - ●
     - ●
     - CrowAMSAA, HPP
   * - ParametricRecurrenceModel
     - mtbf_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, Duane, EffortClock, GoelOkumoto (+4 more)
   * - ParametricRecurrenceModel
     - mtbf_cb
     - ●r
     - ●
     - ●r
     - ●
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - mtbf_cb
     - ●r
     - ●
     - ●
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - next_failure_sf_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, HPP (+4 more)
   * - ParametricRecurrenceModel
     - next_failure_sf_cb
     - ●r
     - ●
     - ○
     - ●
     - ●
     - ●
     - EffortClock, GoelOkumoto
   * - ParametricRecurrenceModel
     - param_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, EffortClock, InflectionS, RayleighDefects, YamadaDelayedS
   * - ParametricRecurrenceModel
     - param_cb
     - ●c
     - ●
     - ○
     - ●
     - ●
     - ●
     - CoxLewis, GoelOkumoto, MusaOkumoto
   * - ParametricRecurrenceModel
     - param_cb
     - ●r
     - ●r
     - ○
     - ●r
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - param_cb
     - ●r
     - ●
     - ○
     - ●
     - ●
     - ●
     - Duane
   * - ParametricRecurrenceModel
     - param_cb
     - ●
     - ●
     - ●
     - ●r
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - release_time_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, EffortClock, InflectionS, RayleighDefects (+1 more)
   * - ParametricRecurrenceModel
     - release_time_cb
     - ●c
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - remaining_faults_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, EffortClock, InflectionS, RayleighDefects (+1 more)
   * - ParametricRecurrenceModel
     - remaining_faults_cb
     - ●c
     - ●
     - ○
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - time_to_intensity_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, InflectionS (+3 more)
   * - ParametricRecurrenceModel
     - time_to_intensity_cb
     - ●
     - ●r
     - ○
     - ●
     - ●
     - ●
     - EffortClock
   * - ParametricRecurrenceModel
     - time_to_intensity_cb
     - ●c
     - ●r
     - ○
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - time_to_reliability_cb
     - ●
     - ●
     - ○
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, InflectionS (+3 more)
   * - ParametricRecurrenceModel
     - time_to_reliability_cb
     - ●r
     - ●
     - ○
     - ●
     - ●
     - ●
     - EffortClock, GoelOkumoto
   * - ProportionalIntensityModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityHPP, ProportionalIntensityNHPP
   * - ProportionalIntensityModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityHPP, ProportionalIntensityNHPP
   * - ProportionalIntensityModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityHPP, ProportionalIntensityNHPP
   * - RecurrentCoxModel
     - cif_cb
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - AndersenGill, PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld
   * - RenewalModel
     - param_cb
     - ?
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - ARA, ARI
   * - RenewalModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ●r
     - ●
     - GeneralizedOneRenewal
   * - RenewalModel
     - param_cb
     - ?
     - ●r
     - ◌
     - ●
     - ●r
     - ●
     - GeneralizedRenewal
   * - RenewalModel
     - param_cb
     - ?
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GeneralizedRenewal[kijima ii]
   * - SharedFrailtyModel
     - cif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma], Duane[frailty=lognormal]
   * - SharedFrailtyModel
     - cif_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian]
   * - SharedFrailtyModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal]
   * - SharedFrailtyModel
     - iif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma], Duane[frailty=lognormal]
   * - SharedFrailtyModel
     - iif_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian]
   * - SharedFrailtyModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal]
   * - SharedFrailtyModel
     - mcf_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma], CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian], Duane[frailty=lognormal], ProportionalIntensityNHPP[frailty=gamma] (+1 more)
   * - SharedFrailtyModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma]
   * - SharedFrailtyModel
     - param_cb
     - ●r
     - ●r
     - ◌
     - ●r
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian]
   * - SharedFrailtyModel
     - param_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - Duane[frailty=lognormal]
   * - SharedFrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal]

Multistate / competing risks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - Cases
   * - CompetingRisks
     - cb (cif, sf, ff, Hf)
     - ●r
     - ○
     - ◌
     - ●r
     - ◌
     - ◌
     - CompetingRisks[Kaplan-Meier], CompetingRisks[Nelson-Aalen], CompetingRisks[tl]
   * - CompetingRisks
     - cb (cif, sf, ff)
     - ⊘
     - ⊘
     - ◌
     - ●r
     - ◌
     - ◌
     - CompetingRisks[interval]
   * - CompetingRisks
     - rmtl
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisks[Kaplan-Meier], CompetingRisks[Nelson-Aalen], CompetingRisks[tl]
   * - CompetingRisksProportionalHazards
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - CompetingRisksProportionalHazards[Cox], CompetingRisksProportionalHazards[Fine-Gray]
   * - FineGrayModel
     - cb (cif, sf)
     - ●r
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - FineGray
   * - FineGrayModel
     - cb (cif, sf)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - FineGray[cluster], FineGray[strata], FineGray[tl]
   * - MultiState
     - cb (occupancy)
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - MultiState
   * - MultiStateProportionalHazards
     - cb (occupancy)
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - MultiStateProportionalHazards, MultiStateProportionalHazards[shared]
   * - MultiStateProportionalHazards
     - cb (occupancy)
     - ⊘
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - MultiStateProportionalHazards[reset]
   * - PanelMultiState
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiState, PanelMultiState[misclassification]
   * - PanelMultiState
     - param_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiState
   * - PanelMultiState
     - param_cb
     - ●r
     - ⧗
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiState[misclassification]
   * - PanelMultiState
     - sojourn_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiState, PanelMultiState[misclassification]
   * - PanelMultiStateRegression
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiStateRegression, PanelMultiStateRegression[misclassification]
   * - PanelMultiStateRegression
     - param_cb
     - ●r
     - ⧗
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiStateRegression, PanelMultiStateRegression[misclassification]
   * - PanelMultiStateRegression
     - sojourn_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - PanelMultiStateRegression, PanelMultiStateRegression[misclassification]
   * - ParametricCompetingRisks
     - cb (cif, sf, ff, Hf)
     - ●r
     - ●r
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricCompetingRisks, ParametricCompetingRisks[interval]
   * - ParametricCompetingRisks
     - rmtl
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricCompetingRisks, ParametricCompetingRisks[interval]
   * - ParametricCompetingRisksRegression
     - cb (cif, sf, ff, Hf)
     - ●
     - ◐⧗
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricCompetingRisksRegression
   * - ParametricMultiState
     - cb (occupancy)
     - ●r
     - ⧗
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiState
   * - ParametricMultiState
     - cb (occupancy)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiState[interval], ParametricMultiState[reset], ParametricMultiState[truncated]
   * - ParametricMultiState
     - length_of_stay_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiState
   * - ParametricMultiState
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiState[interval], ParametricMultiState[reset], ParametricMultiState[truncated]
   * - ParametricMultiStateRegression
     - cb (occupancy)
     - ●r
     - ⧗
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiStateRegression, ParametricMultiStateRegression[reset]
   * - ParametricMultiStateRegression
     - cb (occupancy)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiStateRegression[interval]
   * - ParametricMultiStateRegression
     - length_of_stay_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiStateRegression, ParametricMultiStateRegression[reset]
   * - ParametricMultiStateRegression
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricMultiStateRegression[interval]
   * - ParametricPanelMultiState
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●r
     - ◌
     - ◌
     - ParametricPanelMultiState
   * - ParametricPanelMultiState
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●r
     - ◌
     - ◌
     - ParametricPanelMultiState
   * - ParametricPanelMultiStateRegression
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricPanelMultiStateRegression
   * - ParametricPanelMultiStateRegression
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ParametricPanelMultiStateRegression

Copulas / multivariate
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - Cases
   * - BivariateNonParametric
     - cb (sf, ff)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai]
   * - BivariateNonParametric
     - kendall_tau_cb
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai]
   * - CopulaModel
     - cb (sf, ff)
     - ?
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - AMHCopula
   * - CopulaModel
     - cb (sf, ff)
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ClaytonCopula, ClaytonCopula[rotation=180], FrankCopula, GaussianCopula, GaussianCopula[D=3] (+4 more)
   * - CopulaModel
     - cb (sf, ff)
     - ○
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ClaytonCopula[margins=KaplanMeier]
   * - CopulaModel
     - cb (sf, ff)
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - GumbelCopula
   * - CopulaModel
     - cb (sf, ff)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - IndependenceCopula
   * - CopulaModel
     - kendall_tau_cb
     - ?
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - AMHCopula
   * - CopulaModel
     - kendall_tau_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+2 more)
   * - CopulaModel
     - kendall_tau_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - IndependenceCopula
   * - CopulaModel
     - kendall_tau_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - JoeCopula
   * - CopulaModel
     - param_cb
     - ?
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - AMHCopula
   * - CopulaModel
     - param_cb
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+7 more)
   * - CopulaModel
     - param_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - GumbelCopula
   * - CopulaModel
     - param_cb
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - IndependenceCopula
   * - CopulaModel
     - spearman_rho_cb
     - ?
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - AMHCopula
   * - CopulaModel
     - spearman_rho_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+2 more)
   * - CopulaModel
     - spearman_rho_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - IndependenceCopula
   * - CopulaModel
     - spearman_rho_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - JoeCopula

Degradation
~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - (no method=)
     - Cases
   * - DegradationModel
     - cb (sf, ff, Hf)
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - DegradationAnalysis[linear]
   * - DegradationModel
     - cb (sf, ff, Hf)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - DegradationAnalysis[power], DegradationAnalysis[spline]
   * - DegradationModel
     - induced_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - DegradationAnalysis[linear]
   * - DegradationModel
     - induced_cb
     - ○
     - ●
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - DegradationAnalysis[spline]
   * - DegradationModel
     - predict_rul
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline]
   * - DestructiveDegradationModel
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - DestructiveDegradation
   * - GammaProcessModel
     - cb (sf, ff, Hf)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaProcess
   * - GammaProcessModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaProcess
   * - GammaProcessModel
     - predict_rul
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - GammaProcess
   * - InducedFailureDistribution
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - InducedFailureDistribution
   * - WienerProcessModel
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WienerProcess
   * - WienerProcessModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WienerProcess
   * - WienerProcessModel
     - predict_rul
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - WienerProcess

Bayesian
~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - credible
     - Cases
   * - BayesianCauseSpecific
     - cri
     - ●r
     - CauseSpecificNHPP[bayes]
   * - BayesianCauseSpecific
     - param_cri
     - ●r
     - CauseSpecificNHPP[bayes]
   * - BayesianCompetingRisks
     - cri
     - ●
     - ParametricCompetingRisks[bayes], ParametricCompetingRisks[interval, bayes]
   * - BayesianCompetingRisks
     - param_cri
     - ●
     - ParametricCompetingRisks[bayes], ParametricCompetingRisks[interval, bayes]
   * - BayesianCompetingRisks
     - quantile_cri
     - ●
     - ParametricCompetingRisks[bayes], ParametricCompetingRisks[interval, bayes]
   * - BayesianCompetingRisksRegression
     - cri
     - ●
     - ParametricCompetingRisksRegression[bayes]
   * - BayesianCompetingRisksRegression
     - param_cri
     - ●
     - ParametricCompetingRisksRegression[bayes]
   * - BayesianCompetingRisksRegression
     - quantile_cri
     - ●
     - ParametricCompetingRisksRegression[bayes]
   * - BayesianCox
     - cri
     - ●
     - CoxPH[bayes]
   * - BayesianCox
     - param_cri
     - ●
     - CoxPH[bayes]
   * - BayesianCox
     - quantile_cri
     - ●
     - CoxPH[bayes]
   * - BayesianFrailty
     - cri
     - ●
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - param_cri
     - ●
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - quantile_cri
     - ●
     - WeibullFrailty[bayes]
   * - BayesianMixtureCure
     - cri
     - ●
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - param_cri
     - ●
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - quantile_cri
     - ●
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMultiState
     - length_of_stay_cri
     - ●
     - ParametricMultiState[bayes]
   * - BayesianMultiState
     - occupancy_cri
     - ●
     - ParametricMultiState[bayes]
   * - BayesianMultiState
     - param_cri
     - ●
     - ParametricMultiState[bayes]
   * - BayesianMultiStateRegression
     - length_of_stay_cri
     - ●
     - ParametricMultiStateRegression[bayes]
   * - BayesianMultiStateRegression
     - occupancy_cri
     - ●
     - ParametricMultiStateRegression[bayes]
   * - BayesianMultiStateRegression
     - param_cri
     - ●
     - ParametricMultiStateRegression[bayes]
   * - BayesianParametric
     - cri
     - ●
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - mean_cri
     - ●
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - param_cri
     - ●
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - quantile_cri
     - ●
     - Exponential[bayes], Weibull[bayes]
   * - BayesianProportionalIntensity
     - cri
     - ●
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - mtbf_cri
     - ●
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - param_cri
     - ●
     - ProportionalIntensityHPP[bayes]
   * - BayesianRecurrence
     - cri
     - ●
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - mtbf_cri
     - ●
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - param_cri
     - ●
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRegression
     - cri
     - ●
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - param_cri
     - ●
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - quantile_cri
     - ●
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRenewal
     - param_cri
     - ●
     - ARA[bayes], ARI[bayes], GeneralizedRenewal[bayes]
   * - BayesianRoystonParmar
     - cri
     - ●
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - param_cri
     - ●
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - quantile_cri
     - ●
     - RoystonParmar[bayes]
   * - BayesianZeroInflated
     - cri
     - ●
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - param_cri
     - ●
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - quantile_cri
     - ●
     - WeibullZeroInflated[bayes]

Other
~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - Wald
     - LR
     - exact
     - boot
     - p-boot
     - BCa
     - Cases
   * - JointModel
     - cb (sf, ff)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - WeibullJointAFT, WeibullJointPH, WeibullJointPH[cumulative], WeibullJointPH[diagonal], WeibullJointPH[lag] (+2 more)
   * - JointModel
     - cb (sf, ff)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ◐⧗
     - WeibullJointPH[causes]
   * - JointModel
     - cb (sf, ff)
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ⧗
     - WeibullJointPH[markers], WeibullJointPH[spline]
   * - JointModel
     - cb (sf, ff)
     - ●r
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - WeibullJointPH[markers+causes]
   * - JointModel
     - cb (sf, ff)
     - ●r
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - WeibullJointPH[weight]
   * - JointModel
     - param_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - WeibullJointAFT, WeibullJointPH, WeibullJointPH[causes], WeibullJointPH[cumulative], WeibullJointPH[diagonal] (+3 more)
   * - JointModel
     - param_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - WeibullJointPH[markers], WeibullJointPH[markers+causes], WeibullJointPH[spline]
   * - JointModel
     - param_cb
     - ●
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - WeibullJointPH[weight]
   * - RandomSurvivalForest
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - RandomSurvivalForest, RandomSurvivalForest[causes]
   * - SurvivalTree
     - (no bound function)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - SurvivalTree[causes, non-parametric], SurvivalTree[causes, weibull], SurvivalTree[exponential], SurvivalTree[non-parametric], SurvivalTree[weibull]

Gaps
----

A kind that a bound function refuses and that is feasible, ranked by how feasible (high, medium, low), then by kind (Wald, LR, bootstrap, BCa, parametric bootstrap, exact) and by the number of cases. Feasible means: Wald where there is a Hessian or a variance, LR where there is a likelihood to profile (an empirical likelihood for a non-parametric estimate, the partial likelihood for a Cox model's coefficients), the bootstraps where the units can be resampled or the fit simulated, exact where a pivot or closed form exists. A refusal by design moves a gap one level down: its reason may be why the kind is not feasible, and is quoted. A Bayesian fit, a tree and a simultaneous band have no gaps in the frequentist kinds.

- **high**: CopulaModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), kendall_tau_cb, param_cb, spearman_rho_cb: the case bootstrap with a jackknife. Refused (not built). Cases: AMHCopula, ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+9 more).
- **high**: DegradationModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), induced_cb: the case bootstrap with a jackknife. Refused (not built). Cases: DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline].
- **high**: DiscreteTimeRegressionModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: DiscreteTimeRegression, DiscreteTimeRegression[logit,constant].
- **high**: ParametricCompetingRisks, ``method='bca'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), rmtl: the case bootstrap with a jackknife. Refused (not built). Cases: ParametricCompetingRisks, ParametricCompetingRisks[interval].
- **high**: ParametricMultiState, ``method='bca'`` on cb(on='occupancy'), length_of_stay_cb: the case bootstrap with a jackknife. Refused (not built). Cases: ParametricMultiState, ParametricMultiState[interval], ParametricMultiState[reset], ParametricMultiState[truncated].
- **high**: PanelMultiState, ``method='bca'`` on cb(on='occupancy'), param_cb, sojourn_cb: the case bootstrap with a jackknife. Refused (not built). Cases: PanelMultiState, PanelMultiState[misclassification].
- **high**: PanelMultiStateRegression, ``method='bca'`` on cb(on='occupancy'), param_cb, sojourn_cb: the case bootstrap with a jackknife. Refused (not built). Cases: PanelMultiStateRegression, PanelMultiStateRegression[misclassification].
- **high**: ParametricMultiStateRegression, ``method='bca'`` on cb(on='occupancy'), length_of_stay_cb: the case bootstrap with a jackknife. Refused (not built). Cases: ParametricMultiStateRegression, ParametricMultiStateRegression[interval], ParametricMultiStateRegression[reset].
- **high**: JelinskiMorandaModel, ``method='bca'`` on current_rate_cb, mtbf_cb, param_cb, remaining_faults_cb: the case bootstrap with a jackknife. Refused (not built). Cases: JelinskiMoranda.
- **high**: ParametricCompetingRisksRegression, ``method='bca'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: ParametricCompetingRisksRegression.
- **high**: DestructiveDegradationModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: DestructiveDegradation.
- **high**: ParametricPanelMultiState, ``method='bca'`` on cb(on='occupancy'), length_of_stay_cb: the case bootstrap with a jackknife. Refused (not built). Cases: ParametricPanelMultiState.
- **high**: ParametricPanelMultiStateRegression, ``method='bca'`` on cb(on='occupancy'), length_of_stay_cb: the case bootstrap with a jackknife. Refused (not built). Cases: ParametricPanelMultiStateRegression.
- **high**: LittlewoodVerrallModel, ``method='bca'`` on param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: LittlewoodVerrall.
- **medium**: BivariateNonParametric, ``method='wald'`` on kendall_tau_cb: a Greenwood-type variance. Refused (by design: no closed-form variance exists for Kendall's tau of the Dabrowska estimate). Cases: Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai].
- **medium**: CopulaModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'): a likelihood with a Hessian: the delta method. Refused (by design: The Wald bound on the joint sf carries every margin's parameter covariance into a delta method, and a non-parametric margin is a step function with none. Use th; The Wald bound on the joint ff carries every margin's parameter covariance into a delta method, and a non-parametric margin is a step function with none. Use th). Cases: ClaytonCopula[margins=KaplanMeier].
- **medium**: NonParametric, ``method='wald'`` on cs_cb: a Greenwood-type variance. Refused (by design: on interval-censored data the numbers at risk and of events are the EM's fractional masses, not counts of units, and a Greenwood-type sum over them is not the v). Cases: Turnbull.
- **medium**: PanelCountRegression, ``method='wald'`` on param_cb: a sandwich or information variance. Refused (by design: the coefficients are root-n normal (Wellner and Zhang 2007, Theorem 3.3), but their variance has no closed form and no estimator of it is given for these step-f). Cases: PanelCountRegression.
- **medium**: ParametricRegressionModel, ``method='lr'`` on mean_cb: a likelihood to profile. Refused (by design: use method='wald' or method='bootstrap'.). Cases: GumbelAH, LogisticAH, NormalAH.
- **medium**: NonParametric, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cs_cb, mean_cb, median_cb, quantile_cb, rmst: the case bootstrap with a jackknife. Refused (not built). Cases: FlemingHarrington, KaplanMeier, NelsonAalen, Turnbull.
- **medium**: CompetingRisks, ``method='bca'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), rmtl: the case bootstrap with a jackknife. Refused (not built). Cases: CompetingRisks[Kaplan-Meier], CompetingRisks[Nelson-Aalen], CompetingRisks[interval], CompetingRisks[tl].
- **medium**: CoxNPMLEModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, cb(on='cif'): the case bootstrap with a jackknife. Refused (not built). Cases: CoxPH[interval], CoxPH[interval, causes], CoxPH[right-truncated].
- **medium**: QuantileRegressionModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the case bootstrap with a jackknife. Refused (not built). Cases: QuantileRegression, QuantileRegression[portnoy].
- **medium**: BivariateNonParametric, ``method='bca'`` on cb(on='sf'), cb(on='ff'), kendall_tau_cb: the case bootstrap with a jackknife. Refused (not built). Cases: Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai].
- **medium**: FineGrayModel, ``method='bca'`` on cb(on='cif'), cb(on='sf'): the case bootstrap with a jackknife. Refused (not built). Cases: FineGray, FineGray[cluster], FineGray[strata], FineGray[tl].
- **medium**: SemiParametricRegressionModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: CoxPH, CoxPH[strata].
- **medium**: CoxAalenModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CoxAalen.
- **medium**: IntervalCoxPHModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: IntervalCoxPH.
- **medium**: RecurrentCoxModel, ``method='bca'`` on cif_cb: the case bootstrap with a jackknife. Refused (not built). Cases: AndersenGill, PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld.
- **medium**: AalenAdditiveModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: AalenAdditive.
- **medium**: LandmarkCox, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: LandmarkCox.
- **medium**: MultiStateProportionalHazards, ``method='bca'`` on cb(on='occupancy'): the case bootstrap with a jackknife. Refused (not built). Cases: MultiStateProportionalHazards, MultiStateProportionalHazards[reset], MultiStateProportionalHazards[shared].
- **medium**: RelativeSurvival, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: RelativeSurvival.
- **medium**: CauseSpecificAndersenGill, ``method='bca'`` on cif_cb, total_cif_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CauseSpecificAndersenGill.
- **medium**: PanelCountRegression, ``method='bca'`` on mcf_cb, param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: PanelCountRegression.
- **medium**: RankAFTModel, ``method='bca'`` on param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: RankAFT, RankAFT[logrank].
- **medium**: BuckleyJamesModel, ``method='bca'`` on param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: BuckleyJames.
- **medium**: CauseSpecificMCF, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CauseSpecificMCF.
- **medium**: MultiState, ``method='bca'`` on cb(on='occupancy'): the case bootstrap with a jackknife. Refused (not built). Cases: MultiState.
- **medium**: NonParametricCounting, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: NonParametricCounting.
- **medium**: PanelCountMCF, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: PanelCountMCF.
- **medium**: Parametric, ``method='parametric_bootstrap'`` on param_cb, cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, mrl_cb, quantile_cb, rmst_cb: simulate from the fit and refit. Refused (not built). Cases: Bernoulli, Beta, Beta4, BetaGeometric, Binomial, BirnbaumSaunders (+44 more).
- **medium**: ParametricRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, param_cb, quantile_cb, rmst_cb: simulate from the fit and refit. Refused (not built). Cases: ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT, GammaAH (+36 more).
- **medium**: DistributionalRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, param_cb, quantile_cb, rmst_cb: simulate from the fit and refit. Refused (not built). Cases: ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional, GammaMixtureCure (+17 more).
- **medium**: CopulaModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), kendall_tau_cb, param_cb, spearman_rho_cb: simulate from the fit and refit. Refused (not built). Cases: AMHCopula, ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+9 more).
- **medium**: EquivalenceModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb_at_usage, param_cb, quantile_cb_at_usage: simulate from the fit and refit. Refused (not built). Cases: ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence.
- **medium**: SharedFrailtyModel, ``method='parametric_bootstrap'`` on cif_cb, iif_cb, mcf_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: CoxLewis[frailty=gamma], CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian], Duane[frailty=lognormal], ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal].
- **medium**: DegradationModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), induced_cb: simulate from the fit and refit. Refused (not built). Cases: DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline].
- **medium**: DiscreteTimeRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), param_cb: simulate from the fit and refit. Refused (not built). Cases: DiscreteTimeRegression, DiscreteTimeRegression[logit,constant].
- **medium**: ParametricCompetingRisks, ``method='parametric_bootstrap'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), rmtl: simulate from the fit and refit. Refused (not built). Cases: ParametricCompetingRisks, ParametricCompetingRisks[interval].
- **medium**: ParametricMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricMultiState, ParametricMultiState[interval], ParametricMultiState[reset], ParametricMultiState[truncated].
- **medium**: FrailtyModel, ``method='parametric_bootstrap'`` on param_cb: simulate from the fit and refit. Refused (not built). Cases: ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty, WeibullFrailty[inverse_gaussian], WeibullFrailty[lognormal] (+1 more).
- **medium**: MixtureModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: MixtureModel.
- **medium**: PanelMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), param_cb, sojourn_cb: simulate from the fit and refit. Refused (not built). Cases: PanelMultiState, PanelMultiState[misclassification].
- **medium**: PanelMultiStateRegression, ``method='parametric_bootstrap'`` on cb(on='occupancy'), param_cb, sojourn_cb: simulate from the fit and refit. Refused (not built). Cases: PanelMultiStateRegression, PanelMultiStateRegression[misclassification].
- **medium**: ParametricMultiStateRegression, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricMultiStateRegression, ParametricMultiStateRegression[interval], ParametricMultiStateRegression[reset].
- **medium**: JointFrailtyModel, ``method='parametric_bootstrap'`` on cif_cb, iif_cb, mcf_cb, param_cb, sf_cb: simulate from the fit and refit. Refused (not built). Cases: JointFrailty.
- **medium**: ExcessHazard, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: simulate from the fit and refit. Refused (not built). Cases: ExcessHazard.
- **medium**: GammaProcessModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: simulate from the fit and refit. Refused (not built). Cases: GammaProcess.
- **medium**: ParametricCompetingRisksRegression, ``method='parametric_bootstrap'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'): simulate from the fit and refit. Refused (not built). Cases: ParametricCompetingRisksRegression.
- **medium**: WienerProcessModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: simulate from the fit and refit. Refused (not built). Cases: WienerProcess.
- **medium**: DestructiveDegradationModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): simulate from the fit and refit. Refused (not built). Cases: DestructiveDegradation.
- **medium**: RoystonParmarModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): simulate from the fit and refit. Refused (not built). Cases: RoystonParmar.
- **medium**: ParametricPanelMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricPanelMultiState.
- **medium**: ParametricPanelMultiStateRegression, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricPanelMultiStateRegression.
- **medium**: Parametric, ``method='exact'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, mrl_cb, param_cb, quantile_cb, rmst_cb: a pivot exists: the negative-binomial tail (Clopper-Pearson's). Refused (not built). Cases: Geometric, Gumbel, LogNormal, Normal, Weibull.
- **low**: CoxNPMLEModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='cif'): a profile over the baseline as well. Refused (by design: with left- or interval-censored rows that are not current-status data (case 2 or mixed censoring), or with truncation, no limit of the likelihood ratio at a poi; its chi-square limit is proved for the Kaplan-Meier estimate (one cause, no covariate, no truncation term: Thomas and Grunkemeier 1975), and no theorem for the ). Cases: CoxPH[interval], CoxPH[interval, causes], CoxPH[right-truncated].
- **low**: NonParametric, ``method='lr'`` on cs_cb, mean_cb, rmst: an empirical likelihood (Thomas-Grunkemeier). Refused (by design: the empirical-likelihood bound of cb is built for the survival at one time, not for the ratio of the survival at two times; the empirical likelihood of a mean here is of the masses of a distribution of right-censored data, whose maximum is the Kaplan-Meier estimate (Zhou, Theorem 1),). Cases: FlemingHarrington, KaplanMeier, NelsonAalen.
- **low**: FineGrayModel, ``method='lr'`` on cb(on='cif'), cb(on='sf'): a profile over the baseline as well. Refused (by design: its baseline is estimated without a likelihood to profile). Cases: FineGray, FineGray[cluster], FineGray[strata], FineGray[tl].
- **low**: BivariateNonParametric, ``method='lr'`` on cb(on='sf'), cb(on='ff'): an empirical likelihood (Thomas-Grunkemeier). Refused (by design: a likelihood-ratio bound needs a likelihood, which a non-parametric joint survival does not have (a copula, surpyval.multivariate.Clayton and the others, has on). Cases: Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai].
- **low**: IntervalCoxPHModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): a profile over the baseline as well. Refused (by design: with left- or interval-censored rows that are not current-status data (case 2 or mixed censoring), or with truncation, no limit of the likelihood ratio at a poi). Cases: IntervalCoxPH.
- **low**: MultiStateProportionalHazards, ``method='lr'`` on cb(on='occupancy'): a profile over the baseline as well. Refused (by design: its baseline hazards are estimated without a likelihood to profile). Cases: MultiStateProportionalHazards, MultiStateProportionalHazards[reset], MultiStateProportionalHazards[shared].
- **low**: ParametricRecurrenceModel, ``method='exact'`` on cif_cb, expected_events_cb, next_failure_sf_cb, param_cb, time_to_intensity_cb, time_to_reliability_cb: a pivot exists: Crow's (1982) interval at the end of a test. Refused (by design: exact bounds are built for a CrowAMSAA model (Crow's) and an HPP (chi-square), not for this model). Cases: CrowAMSAA, HPP.
- **low**: Parametric, ``method='exact'`` on cb(on='hf'), mean_cb: a pivot exists: Lawless's conditional pivot (complete or type II). Refused (by design: no closed-form (exact) interval is built for the hazard of a family of two parameters; no closed-form (exact) interval is built for the mean). Cases: Gumbel, LogNormal, Normal, Weibull.

Refusals that leave something out
---------------------------------

A refusal names the argument (``method=``), says why the bound is not there and names what to use instead (principles 2 and 22; the check is the conformance suite's own, ``test_options._refusal_problem``).

None.


Offered, with no independent reference found
---------------------------------------------

An offered kind with no test outside the conformance suite that calls the function with that kind, names the model and marks an independent reference (R, lifelines, mpmath, a closed form, a published value, ...), and no calibration study that does. Read from the tests' source, not run: a lead, not a verdict.

- AalenAdditiveModel: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``wald`` (1).
- BayesianCompetingRisks: cri ``credible`` (2); param_cri ``credible`` (2); quantile_cri ``credible`` (2).
- BayesianCompetingRisksRegression: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianCox: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianFrailty: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianMixtureCure: cri ``credible`` (2); param_cri ``credible`` (2); quantile_cri ``credible`` (2).
- BayesianMultiState: length_of_stay_cri ``credible`` (1); occupancy_cri ``credible`` (1); param_cri ``credible`` (1).
- BayesianMultiStateRegression: length_of_stay_cri ``credible`` (1); occupancy_cri ``credible`` (1); param_cri ``credible`` (1).
- BayesianParametric: cri ``credible`` (2); mean_cri ``credible`` (2); param_cri ``credible`` (2); quantile_cri ``credible`` (2).
- BayesianProportionalIntensity: cri ``credible`` (1); mtbf_cri ``credible`` (1); param_cri ``credible`` (1).
- BayesianRecurrence: cri ``credible`` (2); mtbf_cri ``credible`` (2); param_cri ``credible`` (2).
- BayesianRegression: cri ``credible`` (5); param_cri ``credible`` (5); quantile_cri ``credible`` (5).
- BayesianRenewal: param_cri ``credible`` (3).
- BayesianRoystonParmar: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianZeroInflated: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BivariateNonParametric: cb(on='ff') ``bootstrap`` (3); cb(on='ff') ``wald`` (3); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (3); kendall_tau_cb ``bootstrap`` (3).
- BuckleyJamesModel: param_cb ``bootstrap`` (1).
- CauseSpecificAndersenGill: cif_cb ``bootstrap`` (1); total_cif_cb ``bootstrap`` (1).
- CauseSpecificMCF: mcf_cb ``wald`` (1).
- CauseSpecificNHPP: cif_cb ``bca`` (2); cif_cb ``bootstrap`` (2); cif_cb ``exact`` (1); cif_cb ``lr`` (2); cif_cb ``parametric_bootstrap`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``exact`` (2); iif_cb ``lr`` (2); iif_cb ``parametric_bootstrap`` (2); mtbf_cb ``bca`` (2); mtbf_cb ``bootstrap`` (2); mtbf_cb ``exact`` (2); mtbf_cb ``lr`` (2); mtbf_cb ``parametric_bootstrap`` (2); total_cif_cb ``bca`` (2); total_cif_cb ``bootstrap`` (2); total_cif_cb ``lr`` (2); total_cif_cb ``parametric_bootstrap`` (2); total_iif_cb ``bca`` (2); total_iif_cb ``bootstrap`` (2); total_iif_cb ``lr`` (2); total_iif_cb ``parametric_bootstrap`` (2); total_mtbf_cb ``bca`` (2); total_mtbf_cb ``bootstrap`` (2); total_mtbf_cb ``lr`` (2); total_mtbf_cb ``parametric_bootstrap`` (2).
- CauseSpecificProportionalIntensity: cif_cb ``bca`` (1); cif_cb ``bootstrap`` (1); cif_cb ``lr`` (1); cif_cb ``parametric_bootstrap`` (1); cif_cb ``wald`` (1); iif_cb ``bca`` (1); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``parametric_bootstrap`` (1); iif_cb ``wald`` (1); mtbf_cb ``bca`` (1); mtbf_cb ``bootstrap`` (1); mtbf_cb ``lr`` (1); mtbf_cb ``parametric_bootstrap`` (1); mtbf_cb ``wald`` (1); total_cif_cb ``bca`` (1); total_cif_cb ``bootstrap`` (1); total_cif_cb ``lr`` (1); total_cif_cb ``parametric_bootstrap`` (1); total_cif_cb ``wald`` (1); total_iif_cb ``bca`` (1); total_iif_cb ``bootstrap`` (1); total_iif_cb ``lr`` (1); total_iif_cb ``parametric_bootstrap`` (1); total_iif_cb ``wald`` (1); total_mtbf_cb ``bca`` (1); total_mtbf_cb ``bootstrap`` (1); total_mtbf_cb ``lr`` (1); total_mtbf_cb ``parametric_bootstrap`` (1); total_mtbf_cb ``wald`` (1).
- CompetingRisks: rmtl ``bootstrap`` (3).
- CopulaModel: cb(on='ff') ``bootstrap`` (13); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (13); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); kendall_tau_cb ``bootstrap`` (10); kendall_tau_cb ``lr`` (1); kendall_tau_cb ``wald`` (1); param_cb ``bootstrap`` (14); spearman_rho_cb ``bootstrap`` (10); spearman_rho_cb ``lr`` (1); spearman_rho_cb ``wald`` (1).
- CoxAalenModel: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``wald`` (1); param_cb ``bootstrap`` (1); param_cb ``wald`` (1).
- CoxFrailtyModel: param_cb ``bca`` (3); param_cb ``bootstrap`` (3); param_cb ``lr`` (3); param_cb ``wald`` (3).
- CoxMixedEffectsModel: param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1).
- CoxNPMLEModel: cb(on='Hf') ``bootstrap`` (3); cb(on='Hf') ``wald`` (1); cb(on='cif') ``bootstrap`` (1); cb(on='ff') ``bootstrap`` (3); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (1); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); param_cb ``wald`` (2).
- DegradationModel: cb(on='Hf') ``bootstrap`` (3); cb(on='Hf') ``wald`` (2); cb(on='ff') ``bootstrap`` (3); cb(on='ff') ``wald`` (2); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (2); induced_cb ``bootstrap`` (1); induced_cb ``lr`` (2); predict_rul ``default`` (3).
- DestructiveDegradationModel: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1).
- DiscreteTimeRegressionModel: cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='hf') ``bootstrap`` (2); cb(on='hf') ``lr`` (2); cb(on='hf') ``wald`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (2); cb(on='sf') ``wald`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); param_cb ``wald`` (2).
- DistributionalRegressionModel: cb(on='Hf') ``bca`` (23); cb(on='Hf') ``bootstrap`` (23); cb(on='Hf') ``lr`` (23); cb(on='Hf') ``wald`` (23); cb(on='df') ``bca`` (23); cb(on='df') ``bootstrap`` (23); cb(on='df') ``lr`` (23); cb(on='df') ``wald`` (23); cb(on='ff') ``bca`` (23); cb(on='ff') ``bootstrap`` (23); cb(on='ff') ``lr`` (23); cb(on='ff') ``wald`` (23); cb(on='hf') ``bca`` (23); cb(on='hf') ``bootstrap`` (23); cb(on='hf') ``lr`` (23); cb(on='hf') ``wald`` (23); cb(on='sf') ``bca`` (23); cb(on='sf') ``bootstrap`` (23); cb(on='sf') ``lr`` (23); cb(on='sf') ``wald`` (23); cs_cb ``bca`` (23); cs_cb ``bootstrap`` (23); cs_cb ``lr`` (23); cs_cb ``wald`` (23); mean_cb ``bca`` (23); mean_cb ``bootstrap`` (23); mean_cb ``lr`` (20); mean_cb ``wald`` (22); param_cb ``bca`` (23); param_cb ``bootstrap`` (23); param_cb ``lr`` (21); param_cb ``wald`` (20); quantile_cb ``bca`` (23); quantile_cb ``bootstrap`` (23); quantile_cb ``lr`` (21); quantile_cb ``wald`` (21); rmst_cb ``bca`` (23); rmst_cb ``bootstrap`` (23); rmst_cb ``lr`` (23); rmst_cb ``wald`` (23).
- EquivalenceModel: cb(on='Hf') ``bca`` (5); cb(on='Hf') ``bootstrap`` (5); cb(on='Hf') ``lr`` (5); cb(on='Hf') ``wald`` (5); cb(on='ff') ``bca`` (5); cb(on='ff') ``bootstrap`` (5); cb(on='ff') ``lr`` (5); cb(on='ff') ``wald`` (5); cb(on='sf') ``bca`` (5); cb(on='sf') ``bootstrap`` (5); cb(on='sf') ``lr`` (5); cb(on='sf') ``wald`` (5); cb_at_usage ``bca`` (5); cb_at_usage ``bootstrap`` (5); cb_at_usage ``lr`` (5); cb_at_usage ``wald`` (5); param_cb ``bca`` (5); param_cb ``bootstrap`` (5); param_cb ``lr`` (4); param_cb ``wald`` (5); quantile_cb_at_usage ``bca`` (5); quantile_cb_at_usage ``bootstrap`` (5); quantile_cb_at_usage ``lr`` (5); quantile_cb_at_usage ``wald`` (5).
- ExcessHazard: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1).
- FineGrayModel: cb(on='cif') ``bootstrap`` (3); cb(on='cif') ``wald`` (3); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (3).
- FrailtyModel: param_cb ``bca`` (7); param_cb ``bootstrap`` (7); param_cb ``lr`` (6); param_cb ``wald`` (7).
- GammaProcessModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1); predict_rul ``default`` (1).
- IntervalCoxPHModel: cb(on='Hf') ``bootstrap`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bootstrap`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1).
- JelinskiMorandaModel: current_rate_cb ``parametric_bootstrap`` (1); current_rate_cb ``wald`` (1); mtbf_cb ``parametric_bootstrap`` (1); mtbf_cb ``wald`` (1); param_cb ``parametric_bootstrap`` (1); param_cb ``wald`` (1); remaining_faults_cb ``lr`` (1); remaining_faults_cb ``parametric_bootstrap`` (1); remaining_faults_cb ``wald`` (1).
- JointFrailtyModel: cif_cb ``bca`` (1); cif_cb ``bootstrap`` (1); cif_cb ``lr`` (1); cif_cb ``wald`` (1); iif_cb ``bca`` (1); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``wald`` (1); mcf_cb ``bca`` (1); mcf_cb ``bootstrap`` (1); mcf_cb ``lr`` (1); mcf_cb ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``wald`` (1); sf_cb ``bca`` (1); sf_cb ``bootstrap`` (1); sf_cb ``lr`` (1); sf_cb ``wald`` (1).
- JointModel: cb(on='ff') ``bca`` (8); cb(on='ff') ``bootstrap`` (11); cb(on='ff') ``lr`` (10); cb(on='sf') ``bca`` (7); cb(on='sf') ``bootstrap`` (11); cb(on='sf') ``lr`` (10); param_cb ``bca`` (8); param_cb ``bootstrap`` (11); param_cb ``wald`` (12).
- LandmarkCox: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``wald`` (1).
- LittlewoodVerrallModel: param_cb ``lr`` (1); param_cb ``wald`` (1).
- MixtureModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='df') ``bca`` (1); cb(on='df') ``bootstrap`` (1); cb(on='df') ``lr`` (1); cb(on='df') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='hf') ``bca`` (1); cb(on='hf') ``bootstrap`` (1); cb(on='hf') ``lr`` (1); cb(on='hf') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1); quantile_cb ``bca`` (1); quantile_cb ``bootstrap`` (1); quantile_cb ``lr`` (1); quantile_cb ``wald`` (1).
- MultiState: cb(on='occupancy') ``bootstrap`` (1).
- MultiStateProportionalHazards: cb(on='occupancy') ``bootstrap`` (3).
- NonParametric: cb(on='Hf') ``bootstrap`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='sf') ``bootstrap`` (2); cs_cb ``bootstrap`` (4); cs_cb ``wald`` (3); mean_cb ``bootstrap`` (3); median_cb ``bootstrap`` (4); median_cb ``lr`` (3); median_cb ``wald`` (3); quantile_cb ``bootstrap`` (3); quantile_cb ``lr`` (3); rmst ``bootstrap`` (3).
- PanelCountMCF: mcf_cb ``bootstrap`` (1).
- PanelCountRegression: mcf_cb ``bootstrap`` (1); param_cb ``bootstrap`` (1).
- PanelMultiState: cb(on='occupancy') ``bootstrap`` (2); cb(on='occupancy') ``lr`` (2); cb(on='occupancy') ``wald`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); sojourn_cb ``bootstrap`` (2); sojourn_cb ``lr`` (2).
- PanelMultiStateRegression: cb(on='occupancy') ``bootstrap`` (2); cb(on='occupancy') ``lr`` (2); cb(on='occupancy') ``wald`` (2); param_cb ``bootstrap`` (2); sojourn_cb ``bootstrap`` (2); sojourn_cb ``lr`` (2).
- Parametric: cb(on='Hf') ``bca`` (47); cb(on='Hf') ``bootstrap`` (46); cb(on='Hf') ``exact`` (4); cb(on='Hf') ``pivotal`` (2); cb(on='df') ``bca`` (45); cb(on='df') ``bootstrap`` (44); cb(on='ff') ``bca`` (47); cb(on='ff') ``bootstrap`` (46); cb(on='ff') ``exact`` (4); cb(on='ff') ``pivotal`` (2); cb(on='hf') ``bca`` (45); cb(on='hf') ``bootstrap`` (44); cb(on='hf') ``exact`` (1); cb(on='sf') ``bca`` (46); cb(on='sf') ``bootstrap`` (45); cb(on='sf') ``exact`` (4); cb(on='sf') ``pivotal`` (2); cs_cb ``bca`` (45); cs_cb ``bootstrap`` (45); cs_cb ``exact`` (1); cs_cb ``lr`` (42); cs_cb ``wald`` (43); mean_cb ``bca`` (45); mean_cb ``bootstrap`` (43); mean_cb ``exact`` (2); mean_cb ``lr`` (40); mean_cb ``wald`` (40); mrl_cb ``bca`` (45); mrl_cb ``bootstrap`` (45); mrl_cb ``exact`` (1); mrl_cb ``lr`` (36); mrl_cb ``wald`` (43); param_cb ``bca`` (49); param_cb ``bootstrap`` (49); param_cb ``jeffreys`` (3); param_cb ``lr`` (28); param_cb ``pivotal`` (2); param_cb ``wald`` (3); quantile_cb ``bca`` (47); quantile_cb ``bootstrap`` (47); quantile_cb ``exact`` (4); quantile_cb ``lr`` (29); quantile_cb ``pivotal`` (2); quantile_cb ``wald`` (40); rmst_cb ``bca`` (39); rmst_cb ``exact`` (1).
- ParametricCompetingRisks: cb(on='Hf') ``bootstrap`` (2); cb(on='cif') ``bootstrap`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='sf') ``bootstrap`` (2); rmtl ``bootstrap`` (2); rmtl ``lr`` (2).
- ParametricCompetingRisksRegression: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='cif') ``bootstrap`` (1); cb(on='cif') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1).
- ParametricMultiState: cb(on='occupancy') ``bootstrap`` (4); cb(on='occupancy') ``lr`` (3); length_of_stay_cb ``bootstrap`` (4); length_of_stay_cb ``lr`` (3); length_of_stay_cb ``wald`` (4).
- ParametricMultiStateRegression: cb(on='occupancy') ``bootstrap`` (3); cb(on='occupancy') ``lr`` (1); length_of_stay_cb ``bootstrap`` (3); length_of_stay_cb ``lr`` (1); length_of_stay_cb ``wald`` (3).
- ParametricPanelMultiState: cb(on='occupancy') ``lr`` (1); cb(on='occupancy') ``wald`` (1); length_of_stay_cb ``lr`` (1); length_of_stay_cb ``wald`` (1).
- ParametricPanelMultiStateRegression: cb(on='occupancy') ``bootstrap`` (1); cb(on='occupancy') ``lr`` (1); cb(on='occupancy') ``wald`` (1); length_of_stay_cb ``bootstrap`` (1); length_of_stay_cb ``lr`` (1); length_of_stay_cb ``wald`` (1).
- ParametricRecurrenceModel: cif_cb ``bca`` (11); cif_cb ``bootstrap`` (11); cif_cb ``exact`` (1); cif_cb ``lr`` (11); cif_cb ``parametric_bootstrap`` (11); cif_cb ``wald`` (5); expected_events_cb ``bca`` (11); expected_events_cb ``bootstrap`` (11); expected_events_cb ``lr`` (11); expected_events_cb ``parametric_bootstrap`` (11); expected_events_cb ``wald`` (11); iif_cb ``bca`` (11); iif_cb ``bootstrap`` (11); iif_cb ``exact`` (2); iif_cb ``lr`` (11); iif_cb ``parametric_bootstrap`` (11); iif_cb ``wald`` (5); mtbf_cb ``bca`` (11); mtbf_cb ``bootstrap`` (11); mtbf_cb ``exact`` (1); mtbf_cb ``lr`` (11); mtbf_cb ``parametric_bootstrap`` (11); mtbf_cb ``wald`` (9); next_failure_sf_cb ``bca`` (11); next_failure_sf_cb ``bootstrap`` (11); next_failure_sf_cb ``lr`` (11); next_failure_sf_cb ``parametric_bootstrap`` (11); next_failure_sf_cb ``wald`` (9); param_cb ``bca`` (11); param_cb ``bootstrap`` (9); param_cb ``exact`` (1); param_cb ``lr`` (10); param_cb ``parametric_bootstrap`` (11); param_cb ``wald`` (6); release_time_cb ``bca`` (7); release_time_cb ``bootstrap`` (7); release_time_cb ``lr`` (6); release_time_cb ``parametric_bootstrap`` (7); release_time_cb ``wald`` (6); remaining_faults_cb ``bca`` (7); remaining_faults_cb ``bootstrap`` (7); remaining_faults_cb ``lr`` (7); remaining_faults_cb ``parametric_bootstrap`` (7); remaining_faults_cb ``wald`` (6); time_to_intensity_cb ``bca`` (10); time_to_intensity_cb ``bootstrap`` (10); time_to_intensity_cb ``lr`` (8); time_to_intensity_cb ``parametric_bootstrap`` (10); time_to_intensity_cb ``wald`` (9); time_to_reliability_cb ``bca`` (10); time_to_reliability_cb ``bootstrap`` (10); time_to_reliability_cb ``lr`` (10); time_to_reliability_cb ``parametric_bootstrap`` (10); time_to_reliability_cb ``wald`` (8).
- ParametricRegressionModel: cb(on='Hf') ``bca`` (42); cb(on='Hf') ``bootstrap`` (41); cb(on='Hf') ``lr`` (36); cb(on='Hf') ``wald`` (34); cb(on='df') ``bca`` (42); cb(on='df') ``bootstrap`` (41); cb(on='df') ``lr`` (36); cb(on='df') ``wald`` (34); cb(on='ff') ``bca`` (42); cb(on='ff') ``bootstrap`` (41); cb(on='ff') ``lr`` (36); cb(on='ff') ``wald`` (34); cb(on='hf') ``bca`` (42); cb(on='hf') ``bootstrap`` (41); cb(on='hf') ``lr`` (36); cb(on='hf') ``wald`` (34); cb(on='sf') ``bca`` (42); cb(on='sf') ``bootstrap`` (41); cb(on='sf') ``lr`` (36); cb(on='sf') ``wald`` (34); cs_cb ``bca`` (42); cs_cb ``bootstrap`` (42); cs_cb ``lr`` (42); cs_cb ``wald`` (41); mean_cb ``bca`` (39); mean_cb ``bootstrap`` (37); mean_cb ``lr`` (34); mean_cb ``wald`` (40); param_cb ``bca`` (42); param_cb ``bootstrap`` (42); param_cb ``wald`` (30); quantile_cb ``bca`` (42); quantile_cb ``bootstrap`` (42); quantile_cb ``lr`` (40); quantile_cb ``wald`` (40); rmst_cb ``bca`` (42); rmst_cb ``bootstrap`` (40); rmst_cb ``lr`` (38); rmst_cb ``wald`` (36).
- ProportionalIntensityModel: cif_cb ``bca`` (2); cif_cb ``bootstrap`` (2); cif_cb ``lr`` (2); cif_cb ``parametric_bootstrap`` (2); cif_cb ``wald`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``lr`` (2); iif_cb ``parametric_bootstrap`` (2); iif_cb ``wald`` (2); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); param_cb ``parametric_bootstrap`` (2); param_cb ``wald`` (2).
- ProportionalOddsModel: param_cb ``bca`` (1); param_cb ``bootstrap`` (1).
- QuantileRegressionModel: cb(on='Hf') ``bootstrap`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='sf') ``bootstrap`` (2); param_cb ``bootstrap`` (2); quantile_cb ``bootstrap`` (2).
- RankAFTModel: param_cb ``bootstrap`` (2); param_cb ``wald`` (2).
- RecurrentCoxModel: cif_cb ``bootstrap`` (4).
- RenewalModel: param_cb ``bca`` (5); param_cb ``bootstrap`` (5); param_cb ``lr`` (2); param_cb ``parametric_bootstrap`` (3); param_cb ``wald`` (1).
- RoystonParmarModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1).
- SemiParametricRegressionModel: cb(on='Hf') ``bootstrap`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='sf') ``bootstrap`` (2).
- SharedFrailtyModel: cif_cb ``bca`` (6); cif_cb ``bootstrap`` (6); cif_cb ``lr`` (6); cif_cb ``wald`` (2); iif_cb ``bca`` (6); iif_cb ``bootstrap`` (6); iif_cb ``lr`` (6); iif_cb ``wald`` (2); mcf_cb ``bca`` (6); mcf_cb ``bootstrap`` (6); mcf_cb ``lr`` (6); mcf_cb ``wald`` (6); param_cb ``bca`` (6); param_cb ``bootstrap`` (4); param_cb ``lr`` (4); param_cb ``wald`` (2).
- WienerProcessModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1); predict_rul ``default`` (1).

Unexplained cells
-----------------

A call that raised something other than a ``ValueError``, returned no finite number, returned the default method's bounds for another kind (``method=`` ignored, checked at two other levels and at every time of the query), or returned a bound for a value that is no kind of bound. The call is on the case's own fit, at the point given above; a bootstrap's NaN at 5 replicates may be the small count (fewer than two usable refits). Grouped by what happened.

**NaN with no warning (silent)** (3)

- CoxPH[right-truncated]: ``model.param_cb('coef_0', method='lr')``: returned no finite number (NaN), with no warning (["nan", "nan"])
- GumbelAH: ``model.mean_cb(*args, method='bootstrap', n_boot=5, random_state=0)``: returned no finite number (NaN), with no warning (["nan", "nan"])
- GumbelAH: ``model.mean_cb(*args, method='bca', n_boot=5, random_state=0)``: returned no finite number (NaN), with no warning (["nan", "nan"])

**NaN with a warning saying why** (38)

- AMHCopula: ``model.cb(x, method='wald', on='sf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The Wald confidence bound on sf at x = [[2.0, 1.0], [5.0, 2.0], [8.0, 3.0], [10.0, 5.0], [14.0, 7.0], [3.0, 6.0]] is undefined: its delta-method variance)
- AMHCopula: ``model.cb(x, method='wald', on='ff')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The Wald confidence bound on ff at x = [[2.0, 1.0], [5.0, 2.0], [8.0, 3.0], [10.0, 5.0], [14.0, 7.0], [3.0, 6.0]] is undefined: its delta-method variance)
- AMHCopula: ``model.kendall_tau_cb(*args, method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'theta' is undefined: the estimate 1 is on the edge of its support (-1, 1), where the likelihood is not regular. nan is retur)
- AMHCopula: ``model.param_cb('theta', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'theta' is undefined: the estimate 1 is on the edge of its support (-1, 1), where the likelihood is not regular. nan is retur)
- AMHCopula: ``model.spearman_rho_cb(*args, method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'theta' is undefined: the estimate 1 is on the edge of its support (-1, 1), where the likelihood is not regular. nan is retur)
- ARA: ``model.param_cb('rho', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'rho' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive defi)
- ARI: ``model.param_cb('rho', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'rho' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive defi)
- Beta4: ``model.param_cb('alpha', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'alpha' is undefined: its variance from the inverse observed information is -0.00148, so the information matrix is not positi)
- CoxPH[right-truncated]: ``model.param_cb('coef_0', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'coef_0' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive d)
- CoxPH[right-truncated]: ``model.param_cb('coef_0', method='bootstrap', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; UserWarning: Only 0 bootstrap refits could be used, and a percentile interval needs at least 2, so the bounds are nan. Use more data, a larger n_boot, or bounds that need no refits.)
- Gamma[offset]: ``model.cb(x, method='lr', on='sf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.cb(x, method='lr', on='ff')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.cb(x, method='lr', on='Hf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.cb(x, method='lr', on='hf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.cb(x, method='lr', on='df')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.cs_cb(*args, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset i)
- Gamma[offset]: ``model.mean_cb(*args, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset i)
- Gamma[offset]: ``model.mrl_cb(x, method='lr', on='mrl')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.quantile_cb(x, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Gamma[offset]: ``model.rmst_cb(*args, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset i)
- GeneralizedF: ``model.param_cb('mu', method='bootstrap', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; BootstrapRefitWarning: 4 of the 5 bootstrap refits did not reach a verified maximum of the likelihood: 4 with no finite maximum, kept at the estimate they reached (a parameter running)
- GeneralizedF: ``model.param_cb('mu', method='bca', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; BootstrapRefitWarning: 4 of the 5 bootstrap refits did not reach a verified maximum of the likelihood: 4 with no finite maximum, kept at the estimate they reached (a parameter running)
- GeneralizedRenewal: ``model.param_cb('q', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'q' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive defini)
- GeneralizedRenewal[kijima ii]: ``model.param_cb('q', method='wald')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The Wald confidence bound on the parameter 'q' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive defini)
- LogisticAH: ``model.mean_cb(*args, method='bootstrap', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; BootstrapRefitWarning: 2 of the 5 bootstrap refits did not reach a verified maximum of the likelihood: 2 at an unverified maximum, kept. The data barely determine the model: there are)
- LogisticAH: ``model.mean_cb(*args, method='bca', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; BootstrapRefitWarning: 2 of the 5 bootstrap refits did not reach a verified maximum of the likelihood: 2 at an unverified maximum, kept. The data barely determine the model: there are)
- NormalAH: ``model.mean_cb(*args, method='bootstrap', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; BootstrapRefitWarning: 2 of the 5 bootstrap refits did not reach a verified maximum of the likelihood: 2 at an unverified maximum, kept. The data barely determine the model: there are)
- NormalAH: ``model.mean_cb(*args, method='bca', n_boot=5, random_state=0)``: returned no finite number (NaN), with a warning (["nan", "nan"]; BootstrapRefitWarning: 2 of the 5 bootstrap refits did not reach a verified maximum of the likelihood: 2 at an unverified maximum, kept. The data barely determine the model: there are)
- Weibull[offset]: ``model.cb(x, method='lr', on='sf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.cb(x, method='lr', on='ff')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.cb(x, method='lr', on='Hf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.cb(x, method='lr', on='hf')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.cb(x, method='lr', on='df')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.cs_cb(*args, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset i)
- Weibull[offset]: ``model.mean_cb(*args, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset i)
- Weibull[offset]: ``model.mrl_cb(x, method='lr', on='mrl')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.quantile_cb(x, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan", "nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density a)
- Weibull[offset]: ``model.rmst_cb(*args, method='lr')``: returned no finite number (NaN), with a warning (["nan", "nan"]; RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset i)

**method= ignored or not checked** (1)

- Binomial: ``model.param_cb(..., method='no-such-method')``: returned a bound (parameter 'n')

Still running at the limit
--------------------------

- Beta: ``model.mrl_cb(x, method='lr', on='mrl')``
- BetaGeometric: ``model.mrl_cb(x, method='lr', on='mrl')``
- ExpoWeibull: ``model.mrl_cb(x, method='lr', on='mrl')``
- ExpoWeibull: ``model.rmst_cb(*args, method='lr')``
- GammaAH: ``model.mean_cb(*args, method='lr')``
- GammaZeroInflated: ``model.mean_cb(*args, method='lr')``
- GeneralizedF: ``model.cb(x, method='bootstrap', n_boot=5, on='sf', random_state=0)``
- GeneralizedF: ``model.cb(x, method='bca', n_boot=5, on='sf', random_state=0)``
- GeneralizedF: ``model.mrl_cb(x, method='lr', on='mrl')``
- GeneralizedF: ``model.rmst_cb(*args, method='lr')``
- GeneralizedGamma: ``model.mrl_cb(x, method='lr', on='mrl')``
- GeneralizedGamma: ``model.rmst_cb(*args, method='lr')``
- LogLogisticZeroInflated: ``model.mean_cb(*args, method='lr')``
- LogNormal[offset]: ``model.mrl_cb(x, method='lr', on='mrl')``
- PanelMultiStateRegression: ``model.param_cb('ill -> dead: intensity', method='lr')``
- PanelMultiStateRegression[misclassification]: ``model.param_cb('healthy -> dead: intensity', method='lr')``
- PanelMultiState[misclassification]: ``model.param_cb('ill -> healthy: intensity', method='lr')``
- ParametricCompetingRisksRegression: ``model.cb(x, method='lr', on='cif')``
- ParametricMultiState: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``
- ParametricMultiState: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``
- ParametricMultiStateRegression: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``
- ParametricMultiStateRegression: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``
- ParametricMultiStateRegression[reset]: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``
- ParametricMultiStateRegression[reset]: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``
- RoystonParmarPH: ``model.mean_cb(*args, method='lr')``
- RoystonParmarPH: ``model.rmst_cb(*args, method='lr')``
- RoystonParmarPO: ``model.mean_cb(*args, method='lr')``
- RoystonParmarPO: ``model.rmst_cb(*args, method='lr')``
- WeibullJointAFT: ``model.param_cb('a', method='lr')``
- WeibullJointPH: ``model.param_cb('a', method='lr')``
- WeibullJointPH[causes]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``
- WeibullJointPH[causes]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[cumulative]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[diagonal]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[lag]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[markers]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='sf', random_state=0)``
- WeibullJointPH[markers]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='ff', random_state=0)``
- WeibullJointPH[markers]: ``model.param_cb('vibration.a', method='lr')``
- WeibullJointPH[markers]: ``model.param_cb('vibration.a', method='bca', n_boot=5, random_state=0)``
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr', on='sf')``
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='sf', random_state=0)``
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr', on='ff')``
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='ff', random_state=0)``
- WeibullJointPH[markers+causes]: ``model.param_cb('vibration.a', method='lr')``
- WeibullJointPH[markers+causes]: ``model.param_cb('vibration.a', method='bca', n_boot=5, random_state=0)``
- WeibullJointPH[slope]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[spline]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``
- WeibullJointPH[spline]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``
- WeibullJointPH[spline]: ``model.param_cb('level', method='lr')``
- WeibullJointPH[spline]: ``model.param_cb('level', method='bca', n_boot=5, random_state=0)``
- WeibullJointPH[value+slope]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, on='sf', random_state=0)``
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='ff')``
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, on='ff', random_state=0)``
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``
- WeibullJointPH[weight]: ``model.param_cb('a', method='lr')``
- WeibullJointPH[weight]: ``model.param_cb('a', method='bootstrap', n_boot=5, random_state=0)``
- WeibullJointPH[weight]: ``model.param_cb('a', method='bca', n_boot=5, random_state=0)``

Disagreements with the registry
-------------------------------

Where ``registry_bound_methods.py`` and the cases' swept bounds declare a kind offered and the call did not offer it, or the call offered a kind they do not declare. A kind declared offered that was still running at the limit is listed above, not here.

- AMHCopula: cb(on='sf') ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- AMHCopula: cb(on='ff') ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- AMHCopula: kendall_tau_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- AMHCopula: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- AMHCopula: spearman_rho_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- ARA: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- ARI: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Beta4: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- CoxPH[right-truncated]: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- CoxPH[right-truncated]: param_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with no warning).
- CoxPH[right-truncated]: param_cb ``method='bootstrap'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: cb(on='sf') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: cb(on='ff') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: cb(on='Hf') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: cb(on='hf') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: cb(on='df') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: cs_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: mean_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: mrl_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: quantile_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Gamma[offset]: rmst_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- GeneralizedF: param_cb ``method='bootstrap'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- GeneralizedF: param_cb ``method='bca'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- GeneralizedRenewal: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- GeneralizedRenewal[kijima ii]: param_cb ``method='wald'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- GumbelAH: mean_cb ``method='bootstrap'``: declared offered, unexplained (returned no finite number (NaN), with no warning).
- GumbelAH: mean_cb ``method='bca'``: declared offered, unexplained (returned no finite number (NaN), with no warning).
- LogisticAH: mean_cb ``method='bootstrap'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- LogisticAH: mean_cb ``method='bca'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- NormalAH: mean_cb ``method='bootstrap'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- NormalAH: mean_cb ``method='bca'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: cb(on='sf') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: cb(on='ff') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: cb(on='Hf') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: cb(on='hf') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: cb(on='df') ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: cs_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: mean_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: mrl_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: quantile_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).
- Weibull[offset]: rmst_cb ``method='lr'``: declared offered, unexplained (returned no finite number (NaN), with a warning).

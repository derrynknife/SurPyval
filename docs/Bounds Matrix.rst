.. This page is written by scripts/bounds_matrix.py from
   docs/_data/bounds_matrix.json; do not edit it by hand.

Bounds Matrix
=============

Written by ``scripts/bounds_matrix.py`` from ``docs/_data/bounds_matrix.json``, the data as of ``dev`` at commit ``065fb90e5d12``, 2026-12-24. The calls were made on the code of commit ``06cab2b40262``, ``06cab2b40262`` with uncommitted changes, ``0771f69c80c0``, ``0f6747ae4ead``, ``0f6747ae4ead`` with uncommitted changes, ``16f3af39fff9``, ``21bc761763d5``, ``253f29ee5fa3`` with uncommitted changes, ``2ac57eafaef0``, ``480f537f014f``, ``56a11f1bca0e``, ``666ddd9bcaac`` with uncommitted changes, ``860b46b9538f``, ``8e3fa80ffc53``, ``bb55c5b49886``, ``bce1560e9c8e``, ``c05c5db4751d``, ``c4adc448793d``, ``dc4307403a49`` with uncommitted changes, ``f169d7146b57``.

Every model of the conformance registry, every bound method its fit has (those the registry declares, and the others found on the fitted model by name) and every kind of bound, as the code answered when each was called on the registry's own fit of the model: the default level, two-sided, a function at the middle time of the case's query (every time of it where the middle gives no finite number); param_cb of every parameter; a summary with the first argument tuple; an undeclared method with arguments made from its signature, the bootstraps at 5 replicates (seeded), and a limit of 60 s a call. The design rule is the one in :doc:`Design Principles` and ``CLAUDE.md`` (every bound): a model aims to offer every kind of bound, and a kind it lacks is refused with a ``ValueError`` that says why and what to use instead. Where the registry's declarations (``registry_bound_methods.py`` and each case's swept bounds) and the calls disagree, the calls are what is shown, and the disagreement is listed. A bootstrap that gave no finite number at 5 replicates was called again at the registry's n_boot for that bound, or 200 where it sets none, and a call still running at the limit was timed again alone, up to 300 s (not every one: see below).

What this page does not cover
-----------------------------

How far to trust a bound offered here, what its warnings mean and how to check one are in :doc:`Trusting a Bound`.

Only two-sided bounds are called: a one-sided bound (``bound='lower'`` or ``'upper'``) is not, though the conformance suite checks it is the matching end of the two-sided bound at twice the level. Only the first ``bound_type=`` / ``variance=`` / ``interp=`` variant a row lists is called; the others are the conformance suite's sweeps. A function is called at one time of the query, so a bound offered at some times and refused or NaN at others can show either way. "Still running at the limit" depends on the machine and its load: the same call can finish under the limit elsewhere. A call still running at the limit was timed again alone, up to 300 s, except in 93 of the cells listed below under that heading (67: still running at the limit; 2: a bootstrap that ran out of time when it was called again with more replicates; 24: a ``param_cb`` stopped at the parameter that ran out of time). After a parameter whose call ran out of time the later ones were not called at all, not even alone: 360 parameters in 30 cells (the one that ran out was timed alone in 6). The references (r) are recorded by hand, in the script's ``REFERENCE_TESTS``, and are filled in as they are added: a cell with none says that none is recorded, not that none exists. The coverage studies (c) say themselves what they cover, and :doc:`Coverage Map` lists them by bound.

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
     - refused by design: a ValueError whose reason says why the bound does not exist for this fit (no likelihood to profile, a cube-root limit, no pivot, ...)
   * - ◌
     - refused as not built: a ValueError whose reason says the bound is not built for this fit ("is not built", "not implemented", "no ... is built" or "offered", "built for X, not for Y", "method='bca' is offered by", a "known" or "documented gap"; check_bound_method's generic reasons among them; the script's refusal_class)
   * - ⊘
     - not feasible: refused, and a decision in DECISIONS.md closes it
   * - ∅
     - undefined on this fit, documented: every number nan, with a warning that says why and that matches the script's DOCUMENTED_NAN entry for the case or class, function and kind (the page or docstring that documents it); counted with the refusals by design, and listed below. A documented parameter of a param_cb whose other parameters have a bound leaves the cell offered, as a refused one does, and is listed below too. A nan with no warning, or with other words, is unexplained
   * - ?
     - unexplained: another exception, no finite number, or method= ignored (see the list below)
   * - ⧗
     - still running at the time limit, and alone up to the cap
   * - r
     - (after a symbol) a reference is recorded: a test in the script's REFERENCE_TESTS compares it with an independent reference
   * - c
     - (after a symbol) a coverage study is recorded: a calibration study declares it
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
   * - n/a
     - 1
     - 1
     - 0
     - 1
     - 0
     - 0
     - 0
     - 0
     - 3
   * - not feasible
     - 17
     - 133
     - 0
     - 19
     - 7
     - 0
     - 0
     - 0
     - 176
   * - offered (coverage study recorded)
     - 562
     - 297
     - 13
     - 150
     - 27
     - 112
     - 2
     - 8
     - 1171
   * - offered (no reference recorded)
     - 1440
     - 1412
     - 18
     - 2168
     - 1913
     - 61
     - 16
     - 118
     - 7146
   * - offered (reference recorded)
     - 25
     - 20
     - 16
     - 9
     - 0
     - 0
     - 0
     - 0
     - 70
   * - refused (by design)
     - 153
     - 221
     - 134
     - 126
     - 84
     - 0
     - 0
     - 71
     - 789
   * - refused (not built)
     - 23
     - 78
     - 2041
     - 1962
     - 154
     - 0
     - 0
     - 0
     - 4258
   * - slow
     - 1
     - 60
     - 0
     - 9
     - 37
     - 0
     - 0
     - 0
     - 107

Gaps: 107 (by class and kind); refusals that do not name the argument, the reason or an alternative: 72 (by class, function and kind); refusals whose named alternative gives no finite bound on the same fit: 77 (by case, function, kind and alternative, of 740 distinct alternatives checked); offered with no reference recorded: 1137 (by class, function and kind); unexplained: 0 cells, and 0 row whose method= is not checked; undefined on this fit, documented: 45 cells (counted with the refusals by design), and 10 offered cells with a documented parameter (counted as offered); still running at the limit: 107 cells; disagreements with the registry: 47 cells; bound methods the registry does not declare: 310; not called: 1627 (case and method); for the maintainer's ruling: 6.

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
     - (no method=)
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
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence (+1 more)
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
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence[covariates]
   * - EquivalenceModel
     - cb_at_usage
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullEquivalence
   * - EquivalenceModel
     - mean_cb_at_usage
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence[covariates]
   * - EquivalenceModel
     - mean_cb_at_usage
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - WeibullEquivalence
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
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence[covariates]
   * - EquivalenceModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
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
     - ·
     - ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence[covariates]
   * - EquivalenceModel
     - quantile_cb_at_usage
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullEquivalence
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
     - ·
     - MixtureModel
   * - MixtureModel
     - cs_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - MixtureModel
   * - MixtureModel
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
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
     - ·
     - NeverOccurs
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BirnbaumSaunders, DiscreteWeibull, Geometric, Gompertz (+5 more)
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta4[interior], ConformanceGompertz, Discretize(Weibull), Exponential[lfp], Exponential[offset] (+10 more)
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - BetaGeometric, ExpoWeibull, GeneralizedGamma, NegativeBinomial
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential, Rayleigh
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◐r
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Gamma, Normal
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ∅
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gamma[offset], Weibull[offset]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◐c
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gumbel[complete]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - LogNormal, Weibull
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
     - ·
     - LogNormal[MPP]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◐c
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - LogNormal[complete]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - LogNormal[lfp]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Poisson
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ○
     - ●c
     - ◐c
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - cb (sf, ff, Hf)
     - ○
     - ○
     - ○
     - ●c
     - ●
     - ○
     - ●
     - ·
     - ·
     - Weibull[MPP]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◐c
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull[complete]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull[lfp]
   * - Parametric
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Weibull[zi]
   * - Parametric
     - cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - Bernoulli, Binomial, ExactEventTime, FixedEventProbability
   * - Parametric
     - cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - cs_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BirnbaumSaunders, DiscreteWeibull, Gamma, Geometric (+12 more)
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
     - ·
     - Beta4[interior], ConformanceGompertz, Discretize(Weibull), Exponential[lfp], Exponential[offset] (+13 more)
   * - Parametric
     - cs_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - BetaGeometric, ExpoWeibull, GeneralizedGamma, NegativeBinomial
   * - Parametric
     - cs_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Exponential, Poisson, Rayleigh
   * - Parametric
     - cs_cb
     - ●c
     - ●c
     - ●r
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
   * - Parametric
     - cs_cb
     - ●
     - ∅
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gamma[offset], Weibull[offset]
   * - Parametric
     - cs_cb
     - ●
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - cs_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - Bernoulli, Binomial, ExactEventTime, FixedEventProbability
   * - Parametric
     - cs_cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - cs_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ●
     - ○
     - ●
     - ·
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - Parametric
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BirnbaumSaunders, DiscreteWeibull, Gamma, Geometric (+11 more)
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
     - ·
     - Beta4[interior], ConformanceGompertz, Discretize(Weibull), Exponential[lfp], Exponential[offset] (+13 more)
   * - Parametric
     - mean_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - BetaGeometric, ExpoWeibull, GeneralizedGamma, NegativeBinomial
   * - Parametric
     - mean_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Exponential, Normal, Poisson, Rayleigh
   * - Parametric
     - mean_cb
     - ●c
     - ●c
     - ●r
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
   * - Parametric
     - mean_cb
     - ●
     - ∅
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gamma[offset], Weibull[offset]
   * - Parametric
     - mean_cb
     - ○
     - ●c
     - ●
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - mean_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - Bernoulli, Binomial, ExactEventTime, FixedEventProbability
   * - Parametric
     - mean_cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - mean_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ●
     - ○
     - ●
     - ·
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - Parametric
     - mrl_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BetaGeometric, BirnbaumSaunders, ExpoWeibull, Gompertz (+7 more)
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
     - ·
     - Beta4[interior]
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
     - ·
     - ConformanceGompertz, Discretize(Weibull), Exponential[lfp], Exponential[offset], Exponential[zi] (+12 more)
   * - Parametric
     - mrl_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - DiscreteWeibull, Geometric
   * - Parametric
     - mrl_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential, Rayleigh
   * - Parametric
     - mrl_cb
     - ●c
     - ●c
     - ●r
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
   * - Parametric
     - mrl_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Gamma, LogNormal, LogNormal[complete]
   * - Parametric
     - mrl_cb
     - ●
     - ∅
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gamma[offset], Weibull[offset]
   * - Parametric
     - mrl_cb
     - ●c
     - ⧗
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - GeneralizedGamma
   * - Parametric
     - mrl_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Normal
   * - Parametric
     - mrl_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Poisson
   * - Parametric
     - mrl_cb
     - ○
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - mrl_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull, Weibull[complete]
   * - Parametric
     - mrl_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - Bernoulli, Binomial, ExactEventTime, FixedEventProbability
   * - Parametric
     - mrl_cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - mrl_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ●
     - ○
     - ●
     - ·
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - Parametric
     - param_cb
     - ●c
     - ●r
     - ●r
     - ·
     - ●
     - ◌
     - ●
     - ●c
     - ·
     - Bernoulli, Binomial
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BirnbaumSaunders, DiscreteWeibull, GeneralizedGamma, Geometric (+6 more)
   * - Parametric
     - param_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta4[interior], ConformanceGompertz, Discretize(Weibull), Exponential[lfp], Exponential[offset] (+8 more)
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
     - ·
     - BetaGeometric, ExpoWeibull, NegativeBinomial
   * - Parametric
     - param_cb
     - ●c
     - ●r
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential
   * - Parametric
     - param_cb
     - ●c
     - ●r
     - ●r
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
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
     - ·
     - FixedEventProbability
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Gamma
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ⧗
     - ◌
     - ⧗
     - ·
     - ·
     - GeneralizedF
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gumbel, Poisson
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ●c
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gumbel[complete]
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - LogNormal, Weibull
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
     - ·
     - LogNormal[MPP]
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ●c
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - LogNormal[complete]
   * - Parametric
     - param_cb
     - ●
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - LogNormal[lfp]
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Normal, Rayleigh
   * - Parametric
     - param_cb
     - ○
     - ●c
     - ●r
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - param_cb
     - ○
     - ○
     - ○
     - ●c
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Weibull[MPP]
   * - Parametric
     - param_cb
     - ●c
     - ●c
     - ●c
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull[complete]
   * - Parametric
     - param_cb
     - ●
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull[lfp]
   * - Parametric
     - param_cb
     - ●
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Weibull[offset]
   * - Parametric
     - param_cb
     - ●
     - ●
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Weibull[xcnt]
   * - Parametric
     - param_cb
     - ●
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Weibull[zi]
   * - Parametric
     - param_cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - param_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - ExactEventTime
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BirnbaumSaunders, DiscreteWeibull, Geometric, Gompertz (+4 more)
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
     - ·
     - Beta4[interior], ConformanceGompertz, Discretize(Weibull), Exponential[lfp], Exponential[offset] (+9 more)
   * - Parametric
     - quantile_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - BetaGeometric, ExpoWeibull, GeneralizedGamma, NegativeBinomial
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential, Normal, Rayleigh
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ●r
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Gamma
   * - Parametric
     - quantile_cb
     - ●
     - ∅
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gamma[offset], Weibull[offset]
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gumbel, Poisson
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ●c
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gumbel[complete]
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - LogNormal, Weibull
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
     - ·
     - LogNormal[MPP]
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ●c
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - LogNormal[complete]
   * - Parametric
     - quantile_cb
     - ●
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - LogNormal[lfp], Weibull[lfp]
   * - Parametric
     - quantile_cb
     - ○
     - ●c
     - ●c
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - quantile_cb
     - ○
     - ○
     - ○
     - ●c
     - ●
     - ○
     - ●
     - ·
     - ·
     - Weibull[MPP]
   * - Parametric
     - quantile_cb
     - ●c
     - ●c
     - ●c
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull[complete]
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
     - ·
     - Weibull[xcnt]
   * - Parametric
     - quantile_cb
     - ●
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Weibull[zi]
   * - Parametric
     - quantile_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - Bernoulli, Binomial, ExactEventTime, FixedEventProbability
   * - Parametric
     - quantile_cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - rmst (undeclared)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ○
     - Bernoulli, Beta4, BetaGeometric, Binomial, DiscreteWeibull (+9 more)
   * - Parametric
     - rmst (undeclared)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - Beta, Beta4[interior], BirnbaumSaunders, ConformanceGompertz, ExpoWeibull (+34 more)
   * - Parametric
     - rmst_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta, BirnbaumSaunders, ExpoWeibull, Gompertz, Gumbel (+4 more)
   * - Parametric
     - rmst_cb
     - ●
     - ⧗
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Beta4[interior], GeneralizedF
   * - Parametric
     - rmst_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ConformanceGompertz, Exponential[lfp], Exponential[offset], Exponential[zi], Gamma[lfp] (+10 more)
   * - Parametric
     - rmst_cb
     - ●r
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential
   * - Parametric
     - rmst_cb
     - ●c
     - ●c
     - ●r
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Exponential[complete]
   * - Parametric
     - rmst_cb
     - ●r
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Gamma, LogNormal
   * - Parametric
     - rmst_cb
     - ●
     - ∅
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - Gamma[offset], Weibull[offset]
   * - Parametric
     - rmst_cb
     - ●c
     - ⧗
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - GeneralizedGamma
   * - Parametric
     - rmst_cb
     - ●r
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - LogLogistic
   * - Parametric
     - rmst_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - LogNormal[complete]
   * - Parametric
     - rmst_cb
     - ●c
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Normal
   * - Parametric
     - rmst_cb
     - ●c
     - ●c
     - ○
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Rayleigh
   * - Parametric
     - rmst_cb
     - ○
     - ●
     - ◌
     - ·
     - ●c
     - ◌
     - ●
     - ·
     - ·
     - Uniform
   * - Parametric
     - rmst_cb
     - ●r
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull
   * - Parametric
     - rmst_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●c
     - ◌
     - ●c
     - ·
     - ·
     - Weibull[complete]
   * - Parametric
     - rmst_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ○
     - ○
     - ○
     - ·
     - ·
     - Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull) (+5 more)
   * - Parametric
     - rmst_cb (undeclared)
     - ⊘
     - ⊘
     - ○
     - ·
     - ⊘
     - ○
     - ⊘
     - ·
     - ·
     - Beta4
   * - Parametric
     - rmst_cb (undeclared)
     - ○
     - ○
     - ○
     - ·
     - ●
     - ○
     - ●
     - ·
     - ·
     - LogNormal[MPP], Weibull[MPP]
   * - ServiceAgeingModel
     - ageing_rate_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing[power]
   * - ServiceAgeingModel
     - ageing_rate_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullServiceAgeing
   * - ServiceAgeingModel
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing (+1 more)
   * - ServiceAgeingModel
     - cb_at_interval
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing[power]
   * - ServiceAgeingModel
     - cb_at_interval
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullServiceAgeing
   * - ServiceAgeingModel
     - interval_effect_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing[power]
   * - ServiceAgeingModel
     - interval_effect_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullServiceAgeing
   * - ServiceAgeingModel
     - mean_cb_at_interval
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing[power]
   * - ServiceAgeingModel
     - mean_cb_at_interval
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullServiceAgeing
   * - ServiceAgeingModel
     - param_cb
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing[power]
   * - ServiceAgeingModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullServiceAgeing
   * - ServiceAgeingModel
     - quantile_cb_at_interval
     - ●
     - ●
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing[power]
   * - ServiceAgeingModel
     - quantile_cb_at_interval
     - ●c
     - ●c
     - ◌
     - ·
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullServiceAgeing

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
     - (no method=)
     - Cases
   * - DiscreteTimeRegressionModel
     - cb (sf, ff, Hf, hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DiscreteTimeRegression, DiscreteTimeRegression[logit,constant]
   * - DiscreteTimeRegressionModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DiscreteTimeRegression
   * - DiscreteTimeRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DiscreteTimeRegression[logit,constant]
   * - DistributionalRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+14 more)
   * - DistributionalRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WeibullDistributional, WeibullMixtureCure, WeibullPromotionTimeCure, WeibullZeroInflated
   * - DistributionalRegressionModel
     - cs_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - DistributionalRegressionModel
     - cure_probability_cb (undeclared)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialMixtureCure, ExponentialPromotionTimeCure, GammaMixtureCure, GammaPromotionTimeCure, LogLogisticMixtureCure (+5 more)
   * - DistributionalRegressionModel
     - mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - DistributionalRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+13 more)
   * - DistributionalRegressionModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - LogNormalDistributional, WeibullMixtureCure, WeibullZeroInflated
   * - DistributionalRegressionModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - WeibullDistributional
   * - DistributionalRegressionModel
     - param_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WeibullPromotionTimeCure
   * - DistributionalRegressionModel
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - DistributionalRegressionModel
     - rmst (undeclared)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - DistributionalRegressionModel
     - rmst_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional (+18 more)
   * - ExcessHazard
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExcessHazard
   * - ExcessHazard
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExcessHazard
   * - FrailtyModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty[entry], WeibullFrailty[interval] (+3 more)
   * - FrailtyModel
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - WeibullFrailty
   * - FrailtyModel
     - cs_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty[entry], WeibullFrailty[interval] (+3 more)
   * - FrailtyModel
     - cs_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WeibullFrailty
   * - FrailtyModel
     - kendall_tau_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty[entry], WeibullFrailty[interval] (+3 more)
   * - FrailtyModel
     - kendall_tau_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WeibullFrailty
   * - FrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty, WeibullFrailty[entry] (+2 more)
   * - FrailtyModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WeibullFrailty[inverse_gaussian], WeibullFrailty[positive_stable]
   * - FrailtyModel
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty[entry], WeibullFrailty[interval] (+3 more)
   * - FrailtyModel
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - WeibullFrailty
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAFT, ExponentialPO, GammaPO, GumbelAFT, GumbelPH (+22 more)
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAH, ExponentialPH, WeibullAH
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAFT, GammaPH, LogNormalAFT, LogNormalPO, WeibullAL[InverseExponential] (+3 more)
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAH, GumbelAH, LogNormalAH, LogisticAH, NormalAH
   * - ParametricRegressionModel
     - cb (sf, ff, Hf, hf, df)
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - WeibullAFT
   * - ParametricRegressionModel
     - cs_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAFT, ExponentialPO, GammaPO, GumbelAFT, GumbelPH (+22 more)
   * - ParametricRegressionModel
     - cs_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAH, ExponentialPH, GammaAFT, GammaPH, LogNormalAFT (+7 more)
   * - ParametricRegressionModel
     - cs_cb
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAH, GumbelAH, LogNormalAH, LogisticAH, NormalAH
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAFT, ExponentialPO, GammaPO, GumbelAFT, GumbelPH (+20 more)
   * - ParametricRegressionModel
     - mean_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAH, ExponentialPH, GammaAFT, GammaPH, LogNormalAFT (+7 more)
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAH, LogNormalAH
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GumbelAH, LogisticAH, NormalAH
   * - ParametricRegressionModel
     - mean_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - RoystonParmarPH, RoystonParmarPO
   * - ParametricRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAFT, ExponentialPO, GammaPO, GumbelAFT, GumbelPH (+22 more)
   * - ParametricRegressionModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAH, WeibullAH
   * - ParametricRegressionModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialPH, GammaAFT, GammaPH, LogNormalAFT, LogNormalPO (+5 more)
   * - ParametricRegressionModel
     - param_cb
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAH, GumbelAH, LogNormalAH, LogisticAH, NormalAH
   * - ParametricRegressionModel
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAFT, ExponentialPO, GammaPO, GumbelAFT, GumbelPH (+22 more)
   * - ParametricRegressionModel
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAH
   * - ParametricRegressionModel
     - quantile_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialPH, GammaAFT, GammaPH, LogNormalAFT, LogNormalPO (+6 more)
   * - ParametricRegressionModel
     - quantile_cb
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAH, GumbelAH, LogNormalAH, LogisticAH, NormalAH
   * - ParametricRegressionModel
     - rmst (undeclared)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT (+39 more)
   * - ParametricRegressionModel
     - rmst_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAFT, ExponentialPO, GammaPO, GumbelAFT, GumbelPH (+22 more)
   * - ParametricRegressionModel
     - rmst_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialAH, GammaAFT, GammaPH, LogNormalAFT, LogNormalPO (+6 more)
   * - ParametricRegressionModel
     - rmst_cb
     - ●c
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ExponentialPH
   * - ParametricRegressionModel
     - rmst_cb
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaAH, GumbelAH, LogNormalAH, LogisticAH, NormalAH
   * - RoystonParmarModel
     - cb (sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - RoystonParmar
   * - RoystonParmarModel
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - RoystonParmar
   * - RoystonParmarModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - RoystonParmar
   * - RoystonParmarModel
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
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
     - ◌
     - ◌
     - ●
     - ◌
     - ◌
     - ●
     - ●
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - band (sf, ff, Hf)
     - ○
     - ◌
     - ◌
     - ●r
     - ◌
     - ◌
     - ●c
     - ●c
     - KaplanMeier
   * - NonParametric
     - band (undeclared)
     - ○
     - ○
     - ○
     - ○
     - ○
     - ○
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - cb (sf, ff, Hf)
     - ●c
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
     - ●c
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
     - ●r
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - NelsonAalen
   * - NonParametric
     - cb (sf, ff, Hf)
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
     - cs_cb
     - ●
     - ●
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
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - mean_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, NelsonAalen, Turnbull
   * - NonParametric
     - mean_cb
     - ●c
     - ●c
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
     - ●
     - ◌
     - ●
     - ◌
     - ○
     - ·
     - ·
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - median_cb
     - ●r
     - ●c
     - ◌
     - ●
     - ◌
     - ○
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
     - ○
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ○
     - ·
     - ·
     - FlemingHarrington, NelsonAalen
   * - NonParametric
     - quantile_cb
     - ●r
     - ●c
     - ◌
     - ●r
     - ◌
     - ○
     - ·
     - ·
     - KaplanMeier
   * - NonParametric
     - quantile_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ○
     - ·
     - ·
     - Turnbull
   * - NonParametric
     - rmst
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - ·
     - FlemingHarrington, NelsonAalen, Turnbull
   * - NonParametric
     - rmst
     - ●c
     - ●c
     - ◌
     - ●r
     - ◌
     - ◌
     - ·
     - ·
     - KaplanMeier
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
     - (no method=)
     - Cases
   * - AalenAdditiveModel
     - cb (sf, ff, Hf)
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - AalenAdditive
   * - AalenAdditiveModel
     - cumulative_coefficients_cb (undeclared)
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - AalenAdditive
   * - AdditiveHazardsModel
     - cb (sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - AdditiveHazards
   * - AdditiveHazardsModel
     - param_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - AdditiveHazards
   * - AdditiveHazardsModel
     - quantile_cb
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - AdditiveHazards
   * - BuckleyJamesModel
     - cb (sf, ff, Hf)
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - BuckleyJames
   * - BuckleyJamesModel
     - param_cb
     - ●r
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - BuckleyJames
   * - BuckleyJamesModel
     - quantile_cb
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - BuckleyJames
   * - CaseCohortModel
     - cb (sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - CoxPH[case-cohort]
   * - CaseCohortModel
     - param_cb
     - ●
     - ○
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - CoxPH[case-cohort]
   * - CaseCohortModel
     - quantile_cb
     - ●
     - ○
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - CoxPH[case-cohort]
   * - CoxAalenModel
     - cb (sf, ff, Hf)
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxAalen
   * - CoxAalenModel
     - cumulative_coefficients_cb (undeclared)
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxAalen
   * - CoxAalenModel
     - param_cb
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxAalen
   * - CoxAalenModel
     - quantile_cb
     - ●c
     - ⊘
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - CoxAalen
   * - CoxFrailtyModel
     - cb (sf, ff, Hf)
     - ○
     - ◌
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - CoxFrailty
   * - CoxFrailtyModel
     - cb (sf, ff, Hf)
     - ○
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable]
   * - CoxFrailtyModel
     - kendall_tau_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - CoxFrailty, CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable]
   * - CoxFrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - CoxFrailty
   * - CoxFrailtyModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable]
   * - CoxFrailtyModel
     - quantile_cb
     - ○
     - ◌
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - CoxFrailty
   * - CoxFrailtyModel
     - quantile_cb
     - ○
     - ◌
     - ◌
     - ●
     - ◌
     - ○
     - ·
     - CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable]
   * - CoxMixedEffectsModel
     - cb (sf, ff, Hf)
     - ○
     - ◌
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - CoxMixedEffects
   * - CoxMixedEffectsModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - CoxMixedEffects
   * - CoxMixedEffectsModel
     - quantile_cb
     - ○
     - ◌
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - CoxMixedEffects
   * - CoxMixedEffectsModel
     - variance_cb (undeclared)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●c
     - CoxMixedEffects
   * - CoxNPMLEModel
     - cb (sf, ff, Hf)
     - ⊘
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH[interval]
   * - CoxNPMLEModel
     - cb (sf, ff, Hf, cif)
     - ⊘
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH[interval, causes]
   * - CoxNPMLEModel
     - cb (sf, ff, Hf)
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH[right-truncated]
   * - CoxNPMLEModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH[interval]
   * - CoxNPMLEModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH[interval, causes]
   * - CoxNPMLEModel
     - param_cb
     - ·
     - ·
     - ◌
     - ·
     - ◌
     - ◌
     - ·
     - CoxPH[right-truncated]
   * - IntervalCoxPHModel
     - cb (sf, ff, Hf)
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - IntervalCoxPH
   * - IntervalCoxPHModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - IntervalCoxPH
   * - LandmarkCox
     - beta_cb (undeclared)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - LandmarkCox
   * - LandmarkCox
     - cb (sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - LandmarkCox
   * - NestedCaseControlModel
     - cb (sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - CoxPH[nested case-control]
   * - NestedCaseControlModel
     - param_cb
     - ●
     - ○
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - CoxPH[nested case-control]
   * - NestedCaseControlModel
     - quantile_cb
     - ●
     - ○
     - ◌
     - ○
     - ◌
     - ◌
     - ·
     - CoxPH[nested case-control]
   * - ProportionalOddsModel
     - cb (sf, ff, Hf)
     - ○
     - ◌
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - ProportionalOdds
   * - ProportionalOddsModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ProportionalOdds
   * - ProportionalOddsModel
     - quantile_cb
     - ○
     - ◌
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - ProportionalOdds
   * - QuantileRegressionModel
     - cb (sf, ff, Hf)
     - ○
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - QuantileRegression, QuantileRegression[portnoy]
   * - QuantileRegressionModel
     - param_cb
     - ○
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - QuantileRegression, QuantileRegression[portnoy]
   * - QuantileRegressionModel
     - quantile_cb
     - ○
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - QuantileRegression, QuantileRegression[portnoy]
   * - RankAFTModel
     - cb (sf, ff, Hf)
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - RankAFT
   * - RankAFTModel
     - cb (sf, ff, Hf)
     - ◌
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - RankAFT[logrank]
   * - RankAFTModel
     - param_cb
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - RankAFT, RankAFT[logrank]
   * - RankAFTModel
     - quantile_cb
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - RankAFT
   * - RankAFTModel
     - quantile_cb
     - ◌
     - ○
     - ◌
     - ●
     - ◌
     - ○
     - ·
     - RankAFT[logrank]
   * - SemiParametricRegressionModel
     - cb (sf, ff, Hf)
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH
   * - SemiParametricRegressionModel
     - cb (sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - ·
     - CoxPH[strata]
   * - SemiParametricRegressionModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - CoxPH
   * - SemiParametricRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - CoxPH[strata]
   * - SemiParametricRegressionModel
     - quantile_cb
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ○
     - ·
     - CoxPH
   * - SemiParametricRegressionModel
     - quantile_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ○
     - ·
     - CoxPH[strata]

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
   * - CauseSpecificFrailty
     - cif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CauseSpecificFrailty
   * - CauseSpecificFrailty
     - correlation_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CauseSpecificFrailty
   * - CauseSpecificFrailty
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CauseSpecificFrailty
   * - CauseSpecificFrailty
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CauseSpecificFrailty
   * - CauseSpecificFrailty
     - total_cif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CauseSpecificFrailty
   * - CauseSpecificFrailty
     - total_iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CauseSpecificFrailty
   * - CauseSpecificMCF
     - mcf_cb
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CauseSpecificMCF
   * - CauseSpecificNHPP
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP
   * - CauseSpecificNHPP
     - cif_cb
     - ●
     - ●
     - ●
     - ●
     - ●
     - ●
     - CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - iif_cb
     - ●
     - ●
     - ●
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - mtbf_cb
     - ●
     - ●
     - ●
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - total_cif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP
   * - CauseSpecificNHPP
     - total_cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - total_iif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP
   * - CauseSpecificNHPP
     - total_iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP[HPP]
   * - CauseSpecificNHPP
     - total_mtbf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CauseSpecificNHPP, CauseSpecificNHPP[HPP]
   * - CauseSpecificPanelCountMCF
     - mcf_cb
     - ◌
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CauseSpecificPanelCountMCF
   * - CauseSpecificPanelCountMCF
     - total_mcf_cb
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - CauseSpecificPanelCountMCF
   * - CauseSpecificPanelCountRegression
     - cif_cb
     - ◌
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CauseSpecificPanelCountRegression
   * - CauseSpecificPanelCountRegression
     - total_cif_cb
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - CauseSpecificPanelCountRegression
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
   * - GhoshLinModel
     - mcf_cb
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - GhoshLin
   * - GhoshLinModel
     - param_cb
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - GhoshLin
   * - JelinskiMorandaModel
     - current_rate_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - mtbf_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - next_failure_mean_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - next_failure_sf_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - param_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - JelinskiMoranda
   * - JelinskiMorandaModel
     - remaining_faults_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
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
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - JointFrailtyModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ⧗
     - JointFrailty
   * - JointFrailtyModel
     - sf_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - JointFrailty
   * - LittlewoodVerrallModel
     - current_rate_cb
     - ●c
     - ●c
     - ◌
     - ⊘
     - ●
     - ○
     - LittlewoodVerrall
   * - LittlewoodVerrallModel
     - mtbf_cb
     - ●c
     - ●c
     - ◌
     - ⊘
     - ●
     - ○
     - LittlewoodVerrall
   * - LittlewoodVerrallModel
     - next_failure_mean_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - LittlewoodVerrall
   * - LittlewoodVerrallModel
     - next_failure_qf_cb
     - ●c
     - ●c
     - ◌
     - ⊘
     - ●
     - ○
     - LittlewoodVerrall
   * - LittlewoodVerrallModel
     - next_failure_sf_cb
     - ●c
     - ●c
     - ◌
     - ⊘
     - ●c
     - ○
     - LittlewoodVerrall
   * - LittlewoodVerrallModel
     - param_cb
     - ●
     - ●
     - ◌
     - ⊘
     - ●
     - ○
     - LittlewoodVerrall
   * - NestedFrailtyModel
     - cif_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma,nested]
   * - NestedFrailtyModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ProportionalIntensityNHPP[frailty=gamma,nested]
   * - NestedFrailtyModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma,nested], ProportionalIntensityNHPP[frailty=gamma,nested]
   * - NestedFrailtyModel
     - mcf_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma,nested], ProportionalIntensityNHPP[frailty=gamma,nested]
   * - NestedFrailtyModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma,nested]
   * - NestedFrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ProportionalIntensityNHPP[frailty=gamma,nested]
   * - NonParametricCounting
     - mcf_cb
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - NonParametricCounting
   * - PanelCountMCF
     - mcf_cb
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - PanelCountMCF
   * - PanelCountRegression
     - mcf_cb
     - ◌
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
     - ●c
     - ◌
     - ◌
     - PanelCountRegression
   * - ParametricRecurrenceModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, Duane, EffortClock, InflectionS, RayleighDefects (+1 more)
   * - ParametricRecurrenceModel
     - cif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CoxLewis, CrowAMSAA, GoelOkumoto, MusaOkumoto
   * - ParametricRecurrenceModel
     - cif_cb
     - ●
     - ●
     - ●
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - cif_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ●
     - ●
     - SplineNHPP
   * - ParametricRecurrenceModel
     - expected_events_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, EffortClock (+6 more)
   * - ParametricRecurrenceModel
     - expected_events_cb
     - ●
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, Duane, EffortClock, InflectionS, RayleighDefects (+1 more)
   * - ParametricRecurrenceModel
     - iif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CoxLewis, GoelOkumoto, MusaOkumoto
   * - ParametricRecurrenceModel
     - iif_cb
     - ●c
     - ●
     - ●
     - ●
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - iif_cb
     - ●
     - ●
     - ●
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - iif_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ●
     - ●
     - SplineNHPP
   * - ParametricRecurrenceModel
     - mtbf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, Duane, EffortClock, GoelOkumoto (+5 more)
   * - ParametricRecurrenceModel
     - mtbf_cb
     - ●
     - ●
     - ●c
     - ●
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - mtbf_cb
     - ●
     - ●
     - ●
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - next_failure_mean_cb
     - ●r
     - ●c
     - ◌
     - ●
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - next_failure_mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - Duane, MusaOkumoto
   * - ParametricRecurrenceModel
     - next_failure_mean_cb
     - ●
     - ●
     - ●r
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - next_failure_mean_cb (undeclared)
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, EffortClock, GoelOkumoto, InflectionS, RayleighDefects (+2 more)
   * - ParametricRecurrenceModel
     - next_failure_mean_cb (undeclared)
     - ∅
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CoxLewis
   * - ParametricRecurrenceModel
     - next_failure_qf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CoxLewis, Duane, MusaOkumoto
   * - ParametricRecurrenceModel
     - next_failure_qf_cb
     - ●r
     - ●c
     - ◌
     - ●
     - ●
     - ●
     - CrowAMSAA
   * - ParametricRecurrenceModel
     - next_failure_qf_cb
     - ●
     - ●
     - ●r
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - next_failure_qf_cb (undeclared)
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, EffortClock, GoelOkumoto, InflectionS, RayleighDefects (+2 more)
   * - ParametricRecurrenceModel
     - next_failure_sf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, EffortClock (+5 more)
   * - ParametricRecurrenceModel
     - next_failure_sf_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - next_failure_sf_cb
     - ●
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - HPP
   * - ParametricRecurrenceModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, EffortClock, InflectionS, RayleighDefects, YamadaDelayedS
   * - ParametricRecurrenceModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - CoxLewis, CrowAMSAA, Duane, GoelOkumoto, MusaOkumoto (+1 more)
   * - ParametricRecurrenceModel
     - param_cb
     - ●
     - ●
     - ●c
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
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - remaining_faults_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, EffortClock, InflectionS, RayleighDefects (+1 more)
   * - ParametricRecurrenceModel
     - remaining_faults_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - remaining_faults_cb (undeclared)
     - ○
     - ○
     - ○
     - ○
     - ○
     - ○
     - CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP
   * - ParametricRecurrenceModel
     - time_to_intensity_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, EffortClock (+4 more)
   * - ParametricRecurrenceModel
     - time_to_intensity_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ParametricRecurrenceModel
     - time_to_reliability_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ChangePoint, CoxLewis, CrowAMSAA, Duane, EffortClock (+4 more)
   * - ParametricRecurrenceModel
     - time_to_reliability_cb
     - ●c
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GoelOkumoto
   * - ProportionalIntensityModel
     - cif_cb
     - ●
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityHPP
   * - ProportionalIntensityModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityNHPP
   * - ProportionalIntensityModel
     - iif_cb
     - ●
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityHPP
   * - ProportionalIntensityModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityNHPP
   * - ProportionalIntensityModel
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityHPP
   * - ProportionalIntensityModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityNHPP
   * - RecurrentCoxFrailtyModel
     - cif_cb
     - ●
     - ◌
     - ◌
     - ●
     - ◌
     - ●
     - RecurrentCoxFrailty, RecurrentCoxFrailty[lognormal]
   * - RecurrentCoxFrailtyModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - RecurrentCoxFrailty, RecurrentCoxFrailty[lognormal]
   * - RecurrentCoxModel
     - cif_cb
     - ●r
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - AndersenGill, PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld
   * - RecurrentCoxModel
     - param_cb
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - AndersenGill
   * - RecurrentCoxModel
     - param_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld
   * - RenewalModel
     - next_failure_qf_cb
     - ∅
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ARA, ARI, GeneralizedRenewal[kijima ii]
   * - RenewalModel
     - next_failure_qf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GeneralizedOneRenewal
   * - RenewalModel
     - next_failure_qf_cb
     - ∅
     - ●c
     - ◌
     - ●
     - ●
     - ●
     - GeneralizedRenewal
   * - RenewalModel
     - next_failure_sf_cb
     - ∅
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ARA, ARI, GeneralizedRenewal[kijima ii]
   * - RenewalModel
     - next_failure_sf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - GeneralizedOneRenewal
   * - RenewalModel
     - next_failure_sf_cb
     - ∅
     - ●c
     - ◌
     - ●
     - ●
     - ●
     - GeneralizedRenewal
   * - RenewalModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ARA, ARI, GeneralizedOneRenewal, GeneralizedRenewal, GeneralizedRenewal[kijima ii]
   * - RenewalRegressionModel
     - next_failure_qf_cb
     - ∅
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityARA, ProportionalIntensityARI, ProportionalIntensityRenewal, ProportionalIntensityRenewal[kijima ii]
   * - RenewalRegressionModel
     - next_failure_qf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityG1Renewal
   * - RenewalRegressionModel
     - next_failure_sf_cb
     - ∅
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityARA, ProportionalIntensityARI, ProportionalIntensityRenewal, ProportionalIntensityRenewal[kijima ii]
   * - RenewalRegressionModel
     - next_failure_sf_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityG1Renewal
   * - RenewalRegressionModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ●
     - ●
     - ProportionalIntensityARA, ProportionalIntensityARI, ProportionalIntensityG1Renewal, ProportionalIntensityRenewal, ProportionalIntensityRenewal[kijima ii]
   * - SharedFrailtyModel
     - cif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian], Duane[frailty=lognormal], ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal]
   * - SharedFrailtyModel
     - cif_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma]
   * - SharedFrailtyModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma], CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian], Duane[frailty=lognormal], ProportionalIntensityNHPP[frailty=gamma] (+1 more)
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
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CoxLewis[frailty=gamma], Duane[frailty=lognormal], ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal]
   * - SharedFrailtyModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=gamma]
   * - SharedFrailtyModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CrowAMSAA[frailty=inverse_gaussian]
   * - TerminalMCF
     - mcf_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - TerminalMCF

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
     - CompetingRisks[Kaplan-Meier]
   * - CompetingRisks
     - cb (cif, sf, ff, Hf)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisks[Nelson-Aalen]
   * - CompetingRisks
     - cb (cif, sf, ff)
     - ⊘
     - ⊘
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisks[interval]
   * - CompetingRisks
     - cb (cif, sf, ff, Hf)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisks[tl]
   * - CompetingRisks
     - rmtl
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisks[Kaplan-Meier], CompetingRisks[tl]
   * - CompetingRisks
     - rmtl
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisks[Nelson-Aalen]
   * - CompetingRisks
     - rmtl (undeclared)
     - ○
     - ○
     - ○
     - ○
     - ○
     - ○
     - CompetingRisks[interval]
   * - CompetingRisksFrailty
     - cb (cif, sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksFrailty, CompetingRisksFrailty[entry]
   * - CompetingRisksFrailty
     - iif_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksFrailty
   * - CompetingRisksFrailty
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksFrailty[entry]
   * - CompetingRisksFrailty
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksFrailty, CompetingRisksFrailty[entry]
   * - CompetingRisksFrailty
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksFrailty
   * - CompetingRisksFrailty
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksFrailty[entry]
   * - CompetingRisksProportionalHazards
     - cb (cif, sf, ff, Hf)
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - CompetingRisksProportionalHazards[Cox]
   * - CompetingRisksProportionalHazards
     - cb (cif, sf)
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - CompetingRisksProportionalHazards[Fine-Gray]
   * - CompetingRisksProportionalHazards
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksProportionalHazards[Cox]
   * - CompetingRisksProportionalHazards
     - param_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - CompetingRisksProportionalHazards[Fine-Gray]
   * - DiscreteTimeCompetingRisksModel
     - cb (cif, sf, ff, Hf, hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeCompetingRisks, DiscreteTimeCompetingRisks[logit,constant]
   * - DiscreteTimeCompetingRisksModel
     - iif_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - DiscreteTimeCompetingRisks
   * - DiscreteTimeCompetingRisksModel
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeCompetingRisks[logit,constant]
   * - DiscreteTimeCompetingRisksModel
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeCompetingRisks, DiscreteTimeCompetingRisks[logit,constant]
   * - DiscreteTimeMultiState
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeMultiState, DiscreteTimeMultiState[logit,log,reset]
   * - DiscreteTimeMultiState
     - cb (occupancy)
     - ●c
     - ∅
     - ◌
     - ●c
     - ◌
     - ●
     - DiscreteTimeMultiState[free]
   * - DiscreteTimeMultiState
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeMultiState, DiscreteTimeMultiState[logit,log,reset]
   * - DiscreteTimeMultiState
     - length_of_stay_cb
     - ●c
     - ∅
     - ◌
     - ●c
     - ◌
     - ●
     - DiscreteTimeMultiState[free]
   * - DiscreteTimeMultiState
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeMultiState, DiscreteTimeMultiState[free], DiscreteTimeMultiState[logit,log,reset]
   * - DiscreteTimeMultiState
     - probability_of_reaching_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - DiscreteTimeMultiState, DiscreteTimeMultiState[logit,log,reset]
   * - DiscreteTimeMultiState
     - probability_of_reaching_cb
     - ●c
     - ∅
     - ◌
     - ●c
     - ◌
     - ●
     - DiscreteTimeMultiState[free]
   * - FineGrayModel
     - cb (cif, sf)
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - FineGray, FineGray[tl]
   * - FineGrayModel
     - cb (cif, sf)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - FineGray[cluster], FineGray[strata]
   * - FineGrayModel
     - param_cb
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ●
     - FineGray
   * - FineGrayModel
     - param_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - FineGray[cluster], FineGray[strata], FineGray[tl]
   * - MultiState
     - cb (occupancy)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - MultiState
   * - MultiStateProportionalHazards
     - cb (occupancy)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - MultiStateProportionalHazards, MultiStateProportionalHazards[shared]
   * - MultiStateProportionalHazards
     - cb (occupancy)
     - ◌
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - MultiStateProportionalHazards[reset]
   * - PanelMultiState
     - cb (occupancy)
     - ●c
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiState
   * - PanelMultiState
     - cb (occupancy)
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiState[misclassification]
   * - PanelMultiState
     - param_cb
     - ●c
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiState
   * - PanelMultiState
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiState[misclassification]
   * - PanelMultiState
     - sojourn_cb
     - ●r
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiState
   * - PanelMultiState
     - sojourn_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiState[misclassification]
   * - PanelMultiStateRegression
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiStateRegression, PanelMultiStateRegression[misclassification], PanelMultiStateRegression[misclassification_covariates]
   * - PanelMultiStateRegression
     - param_cb
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiStateRegression
   * - PanelMultiStateRegression
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ⧗
     - PanelMultiStateRegression[misclassification]
   * - PanelMultiStateRegression
     - param_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - PanelMultiStateRegression[misclassification_covariates]
   * - PanelMultiStateRegression
     - sojourn_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - PanelMultiStateRegression, PanelMultiStateRegression[misclassification], PanelMultiStateRegression[misclassification_covariates]
   * - ParametricCompetingRisks
     - cb (cif, sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks
   * - ParametricCompetingRisks
     - cb (cif, sf, ff, Hf)
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks[interval]
   * - ParametricCompetingRisks
     - iif_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ParametricCompetingRisks
   * - ParametricCompetingRisks
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks[interval]
   * - ParametricCompetingRisks
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ParametricCompetingRisks
   * - ParametricCompetingRisks
     - mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks[interval]
   * - ParametricCompetingRisks
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ParametricCompetingRisks
   * - ParametricCompetingRisks
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks[interval]
   * - ParametricCompetingRisks
     - rmtl
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks
   * - ParametricCompetingRisks
     - rmtl
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisks[interval]
   * - ParametricCompetingRisksRegression
     - cb (cif, sf, ff, Hf)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression, ParametricCompetingRisksRegression[interval]
   * - ParametricCompetingRisksRegression
     - iif_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression
   * - ParametricCompetingRisksRegression
     - iif_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression[interval]
   * - ParametricCompetingRisksRegression
     - mean_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression
   * - ParametricCompetingRisksRegression
     - mean_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression[interval]
   * - ParametricCompetingRisksRegression
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression
   * - ParametricCompetingRisksRegression
     - quantile_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricCompetingRisksRegression[interval]
   * - ParametricMultiState
     - cb (occupancy)
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiState, ParametricMultiState[reset]
   * - ParametricMultiState
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiState[interval], ParametricMultiState[truncated]
   * - ParametricMultiState
     - length_of_stay_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiState
   * - ParametricMultiState
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiState[interval], ParametricMultiState[truncated]
   * - ParametricMultiState
     - length_of_stay_cb
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiState[reset]
   * - ParametricMultiState
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiState, ParametricMultiState[interval], ParametricMultiState[truncated]
   * - ParametricMultiState
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ParametricMultiState[reset]
   * - ParametricMultiStateRegression
     - cb (occupancy)
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression
   * - ParametricMultiStateRegression
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression[interval]
   * - ParametricMultiStateRegression
     - cb (occupancy)
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression[reset]
   * - ParametricMultiStateRegression
     - length_of_stay_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression, ParametricMultiStateRegression[reset]
   * - ParametricMultiStateRegression
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression[interval]
   * - ParametricMultiStateRegression
     - param_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression
   * - ParametricMultiStateRegression
     - param_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ParametricMultiStateRegression[interval]
   * - ParametricMultiStateRegression
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ParametricMultiStateRegression[reset]
   * - ParametricPanelMultiState
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●r
     - ◌
     - ●
     - ParametricPanelMultiState
   * - ParametricPanelMultiState
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●r
     - ◌
     - ●
     - ParametricPanelMultiState
   * - ParametricPanelMultiState
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ParametricPanelMultiState
   * - ParametricPanelMultiStateRegression
     - cb (occupancy)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricPanelMultiStateRegression
   * - ParametricPanelMultiStateRegression
     - length_of_stay_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ParametricPanelMultiStateRegression
   * - ParametricPanelMultiStateRegression
     - param_cb
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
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
     - ●c
     - ○
     - ◌
     - ●c
     - ◌
     - ◌
     - Dabrowska
   * - BivariateNonParametric
     - cb (sf, ff)
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - Dabrowska[lin-ying], Dabrowska[prentice-cai]
   * - BivariateNonParametric
     - kendall_tau_cb
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai]
   * - BivariateTurnbullModel
     - cb (sf, ff)
     - ○
     - ○
     - ◌
     - ●
     - ◌
     - ◌
     - BivariateTurnbull
   * - CopulaModel
     - cb (sf, ff)
     - ∅
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - AMHCopula
   * - CopulaModel
     - cb (sf, ff)
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula, ClaytonCopula[D=3], FrankCopula, FrankCopula[D=3], GaussianCopula (+8 more)
   * - CopulaModel
     - cb (sf, ff)
     - ○
     - ⊘
     - ◌
     - ●c
     - ◌
     - ●
     - ClaytonCopula[margins=KaplanMeier]
   * - CopulaModel
     - cb (sf, ff)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula[rotation=180]
   * - CopulaModel
     - cb (sf, ff)
     - ●
     - ●r
     - ◌
     - ●
     - ◌
     - ●
     - IndependenceCopula
   * - CopulaModel
     - cb (undeclared)
     - ○
     - ○
     - ○
     - ○
     - ○
     - ○
     - VineCopula[D=3], VineCopula[D=3,censored]
   * - CopulaModel
     - kendall_tau_cb
     - ∅
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - AMHCopula
   * - CopulaModel
     - kendall_tau_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+3 more)
   * - CopulaModel
     - kendall_tau_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - IndependenceCopula
   * - CopulaModel
     - kendall_tau_cb (undeclared)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula[D=3], FrankCopula[D=3], GumbelCopula[D=3], JoeCopula[D=3]
   * - CopulaModel
     - kendall_tau_cb (undeclared)
     - ○
     - ⊘
     - ◌
     - ○
     - ◌
     - ○
     - GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored]
   * - CopulaModel
     - param_cb
     - ∅
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - AMHCopula
   * - CopulaModel
     - param_cb
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula, ClaytonCopula[D=3], FrankCopula, FrankCopula[D=3], GaussianCopula (+9 more)
   * - CopulaModel
     - param_cb
     - ●c
     - ⊘
     - ◌
     - ●c
     - ◌
     - ●
     - ClaytonCopula[margins=KaplanMeier]
   * - CopulaModel
     - param_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula[rotation=180], VineCopula[D=3]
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
     - ∅
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - AMHCopula
   * - CopulaModel
     - spearman_rho_cb
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula, ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula, GaussianCopula (+3 more)
   * - CopulaModel
     - spearman_rho_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - IndependenceCopula
   * - CopulaModel
     - spearman_rho_cb (undeclared)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ClaytonCopula[D=3], FrankCopula[D=3], GumbelCopula[D=3], JoeCopula[D=3]
   * - CopulaModel
     - spearman_rho_cb (undeclared)
     - ○
     - ⊘
     - ◌
     - ○
     - ◌
     - ○
     - GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored]
   * - CopulaRegressionModel
     - cb (sf, ff)
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CopulaRegression, CopulaRegression[dependence]
   * - CopulaRegressionModel
     - kendall_tau_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CopulaRegression
   * - CopulaRegressionModel
     - kendall_tau_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CopulaRegression[dependence]
   * - CopulaRegressionModel
     - param_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CopulaRegression, CopulaRegression[dependence]
   * - CopulaRegressionModel
     - spearman_rho_cb
     - ●c
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CopulaRegression
   * - CopulaRegressionModel
     - spearman_rho_cb
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - CopulaRegression[dependence]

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
     - ●c
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DegradationAnalysis[linear]
   * - DegradationModel
     - cb (sf, ff, Hf)
     - ●
     - ⊘
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DegradationAnalysis[power], DegradationAnalysis[spline]
   * - DegradationModel
     - induced_cb
     - ●r
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DegradationAnalysis[linear]
   * - DegradationModel
     - induced_cb
     - ○
     - ●
     - ◌
     - ○
     - ◌
     - ○
     - ·
     - DegradationAnalysis[spline]
   * - DegradationModel
     - induced_cb (undeclared)
     - ○
     - ○
     - ○
     - ○
     - ○
     - ○
     - ·
     - DegradationAnalysis[power]
   * - DegradationModel
     - predict_rul
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●c
     - DegradationAnalysis[linear]
   * - DegradationModel
     - predict_rul
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - DegradationAnalysis[power], DegradationAnalysis[spline]
   * - DegradationModel
     - quantile_cb
     - ●c
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DegradationAnalysis[linear]
   * - DegradationModel
     - quantile_cb
     - ●
     - ○
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DegradationAnalysis[power], DegradationAnalysis[spline]
   * - DestructiveDegradationModel
     - cb (sf, ff, Hf)
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DestructiveDegradation
   * - DestructiveDegradationModel
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DestructiveDegradation
   * - DestructiveDegradationModel
     - param_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - DestructiveDegradation
   * - DestructiveDegradationModel
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - DestructiveDegradation
   * - GammaProcessModel
     - cb (sf, ff, Hf)
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaProcess
   * - GammaProcessModel
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - GammaProcess
   * - GammaProcessModel
     - param_cb
     - ●c
     - ●r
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
   * - GammaProcessModel
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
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
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WienerProcess
   * - WienerProcessModel
     - mean_cb
     - ●c
     - ●c
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - WienerProcess
   * - WienerProcessModel
     - param_cb
     - ●c
     - ●r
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
   * - WienerProcessModel
     - quantile_cb
     - ●c
     - ●c
     - ◌
     - ●c
     - ◌
     - ●
     - ·
     - WienerProcess

Bayesian
~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Function
     - credible
     - (no method=)
     - Cases
   * - BayesianCauseSpecific
     - cri
     - ●
     - ·
     - CauseSpecificNHPP[bayes]
   * - BayesianCauseSpecific
     - param_cri
     - ●
     - ·
     - CauseSpecificNHPP[bayes]
   * - BayesianCompetingRisks
     - cri
     - ●c
     - ·
     - ParametricCompetingRisks[bayes]
   * - BayesianCompetingRisks
     - cri
     - ●
     - ·
     - ParametricCompetingRisks[interval, bayes]
   * - BayesianCompetingRisks
     - param_cri
     - ●c
     - ·
     - ParametricCompetingRisks[bayes]
   * - BayesianCompetingRisks
     - param_cri
     - ●
     - ·
     - ParametricCompetingRisks[interval, bayes]
   * - BayesianCompetingRisks
     - quantile_cri
     - ●c
     - ·
     - ParametricCompetingRisks[bayes]
   * - BayesianCompetingRisks
     - quantile_cri
     - ●
     - ·
     - ParametricCompetingRisks[interval, bayes]
   * - BayesianCompetingRisksRegression
     - cri
     - ●
     - ·
     - ParametricCompetingRisksRegression[bayes]
   * - BayesianCompetingRisksRegression
     - param_cri
     - ●
     - ·
     - ParametricCompetingRisksRegression[bayes]
   * - BayesianCompetingRisksRegression
     - quantile_cri
     - ●
     - ·
     - ParametricCompetingRisksRegression[bayes]
   * - BayesianCox
     - cb (undeclared)
     - ·
     - ○
     - CoxPH[bayes]
   * - BayesianCox
     - cri
     - ●c
     - ·
     - CoxPH[bayes]
   * - BayesianCox
     - function_cri (undeclared)
     - ●
     - ·
     - CoxPH[bayes]
   * - BayesianCox
     - param_cb (undeclared)
     - ·
     - ○
     - CoxPH[bayes]
   * - BayesianCox
     - param_cri
     - ●c
     - ·
     - CoxPH[bayes]
   * - BayesianCox
     - quantile_cb (undeclared)
     - ·
     - ○
     - CoxPH[bayes]
   * - BayesianCox
     - quantile_cri
     - ●
     - ·
     - CoxPH[bayes]
   * - BayesianFrailty
     - cb (undeclared)
     - ·
     - ○
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - cri
     - ●c
     - ·
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - function_cri (undeclared)
     - ●
     - ·
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - param_cb (undeclared)
     - ·
     - ○
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - param_cri
     - ●c
     - ·
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - quantile_cb (undeclared)
     - ·
     - ○
     - WeibullFrailty[bayes]
   * - BayesianFrailty
     - quantile_cri
     - ●c
     - ·
     - WeibullFrailty[bayes]
   * - BayesianJelinskiMoranda
     - cri
     - ●c
     - ·
     - JelinskiMoranda[bayes]
   * - BayesianJelinskiMoranda
     - current_rate_cri
     - ●c
     - ·
     - JelinskiMoranda[bayes]
   * - BayesianJelinskiMoranda
     - function_cri (undeclared)
     - ●
     - ·
     - JelinskiMoranda[bayes]
   * - BayesianJelinskiMoranda
     - param_cri
     - ●c
     - ·
     - JelinskiMoranda[bayes]
   * - BayesianJelinskiMoranda
     - quantile_cri
     - ●c
     - ·
     - JelinskiMoranda[bayes]
   * - BayesianJelinskiMoranda
     - remaining_faults_cri
     - ●c
     - ·
     - JelinskiMoranda[bayes]
   * - BayesianLittlewoodVerrall
     - cri
     - ●c
     - ·
     - LittlewoodVerrall[bayes]
   * - BayesianLittlewoodVerrall
     - current_rate_cri
     - ●c
     - ·
     - LittlewoodVerrall[bayes]
   * - BayesianLittlewoodVerrall
     - function_cri (undeclared)
     - ●
     - ·
     - LittlewoodVerrall[bayes]
   * - BayesianLittlewoodVerrall
     - param_cri
     - ●c
     - ·
     - LittlewoodVerrall[bayes]
   * - BayesianLittlewoodVerrall
     - quantile_cri
     - ●c
     - ·
     - LittlewoodVerrall[bayes]
   * - BayesianMixtureCure
     - cb (undeclared)
     - ·
     - ○
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - cri
     - ●c
     - ·
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - cure_cri (undeclared)
     - ●
     - ·
     - WeibullMixtureCure[bayes]
   * - BayesianMixtureCure
     - cure_cri (undeclared)
     - ●c
     - ·
     - WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - function_cri (undeclared)
     - ●
     - ·
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - param_cb (undeclared)
     - ·
     - ○
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - param_cri
     - ●c
     - ·
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - quantile_cb (undeclared)
     - ·
     - ○
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMixtureCure
     - quantile_cri
     - ●c
     - ·
     - WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes]
   * - BayesianMultiState
     - length_of_stay_cri
     - ●
     - ·
     - ParametricMultiState[bayes]
   * - BayesianMultiState
     - occupancy_cri
     - ●
     - ·
     - ParametricMultiState[bayes]
   * - BayesianMultiState
     - param_cri
     - ●
     - ·
     - ParametricMultiState[bayes]
   * - BayesianMultiStateRegression
     - length_of_stay_cri
     - ●
     - ·
     - ParametricMultiStateRegression[bayes]
   * - BayesianMultiStateRegression
     - occupancy_cri
     - ●
     - ·
     - ParametricMultiStateRegression[bayes]
   * - BayesianMultiStateRegression
     - param_cri
     - ●
     - ·
     - ParametricMultiStateRegression[bayes]
   * - BayesianPanelMultiState
     - function_cri (undeclared)
     - ●
     - ·
     - ParametricPanelMultiState[bayes]
   * - BayesianPanelMultiState
     - length_of_stay_cri
     - ●c
     - ·
     - ParametricPanelMultiState[bayes]
   * - BayesianPanelMultiState
     - occupancy_cri
     - ●c
     - ·
     - ParametricPanelMultiState[bayes]
   * - BayesianPanelMultiState
     - param_cri
     - ●c
     - ·
     - ParametricPanelMultiState[bayes]
   * - BayesianPanelMultiStateRegression
     - function_cri (undeclared)
     - ●
     - ·
     - ParametricPanelMultiStateRegression[bayes]
   * - BayesianPanelMultiStateRegression
     - length_of_stay_cri
     - ●c
     - ·
     - ParametricPanelMultiStateRegression[bayes]
   * - BayesianPanelMultiStateRegression
     - occupancy_cri
     - ●c
     - ·
     - ParametricPanelMultiStateRegression[bayes]
   * - BayesianPanelMultiStateRegression
     - param_cri
     - ●c
     - ·
     - ParametricPanelMultiStateRegression[bayes]
   * - BayesianParametric
     - cb (undeclared)
     - ·
     - ○
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - cri
     - ●c
     - ·
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - mean_cb (undeclared)
     - ·
     - ○
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - mean_cri
     - ●c
     - ·
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - param_cb (undeclared)
     - ·
     - ○
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - param_cri
     - ●c
     - ·
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - quantile_cb (undeclared)
     - ·
     - ○
     - Exponential[bayes], Weibull[bayes]
   * - BayesianParametric
     - quantile_cri
     - ●c
     - ·
     - Exponential[bayes], Weibull[bayes]
   * - BayesianProportionalIntensity
     - cif_cb (undeclared)
     - ·
     - ○
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - cri
     - ●c
     - ·
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - function_cri (undeclared)
     - ●
     - ·
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - iif_cb (undeclared)
     - ·
     - ○
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - mtbf_cb (undeclared)
     - ·
     - ○
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - mtbf_cri
     - ●c
     - ·
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - param_cb (undeclared)
     - ·
     - ○
     - ProportionalIntensityHPP[bayes]
   * - BayesianProportionalIntensity
     - param_cri
     - ●c
     - ·
     - ProportionalIntensityHPP[bayes]
   * - BayesianRecurrence
     - cif_cb (undeclared)
     - ·
     - ○
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - cri
     - ●c
     - ·
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - function_cri (undeclared)
     - ●
     - ·
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - iif_cb (undeclared)
     - ·
     - ○
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - mtbf_cb (undeclared)
     - ·
     - ○
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - mtbf_cri
     - ●c
     - ·
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - param_cb (undeclared)
     - ·
     - ○
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRecurrence
     - param_cri
     - ●c
     - ·
     - CrowAMSAA[bayes], HPP[bayes]
   * - BayesianRegression
     - cb (undeclared)
     - ·
     - ○
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - cri
     - ●c
     - ·
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - function_cri (undeclared)
     - ●
     - ·
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - param_cb (undeclared)
     - ·
     - ○
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - param_cri
     - ●c
     - ·
     - ExponentialAH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - param_cri
     - ●
     - ·
     - RoystonParmarPH[bayes]
   * - BayesianRegression
     - quantile_cb (undeclared)
     - ·
     - ○
     - ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - quantile_cri
     - ●c
     - ·
     - ExponentialAH[bayes], WeibullDistributional[bayes], WeibullPH[bayes], WeibullPO[bayes]
   * - BayesianRegression
     - quantile_cri
     - ●
     - ·
     - RoystonParmarPH[bayes]
   * - BayesianRenewal
     - function_cri (undeclared)
     - ●
     - ·
     - ARA[bayes], ARI[bayes], GeneralizedOneRenewal[bayes], GeneralizedRenewal[bayes]
   * - BayesianRenewal
     - next_failure_cri (undeclared)
     - ●
     - ·
     - ARA[bayes], ARI[bayes], GeneralizedOneRenewal[bayes], GeneralizedRenewal[bayes]
   * - BayesianRenewal
     - param_cb (undeclared)
     - ·
     - ○
     - ARA[bayes], ARI[bayes], GeneralizedOneRenewal[bayes], GeneralizedRenewal[bayes]
   * - BayesianRenewal
     - param_cri
     - ●c
     - ·
     - ARA[bayes], ARI[bayes], GeneralizedOneRenewal[bayes], GeneralizedRenewal[bayes]
   * - BayesianRoystonParmar
     - cb (undeclared)
     - ·
     - ○
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - cri
     - ●c
     - ·
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - function_cri (undeclared)
     - ●
     - ·
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - param_cb (undeclared)
     - ·
     - ○
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - param_cri
     - ●
     - ·
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - quantile_cb (undeclared)
     - ·
     - ○
     - RoystonParmar[bayes]
   * - BayesianRoystonParmar
     - quantile_cri
     - ●
     - ·
     - RoystonParmar[bayes]
   * - BayesianZeroInflated
     - cb (undeclared)
     - ·
     - ○
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - cri
     - ●c
     - ·
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - doa_cri (undeclared)
     - ●c
     - ·
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - function_cri (undeclared)
     - ●
     - ·
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - param_cb (undeclared)
     - ·
     - ○
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - param_cri
     - ●c
     - ·
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - quantile_cb (undeclared)
     - ·
     - ○
     - WeibullZeroInflated[bayes]
   * - BayesianZeroInflated
     - quantile_cri
     - ●c
     - ·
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
     - credible
     - (no method=)
     - Cases
   * - BayesianDegradation
     - cri
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●c
     - ·
     - DegradationAnalysis[bayes]
   * - BayesianDegradation
     - function_cri (undeclared)
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●
     - ·
     - DegradationAnalysis[bayes]
   * - BayesianDegradation
     - param_cri
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●c
     - ·
     - DegradationAnalysis[bayes]
   * - BayesianDegradation
     - predict_rul
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●c
     - DegradationAnalysis[bayes]
   * - BayesianDegradation
     - quantile_cri
     - ·
     - ·
     - ·
     - ·
     - ·
     - ·
     - ●c
     - ·
     - DegradationAnalysis[bayes]
   * - JointModel
     - cb (sf, ff)
     - ●
     - ◐⧗
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullJointAFT, WeibullJointPH[lag]
   * - JointModel
     - cb (sf, ff)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullJointAFT[causes], WeibullJointPH, WeibullJointPH[diagonal]
   * - JointModel
     - cb (sf, ff)
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[causes], WeibullJointPH[cumulative], WeibullJointPH[markers], WeibullJointPH[markers+causes], WeibullJointPH[spline]
   * - JointModel
     - cb (sf, ff)
     - ●
     - ●
     - ◌
     - ●
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[slope]
   * - JointModel
     - cb (sf, ff)
     - ●
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[value+slope], WeibullJointPH[weight]
   * - JointModel
     - param_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullJointAFT, WeibullJointPH[diagonal]
   * - JointModel
     - param_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointAFT[causes], WeibullJointPH[cumulative], WeibullJointPH[markers], WeibullJointPH[slope], WeibullJointPH[spline]
   * - JointModel
     - param_cb
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullJointPH, WeibullJointPH[lag]
   * - JointModel
     - param_cb
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[causes], WeibullJointPH[markers+causes]
   * - JointModel
     - param_cb
     - ●
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[value+slope]
   * - JointModel
     - param_cb
     - ●c
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[weight]
   * - JointModel
     - quantile_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullJointAFT, WeibullJointAFT[causes], WeibullJointPH[diagonal], WeibullJointPH[lag]
   * - JointModel
     - quantile_cb
     - ●c
     - ⧗
     - ◌
     - ●
     - ◌
     - ●
     - ·
     - ·
     - WeibullJointPH
   * - JointModel
     - quantile_cb
     - ●
     - ⧗
     - ◌
     - ●
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[causes], WeibullJointPH[cumulative], WeibullJointPH[markers], WeibullJointPH[markers+causes], WeibullJointPH[slope] (+1 more)
   * - JointModel
     - quantile_cb
     - ●
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[value+slope]
   * - JointModel
     - quantile_cb
     - ⧗
     - ⧗
     - ◌
     - ⧗
     - ◌
     - ⧗
     - ·
     - ·
     - WeibullJointPH[weight]
   * - RandomSurvivalForest
     - (no bound function)
     - ·
     - ·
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
     - ·
     - ·
     - SurvivalTree[causes, non-parametric], SurvivalTree[causes, weibull], SurvivalTree[exponential], SurvivalTree[non-parametric], SurvivalTree[weibull]

Gaps
----

A kind that a bound function refuses and that is feasible, ranked by how feasible (high, medium, low), then by kind (Wald, LR, bootstrap, BCa, parametric bootstrap, exact) and by the number of cases. Feasible means: Wald where there is a Hessian or a variance, LR where there is a likelihood to profile (an empirical likelihood for a non-parametric estimate, the partial likelihood for a Cox model's coefficients), the bootstraps where the units can be resampled or the fit simulated, exact where a pivot or closed form exists. A refusal by design moves a gap one level down: its reason may be why the kind is not feasible, and is quoted. A Bayesian fit, a tree and a simultaneous band have no gaps in the frequentist kinds.

- **high**: RankAFTModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a sandwich or information variance. Refused (not built). Cases: RankAFT, RankAFT[logrank].
- **high**: BuckleyJamesModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a sandwich or information variance. Refused (not built). Cases: BuckleyJames.
- **high**: CompetingRisksProportionalHazards, ``method='wald'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'): a sandwich or information variance. Refused (not built). Cases: CompetingRisksProportionalHazards[Cox].
- **high**: CauseSpecificPanelCountMCF, ``method='wald'`` on mcf_cb, total_mcf_cb: a Greenwood-type variance. Refused (not built). Cases: CauseSpecificPanelCountMCF.
- **high**: CauseSpecificPanelCountRegression, ``method='wald'`` on cif_cb, total_cif_cb: a sandwich or information variance. Refused (not built). Cases: CauseSpecificPanelCountRegression.
- **high**: MultiStateProportionalHazards, ``method='wald'`` on cb(on='occupancy'): a sandwich or information variance. Refused (not built). Cases: MultiStateProportionalHazards[reset].
- **high**: PanelCountMCF, ``method='wald'`` on mcf_cb: a Greenwood-type variance. Refused (not built). Cases: PanelCountMCF.
- **high**: PanelCountRegression, ``method='wald'`` on mcf_cb: a sandwich or information variance. Refused (not built). Cases: PanelCountRegression.
- **high**: ParametricRegressionModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, param_cb, quantile_cb, rmst_cb: a likelihood to profile. Refused (not built). Cases: GammaAH, GumbelAH, LogNormalAH, LogisticAH, NormalAH.
- **medium**: CoxFrailtyModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a sandwich or information variance. Refused (by design: the covariance of the baseline, one parameter for each event time, is not kept with the others'). Cases: CoxFrailty, CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable].
- **medium**: QuantileRegressionModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: a sandwich or information variance. Refused (by design: the coefficients' asymptotic covariance involves the conditional density of the life at the quantile, and neither Peng and Huang (2008) nor Portnoy (2003) estim). Cases: QuantileRegression, QuantileRegression[portnoy].
- **medium**: CoxMixedEffectsModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a sandwich or information variance. Refused (by design: the covariance of the baseline, one parameter for each event time, is not kept with the others'). Cases: CoxMixedEffects.
- **medium**: ProportionalOddsModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a sandwich or information variance. Refused (by design: the covariance of the baseline, one parameter for each event time, is not kept with the coefficients'). Cases: ProportionalOdds.
- **medium**: BivariateNonParametric, ``method='wald'`` on kendall_tau_cb: a Greenwood-type variance. Refused (by design: no closed-form variance exists for Kendall's tau of the Dabrowska estimate). Cases: Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai].
- **medium**: BivariateTurnbullModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'): a Greenwood-type variance. Refused (by design: the estimate has no standard error to build one from: with interval-censored data a non-parametric maximum likelihood estimate is not known to be approximately ). Cases: BivariateTurnbull.
- **medium**: CopulaModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'): a likelihood with a Hessian: the delta method. Refused (by design: The Wald bound on the joint sf carries every margin's parameter covariance into a delta method, and a non-parametric margin is a step function with none. Use th; The Wald bound on the joint ff carries every margin's parameter covariance into a delta method, and a non-parametric margin is a step function with none. Use th). Cases: ClaytonCopula[margins=KaplanMeier].
- **medium**: NonParametric, ``method='wald'`` on cs_cb: a Greenwood-type variance. Refused (by design: on interval-censored data the numbers at risk and of events are the EM's fractional masses, not counts of units, and a Greenwood-type sum over them is not the v). Cases: Turnbull.
- **medium**: PanelCountRegression, ``method='wald'`` on param_cb: a sandwich or information variance. Refused (by design: the coefficients are root-n normal (Wellner and Zhang 2007, Theorem 3.3), but their variance has no closed form and no estimator of it is given for these step-f). Cases: PanelCountRegression.
- **medium**: DegradationModel, ``method='lr'`` on quantile_cb: a likelihood to profile. Refused (by design: the life model is fitted to pseudo failure times, a two-stage estimator with no joint likelihood to profile (Meeker & Escobar 1998, ch. 13, approximate degradat). Cases: DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline].
- **medium**: CaseCohortModel, ``method='bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: resample the units. Refused (by design: a resample of the cohort needs the units that were not sampled, which the data do not hold). Cases: CoxPH[case-cohort].
- **medium**: NestedCaseControlModel, ``method='bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: resample the units. Refused (by design: a resample of the cohort needs the units that were not sampled, which the data do not hold). Cases: CoxPH[nested case-control].
- **medium**: NonParametric, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cs_cb, mean_cb, rmst: the case bootstrap with a jackknife. Refused (not built). Cases: FlemingHarrington, KaplanMeier, NelsonAalen, Turnbull.
- **medium**: CompetingRisks, ``method='bca'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), rmtl: the case bootstrap with a jackknife. Refused (not built). Cases: CompetingRisks[Kaplan-Meier], CompetingRisks[Nelson-Aalen], CompetingRisks[interval], CompetingRisks[tl].
- **medium**: CoxNPMLEModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, cb(on='cif'): the case bootstrap with a jackknife. Refused (not built). Cases: CoxPH[interval], CoxPH[interval, causes], CoxPH[right-truncated].
- **medium**: QuantileRegressionModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the case bootstrap with a jackknife. Refused (not built). Cases: QuantileRegression, QuantileRegression[portnoy].
- **medium**: BivariateNonParametric, ``method='bca'`` on cb(on='sf'), cb(on='ff'), kendall_tau_cb: the case bootstrap with a jackknife. Refused (not built). Cases: Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai].
- **medium**: FineGrayModel, ``method='bca'`` on cb(on='cif'), cb(on='sf'): the case bootstrap with a jackknife. Refused (not built). Cases: FineGray, FineGray[cluster], FineGray[strata], FineGray[tl].
- **medium**: SemiParametricRegressionModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: CoxPH, CoxPH[strata].
- **medium**: CaseCohortModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CoxPH[case-cohort].
- **medium**: CoxAalenModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, cumulative_coefficients_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CoxAalen.
- **medium**: NestedCaseControlModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CoxPH[nested case-control].
- **medium**: AalenAdditiveModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cumulative_coefficients_cb: the case bootstrap with a jackknife. Refused (not built). Cases: AalenAdditive.
- **medium**: IntervalCoxPHModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: IntervalCoxPH.
- **medium**: LandmarkCox, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), beta_cb: the case bootstrap with a jackknife. Refused (not built). Cases: LandmarkCox.
- **medium**: RecurrentCoxModel, ``method='bca'`` on cif_cb: the case bootstrap with a jackknife. Refused (not built). Cases: AndersenGill, PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld.
- **medium**: MultiStateProportionalHazards, ``method='bca'`` on cb(on='occupancy'): the case bootstrap with a jackknife. Refused (not built). Cases: MultiStateProportionalHazards, MultiStateProportionalHazards[reset], MultiStateProportionalHazards[shared].
- **medium**: RelativeSurvival, ``method='bca'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): the case bootstrap with a jackknife. Refused (not built). Cases: RelativeSurvival.
- **medium**: BivariateTurnbullModel, ``method='bca'`` on cb(on='sf'), cb(on='ff'): the case bootstrap with a jackknife. Refused (not built). Cases: BivariateTurnbull.
- **medium**: CauseSpecificAndersenGill, ``method='bca'`` on cif_cb, total_cif_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CauseSpecificAndersenGill.
- **medium**: CauseSpecificPanelCountMCF, ``method='bca'`` on mcf_cb, total_mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CauseSpecificPanelCountMCF.
- **medium**: CauseSpecificPanelCountRegression, ``method='bca'`` on cif_cb, total_cif_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CauseSpecificPanelCountRegression.
- **medium**: CompetingRisksProportionalHazards, ``method='bca'`` on cb(on='cif'), cb(on='sf'): the case bootstrap with a jackknife. Refused (not built). Cases: CompetingRisksProportionalHazards[Fine-Gray].
- **medium**: PanelCountRegression, ``method='bca'`` on mcf_cb, param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: PanelCountRegression.
- **medium**: RankAFTModel, ``method='bca'`` on param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: RankAFT, RankAFT[logrank].
- **medium**: BuckleyJamesModel, ``method='bca'`` on param_cb: the case bootstrap with a jackknife. Refused (not built). Cases: BuckleyJames.
- **medium**: CauseSpecificMCF, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: CauseSpecificMCF.
- **medium**: MultiState, ``method='bca'`` on cb(on='occupancy'): the case bootstrap with a jackknife. Refused (not built). Cases: MultiState.
- **medium**: NonParametricCounting, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: NonParametricCounting.
- **medium**: PanelCountMCF, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: PanelCountMCF.
- **medium**: TerminalMCF, ``method='bca'`` on mcf_cb: the case bootstrap with a jackknife. Refused (not built). Cases: TerminalMCF.
- **medium**: Parametric, ``method='parametric_bootstrap'`` on param_cb, cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, mrl_cb, quantile_cb, rmst_cb: simulate from the fit and refit. Refused (not built). Cases: Bernoulli, Beta, Beta4[interior], BetaGeometric, Binomial, BirnbaumSaunders (+45 more).
- **medium**: ParametricRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, param_cb, quantile_cb, rmst_cb: simulate from the fit and refit. Refused (not built). Cases: ExponentialAFT, ExponentialAH, ExponentialPH, ExponentialPO, GammaAFT, GammaAH (+38 more).
- **medium**: DistributionalRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, param_cb, quantile_cb, rmst_cb, cure_probability_cb: simulate from the fit and refit. Refused (not built). Cases: ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated, GammaDistributional, GammaMixtureCure (+17 more).
- **medium**: CopulaModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), kendall_tau_cb, param_cb, spearman_rho_cb: simulate from the fit and refit. Refused (not built). Cases: AMHCopula, ClaytonCopula, ClaytonCopula[D=3], ClaytonCopula[margins=KaplanMeier], ClaytonCopula[rotation=180], FrankCopula (+13 more).
- **medium**: FrailtyModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, kendall_tau_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty, WeibullFrailty[entry], WeibullFrailty[interval] (+3 more).
- **medium**: ServiceAgeingModel, ``method='parametric_bootstrap'`` on ageing_rate_cb, cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb_at_interval, interval_effect_cb, mean_cb_at_interval, param_cb, quantile_cb_at_interval: simulate from the fit and refit. Refused (not built). Cases: ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing, WeibullServiceAgeing, WeibullServiceAgeing[power].
- **medium**: EquivalenceModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb_at_usage, mean_cb_at_usage, param_cb, quantile_cb_at_usage: simulate from the fit and refit. Refused (not built). Cases: ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence, WeibullEquivalence, WeibullEquivalence[covariates].
- **medium**: SharedFrailtyModel, ``method='parametric_bootstrap'`` on cif_cb, iif_cb, mcf_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: CoxLewis[frailty=gamma], CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian], Duane[frailty=lognormal], ProportionalIntensityNHPP[frailty=gamma], ProportionalIntensityNHPP[frailty=lognormal].
- **medium**: ParametricCompetingRisks, ``method='parametric_bootstrap'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), iif_cb, mean_cb, quantile_cb, rmtl: simulate from the fit and refit. Refused (not built). Cases: ParametricCompetingRisks, ParametricCompetingRisks[interval].
- **medium**: DegradationModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), induced_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline].
- **medium**: CompetingRisksFrailty, ``method='parametric_bootstrap'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), iif_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: CompetingRisksFrailty, CompetingRisksFrailty[entry].
- **medium**: DiscreteTimeCompetingRisksModel, ``method='parametric_bootstrap'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), iif_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: DiscreteTimeCompetingRisks, DiscreteTimeCompetingRisks[logit,constant].
- **medium**: ParametricCompetingRisksRegression, ``method='parametric_bootstrap'`` on cb(on='cif'), cb(on='sf'), cb(on='ff'), cb(on='Hf'), iif_cb, mean_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricCompetingRisksRegression, ParametricCompetingRisksRegression[interval].
- **medium**: DiscreteTimeMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb, param_cb, probability_of_reaching_cb: simulate from the fit and refit. Refused (not built). Cases: DiscreteTimeMultiState, DiscreteTimeMultiState[free], DiscreteTimeMultiState[logit,log,reset].
- **medium**: ParametricMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricMultiState, ParametricMultiState[interval], ParametricMultiState[reset], ParametricMultiState[truncated].
- **medium**: CopulaRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), kendall_tau_cb, param_cb, spearman_rho_cb: simulate from the fit and refit. Refused (not built). Cases: CopulaRegression, CopulaRegression[dependence].
- **medium**: DiscreteTimeRegressionModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), param_cb: simulate from the fit and refit. Refused (not built). Cases: DiscreteTimeRegression, DiscreteTimeRegression[logit,constant].
- **medium**: MixtureModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: MixtureModel.
- **medium**: PanelMultiStateRegression, ``method='parametric_bootstrap'`` on cb(on='occupancy'), param_cb, sojourn_cb: simulate from the fit and refit. Refused (not built). Cases: PanelMultiStateRegression, PanelMultiStateRegression[misclassification], PanelMultiStateRegression[misclassification_covariates].
- **medium**: ParametricMultiStateRegression, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricMultiStateRegression, ParametricMultiStateRegression[interval], ParametricMultiStateRegression[reset].
- **medium**: NestedFrailtyModel, ``method='parametric_bootstrap'`` on cif_cb, iif_cb, mcf_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: CrowAMSAA[frailty=gamma,nested], ProportionalIntensityNHPP[frailty=gamma,nested].
- **medium**: CauseSpecificFrailty, ``method='parametric_bootstrap'`` on cif_cb, correlation_cb, iif_cb, param_cb, total_cif_cb, total_iif_cb: simulate from the fit and refit. Refused (not built). Cases: CauseSpecificFrailty.
- **medium**: DestructiveDegradationModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), mean_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: DestructiveDegradation.
- **medium**: GammaProcessModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), mean_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: GammaProcess.
- **medium**: PanelMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), param_cb, sojourn_cb: simulate from the fit and refit. Refused (not built). Cases: PanelMultiState, PanelMultiState[misclassification].
- **medium**: RoystonParmarModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), mean_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: RoystonParmar.
- **medium**: WienerProcessModel, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), mean_cb, param_cb, quantile_cb: simulate from the fit and refit. Refused (not built). Cases: WienerProcess.
- **medium**: JointFrailtyModel, ``method='parametric_bootstrap'`` on cif_cb, iif_cb, mcf_cb, param_cb, sf_cb: simulate from the fit and refit. Refused (not built). Cases: JointFrailty.
- **medium**: ExcessHazard, ``method='parametric_bootstrap'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb: simulate from the fit and refit. Refused (not built). Cases: ExcessHazard.
- **medium**: ParametricPanelMultiState, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricPanelMultiState.
- **medium**: ParametricPanelMultiStateRegression, ``method='parametric_bootstrap'`` on cb(on='occupancy'), length_of_stay_cb, param_cb: simulate from the fit and refit. Refused (not built). Cases: ParametricPanelMultiStateRegression.
- **medium**: Parametric, ``method='exact'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='hf'), cb(on='df'), cs_cb, mean_cb, mrl_cb, param_cb, quantile_cb, rmst_cb: a pivot exists: the negative-binomial tail (Clopper-Pearson's). Refused (not built). Cases: Geometric, Gumbel, LogNormal, Normal, Weibull.
- **medium**: ParametricRecurrenceModel, ``method='exact'`` on cif_cb, expected_events_cb, next_failure_mean_cb, next_failure_qf_cb, next_failure_sf_cb, param_cb, time_to_intensity_cb, time_to_reliability_cb: a pivot exists: Crow's (1982) interval at the end of a test. Refused (not built). Cases: CrowAMSAA, HPP.
- **low**: CoxFrailtyModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a profile over the baseline as well. Refused (not built). Cases: CoxFrailty, CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable].
- **low**: CoxNPMLEModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cb(on='cif'): a profile over the baseline as well. Refused (by design: with left- or interval-censored rows that are not current-status data (case 2 or mixed censoring), or with truncation, no limit of the likelihood ratio at a poi; its chi-square limit is proved for the Kaplan-Meier estimate (one cause, no covariate, no truncation term: Thomas and Grunkemeier 1975), and no theorem for the ). Cases: CoxPH[interval], CoxPH[interval, causes], CoxPH[right-truncated].
- **low**: FineGrayModel, ``method='lr'`` on cb(on='cif'), cb(on='sf'), param_cb: a profile over the baseline as well. Refused (by design: its baseline is estimated without a likelihood to profile; the units that failed of another cause stay in the risk sets with estimated weights, so the partial likelihood is not one, and its ratio has no chi-squared law). Cases: FineGray, FineGray[cluster], FineGray[strata], FineGray[tl].
- **low**: NonParametric, ``method='lr'`` on mean_cb, rmst, cs_cb: an empirical likelihood (Thomas-Grunkemeier). Refused (by design: the empirical likelihood of a mean here is of the masses of a distribution of right-censored data, whose maximum is the Kaplan-Meier estimate (Zhou, Theorem 1),; the empirical likelihood of a mean here is of the masses of a distribution of right-censored data, whose maximum is the Kaplan-Meier estimate (Zhou, Theorem 1),). Cases: FlemingHarrington, NelsonAalen, Turnbull.
- **low**: BivariateNonParametric, ``method='lr'`` on cb(on='sf'), cb(on='ff'): an empirical likelihood (Thomas-Grunkemeier). Refused (by design: a likelihood-ratio bound needs a likelihood, which a non-parametric joint survival does not have (a copula, surpyval.multivariate.Clayton and the others, has on). Cases: Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai].
- **low**: CoxMixedEffectsModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a profile over the baseline as well. Refused (not built). Cases: CoxMixedEffects.
- **low**: ProportionalOddsModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), quantile_cb: a profile over the baseline as well. Refused (not built). Cases: ProportionalOdds.
- **low**: RecurrentCoxModel, ``method='lr'`` on param_cb: the partial likelihood profiled. Refused (by design: the events of one item are not independent, so the partial likelihood of them all is not one, and its ratio has no chi-squared law). Cases: AndersenGill, PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld.
- **low**: IntervalCoxPHModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'): a profile over the baseline as well. Refused (by design: with left- or interval-censored rows that are not current-status data (case 2 or mixed censoring), or with truncation, no limit of the likelihood ratio at a poi). Cases: IntervalCoxPH.
- **low**: MultiStateProportionalHazards, ``method='lr'`` on cb(on='occupancy'): a profile over the baseline as well. Refused (by design: its baseline hazards are estimated without a likelihood to profile). Cases: MultiStateProportionalHazards, MultiStateProportionalHazards[reset], MultiStateProportionalHazards[shared].
- **low**: BivariateTurnbullModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'): an empirical likelihood (Thomas-Grunkemeier). Refused (by design: the distribution of its likelihood ratio, and so the critical value, is not known for a joint survival). Cases: BivariateTurnbull.
- **low**: RecurrentCoxFrailtyModel, ``method='lr'`` on cif_cb: a profile over the baseline as well. Refused (not built). Cases: RecurrentCoxFrailty, RecurrentCoxFrailty[lognormal].
- **low**: CaseCohortModel, ``method='lr'`` on param_cb: the partial likelihood profiled. Refused (by design: the units at risk are a sample, so the likelihood it would profile is not the cohort's, and its ratio is not held to the chi-squared law here). Cases: CoxPH[case-cohort].
- **low**: CompetingRisksProportionalHazards, ``method='lr'`` on param_cb: the partial likelihood profiled. Refused (by design: the units that failed of another cause stay in the risk sets with estimated weights, so the partial likelihood is not one, and its ratio has no chi-squared law). Cases: CompetingRisksProportionalHazards[Fine-Gray].
- **low**: NestedCaseControlModel, ``method='lr'`` on param_cb: the partial likelihood profiled. Refused (by design: the units at risk are a sample, so the likelihood it would profile is not the cohort's, and its ratio is not held to the chi-squared law here). Cases: CoxPH[nested case-control].
- **low**: NonParametric, ``method='bca'`` on median_cb, quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: FlemingHarrington, KaplanMeier, NelsonAalen, Turnbull.
- **low**: CoxFrailtyModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: CoxFrailty, CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable].
- **low**: RankAFTModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: RankAFT, RankAFT[logrank].
- **low**: SemiParametricRegressionModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: CoxPH, CoxPH[strata].
- **low**: AdditiveHazardsModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: AdditiveHazards.
- **low**: BuckleyJamesModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: BuckleyJames.
- **low**: CoxAalenModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: CoxAalen.
- **low**: CoxMixedEffectsModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: CoxMixedEffects.
- **low**: ProportionalOddsModel, ``method='bca'`` on quantile_cb: the case bootstrap with a jackknife. Refused (by design: its acceleration is a jackknife, which is inconsistent for the quantile of a curve that moves in steps (Efron and Tibshirani 1993, section 11.6)). Cases: ProportionalOdds.

Refusals that leave something out
---------------------------------

A refusal names the argument (``method=``), says why the bound is not there and names what to use instead (principles 2 and 22; the check is the conformance suite's own, ``test_options._refusal_problem``).

- CompetingRisks.rmtl, ``method='bca'``: does not name the argument method= Cases: CompetingRisks[interval].
- CompetingRisks.rmtl, ``method='bootstrap'``: does not name the argument method= Cases: CompetingRisks[interval].
- CompetingRisks.rmtl, ``method='exact'``: does not name the argument method= Cases: CompetingRisks[interval].
- CompetingRisks.rmtl, ``method='lr'``: does not name the argument method= Cases: CompetingRisks[interval].
- CompetingRisks.rmtl, ``method='parametric_bootstrap'``: does not name the argument method= Cases: CompetingRisks[interval].
- CompetingRisks.rmtl, ``method='wald'``: does not name the argument method= Cases: CompetingRisks[interval].
- CopulaModel.cb, ``method='bca'``: does not name the argument method= Cases: VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.cb, ``method='bootstrap'``: does not name the argument method= Cases: VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.cb, ``method='exact'``: does not name the argument method= Cases: VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.cb, ``method='lr'``: does not name the argument method= Cases: VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.cb, ``method='wald'``: does not name the argument method= Cases: VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.kendall_tau_cb, ``method='bca'``: does not name the argument method= Cases: GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.kendall_tau_cb, ``method='bootstrap'``: does not name the argument method= Cases: GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.kendall_tau_cb, ``method='wald'``: does not name the argument method= Cases: GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.spearman_rho_cb, ``method='bca'``: does not name the argument method= Cases: GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.spearman_rho_cb, ``method='bootstrap'``: does not name the argument method= Cases: GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored].
- CopulaModel.spearman_rho_cb, ``method='wald'``: does not name the argument method= Cases: GaussianCopula[D=3], GaussianCopula[D=3,exchangeable], StudentTCopula[D=3], VineCopula[D=3], VineCopula[D=3,censored].
- NonParametric.band, ``method='bca'``: does not name the argument method= Cases: Turnbull.
- NonParametric.band, ``method='bootstrap'``: does not name the argument method= Cases: Turnbull.
- NonParametric.band, ``method='exact'``: does not name the argument method= Cases: Turnbull.
- NonParametric.band, ``method='lr'``: does not name the argument method= Cases: Turnbull.
- NonParametric.band, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Turnbull.
- NonParametric.band, ``method='wald'``: does not name the argument method= Cases: Turnbull.
- Parametric.cb, ``method='bca'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cb, ``method='bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cb, ``method='exact'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cb, ``method='lr'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cb, ``method='wald'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cs_cb, ``method='bca'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cs_cb, ``method='bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cs_cb, ``method='exact'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cs_cb, ``method='lr'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cs_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.cs_cb, ``method='wald'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mean_cb, ``method='bca'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mean_cb, ``method='bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mean_cb, ``method='exact'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mean_cb, ``method='lr'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mean_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mean_cb, ``method='wald'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mrl_cb, ``method='bca'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mrl_cb, ``method='bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mrl_cb, ``method='exact'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mrl_cb, ``method='lr'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mrl_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.mrl_cb, ``method='wald'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.param_cb, ``method='bca'``: does not name the argument method= Cases: ExactEventTime.
- Parametric.param_cb, ``method='bootstrap'``: does not name the argument method= Cases: ExactEventTime.
- Parametric.param_cb, ``method='exact'``: does not name the argument method= Cases: ExactEventTime.
- Parametric.param_cb, ``method='lr'``: does not name the argument method= Cases: ExactEventTime.
- Parametric.param_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: ExactEventTime.
- Parametric.param_cb, ``method='wald'``: does not name the argument method= Cases: ExactEventTime.
- Parametric.quantile_cb, ``method='bca'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.quantile_cb, ``method='bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.quantile_cb, ``method='exact'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.quantile_cb, ``method='lr'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.quantile_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.quantile_cb, ``method='wald'``: does not name the argument method= Cases: Bernoulli, Binomial, ExactEventTime, FixedEventProbability.
- Parametric.rmst_cb, ``method='bca'``: does not name the argument method= Cases: Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull), ExactEventTime (+4 more).
- Parametric.rmst_cb, ``method='bootstrap'``: does not name the argument method= Cases: Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull), ExactEventTime (+4 more).
- Parametric.rmst_cb, ``method='exact'``: does not name the argument method= Cases: Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull), ExactEventTime (+4 more).
- Parametric.rmst_cb, ``method='lr'``: does not name the argument method= Cases: Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull), ExactEventTime (+4 more).
- Parametric.rmst_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull), ExactEventTime (+4 more).
- Parametric.rmst_cb, ``method='wald'``: does not name the argument method= Cases: Bernoulli, BetaGeometric, Binomial, DiscreteWeibull, Discretize(Weibull), ExactEventTime (+4 more).
- ParametricRecurrenceModel.remaining_faults_cb, ``method='bca'``: does not name the argument method= Cases: CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP.
- ParametricRecurrenceModel.remaining_faults_cb, ``method='bootstrap'``: does not name the argument method= Cases: CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP.
- ParametricRecurrenceModel.remaining_faults_cb, ``method='exact'``: does not name the argument method= Cases: CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP.
- ParametricRecurrenceModel.remaining_faults_cb, ``method='lr'``: does not name the argument method= Cases: CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP.
- ParametricRecurrenceModel.remaining_faults_cb, ``method='parametric_bootstrap'``: does not name the argument method= Cases: CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP.
- ParametricRecurrenceModel.remaining_faults_cb, ``method='wald'``: does not name the argument method= Cases: CrowAMSAA, Duane, HPP, MusaOkumoto, SplineNHPP.

Offered, with no reference recorded
-----------------------------------

An offered kind with no entry in ``REFERENCE_TESTS`` that no coverage study declares: none is recorded for it yet. The table of references is filled in by hand as each is opened and confirmed, so this list is an upper bound on what lacks one. By model class, each function and kind with its number of cases.

- AalenAdditiveModel: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cumulative_coefficients_cb ``bootstrap`` (1).
- AdditiveHazardsModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``wald`` (1).
- BayesianCauseSpecific: cri ``credible`` (1); param_cri ``credible`` (1).
- BayesianCompetingRisks: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianCompetingRisksRegression: cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianCox: cri ``credible`` (1); function_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianDegradation: function_cri ``credible`` (1).
- BayesianFrailty: function_cri ``credible`` (1).
- BayesianJelinskiMoranda: function_cri ``credible`` (1).
- BayesianLittlewoodVerrall: function_cri ``credible`` (1).
- BayesianMixtureCure: cure_cri ``credible`` (1); function_cri ``credible`` (2).
- BayesianMultiState: length_of_stay_cri ``credible`` (1); occupancy_cri ``credible`` (1); param_cri ``credible`` (1).
- BayesianMultiStateRegression: length_of_stay_cri ``credible`` (1); occupancy_cri ``credible`` (1); param_cri ``credible`` (1).
- BayesianPanelMultiState: function_cri ``credible`` (1).
- BayesianPanelMultiStateRegression: function_cri ``credible`` (1).
- BayesianProportionalIntensity: function_cri ``credible`` (1).
- BayesianRecurrence: function_cri ``credible`` (2).
- BayesianRegression: cri ``credible`` (1); function_cri ``credible`` (5); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianRenewal: function_cri ``credible`` (4); next_failure_cri ``credible`` (4).
- BayesianRoystonParmar: cri ``credible`` (1); function_cri ``credible`` (1); param_cri ``credible`` (1); quantile_cri ``credible`` (1).
- BayesianZeroInflated: function_cri ``credible`` (1).
- BivariateNonParametric: cb(on='ff') ``bootstrap`` (3); cb(on='ff') ``wald`` (3); cb(on='sf') ``bootstrap`` (2); kendall_tau_cb ``bootstrap`` (3).
- BivariateTurnbullModel: cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bootstrap`` (1).
- BuckleyJamesModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bca`` (1); param_cb ``bootstrap`` (1).
- CaseCohortModel: cb(on='Hf') ``wald`` (1); cb(on='ff') ``wald`` (1); param_cb ``wald`` (1); quantile_cb ``wald`` (1).
- CauseSpecificAndersenGill: cif_cb ``bootstrap`` (1); total_cif_cb ``bootstrap`` (1).
- CauseSpecificFrailty: cif_cb ``bca`` (1); cif_cb ``bootstrap`` (1); cif_cb ``lr`` (1); correlation_cb ``bca`` (1); correlation_cb ``bootstrap`` (1); iif_cb ``bca`` (1); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); total_cif_cb ``bca`` (1); total_cif_cb ``bootstrap`` (1); total_cif_cb ``lr`` (1); total_iif_cb ``bca`` (1); total_iif_cb ``bootstrap`` (1); total_iif_cb ``lr`` (1); total_iif_cb ``wald`` (1).
- CauseSpecificMCF: mcf_cb ``bootstrap`` (1).
- CauseSpecificNHPP: cif_cb ``bca`` (2); cif_cb ``bootstrap`` (2); cif_cb ``exact`` (1); cif_cb ``lr`` (2); cif_cb ``parametric_bootstrap`` (2); cif_cb ``wald`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``exact`` (2); iif_cb ``lr`` (2); iif_cb ``parametric_bootstrap`` (2); iif_cb ``wald`` (2); mtbf_cb ``bca`` (2); mtbf_cb ``bootstrap`` (2); mtbf_cb ``exact`` (2); mtbf_cb ``lr`` (2); mtbf_cb ``parametric_bootstrap`` (2); mtbf_cb ``wald`` (2); total_cif_cb ``bca`` (2); total_cif_cb ``bootstrap`` (2); total_cif_cb ``lr`` (2); total_cif_cb ``parametric_bootstrap`` (2); total_cif_cb ``wald`` (1); total_iif_cb ``bca`` (2); total_iif_cb ``bootstrap`` (2); total_iif_cb ``lr`` (2); total_iif_cb ``parametric_bootstrap`` (2); total_iif_cb ``wald`` (1); total_mtbf_cb ``bca`` (2); total_mtbf_cb ``bootstrap`` (2); total_mtbf_cb ``lr`` (2); total_mtbf_cb ``parametric_bootstrap`` (2); total_mtbf_cb ``wald`` (2).
- CauseSpecificPanelCountMCF: mcf_cb ``bootstrap`` (1).
- CauseSpecificPanelCountRegression: cif_cb ``bootstrap`` (1).
- CauseSpecificProportionalIntensity: cif_cb ``bca`` (1); cif_cb ``bootstrap`` (1); cif_cb ``lr`` (1); cif_cb ``parametric_bootstrap`` (1); cif_cb ``wald`` (1); iif_cb ``bca`` (1); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``parametric_bootstrap`` (1); iif_cb ``wald`` (1); mtbf_cb ``bca`` (1); mtbf_cb ``bootstrap`` (1); mtbf_cb ``lr`` (1); mtbf_cb ``parametric_bootstrap`` (1); mtbf_cb ``wald`` (1); total_cif_cb ``bca`` (1); total_cif_cb ``bootstrap`` (1); total_cif_cb ``lr`` (1); total_cif_cb ``parametric_bootstrap`` (1); total_cif_cb ``wald`` (1); total_iif_cb ``bca`` (1); total_iif_cb ``bootstrap`` (1); total_iif_cb ``lr`` (1); total_iif_cb ``parametric_bootstrap`` (1); total_iif_cb ``wald`` (1); total_mtbf_cb ``bca`` (1); total_mtbf_cb ``bootstrap`` (1); total_mtbf_cb ``lr`` (1); total_mtbf_cb ``parametric_bootstrap`` (1); total_mtbf_cb ``wald`` (1).
- CompetingRisks: cb(on='Hf') ``bootstrap`` (3); cb(on='Hf') ``wald`` (3); cb(on='cif') ``bootstrap`` (3); cb(on='cif') ``wald`` (1); cb(on='ff') ``bootstrap`` (4); cb(on='ff') ``wald`` (3); cb(on='sf') ``bootstrap`` (4); cb(on='sf') ``wald`` (1); rmtl ``bootstrap`` (3); rmtl ``wald`` (2).
- CompetingRisksFrailty: cb(on='Hf') ``bca`` (2); cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (2); cb(on='cif') ``bca`` (2); cb(on='cif') ``bootstrap`` (2); cb(on='cif') ``lr`` (2); cb(on='cif') ``wald`` (2); cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (2); cb(on='sf') ``wald`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``lr`` (1); iif_cb ``wald`` (1); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); param_cb ``wald`` (2); quantile_cb ``bca`` (2); quantile_cb ``bootstrap`` (2); quantile_cb ``lr`` (1); quantile_cb ``wald`` (1).
- CompetingRisksProportionalHazards: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='cif') ``bca`` (1); cb(on='cif') ``bootstrap`` (1); cb(on='cif') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``wald`` (1); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); param_cb ``wald`` (2).
- CopulaModel: cb(on='ff') ``bca`` (17); cb(on='ff') ``bootstrap`` (17); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (15); cb(on='sf') ``bca`` (17); cb(on='sf') ``bootstrap`` (16); cb(on='sf') ``wald`` (2); kendall_tau_cb ``bca`` (14); kendall_tau_cb ``bootstrap`` (14); kendall_tau_cb ``lr`` (1); kendall_tau_cb ``wald`` (13); param_cb ``bca`` (18); param_cb ``bootstrap`` (17); param_cb ``wald`` (2); spearman_rho_cb ``bca`` (14); spearman_rho_cb ``bootstrap`` (14); spearman_rho_cb ``lr`` (1); spearman_rho_cb ``wald`` (13).
- CopulaRegressionModel: cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (2); kendall_tau_cb ``bca`` (2); kendall_tau_cb ``bootstrap`` (2); kendall_tau_cb ``lr`` (2); kendall_tau_cb ``wald`` (1); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); spearman_rho_cb ``bca`` (2); spearman_rho_cb ``bootstrap`` (2); spearman_rho_cb ``lr`` (2); spearman_rho_cb ``wald`` (1).
- CoxAalenModel: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bootstrap`` (1); cumulative_coefficients_cb ``bootstrap`` (1); param_cb ``bootstrap`` (1).
- CoxFrailtyModel: cb(on='Hf') ``bca`` (3); cb(on='Hf') ``bootstrap`` (3); cb(on='ff') ``bca`` (3); cb(on='ff') ``bootstrap`` (3); cb(on='sf') ``bca`` (3); cb(on='sf') ``bootstrap`` (2); kendall_tau_cb ``bca`` (3); kendall_tau_cb ``bootstrap`` (3); kendall_tau_cb ``lr`` (3); kendall_tau_cb ``wald`` (3); param_cb ``bca`` (3); param_cb ``bootstrap`` (3); param_cb ``lr`` (3); param_cb ``wald`` (1); quantile_cb ``bootstrap`` (2).
- CoxMixedEffectsModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bca`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1).
- CoxNPMLEModel: cb(on='Hf') ``bootstrap`` (3); cb(on='Hf') ``wald`` (1); cb(on='cif') ``bootstrap`` (1); cb(on='ff') ``bootstrap`` (3); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (1); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); param_cb ``wald`` (1).
- DegradationModel: cb(on='Hf') ``bca`` (3); cb(on='Hf') ``bootstrap`` (3); cb(on='Hf') ``wald`` (3); cb(on='ff') ``bca`` (3); cb(on='ff') ``bootstrap`` (3); cb(on='ff') ``wald`` (3); cb(on='sf') ``bca`` (3); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (2); induced_cb ``bca`` (1); induced_cb ``bootstrap`` (1); induced_cb ``lr`` (2); predict_rul ``default`` (2); quantile_cb ``bca`` (3); quantile_cb ``bootstrap`` (3); quantile_cb ``wald`` (2).
- DestructiveDegradationModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); mean_cb ``bca`` (1); mean_cb ``bootstrap`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); quantile_cb ``bca`` (1).
- DiscreteTimeCompetingRisksModel: cb(on='Hf') ``bca`` (2); cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (2); cb(on='cif') ``bca`` (2); cb(on='cif') ``bootstrap`` (2); cb(on='cif') ``lr`` (2); cb(on='cif') ``wald`` (2); cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='hf') ``bca`` (2); cb(on='hf') ``bootstrap`` (2); cb(on='hf') ``lr`` (2); cb(on='hf') ``wald`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (2); cb(on='sf') ``wald`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``wald`` (1); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); param_cb ``wald`` (2).
- DiscreteTimeMultiState: cb(on='occupancy') ``bca`` (3); cb(on='occupancy') ``bootstrap`` (2); cb(on='occupancy') ``lr`` (2); cb(on='occupancy') ``wald`` (2); length_of_stay_cb ``bca`` (3); length_of_stay_cb ``bootstrap`` (2); length_of_stay_cb ``lr`` (2); length_of_stay_cb ``wald`` (2); param_cb ``bca`` (3); param_cb ``bootstrap`` (3); param_cb ``lr`` (3); param_cb ``wald`` (3); probability_of_reaching_cb ``bca`` (3); probability_of_reaching_cb ``bootstrap`` (2); probability_of_reaching_cb ``lr`` (2); probability_of_reaching_cb ``wald`` (2).
- DiscreteTimeRegressionModel: cb(on='Hf') ``bca`` (2); cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (2); cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='hf') ``bca`` (2); cb(on='hf') ``bootstrap`` (2); cb(on='hf') ``lr`` (2); cb(on='hf') ``wald`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (2); cb(on='sf') ``wald`` (2); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); param_cb ``wald`` (2).
- DistributionalRegressionModel: cb(on='Hf') ``bca`` (23); cb(on='Hf') ``bootstrap`` (23); cb(on='Hf') ``lr`` (23); cb(on='Hf') ``wald`` (23); cb(on='df') ``bca`` (23); cb(on='df') ``bootstrap`` (23); cb(on='df') ``lr`` (23); cb(on='df') ``wald`` (23); cb(on='ff') ``bca`` (23); cb(on='ff') ``bootstrap`` (23); cb(on='ff') ``lr`` (23); cb(on='ff') ``wald`` (23); cb(on='hf') ``bca`` (23); cb(on='hf') ``bootstrap`` (23); cb(on='hf') ``lr`` (23); cb(on='hf') ``wald`` (23); cb(on='sf') ``bca`` (23); cb(on='sf') ``bootstrap`` (23); cb(on='sf') ``lr`` (23); cb(on='sf') ``wald`` (19); cs_cb ``bca`` (23); cs_cb ``bootstrap`` (23); cs_cb ``lr`` (23); cs_cb ``wald`` (23); cure_probability_cb ``bca`` (10); cure_probability_cb ``bootstrap`` (10); cure_probability_cb ``lr`` (10); cure_probability_cb ``wald`` (10); mean_cb ``bca`` (23); mean_cb ``bootstrap`` (23); mean_cb ``lr`` (23); mean_cb ``wald`` (23); param_cb ``bca`` (23); param_cb ``bootstrap`` (22); param_cb ``lr`` (22); param_cb ``wald`` (18); quantile_cb ``bca`` (23); quantile_cb ``bootstrap`` (23); quantile_cb ``lr`` (23); quantile_cb ``wald`` (23); rmst ``default`` (23); rmst_cb ``bca`` (23); rmst_cb ``bootstrap`` (23); rmst_cb ``lr`` (23); rmst_cb ``wald`` (23).
- EquivalenceModel: cb(on='Hf') ``bca`` (6); cb(on='Hf') ``bootstrap`` (6); cb(on='Hf') ``lr`` (6); cb(on='Hf') ``wald`` (6); cb(on='ff') ``bca`` (6); cb(on='ff') ``bootstrap`` (6); cb(on='ff') ``lr`` (6); cb(on='ff') ``wald`` (6); cb(on='sf') ``bca`` (6); cb(on='sf') ``bootstrap`` (6); cb(on='sf') ``lr`` (6); cb(on='sf') ``wald`` (6); cb_at_usage ``bca`` (6); cb_at_usage ``bootstrap`` (6); cb_at_usage ``lr`` (6); cb_at_usage ``wald`` (5); mean_cb_at_usage ``bca`` (6); mean_cb_at_usage ``bootstrap`` (5); mean_cb_at_usage ``lr`` (5); mean_cb_at_usage ``wald`` (5); param_cb ``bca`` (6); param_cb ``bootstrap`` (6); param_cb ``lr`` (5); param_cb ``wald`` (5); quantile_cb_at_usage ``bca`` (6); quantile_cb_at_usage ``bootstrap`` (6); quantile_cb_at_usage ``lr`` (6); quantile_cb_at_usage ``wald`` (5).
- ExcessHazard: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1).
- FineGrayModel: cb(on='cif') ``bootstrap`` (2); cb(on='sf') ``bootstrap`` (4); cb(on='sf') ``wald`` (4); param_cb ``bca`` (4); param_cb ``bootstrap`` (3); param_cb ``wald`` (3).
- FrailtyModel: cb(on='Hf') ``bca`` (9); cb(on='Hf') ``bootstrap`` (9); cb(on='Hf') ``lr`` (9); cb(on='Hf') ``wald`` (9); cb(on='df') ``bca`` (9); cb(on='df') ``bootstrap`` (9); cb(on='df') ``lr`` (9); cb(on='df') ``wald`` (9); cb(on='ff') ``bca`` (9); cb(on='ff') ``bootstrap`` (9); cb(on='ff') ``lr`` (9); cb(on='ff') ``wald`` (9); cb(on='hf') ``bca`` (9); cb(on='hf') ``bootstrap`` (9); cb(on='hf') ``lr`` (8); cb(on='hf') ``wald`` (8); cb(on='sf') ``bca`` (9); cb(on='sf') ``bootstrap`` (8); cb(on='sf') ``lr`` (8); cb(on='sf') ``wald`` (8); cs_cb ``bca`` (9); cs_cb ``bootstrap`` (9); cs_cb ``lr`` (8); cs_cb ``wald`` (8); kendall_tau_cb ``bca`` (9); kendall_tau_cb ``bootstrap`` (9); kendall_tau_cb ``lr`` (8); kendall_tau_cb ``wald`` (8); param_cb ``bca`` (9); param_cb ``bootstrap`` (9); param_cb ``lr`` (9); param_cb ``wald`` (7); quantile_cb ``bca`` (9); quantile_cb ``bootstrap`` (8); quantile_cb ``lr`` (8); quantile_cb ``wald`` (8).
- GammaProcessModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); mean_cb ``bca`` (1); mean_cb ``bootstrap`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); predict_rul ``default`` (1); quantile_cb ``bca`` (1).
- GhoshLinModel: mcf_cb ``bca`` (1); param_cb ``bca`` (1).
- IntervalCoxPHModel: cb(on='Hf') ``bootstrap`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bootstrap`` (1); param_cb ``bootstrap`` (1).
- JelinskiMorandaModel: current_rate_cb ``lr`` (1); current_rate_cb ``parametric_bootstrap`` (1); current_rate_cb ``wald`` (1); mtbf_cb ``lr`` (1); mtbf_cb ``parametric_bootstrap`` (1); mtbf_cb ``wald`` (1); next_failure_mean_cb ``lr`` (1); next_failure_mean_cb ``parametric_bootstrap`` (1); next_failure_mean_cb ``wald`` (1); next_failure_sf_cb ``lr`` (1); next_failure_sf_cb ``parametric_bootstrap`` (1); next_failure_sf_cb ``wald`` (1); param_cb ``lr`` (1); param_cb ``parametric_bootstrap`` (1); param_cb ``wald`` (1); remaining_faults_cb ``lr`` (1); remaining_faults_cb ``parametric_bootstrap`` (1); remaining_faults_cb ``wald`` (1).
- JointFrailtyModel: cif_cb ``bca`` (1); cif_cb ``bootstrap`` (1); cif_cb ``lr`` (1); cif_cb ``wald`` (1); iif_cb ``bca`` (1); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``wald`` (1); mcf_cb ``bca`` (1); mcf_cb ``bootstrap`` (1); mcf_cb ``lr`` (1); param_cb ``bootstrap`` (1); sf_cb ``bca`` (1); sf_cb ``bootstrap`` (1); sf_cb ``lr`` (1).
- JointModel: cb(on='ff') ``bca`` (5); cb(on='ff') ``bootstrap`` (11); cb(on='ff') ``lr`` (6); cb(on='ff') ``wald`` (13); cb(on='sf') ``bca`` (5); cb(on='sf') ``bootstrap`` (11); cb(on='sf') ``lr`` (4); cb(on='sf') ``wald`` (13); param_cb ``bca`` (4); param_cb ``bootstrap`` (11); param_cb ``wald`` (8); quantile_cb ``bca`` (5); quantile_cb ``bootstrap`` (11); quantile_cb ``wald`` (11).
- LandmarkCox: beta_cb ``bootstrap`` (1); beta_cb ``wald`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``wald`` (1).
- LittlewoodVerrallModel: current_rate_cb ``parametric_bootstrap`` (1); mtbf_cb ``parametric_bootstrap`` (1); next_failure_mean_cb ``lr`` (1); next_failure_mean_cb ``parametric_bootstrap`` (1); next_failure_mean_cb ``wald`` (1); next_failure_qf_cb ``parametric_bootstrap`` (1); param_cb ``lr`` (1); param_cb ``parametric_bootstrap`` (1); param_cb ``wald`` (1).
- MixtureModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='df') ``bca`` (1); cb(on='df') ``bootstrap`` (1); cb(on='df') ``lr`` (1); cb(on='df') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='hf') ``bca`` (1); cb(on='hf') ``bootstrap`` (1); cb(on='hf') ``lr`` (1); cb(on='hf') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); cs_cb ``bca`` (1); cs_cb ``bootstrap`` (1); mean_cb ``bca`` (1); mean_cb ``bootstrap`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1); quantile_cb ``bca`` (1); quantile_cb ``bootstrap`` (1); quantile_cb ``lr`` (1); quantile_cb ``wald`` (1).
- MultiState: cb(on='occupancy') ``bootstrap`` (1).
- MultiStateProportionalHazards: cb(on='occupancy') ``bootstrap`` (2).
- NestedCaseControlModel: cb(on='Hf') ``wald`` (1); cb(on='ff') ``wald`` (1); param_cb ``wald`` (1); quantile_cb ``wald`` (1).
- NestedFrailtyModel: cif_cb ``bca`` (2); cif_cb ``bootstrap`` (2); cif_cb ``lr`` (1); cif_cb ``wald`` (1); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``lr`` (2); iif_cb ``wald`` (2); mcf_cb ``bca`` (2); mcf_cb ``bootstrap`` (2); mcf_cb ``lr`` (2); mcf_cb ``wald`` (2); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); param_cb ``wald`` (1).
- NonParametric: band(on='Hf') ``bootstrap`` (3); band(on='Hf') ``hall-wellner`` (3); band(on='Hf') ``nair`` (3); band(on='ff') ``bootstrap`` (3); band(on='ff') ``hall-wellner`` (3); band(on='ff') ``nair`` (3); band(on='sf') ``bootstrap`` (2); band(on='sf') ``hall-wellner`` (2); band(on='sf') ``nair`` (2); cb(on='Hf') ``bootstrap`` (4); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (4); cb(on='ff') ``bootstrap`` (4); cb(on='ff') ``lr`` (3); cb(on='ff') ``wald`` (4); cb(on='sf') ``bootstrap`` (3); cb(on='sf') ``wald`` (1); cs_cb ``bootstrap`` (4); cs_cb ``lr`` (3); cs_cb ``wald`` (3); mean_cb ``bootstrap`` (4); mean_cb ``wald`` (3); median_cb ``bootstrap`` (4); median_cb ``lr`` (2); median_cb ``wald`` (3); quantile_cb ``bootstrap`` (3); quantile_cb ``lr`` (2); quantile_cb ``wald`` (3); rmst ``bootstrap`` (3); rmst ``wald`` (3).
- NonParametricCounting: mcf_cb ``bootstrap`` (1).
- PanelCountRegression: mcf_cb ``bootstrap`` (1).
- PanelMultiState: cb(on='occupancy') ``bca`` (2); cb(on='occupancy') ``bootstrap`` (2); cb(on='occupancy') ``lr`` (1); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); sojourn_cb ``bca`` (2); sojourn_cb ``bootstrap`` (2); sojourn_cb ``lr`` (1).
- PanelMultiStateRegression: cb(on='occupancy') ``bca`` (3); cb(on='occupancy') ``bootstrap`` (3); cb(on='occupancy') ``lr`` (3); cb(on='occupancy') ``wald`` (3); param_cb ``bca`` (1); param_cb ``bootstrap`` (3); param_cb ``lr`` (1); param_cb ``wald`` (3); sojourn_cb ``bca`` (3); sojourn_cb ``bootstrap`` (3); sojourn_cb ``lr`` (3); sojourn_cb ``wald`` (3).
- Parametric: cb(on='Hf') ``bca`` (46); cb(on='Hf') ``bootstrap`` (38); cb(on='Hf') ``exact`` (4); cb(on='Hf') ``lr`` (22); cb(on='Hf') ``pivotal`` (2); cb(on='Hf') ``wald`` (20); cb(on='df') ``bca`` (44); cb(on='df') ``bootstrap`` (36); cb(on='df') ``lr`` (22); cb(on='df') ``wald`` (20); cb(on='ff') ``bca`` (46); cb(on='ff') ``bootstrap`` (38); cb(on='ff') ``exact`` (4); cb(on='ff') ``lr`` (22); cb(on='ff') ``pivotal`` (2); cb(on='ff') ``wald`` (20); cb(on='hf') ``bca`` (44); cb(on='hf') ``bootstrap`` (36); cb(on='hf') ``lr`` (22); cb(on='hf') ``wald`` (20); cb(on='sf') ``bca`` (43); cb(on='sf') ``bootstrap`` (35); cb(on='sf') ``lr`` (20); cb(on='sf') ``pivotal`` (1); cb(on='sf') ``wald`` (20); cs_cb ``bca`` (48); cs_cb ``bootstrap`` (48); cs_cb ``lr`` (22); cs_cb ``wald`` (21); mean_cb ``bca`` (48); mean_cb ``bootstrap`` (48); mean_cb ``exact`` (1); mean_cb ``lr`` (22); mean_cb ``wald`` (20); mrl_cb ``bca`` (46); mrl_cb ``bootstrap`` (38); mrl_cb ``lr`` (31); mrl_cb ``wald`` (20); param_cb ``bca`` (45); param_cb ``bootstrap`` (37); param_cb ``jeffreys`` (1); param_cb ``lr`` (18); param_cb ``pivotal`` (1); param_cb ``wald`` (19); quantile_cb ``bca`` (43); quantile_cb ``bootstrap`` (35); quantile_cb ``lr`` (22); quantile_cb ``pivotal`` (1); quantile_cb ``wald`` (20); rmst ``default`` (39); rmst_cb ``bca`` (40); rmst_cb ``bootstrap`` (32); rmst_cb ``lr`` (27); rmst_cb ``wald`` (19).
- ParametricCompetingRisks: cb(on='Hf') ``bca`` (2); cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (2); cb(on='cif') ``bca`` (2); cb(on='cif') ``bootstrap`` (2); cb(on='cif') ``lr`` (2); cb(on='cif') ``wald`` (1); cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (1); iif_cb ``lr`` (1); iif_cb ``wald`` (1); mean_cb ``bca`` (2); mean_cb ``bootstrap`` (1); mean_cb ``lr`` (1); mean_cb ``wald`` (1); quantile_cb ``bca`` (2); quantile_cb ``bootstrap`` (1); quantile_cb ``lr`` (1); quantile_cb ``wald`` (1); rmtl ``bca`` (2); rmtl ``bootstrap`` (2); rmtl ``lr`` (2); rmtl ``wald`` (1).
- ParametricCompetingRisksRegression: cb(on='Hf') ``bca`` (2); cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``lr`` (2); cb(on='Hf') ``wald`` (2); cb(on='cif') ``bca`` (2); cb(on='cif') ``bootstrap`` (2); cb(on='cif') ``lr`` (2); cb(on='cif') ``wald`` (2); cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``lr`` (2); cb(on='ff') ``wald`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (2); cb(on='sf') ``lr`` (2); cb(on='sf') ``wald`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``lr`` (1); iif_cb ``wald`` (1); mean_cb ``bca`` (2); mean_cb ``bootstrap`` (2); mean_cb ``lr`` (2); mean_cb ``wald`` (1); quantile_cb ``bca`` (2); quantile_cb ``bootstrap`` (2); quantile_cb ``lr`` (1); quantile_cb ``wald`` (1).
- ParametricMultiState: cb(on='occupancy') ``bca`` (4); cb(on='occupancy') ``bootstrap`` (4); cb(on='occupancy') ``lr`` (2); cb(on='occupancy') ``wald`` (2); length_of_stay_cb ``bca`` (4); length_of_stay_cb ``bootstrap`` (4); length_of_stay_cb ``lr`` (2); length_of_stay_cb ``wald`` (3); param_cb ``bca`` (4); param_cb ``bootstrap`` (3); param_cb ``lr`` (3); param_cb ``wald`` (3).
- ParametricMultiStateRegression: cb(on='occupancy') ``bca`` (3); cb(on='occupancy') ``bootstrap`` (3); cb(on='occupancy') ``lr`` (1); cb(on='occupancy') ``wald`` (2); length_of_stay_cb ``bca`` (3); length_of_stay_cb ``bootstrap`` (3); length_of_stay_cb ``lr`` (1); length_of_stay_cb ``wald`` (3); param_cb ``bca`` (3); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); param_cb ``wald`` (2).
- ParametricPanelMultiState: cb(on='occupancy') ``bca`` (1); cb(on='occupancy') ``lr`` (1); cb(on='occupancy') ``wald`` (1); length_of_stay_cb ``bca`` (1); length_of_stay_cb ``lr`` (1); length_of_stay_cb ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1).
- ParametricPanelMultiStateRegression: cb(on='occupancy') ``bca`` (1); cb(on='occupancy') ``bootstrap`` (1); cb(on='occupancy') ``lr`` (1); cb(on='occupancy') ``wald`` (1); length_of_stay_cb ``bca`` (1); length_of_stay_cb ``bootstrap`` (1); length_of_stay_cb ``lr`` (1); length_of_stay_cb ``wald`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1).
- ParametricRecurrenceModel: cif_cb ``bca`` (12); cif_cb ``bootstrap`` (12); cif_cb ``exact`` (1); cif_cb ``lr`` (11); cif_cb ``parametric_bootstrap`` (12); cif_cb ``wald`` (7); expected_events_cb ``bca`` (12); expected_events_cb ``bootstrap`` (12); expected_events_cb ``lr`` (11); expected_events_cb ``parametric_bootstrap`` (12); expected_events_cb ``wald`` (12); iif_cb ``bca`` (12); iif_cb ``bootstrap`` (12); iif_cb ``exact`` (2); iif_cb ``lr`` (11); iif_cb ``parametric_bootstrap`` (12); iif_cb ``wald`` (7); mtbf_cb ``bca`` (12); mtbf_cb ``bootstrap`` (12); mtbf_cb ``exact`` (1); mtbf_cb ``lr`` (12); mtbf_cb ``parametric_bootstrap`` (12); mtbf_cb ``wald`` (12); next_failure_mean_cb ``bca`` (12); next_failure_mean_cb ``bootstrap`` (12); next_failure_mean_cb ``lr`` (11); next_failure_mean_cb ``parametric_bootstrap`` (12); next_failure_mean_cb ``wald`` (10); next_failure_qf_cb ``bca`` (12); next_failure_qf_cb ``bootstrap`` (12); next_failure_qf_cb ``lr`` (11); next_failure_qf_cb ``parametric_bootstrap`` (12); next_failure_qf_cb ``wald`` (11); next_failure_sf_cb ``bca`` (12); next_failure_sf_cb ``bootstrap`` (12); next_failure_sf_cb ``lr`` (11); next_failure_sf_cb ``parametric_bootstrap`` (12); next_failure_sf_cb ``wald`` (11); param_cb ``bca`` (12); param_cb ``bootstrap`` (11); param_cb ``lr`` (12); param_cb ``parametric_bootstrap`` (12); param_cb ``wald`` (6); release_time_cb ``bca`` (7); release_time_cb ``bootstrap`` (7); release_time_cb ``lr`` (7); release_time_cb ``parametric_bootstrap`` (7); release_time_cb ``wald`` (6); remaining_faults_cb ``bca`` (7); remaining_faults_cb ``bootstrap`` (7); remaining_faults_cb ``lr`` (7); remaining_faults_cb ``parametric_bootstrap`` (7); remaining_faults_cb ``wald`` (6); time_to_intensity_cb ``bca`` (10); time_to_intensity_cb ``bootstrap`` (10); time_to_intensity_cb ``lr`` (10); time_to_intensity_cb ``parametric_bootstrap`` (10); time_to_intensity_cb ``wald`` (9); time_to_reliability_cb ``bca`` (10); time_to_reliability_cb ``bootstrap`` (10); time_to_reliability_cb ``lr`` (10); time_to_reliability_cb ``parametric_bootstrap`` (10); time_to_reliability_cb ``wald`` (9).
- ParametricRegressionModel: cb(on='Hf') ``bca`` (44); cb(on='Hf') ``bootstrap`` (44); cb(on='Hf') ``lr`` (39); cb(on='Hf') ``wald`` (44); cb(on='df') ``bca`` (44); cb(on='df') ``bootstrap`` (44); cb(on='df') ``lr`` (38); cb(on='df') ``wald`` (32); cb(on='ff') ``bca`` (44); cb(on='ff') ``bootstrap`` (44); cb(on='ff') ``lr`` (39); cb(on='ff') ``wald`` (44); cb(on='hf') ``bca`` (44); cb(on='hf') ``bootstrap`` (44); cb(on='hf') ``lr`` (38); cb(on='hf') ``wald`` (32); cb(on='sf') ``bca`` (44); cb(on='sf') ``bootstrap`` (43); cb(on='sf') ``lr`` (36); cb(on='sf') ``wald`` (32); cs_cb ``bca`` (44); cs_cb ``bootstrap`` (44); cs_cb ``lr`` (39); cs_cb ``wald`` (32); mean_cb ``bca`` (44); mean_cb ``bootstrap`` (44); mean_cb ``lr`` (37); mean_cb ``wald`` (32); param_cb ``bca`` (44); param_cb ``bootstrap`` (44); param_cb ``lr`` (37); param_cb ``wald`` (32); quantile_cb ``bca`` (44); quantile_cb ``bootstrap`` (44); quantile_cb ``lr`` (38); quantile_cb ``wald`` (32); rmst ``default`` (44); rmst_cb ``bca`` (44); rmst_cb ``bootstrap`` (44); rmst_cb ``lr`` (38); rmst_cb ``wald`` (32).
- ProportionalIntensityModel: cif_cb ``bca`` (2); cif_cb ``bootstrap`` (2); cif_cb ``lr`` (1); cif_cb ``parametric_bootstrap`` (2); cif_cb ``wald`` (2); iif_cb ``bca`` (2); iif_cb ``bootstrap`` (2); iif_cb ``lr`` (1); iif_cb ``parametric_bootstrap`` (2); iif_cb ``wald`` (2); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (1); param_cb ``parametric_bootstrap`` (2); param_cb ``wald`` (2).
- ProportionalOddsModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='sf') ``bca`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); param_cb ``lr`` (1).
- QuantileRegressionModel: cb(on='Hf') ``bootstrap`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='sf') ``bootstrap`` (2); param_cb ``bootstrap`` (2); quantile_cb ``bootstrap`` (2).
- RankAFTModel: cb(on='Hf') ``bca`` (2); cb(on='Hf') ``bootstrap`` (2); cb(on='ff') ``bca`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='sf') ``bca`` (2); cb(on='sf') ``bootstrap`` (1); param_cb ``bootstrap`` (2); quantile_cb ``bootstrap`` (1).
- RecurrentCoxFrailtyModel: cif_cb ``bca`` (2); cif_cb ``bootstrap`` (2); cif_cb ``wald`` (2); param_cb ``bca`` (2); param_cb ``bootstrap`` (2); param_cb ``lr`` (2); param_cb ``wald`` (2).
- RecurrentCoxModel: cif_cb ``bootstrap`` (4); param_cb ``bca`` (4); param_cb ``bootstrap`` (3); param_cb ``wald`` (3).
- RelativeSurvival: cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``wald`` (1).
- RenewalModel: next_failure_qf_cb ``bca`` (5); next_failure_qf_cb ``bootstrap`` (5); next_failure_qf_cb ``lr`` (4); next_failure_qf_cb ``parametric_bootstrap`` (5); next_failure_qf_cb ``wald`` (1); next_failure_sf_cb ``bca`` (5); next_failure_sf_cb ``bootstrap`` (5); next_failure_sf_cb ``lr`` (4); next_failure_sf_cb ``parametric_bootstrap`` (5); next_failure_sf_cb ``wald`` (1); param_cb ``bca`` (5); param_cb ``bootstrap`` (5); param_cb ``lr`` (5); param_cb ``parametric_bootstrap`` (5); param_cb ``wald`` (5).
- RenewalRegressionModel: next_failure_qf_cb ``bca`` (5); next_failure_qf_cb ``bootstrap`` (5); next_failure_qf_cb ``lr`` (5); next_failure_qf_cb ``parametric_bootstrap`` (5); next_failure_qf_cb ``wald`` (1); next_failure_sf_cb ``bca`` (5); next_failure_sf_cb ``bootstrap`` (5); next_failure_sf_cb ``lr`` (5); next_failure_sf_cb ``parametric_bootstrap`` (5); next_failure_sf_cb ``wald`` (1); param_cb ``bca`` (5); param_cb ``bootstrap`` (5); param_cb ``lr`` (5); param_cb ``parametric_bootstrap`` (5); param_cb ``wald`` (5).
- RoystonParmarModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); cb(on='sf') ``lr`` (1); cb(on='sf') ``wald`` (1); mean_cb ``bca`` (1); param_cb ``bca`` (1); quantile_cb ``bca`` (1).
- SemiParametricRegressionModel: cb(on='Hf') ``bootstrap`` (2); cb(on='Hf') ``wald`` (2); cb(on='ff') ``bootstrap`` (2); cb(on='ff') ``wald`` (2); cb(on='sf') ``bootstrap`` (2); param_cb ``bca`` (2); param_cb ``bootstrap`` (1); param_cb ``lr`` (1); param_cb ``wald`` (1); quantile_cb ``bootstrap`` (1); quantile_cb ``wald`` (1).
- ServiceAgeingModel: ageing_rate_cb ``bca`` (6); ageing_rate_cb ``bootstrap`` (6); ageing_rate_cb ``lr`` (5); ageing_rate_cb ``wald`` (5); cb(on='Hf') ``bca`` (6); cb(on='Hf') ``bootstrap`` (6); cb(on='Hf') ``lr`` (6); cb(on='Hf') ``wald`` (6); cb(on='ff') ``bca`` (6); cb(on='ff') ``bootstrap`` (6); cb(on='ff') ``lr`` (6); cb(on='ff') ``wald`` (6); cb(on='sf') ``bca`` (6); cb(on='sf') ``bootstrap`` (6); cb(on='sf') ``lr`` (6); cb(on='sf') ``wald`` (6); cb_at_interval ``bca`` (6); cb_at_interval ``bootstrap`` (6); cb_at_interval ``lr`` (5); cb_at_interval ``wald`` (5); interval_effect_cb ``bca`` (6); interval_effect_cb ``bootstrap`` (6); interval_effect_cb ``lr`` (5); interval_effect_cb ``wald`` (5); mean_cb_at_interval ``bca`` (6); mean_cb_at_interval ``bootstrap`` (6); mean_cb_at_interval ``lr`` (5); mean_cb_at_interval ``wald`` (5); param_cb ``bca`` (6); param_cb ``bootstrap`` (6); param_cb ``lr`` (5); param_cb ``wald`` (5); quantile_cb_at_interval ``bca`` (6); quantile_cb_at_interval ``bootstrap`` (6); quantile_cb_at_interval ``lr`` (5); quantile_cb_at_interval ``wald`` (5).
- SharedFrailtyModel: cif_cb ``bca`` (6); cif_cb ``bootstrap`` (6); cif_cb ``lr`` (6); cif_cb ``wald`` (5); iif_cb ``bca`` (6); iif_cb ``bootstrap`` (6); iif_cb ``lr`` (6); iif_cb ``wald`` (6); mcf_cb ``bca`` (6); mcf_cb ``bootstrap`` (6); mcf_cb ``lr`` (6); mcf_cb ``wald`` (6); param_cb ``bca`` (6); param_cb ``bootstrap`` (6); param_cb ``lr`` (5); param_cb ``wald`` (4).
- TerminalMCF: mcf_cb ``bootstrap`` (1); mcf_cb ``wald`` (1).
- WienerProcessModel: cb(on='Hf') ``bca`` (1); cb(on='Hf') ``bootstrap`` (1); cb(on='Hf') ``lr`` (1); cb(on='Hf') ``wald`` (1); cb(on='ff') ``bca`` (1); cb(on='ff') ``bootstrap`` (1); cb(on='ff') ``lr`` (1); cb(on='ff') ``wald`` (1); cb(on='sf') ``bca`` (1); cb(on='sf') ``bootstrap`` (1); mean_cb ``bca`` (1); mean_cb ``bootstrap`` (1); param_cb ``bca`` (1); param_cb ``bootstrap`` (1); predict_rul ``default`` (1); quantile_cb ``bca`` (1).

Unexplained cells
-----------------

A call that raised something other than a ``ValueError``, returned no finite number, returned the default method's bounds for another kind (``method=`` ignored, checked at two other levels and at every time of the query), or returned a bound for a value that is no kind of bound. The call is on the case's own fit, at the point given above; a bootstrap's NaN at 5 replicates may be the small count (fewer than two usable refits). Grouped by what happened.

None.

Undefined on this fit: documented
---------------------------------

A call whose every number is nan, with a warning that says why and names a bound that works on the same fit, where the package documents that nan: the warning has the words of the script's ``DOCUMENTED_NAN`` entry for the case or class, function and kind, which cites the document. Counted with the refusals by design in the totals and the survey's view. A parameter of a ``param_cb`` whose other parameters have a bound merges as a refused parameter does: the cell is offered, and the parameter is listed here. By document, each call with its warning.

**CopulaModel.cb's docstring (a delta-method variance that is not positive gives nan, with a warning)** (2)

- AMHCopula: ``model.cb(x, method='wald', on='sf')``: RuntimeWarning: The Wald confidence bound on sf at x = [[2.0, 1.0], [5.0, 2.0], [8.0, 3.0], [10.0, 5.0], [14.0, 7.0], [3.0, 6.0]] is undefined: its delta-method variance is negative or not finite, so ...
- AMHCopula: ``model.cb(x, method='wald', on='ff')``: RuntimeWarning: The Wald confidence bound on ff at x = [[2.0, 1.0], [5.0, 2.0], [8.0, 3.0], [10.0, 5.0], [14.0, 7.0], [3.0, 6.0]] is undefined: its delta-method variance is negative or not finite, so ...

**CopulaModel.param_cb's warning (a Student-t's nu that ran off to its limit, the Gaussian copula, has no Wald interval)** (2)

- StudentTCopula: ``model.param_cb('nu', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'nu' is undefined: it ran off to its limit, where the t copula is the Gaussian copula and the likelihood no longer depends on it. nan is ...
- StudentTCopula[D=3]: ``model.param_cb('nu', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'nu' is undefined: it ran off to its limit, where the t copula is the Gaussian copula and the likelihood no longer depends on it. nan is ...

**DiscreteTimeMultiState.cb's docstring (with a free baseline, a probability that relies on a count on which no unit was at risk of a move has no bound of any kind: nan, with a warning)** (3)

- DiscreteTimeMultiState[free]: ``model.cb(x, method='lr', on='occupancy')``: UserWarning: 2 of the 2 predictions (from count 2) give a chance of up to 0.056 to a state on a count where no unit was at risk of leaving it, of which a free baseline says nothing: no move is made ...
- DiscreteTimeMultiState[free]: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``: UserWarning: 2 of the 2 predictions (from count 2) give a chance of up to 0.056 to a state on a count where no unit was at risk of leaving it, of which a free baseline says nothing: no move is made ...
- DiscreteTimeMultiState[free]: ``model.probability_of_reaching_cb(x, method='lr', on='probability_of_reaching')``: UserWarning: 2 of the 2 predictions (from count 2) give a chance of up to 0.056 to a state on a count where no unit was at risk of leaving it, of which a free baseline says nothing: no move is made ...

**ParametricRecurrenceModel.next_failure_mean_cb's docstring (where the mean is infinite at the estimate but finite elsewhere, the Wald bounds are nan: use method='lr')** (1)

- CoxLewis: ``model.next_failure_mean_cb(method='wald')``: RuntimeWarning: The mean time to the next failure is infinite at the estimate for 3 of the 3 units, but finite at other parameters, so the delta method has no value to work from: their Wald bounds ...

**docs/Multivariate Modelling with SurPyval.rst (a parameter on a bound of its space, an AMH theta of 1, has no Wald interval)** (3)

- AMHCopula: ``model.kendall_tau_cb(*args, method='wald')``: RuntimeWarning: The Wald confidence bound on the parameter 'theta' is undefined: the estimate 1 is on the edge of its support (-1, 1), where the likelihood is not regular. nan is returned; use the ...
- AMHCopula: ``model.param_cb('theta', method='wald')``: RuntimeWarning: The Wald confidence bound on the parameter 'theta' is undefined: the estimate 1 is on the edge of its support (-1, 1), where the likelihood is not regular. nan is returned; use the ...
- AMHCopula: ``model.spearman_rho_cb(*args, method='wald')``: RuntimeWarning: The Wald confidence bound on the parameter 'theta' is undefined: the estimate 1 is on the edge of its support (-1, 1), where the likelihood is not regular. nan is returned; use the ...

**docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)** (20)

- Gamma[offset]: ``model.cb(x, method='lr', on='sf')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.cb(x, method='lr', on='ff')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.cb(x, method='lr', on='Hf')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.cb(x, method='lr', on='hf')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.cb(x, method='lr', on='df')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.cs_cb(*args, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.mean_cb(*args, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.mrl_cb(x, method='lr', on='mrl')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.quantile_cb(x, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Gamma[offset]: ``model.rmst_cb(*args, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.cb(x, method='lr', on='sf')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.cb(x, method='lr', on='ff')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.cb(x, method='lr', on='Hf')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.cb(x, method='lr', on='hf')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.cb(x, method='lr', on='df')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.cs_cb(*args, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.mean_cb(*args, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.mrl_cb(x, method='lr', on='mrl')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.quantile_cb(x, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...
- Weibull[offset]: ``model.rmst_cb(*args, method='lr')``: RuntimeWarning: The likelihood-ratio region of this offset model at this level reaches the first failure with its offset, where the likelihood is unbounded (the density at the offset is not finite ...

**docs/Recurrent Event Modelling with SurPyval.rst (a restoration parameter on the edge of its range has no standard error)** (8)

- ARA: ``model.param_cb('rho', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'rho' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- ARI: ``model.param_cb('rho', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'rho' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- GeneralizedRenewal: ``model.param_cb('q', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'q' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- GeneralizedRenewal[kijima ii]: ``model.param_cb('q', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'q' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- ProportionalIntensityARA: ``model.param_cb('rho', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'rho' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- ProportionalIntensityARI: ``model.param_cb('rho', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'rho' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- ProportionalIntensityRenewal: ``model.param_cb('q', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'q' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...
- ProportionalIntensityRenewal[kijima ii]: ``model.param_cb('q', method='wald')`` (the cell: offered, for its other parts): RuntimeWarning: The Wald confidence bound on the parameter 'q' is undefined: its variance from the inverse observed information is nan, so the information matrix is not positive definite (the ...

**docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')** (16)

- ARA: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- ARA: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- ARI: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- ARI: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- GeneralizedRenewal: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- GeneralizedRenewal: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- GeneralizedRenewal[kijima ii]: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- GeneralizedRenewal[kijima ii]: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- ProportionalIntensityARA: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- ProportionalIntensityARA: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- ProportionalIntensityARI: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- ProportionalIntensityARI: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- ProportionalIntensityRenewal: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- ProportionalIntensityRenewal: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...
- ProportionalIntensityRenewal[kijima ii]: ``model.next_failure_qf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at p = 0.5, unit 1 at p = 0.5, unit 2 at p = 0.5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not ...
- ProportionalIntensityRenewal[kijima ii]: ``model.next_failure_sf_cb(*args, method='wald')``: UserWarning: The Wald bound of 3 of 3 values (unit 0 at 5, unit 1 at 5, unit 2 at 5) is undefined, and nan: the variance of the estimate, from the inverse of the information, is not positive there ...

Still running at the limit
--------------------------

- Beta4[interior]: ``model.mrl_cb(x, method='lr', on='mrl')``: did not finish in 300 s
- Beta4[interior]: ``model.rmst_cb(*args, method='lr')``: did not finish in 300 s
- GeneralizedF: ``model.param_cb('mu', method='bootstrap', n_boot=200, random_state=0)``: did not finish in 60 s
- GeneralizedF: ``model.param_cb('mu', method='bca', n_boot=200, random_state=0)``: did not finish in 60 s
- GeneralizedF: ``model.rmst_cb(*args, method='lr')``: did not finish in 300 s
- GeneralizedGamma: ``model.mrl_cb(x, method='lr', on='mrl')``: did not finish in 300 s
- GeneralizedGamma: ``model.rmst_cb(*args, method='lr')``: did not finish in 300 s
- JointFrailty: ``model.param_cb('terminal: coef_0')``: not called for 'terminal: coef_0': an earlier parameter's call ran out of time; alone: 45 s
- PanelMultiStateRegression[misclassification]: ``model.param_cb('healthy -> dead: intensity')``: not called for 'healthy -> dead: intensity', 'ill -> healthy: intensity', 'ill -> dead: intensity', 'healthy -> ill: z0', 'healthy -> dead: z0', 'ill -> healthy: z0', 'ill -> dead: z0', 'healthy recorded as ill: probability', 'ill: initial probability': an earlier parameter's call ran out of time; alone: 94 s
- PanelMultiStateRegression[misclassification_covariates]: ``model.param_cb('ill -> dead: intensity')``: not called for 'ill -> dead: intensity', 'healthy -> ill: z0', 'healthy -> dead: z0', 'ill -> healthy: z0', 'ill -> dead: z0', 'healthy recorded as ill: probability', 'healthy recorded as ill: z0', 'ill: initial probability', 'ill: initial: z0': an earlier parameter's call ran out of time; alone: 62 s
- PanelMultiStateRegression[misclassification_covariates]: ``model.param_cb('healthy -> dead: intensity')``: not called for 'healthy -> dead: intensity', 'ill -> healthy: intensity', 'ill -> dead: intensity', 'healthy -> ill: z0', 'healthy -> dead: z0', 'ill -> healthy: z0', 'ill -> dead: z0', 'healthy recorded as ill: probability', 'healthy recorded as ill: z0', 'ill: initial probability', 'ill: initial: z0': an earlier parameter's call ran out of time; alone: 194 s
- ParametricMultiState: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``: still running after 60 s
- ParametricMultiState: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``: still running after 60 s
- ParametricMultiStateRegression: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``: still running after 60 s
- ParametricMultiStateRegression: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``: still running after 60 s
- ParametricMultiStateRegression[interval]: ``model.param_cb('ill -> healthy: z0')``: not called for 'ill -> healthy: z0', 'ill -> dead: failure_rate', 'ill -> dead: z0': an earlier parameter's call ran out of time
- ParametricMultiStateRegression[reset]: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``: still running after 60 s
- ParametricMultiStateRegression[reset]: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``: still running after 60 s
- ParametricMultiState[reset]: ``model.cb(x, bound_type='log-log', method='lr', on='occupancy')``: still running after 60 s
- ParametricMultiState[reset]: ``model.length_of_stay_cb(x, method='lr', on='length_of_stay')``: still running after 60 s
- ParametricPanelMultiStateRegression: ``model.param_cb('healthy -> ill: z0')``: not called for 'healthy -> ill: z0', 'healthy -> dead: failure_rate', 'healthy -> dead: z0', 'ill -> healthy: failure_rate', 'ill -> healthy: z0', 'ill -> dead: failure_rate', 'ill -> dead: z0': an earlier parameter's call ran out of time
- RoystonParmarPH: ``model.mean_cb(*args, method='lr')``: did not finish in 300 s
- RoystonParmarPO: ``model.mean_cb(*args, method='lr')``: did not finish in 300 s
- WeibullJointAFT: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointAFT: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect': an earlier parameter's call ran out of time
- WeibullJointAFT: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointAFT[causes]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'a: alpha', 'a: beta', 'a: coef_0', 'a: marker_effect', 'b: alpha', 'b: beta', 'b: coef_0', 'b: marker_effect': an earlier parameter's call ran out of time; alone: 151 s
- WeibullJointAFT[causes]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'a: alpha', 'a: beta', 'a: coef_0', 'a: marker_effect', 'b: alpha', 'b: beta', 'b: coef_0', 'b: marker_effect': an earlier parameter's call ran out of time; alone: 91 s
- WeibullJointAFT[causes]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: did not finish in 300 s
- WeibullJointPH: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[causes]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[causes]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[causes]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[causes]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[causes]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'a: alpha', 'a: beta', 'a: coef_0', 'a: marker_effect', 'b: alpha', 'b: beta', 'b: coef_0', 'b: marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[causes]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'a: alpha', 'a: beta', 'a: coef_0', 'a: marker_effect', 'b: alpha', 'b: beta', 'b: coef_0', 'b: marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[causes]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[causes]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[cumulative]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[cumulative]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[cumulative]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[cumulative]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[cumulative]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'cumulative_effect': an earlier parameter's call ran out of time
- WeibullJointPH[cumulative]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'cumulative_effect': an earlier parameter's call ran out of time
- WeibullJointPH[cumulative]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[cumulative]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[diagonal]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[diagonal]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[lag]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[lag]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[lag]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[markers]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[markers]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[markers]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[markers]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[markers]: ``model.param_cb('vibration.a_coef_0')``: not called for 'vibration.a_coef_0', 'vibration.b', 'vibration.b_coef_0', 'temperature.a', 'temperature.a_coef_0', 'temperature.b', 'temperature.b_coef_0', 'sd_vibration.a', 'sd_temperature.a', 'corr_vibration.a_temperature.a', 'vibration.sd_noise', 'temperature.sd_noise', 'alpha', 'beta', 'coef_0', 'vibration.marker_effect', 'temperature.marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[markers]: ``model.param_cb('vibration.a_coef_0')``: not called for 'vibration.a_coef_0', 'vibration.b', 'vibration.b_coef_0', 'temperature.a', 'temperature.a_coef_0', 'temperature.b', 'temperature.b_coef_0', 'sd_vibration.a', 'sd_temperature.a', 'corr_vibration.a_temperature.a', 'vibration.sd_noise', 'temperature.sd_noise', 'alpha', 'beta', 'coef_0', 'vibration.marker_effect', 'temperature.marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[markers]: ``model.quantile_cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr')``: still running after 60 s
- WeibullJointPH[markers]: ``model.quantile_cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[markers+causes]: ``model.cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[markers+causes]: ``model.param_cb('vibration.a_coef_0')``: not called for 'vibration.a_coef_0', 'vibration.b', 'vibration.b_coef_0', 'temperature.a', 'temperature.a_coef_0', 'temperature.b', 'temperature.b_coef_0', 'sd_vibration.a', 'sd_temperature.a', 'corr_vibration.a_temperature.a', 'vibration.sd_noise', 'temperature.sd_noise', 'a: alpha', 'a: beta', 'a: coef_0', 'a: vibration.marker_effect', 'a: temperature.marker_effect', 'b: alpha', 'b: beta', 'b: coef_0', 'b: vibration.marker_effect', 'b: temperature.marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[markers+causes]: ``model.param_cb('vibration.a_coef_0')``: not called for 'vibration.a_coef_0', 'vibration.b', 'vibration.b_coef_0', 'temperature.a', 'temperature.a_coef_0', 'temperature.b', 'temperature.b_coef_0', 'sd_vibration.a', 'sd_temperature.a', 'corr_vibration.a_temperature.a', 'vibration.sd_noise', 'temperature.sd_noise', 'a: alpha', 'a: beta', 'a: coef_0', 'a: vibration.marker_effect', 'a: temperature.marker_effect', 'b: alpha', 'b: beta', 'b: coef_0', 'b: vibration.marker_effect', 'b: temperature.marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[markers+causes]: ``model.quantile_cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='lr')``: still running after 60 s
- WeibullJointPH[markers+causes]: ``model.quantile_cb(x, given=400.0, markers={'temperature': {'0.0': 61.0, '180.0': 63.0, '360.0': 64.5}, 'vibration': {'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[slope]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'slope_effect': an earlier parameter's call ran out of time
- WeibullJointPH[slope]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'slope_effect': an earlier parameter's call ran out of time
- WeibullJointPH[slope]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[slope]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[spline]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[spline]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[spline]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[spline]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[spline]: ``model.param_cb('level_coef_0')``: not called for 'level_coef_0', 'rate', 'rate_coef_0', 's1', 's1_coef_0', 'sd_level', 'sd_rate', 'corr_level_rate', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[spline]: ``model.param_cb('level_coef_0')``: not called for 'level_coef_0', 'rate', 'rate_coef_0', 's1', 's1_coef_0', 'sd_level', 'sd_rate', 'corr_level_rate', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect': an earlier parameter's call ran out of time
- WeibullJointPH[spline]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[spline]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect', 'slope_effect': an earlier parameter's call ran out of time
- WeibullJointPH[value+slope]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect', 'slope_effect': an earlier parameter's call ran out of time
- WeibullJointPH[value+slope]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'marker_effect', 'slope_effect': an earlier parameter's call ran out of time
- WeibullJointPH[value+slope]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[value+slope]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='sf')``: still running after 60 s
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='sf', random_state=0)``: still running after 60 s
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr', on='ff')``: still running after 60 s
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[weight]: ``model.cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, on='ff', random_state=0)``: still running after 60 s
- WeibullJointPH[weight]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'cumulative_effect': an earlier parameter's call ran out of time
- WeibullJointPH[weight]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'cumulative_effect': an earlier parameter's call ran out of time
- WeibullJointPH[weight]: ``model.param_cb('a_coef_0')``: not called for 'a_coef_0', 'b', 'b_coef_0', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise', 'alpha', 'beta', 'coef_0', 'cumulative_effect': an earlier parameter's call ran out of time
- WeibullJointPH[weight]: ``model.quantile_cb(x)``: still running after 60 s
- WeibullJointPH[weight]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='lr')``: still running after 60 s
- WeibullJointPH[weight]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bootstrap', n_boot=5, random_state=0)``: still running after 60 s
- WeibullJointPH[weight]: ``model.quantile_cb(x, given=400.0, markers={'0.0': 3.1, '120.0': 3.4, '240.0': 3.6, '360.0': 3.9}, method='bca', n_boot=5, random_state=0)``: still running after 60 s

Disagreements with the registry
-------------------------------

Where ``registry_bound_methods.py`` and the cases' swept bounds declare a kind offered and the call did not offer it, or the call offered a kind they do not declare. A kind declared offered that was still running at the limit is listed above, not here.

- AMHCopula: cb(on='sf') ``method='wald'``: declared offered, undefined on this fit: documented (CopulaModel.cb's docstring (a delta-method variance that is not positive gives nan, with a warning)).
- AMHCopula: cb(on='ff') ``method='wald'``: declared offered, undefined on this fit: documented (CopulaModel.cb's docstring (a delta-method variance that is not positive gives nan, with a warning)).
- AMHCopula: kendall_tau_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Multivariate Modelling with SurPyval.rst (a parameter on a bound of its space, an AMH theta of 1, has no Wald interval)).
- AMHCopula: param_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Multivariate Modelling with SurPyval.rst (a parameter on a bound of its space, an AMH theta of 1, has no Wald interval)).
- AMHCopula: spearman_rho_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Multivariate Modelling with SurPyval.rst (a parameter on a bound of its space, an AMH theta of 1, has no Wald interval)).
- ARA: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ARA: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ARI: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ARI: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- CoxPH[right-truncated]: param_cb ``method='wald'``: declared offered, n/a (an aliased coefficient).
- CoxPH[right-truncated]: param_cb ``method='lr'``: declared offered, n/a (an aliased coefficient).
- CoxPH[right-truncated]: param_cb ``method='bootstrap'``: declared offered, n/a (an aliased coefficient).
- DiscreteTimeMultiState[free]: cb(on='occupancy') ``method='lr'``: declared offered, undefined on this fit: documented (DiscreteTimeMultiState.cb's docstring (with a free baseline, a probability that relies on a count on which no unit was at risk of a move has no bound of any kind: nan, with a warning)).
- DiscreteTimeMultiState[free]: length_of_stay_cb ``method='lr'``: declared offered, undefined on this fit: documented (DiscreteTimeMultiState.cb's docstring (with a free baseline, a probability that relies on a count on which no unit was at risk of a move has no bound of any kind: nan, with a warning)).
- DiscreteTimeMultiState[free]: probability_of_reaching_cb ``method='lr'``: declared offered, undefined on this fit: documented (DiscreteTimeMultiState.cb's docstring (with a free baseline, a probability that relies on a count on which no unit was at risk of a move has no bound of any kind: nan, with a warning)).
- Gamma[offset]: cb(on='sf') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: cb(on='ff') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: cb(on='Hf') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: cb(on='hf') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: cb(on='df') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: cs_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: mean_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: mrl_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: quantile_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Gamma[offset]: rmst_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- GeneralizedRenewal: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- GeneralizedRenewal: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- GeneralizedRenewal[kijima ii]: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- GeneralizedRenewal[kijima ii]: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityARA: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityARA: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityARI: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityARI: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityRenewal: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityRenewal: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityRenewal[kijima ii]: next_failure_qf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- ProportionalIntensityRenewal[kijima ii]: next_failure_sf_cb ``method='wald'``: declared offered, undefined on this fit: documented (docs/Recurrent Event Modelling with SurPyval.rst (where the restoration parameter is on the edge of its range the Wald bound is nan, with a warning: use method='lr')).
- Weibull[offset]: cb(on='sf') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: cb(on='ff') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: cb(on='Hf') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: cb(on='hf') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: cb(on='df') ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: cs_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: mean_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: mrl_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: quantile_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).
- Weibull[offset]: rmst_cb ``method='lr'``: declared offered, undefined on this fit: documented (docs/Parametric SurPyval Modelling.rst (an offset model's region that reaches the offset at the first failure: the bounds on functions of the model are nan, with a warning)).

Refusals whose alternative does not work here
---------------------------------------------

The first alternative a refusal names (another ``method=``, or another bound method), looked up among this fit's own calls: these gave no finite bound on the same fit.

- AMHCopula: cb(on='sf') ``method='lr'`` names ``method='wald'``
- AMHCopula: cb(on='sf') ``method='exact'`` names ``method='wald'``
- AMHCopula: cb(on='sf') ``method='parametric_bootstrap'`` names ``method='wald'``
- AMHCopula: kendall_tau_cb ``method='lr'`` names ``method='wald'``
- AMHCopula: kendall_tau_cb ``method='exact'`` names ``method='wald'``
- AMHCopula: kendall_tau_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- AMHCopula: param_cb ``method='lr'`` names ``method='wald'``
- AMHCopula: param_cb ``method='exact'`` names ``method='wald'``
- AMHCopula: param_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- AMHCopula: spearman_rho_cb ``method='lr'`` names ``method='wald'``
- AMHCopula: spearman_rho_cb ``method='exact'`` names ``method='wald'``
- AMHCopula: spearman_rho_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- ARA: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- ARA: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- ARA: param_cb ``method='exact'`` names ``method='wald'``
- ARI: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- ARI: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- ARI: param_cb ``method='exact'`` names ``method='wald'``
- CoxLewis: next_failure_mean_cb ``method='exact'`` names ``method='wald'``
- CoxPH[right-truncated]: param_cb ``method='exact'`` names ``method='wald'``
- CoxPH[right-truncated]: param_cb ``method='bca'`` names ``method='wald'``
- CoxPH[right-truncated]: param_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- DegradationAnalysis[power]: induced_cb ``method='wald'`` names ``method='bootstrap'``
- DegradationAnalysis[power]: induced_cb ``method='lr'`` names ``method='bootstrap'``
- DegradationAnalysis[power]: induced_cb ``method='exact'`` names ``method='bootstrap'``
- DegradationAnalysis[power]: induced_cb ``method='bca'`` names ``method='bootstrap'``
- DegradationAnalysis[power]: induced_cb ``method='parametric_bootstrap'`` names ``method='bootstrap'``
- GaussianCopula[D=3]: kendall_tau_cb ``method='lr'`` names ``method='wald'``
- GaussianCopula[D=3]: kendall_tau_cb ``method='exact'`` names ``method='wald'``
- GaussianCopula[D=3]: kendall_tau_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- GaussianCopula[D=3]: spearman_rho_cb ``method='lr'`` names ``method='wald'``
- GaussianCopula[D=3]: spearman_rho_cb ``method='exact'`` names ``method='wald'``
- GaussianCopula[D=3]: spearman_rho_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- GaussianCopula[D=3,exchangeable]: kendall_tau_cb ``method='lr'`` names ``method='wald'``
- GaussianCopula[D=3,exchangeable]: kendall_tau_cb ``method='exact'`` names ``method='wald'``
- GaussianCopula[D=3,exchangeable]: kendall_tau_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- GaussianCopula[D=3,exchangeable]: spearman_rho_cb ``method='lr'`` names ``method='wald'``
- GaussianCopula[D=3,exchangeable]: spearman_rho_cb ``method='exact'`` names ``method='wald'``
- GaussianCopula[D=3,exchangeable]: spearman_rho_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- GeneralizedRenewal: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- GeneralizedRenewal: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- GeneralizedRenewal: param_cb ``method='exact'`` names ``method='wald'``
- GeneralizedRenewal[kijima ii]: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- GeneralizedRenewal[kijima ii]: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- GeneralizedRenewal[kijima ii]: param_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityARA: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityARA: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityARA: param_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityARI: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityARI: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityARI: param_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityRenewal: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityRenewal: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityRenewal: param_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityRenewal[kijima ii]: next_failure_qf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityRenewal[kijima ii]: next_failure_sf_cb ``method='exact'`` names ``method='wald'``
- ProportionalIntensityRenewal[kijima ii]: param_cb ``method='exact'`` names ``method='wald'``
- StudentTCopula[D=3]: kendall_tau_cb ``method='lr'`` names ``method='wald'``
- StudentTCopula[D=3]: kendall_tau_cb ``method='exact'`` names ``method='wald'``
- StudentTCopula[D=3]: kendall_tau_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- StudentTCopula[D=3]: spearman_rho_cb ``method='lr'`` names ``method='wald'``
- StudentTCopula[D=3]: spearman_rho_cb ``method='exact'`` names ``method='wald'``
- StudentTCopula[D=3]: spearman_rho_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- VineCopula[D=3]: kendall_tau_cb ``method='lr'`` names ``method='wald'``
- VineCopula[D=3]: kendall_tau_cb ``method='exact'`` names ``method='wald'``
- VineCopula[D=3]: kendall_tau_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- VineCopula[D=3]: spearman_rho_cb ``method='lr'`` names ``method='wald'``
- VineCopula[D=3]: spearman_rho_cb ``method='exact'`` names ``method='wald'``
- VineCopula[D=3]: spearman_rho_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- VineCopula[D=3,censored]: kendall_tau_cb ``method='lr'`` names ``method='wald'``
- VineCopula[D=3,censored]: kendall_tau_cb ``method='exact'`` names ``method='wald'``
- VineCopula[D=3,censored]: kendall_tau_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- VineCopula[D=3,censored]: spearman_rho_cb ``method='lr'`` names ``method='wald'``
- VineCopula[D=3,censored]: spearman_rho_cb ``method='exact'`` names ``method='wald'``
- VineCopula[D=3,censored]: spearman_rho_cb ``method='parametric_bootstrap'`` names ``method='wald'``
- WeibullJointPH[weight]: quantile_cb ``method='exact'`` names ``method='wald'``
- WeibullJointPH[weight]: quantile_cb ``method='parametric_bootstrap'`` names ``method='wald'``

Alternatives not checked
------------------------

The alternative a refusal names is not a call the matrix makes (a method with arguments it does not make, or not a bound), so whether it works on this fit is not known here.

- CompetingRisks[interval]: rmtl ``method='wald'`` names ``cif(...)``
- CompetingRisks[interval]: rmtl ``method='lr'`` names ``cif(...)``
- CompetingRisks[interval]: rmtl ``method='exact'`` names ``cif(...)``
- CompetingRisks[interval]: rmtl ``method='bootstrap'`` names ``cif(...)``
- CompetingRisks[interval]: rmtl ``method='bca'`` names ``cif(...)``
- CompetingRisks[interval]: rmtl ``method='parametric_bootstrap'`` names ``cif(...)``
- DegradationAnalysis[power]: induced_cb ``method='bootstrap'`` names ``induced_life(...)``

For the maintainer's ruling
---------------------------

Refused by design, and the decision it cites records the refusal's wording, not that the kind cannot be built.

- AalenAdditiveModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), cumulative_coefficients_cb: the estimating-equation fits' likelihood-ratio rows are closed by #1637 part c, a decision about how the refusal is worded; an empirical-likelihood bound exists in the literature for the rank estimator (Zhou 2005, Biometrika) and may for the others: is the kind to be built?. Cases: AalenAdditive.
- BuckleyJamesModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the estimating-equation fits' likelihood-ratio rows are closed by #1637 part c, a decision about how the refusal is worded; an empirical-likelihood bound exists in the literature for the rank estimator (Zhou 2005, Biometrika) and may for the others: is the kind to be built?. Cases: BuckleyJames.
- CoxAalenModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb, cumulative_coefficients_cb: the estimating-equation fits' likelihood-ratio rows are closed by #1637 part c, a decision about how the refusal is worded; an empirical-likelihood bound exists in the literature for the rank estimator (Zhou 2005, Biometrika) and may for the others: is the kind to be built?. Cases: CoxAalen.
- QuantileRegressionModel, ``method='wald'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: #1637 part c records why the refusal is worded as it is (neither Peng and Huang 2008 nor Portnoy 2003 estimate the conditional density the covariance needs; both resample), not that a Wald bound cannot be built (a kernel estimate of the density would give one). Cases: QuantileRegression, QuantileRegression[portnoy].
- QuantileRegressionModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the estimating-equation fits' likelihood-ratio rows are closed by #1637 part c, a decision about how the refusal is worded; an empirical-likelihood bound exists in the literature for the rank estimator (Zhou 2005, Biometrika) and may for the others: is the kind to be built?. Cases: QuantileRegression, QuantileRegression[portnoy].
- RankAFTModel, ``method='lr'`` on cb(on='sf'), cb(on='ff'), cb(on='Hf'), param_cb, quantile_cb: the estimating-equation fits' likelihood-ratio rows are closed by #1637 part c, a decision about how the refusal is worded; an empirical-likelihood bound exists in the literature for the rank estimator (Zhou 2005, Biometrika) and may for the others: is the kind to be built?. Cases: RankAFT, RankAFT[logrank].

Bound methods the registry does not declare
-------------------------------------------

Found on the fitted model by name (``*_cb``, ``*_cri``, ``cb``, ``band``, ``rmst``, ``rmtl``, ``cri``) and called with arguments made from their signatures; their cells are in the tables above and the totals. By case, the states of each method's cells.

- ARA[bayes]: ``function_cri`` (offered 1)
- ARA[bayes]: ``next_failure_cri`` (offered 1)
- ARA[bayes]: ``param_cb`` (refused 1)
- ARI[bayes]: ``function_cri`` (offered 1)
- ARI[bayes]: ``next_failure_cri`` (offered 1)
- ARI[bayes]: ``param_cb`` (refused 1)
- AalenAdditive: ``cumulative_coefficients_cb`` (not feasible 1, offered 2, refused 3)
- Bernoulli: ``cb`` (refused 6)
- Bernoulli: ``cs_cb`` (refused 6)
- Bernoulli: ``mean_cb`` (refused 6)
- Bernoulli: ``mrl_cb`` (refused 6)
- Bernoulli: ``quantile_cb`` (refused 6)
- Bernoulli: ``rmst`` (refused 1)
- Bernoulli: ``rmst_cb`` (refused 6)
- Beta: ``rmst`` (offered 1)
- Beta4: ``cb`` (not feasible 4, refused 2)
- Beta4: ``cs_cb`` (not feasible 4, refused 2)
- Beta4: ``mean_cb`` (not feasible 4, refused 2)
- Beta4: ``mrl_cb`` (not feasible 4, refused 2)
- Beta4: ``param_cb`` (not feasible 4, refused 2)
- Beta4: ``quantile_cb`` (not feasible 4, refused 2)
- Beta4: ``rmst`` (refused 1)
- Beta4: ``rmst_cb`` (not feasible 4, refused 2)
- Beta4[interior]: ``rmst`` (offered 1)
- BetaGeometric: ``rmst`` (refused 1)
- BetaGeometric: ``rmst_cb`` (refused 6)
- Binomial: ``cb`` (refused 6)
- Binomial: ``cs_cb`` (refused 6)
- Binomial: ``mean_cb`` (refused 6)
- Binomial: ``mrl_cb`` (refused 6)
- Binomial: ``quantile_cb`` (refused 6)
- Binomial: ``rmst`` (refused 1)
- Binomial: ``rmst_cb`` (refused 6)
- BirnbaumSaunders: ``rmst`` (offered 1)
- ChangePoint: ``next_failure_mean_cb`` (offered 5, refused 1)
- ChangePoint: ``next_failure_qf_cb`` (offered 5, refused 1)
- ClaytonCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, offered 3, refused 2)
- ClaytonCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, offered 3, refused 2)
- CompetingRisks[interval]: ``rmtl`` (refused 6)
- ConformanceGompertz: ``rmst`` (offered 1)
- CoxAalen: ``cumulative_coefficients_cb`` (not feasible 1, offered 2, refused 3)
- CoxLewis: ``next_failure_mean_cb`` (offered 4, refused 1, undefined on this fit: documented 1)
- CoxMixedEffects: ``variance_cb`` (offered 1)
- CoxPH[bayes]: ``cb`` (refused 1)
- CoxPH[bayes]: ``function_cri`` (offered 1)
- CoxPH[bayes]: ``param_cb`` (refused 1)
- CoxPH[bayes]: ``quantile_cb`` (refused 1)
- CrowAMSAA: ``remaining_faults_cb`` (refused 6)
- CrowAMSAA[bayes]: ``cif_cb`` (refused 1)
- CrowAMSAA[bayes]: ``function_cri`` (offered 1)
- CrowAMSAA[bayes]: ``iif_cb`` (refused 1)
- CrowAMSAA[bayes]: ``mtbf_cb`` (refused 1)
- CrowAMSAA[bayes]: ``param_cb`` (refused 1)
- DegradationAnalysis[bayes]: ``function_cri`` (offered 1)
- DegradationAnalysis[power]: ``induced_cb`` (refused 6)
- DiscreteWeibull: ``rmst`` (refused 1)
- DiscreteWeibull: ``rmst_cb`` (refused 6)
- Discretize(Weibull): ``rmst`` (refused 1)
- Discretize(Weibull): ``rmst_cb`` (refused 6)
- Duane: ``remaining_faults_cb`` (refused 6)
- EffortClock: ``next_failure_mean_cb`` (offered 5, refused 1)
- EffortClock: ``next_failure_qf_cb`` (offered 5, refused 1)
- ExactEventTime: ``cb`` (refused 6)
- ExactEventTime: ``cs_cb`` (refused 6)
- ExactEventTime: ``mean_cb`` (refused 6)
- ExactEventTime: ``mrl_cb`` (refused 6)
- ExactEventTime: ``param_cb`` (refused 6)
- ExactEventTime: ``quantile_cb`` (refused 6)
- ExactEventTime: ``rmst`` (refused 1)
- ExactEventTime: ``rmst_cb`` (refused 6)
- ExpoWeibull: ``rmst`` (offered 1)
- Exponential: ``rmst`` (offered 1)
- ExponentialAFT: ``rmst`` (offered 1)
- ExponentialAH: ``rmst`` (offered 1)
- ExponentialAH[bayes]: ``cb`` (refused 1)
- ExponentialAH[bayes]: ``function_cri`` (offered 1)
- ExponentialAH[bayes]: ``param_cb`` (refused 1)
- ExponentialAH[bayes]: ``quantile_cb`` (refused 1)
- ExponentialDistributional: ``rmst`` (offered 1)
- ExponentialMixtureCure: ``cure_probability_cb`` (offered 4, refused 2)
- ExponentialMixtureCure: ``rmst`` (offered 1)
- ExponentialPH: ``rmst`` (offered 1)
- ExponentialPO: ``rmst`` (offered 1)
- ExponentialPromotionTimeCure: ``cure_probability_cb`` (offered 4, refused 2)
- ExponentialPromotionTimeCure: ``rmst`` (offered 1)
- ExponentialZeroInflated: ``rmst`` (offered 1)
- Exponential[bayes]: ``cb`` (refused 1)
- Exponential[bayes]: ``mean_cb`` (refused 1)
- Exponential[bayes]: ``param_cb`` (refused 1)
- Exponential[bayes]: ``quantile_cb`` (refused 1)
- Exponential[complete]: ``rmst`` (offered 1)
- Exponential[lfp]: ``rmst`` (offered 1)
- Exponential[offset]: ``rmst`` (offered 1)
- Exponential[zi]: ``rmst`` (offered 1)
- FixedEventProbability: ``cb`` (refused 6)
- FixedEventProbability: ``cs_cb`` (refused 6)
- FixedEventProbability: ``mean_cb`` (refused 6)
- FixedEventProbability: ``mrl_cb`` (refused 6)
- FixedEventProbability: ``quantile_cb`` (refused 6)
- FixedEventProbability: ``rmst`` (refused 1)
- FixedEventProbability: ``rmst_cb`` (refused 6)
- FrankCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, offered 3, refused 2)
- FrankCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, offered 3, refused 2)
- Gamma: ``rmst`` (offered 1)
- GammaAFT: ``rmst`` (offered 1)
- GammaAH: ``rmst`` (offered 1)
- GammaDistributional: ``rmst`` (offered 1)
- GammaMixtureCure: ``cure_probability_cb`` (offered 4, refused 2)
- GammaMixtureCure: ``rmst`` (offered 1)
- GammaPH: ``rmst`` (offered 1)
- GammaPO: ``rmst`` (offered 1)
- GammaPromotionTimeCure: ``cure_probability_cb`` (offered 4, refused 2)
- GammaPromotionTimeCure: ``rmst`` (offered 1)
- GammaZeroInflated: ``rmst`` (offered 1)
- Gamma[lfp]: ``rmst`` (offered 1)
- Gamma[offset]: ``rmst`` (offered 1)
- Gamma[zi]: ``rmst`` (offered 1)
- GaussianCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, refused 5)
- GaussianCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, refused 5)
- GaussianCopula[D=3,exchangeable]: ``kendall_tau_cb`` (not feasible 1, refused 5)
- GaussianCopula[D=3,exchangeable]: ``spearman_rho_cb`` (not feasible 1, refused 5)
- GeneralizedF: ``rmst`` (offered 1)
- GeneralizedGamma: ``rmst`` (offered 1)
- GeneralizedOneRenewal[bayes]: ``function_cri`` (offered 1)
- GeneralizedOneRenewal[bayes]: ``next_failure_cri`` (offered 1)
- GeneralizedOneRenewal[bayes]: ``param_cb`` (refused 1)
- GeneralizedRenewal[bayes]: ``function_cri`` (offered 1)
- GeneralizedRenewal[bayes]: ``next_failure_cri`` (offered 1)
- GeneralizedRenewal[bayes]: ``param_cb`` (refused 1)
- Geometric: ``rmst`` (refused 1)
- Geometric: ``rmst_cb`` (refused 6)
- GoelOkumoto: ``next_failure_mean_cb`` (offered 5, refused 1)
- GoelOkumoto: ``next_failure_qf_cb`` (offered 5, refused 1)
- Gompertz: ``rmst`` (offered 1)
- Gumbel: ``rmst`` (offered 1)
- GumbelAFT: ``rmst`` (offered 1)
- GumbelAH: ``rmst`` (offered 1)
- GumbelCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, offered 3, refused 2)
- GumbelCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, offered 3, refused 2)
- GumbelDistributional: ``rmst`` (offered 1)
- GumbelLEV: ``rmst`` (offered 1)
- GumbelPH: ``rmst`` (offered 1)
- GumbelPO: ``rmst`` (offered 1)
- Gumbel[complete]: ``rmst`` (offered 1)
- HPP: ``remaining_faults_cb`` (refused 6)
- HPP[bayes]: ``cif_cb`` (refused 1)
- HPP[bayes]: ``function_cri`` (offered 1)
- HPP[bayes]: ``iif_cb`` (refused 1)
- HPP[bayes]: ``mtbf_cb`` (refused 1)
- HPP[bayes]: ``param_cb`` (refused 1)
- Hypoexponential: ``rmst`` (offered 1)
- InflectionS: ``next_failure_mean_cb`` (offered 5, refused 1)
- InflectionS: ``next_failure_qf_cb`` (offered 5, refused 1)
- InverseGaussian: ``rmst`` (offered 1)
- JelinskiMoranda[bayes]: ``function_cri`` (offered 1)
- JoeCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, offered 3, refused 2)
- JoeCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, offered 3, refused 2)
- LandmarkCox: ``beta_cb`` (offered 2, refused 4)
- LittlewoodVerrall[bayes]: ``function_cri`` (offered 1)
- LogLogistic: ``rmst`` (offered 1)
- LogLogisticDistributional: ``rmst`` (offered 1)
- LogLogisticMixtureCure: ``cure_probability_cb`` (offered 4, refused 2)
- LogLogisticMixtureCure: ``rmst`` (offered 1)
- LogLogisticPromotionTimeCure: ``cure_probability_cb`` (offered 4, refused 2)
- LogLogisticPromotionTimeCure: ``rmst`` (offered 1)
- LogLogisticZeroInflated: ``rmst`` (offered 1)
- LogNormal: ``rmst`` (offered 1)
- LogNormalAFT: ``rmst`` (offered 1)
- LogNormalAH: ``rmst`` (offered 1)
- LogNormalDistributional: ``rmst`` (offered 1)
- LogNormalMixtureCure: ``cure_probability_cb`` (offered 4, refused 2)
- LogNormalMixtureCure: ``rmst`` (offered 1)
- LogNormalPH: ``rmst`` (offered 1)
- LogNormalPO: ``rmst`` (offered 1)
- LogNormalPromotionTimeCure: ``cure_probability_cb`` (offered 4, refused 2)
- LogNormalPromotionTimeCure: ``rmst`` (offered 1)
- LogNormalZeroInflated: ``rmst`` (offered 1)
- LogNormal[MPP]: ``cs_cb`` (offered 2, refused 4)
- LogNormal[MPP]: ``mean_cb`` (offered 2, refused 4)
- LogNormal[MPP]: ``mrl_cb`` (offered 2, refused 4)
- LogNormal[MPP]: ``rmst`` (refused 1)
- LogNormal[MPP]: ``rmst_cb`` (offered 2, refused 4)
- LogNormal[complete]: ``rmst`` (offered 1)
- LogNormal[lfp]: ``rmst`` (offered 1)
- LogNormal[offset]: ``rmst`` (offered 1)
- LogNormal[zi]: ``rmst`` (offered 1)
- Logistic: ``rmst`` (offered 1)
- LogisticAFT: ``rmst`` (offered 1)
- LogisticAH: ``rmst`` (offered 1)
- LogisticDistributional: ``rmst`` (offered 1)
- LogisticPH: ``rmst`` (offered 1)
- LogisticPO: ``rmst`` (offered 1)
- MusaOkumoto: ``remaining_faults_cb`` (refused 6)
- NegativeBinomial: ``rmst`` (refused 1)
- NegativeBinomial: ``rmst_cb`` (refused 6)
- Normal: ``rmst`` (offered 1)
- NormalAFT: ``rmst`` (offered 1)
- NormalAH: ``rmst`` (offered 1)
- NormalAL[GeneralLinear]: ``rmst`` (offered 1)
- NormalDistributional: ``rmst`` (offered 1)
- NormalPH: ``rmst`` (offered 1)
- NormalPO: ``rmst`` (offered 1)
- PH[DiscreteWeibull]: ``rmst`` (offered 1)
- PO[DiscreteWeibull]: ``rmst`` (offered 1)
- ParametricPanelMultiStateRegression[bayes]: ``function_cri`` (offered 1)
- ParametricPanelMultiState[bayes]: ``function_cri`` (offered 1)
- Poisson: ``rmst`` (refused 1)
- Poisson: ``rmst_cb`` (refused 6)
- PromotionTime(Weibull): ``rmst`` (offered 1)
- ProportionalIntensityHPP[bayes]: ``cif_cb`` (refused 1)
- ProportionalIntensityHPP[bayes]: ``function_cri`` (offered 1)
- ProportionalIntensityHPP[bayes]: ``iif_cb`` (refused 1)
- ProportionalIntensityHPP[bayes]: ``mtbf_cb`` (refused 1)
- ProportionalIntensityHPP[bayes]: ``param_cb`` (refused 1)
- Rayleigh: ``rmst`` (offered 1)
- RayleighDefects: ``next_failure_mean_cb`` (offered 5, refused 1)
- RayleighDefects: ``next_failure_qf_cb`` (offered 5, refused 1)
- RoystonParmarPH: ``rmst`` (offered 1)
- RoystonParmarPH[bayes]: ``cb`` (refused 1)
- RoystonParmarPH[bayes]: ``function_cri`` (offered 1)
- RoystonParmarPH[bayes]: ``param_cb`` (refused 1)
- RoystonParmarPH[bayes]: ``quantile_cb`` (refused 1)
- RoystonParmarPO: ``rmst`` (offered 1)
- RoystonParmar[bayes]: ``cb`` (refused 1)
- RoystonParmar[bayes]: ``function_cri`` (offered 1)
- RoystonParmar[bayes]: ``param_cb`` (refused 1)
- RoystonParmar[bayes]: ``quantile_cb`` (refused 1)
- SplineNHPP: ``next_failure_mean_cb`` (offered 5, refused 1)
- SplineNHPP: ``next_failure_qf_cb`` (offered 5, refused 1)
- SplineNHPP: ``remaining_faults_cb`` (refused 6)
- StudentTCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, refused 5)
- StudentTCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, refused 5)
- Turnbull: ``band`` (refused 6)
- Uniform: ``rmst`` (refused 1)
- VineCopula[D=3]: ``cb`` (refused 6)
- VineCopula[D=3]: ``kendall_tau_cb`` (not feasible 1, refused 5)
- VineCopula[D=3]: ``spearman_rho_cb`` (not feasible 1, refused 5)
- VineCopula[D=3,censored]: ``cb`` (refused 6)
- VineCopula[D=3,censored]: ``kendall_tau_cb`` (not feasible 1, refused 5)
- VineCopula[D=3,censored]: ``spearman_rho_cb`` (not feasible 1, refused 5)
- Weibull: ``rmst`` (offered 1)
- WeibullAFT: ``rmst`` (offered 1)
- WeibullAH: ``rmst`` (offered 1)
- WeibullAL[DualExponential]: ``rmst`` (offered 1)
- WeibullAL[DualPower]: ``rmst`` (offered 1)
- WeibullAL[Exponential]: ``rmst`` (offered 1)
- WeibullAL[Eyring]: ``rmst`` (offered 1)
- WeibullAL[GeneralLogLinear]: ``rmst`` (offered 1)
- WeibullAL[InverseExponential]: ``rmst`` (offered 1)
- WeibullAL[InverseEyring]: ``rmst`` (offered 1)
- WeibullAL[InversePower]: ``rmst`` (offered 1)
- WeibullAL[Linear]: ``rmst`` (offered 1)
- WeibullAL[PowerExponential]: ``rmst`` (offered 1)
- WeibullAL[Power]: ``rmst`` (offered 1)
- WeibullDistributional: ``rmst`` (offered 1)
- WeibullDistributional[bayes]: ``cb`` (refused 1)
- WeibullDistributional[bayes]: ``function_cri`` (offered 1)
- WeibullDistributional[bayes]: ``param_cb`` (refused 1)
- WeibullDistributional[bayes]: ``quantile_cb`` (refused 1)
- WeibullFrailty[bayes]: ``cb`` (refused 1)
- WeibullFrailty[bayes]: ``function_cri`` (offered 1)
- WeibullFrailty[bayes]: ``param_cb`` (refused 1)
- WeibullFrailty[bayes]: ``quantile_cb`` (refused 1)
- WeibullMixtureCure: ``cure_probability_cb`` (offered 4, refused 2)
- WeibullMixtureCure: ``rmst`` (offered 1)
- WeibullMixtureCure[bayes]: ``cb`` (refused 1)
- WeibullMixtureCure[bayes]: ``cure_cri`` (offered 1)
- WeibullMixtureCure[bayes]: ``function_cri`` (offered 1)
- WeibullMixtureCure[bayes]: ``param_cb`` (refused 1)
- WeibullMixtureCure[bayes]: ``quantile_cb`` (refused 1)
- WeibullPH: ``rmst`` (offered 1)
- WeibullPH[bayes]: ``cb`` (refused 1)
- WeibullPH[bayes]: ``function_cri`` (offered 1)
- WeibullPH[bayes]: ``param_cb`` (refused 1)
- WeibullPH[bayes]: ``quantile_cb`` (refused 1)
- WeibullPO: ``rmst`` (offered 1)
- WeibullPO[bayes]: ``cb`` (refused 1)
- WeibullPO[bayes]: ``function_cri`` (offered 1)
- WeibullPO[bayes]: ``param_cb`` (refused 1)
- WeibullPO[bayes]: ``quantile_cb`` (refused 1)
- WeibullPromotionTimeCure: ``cure_probability_cb`` (offered 4, refused 2)
- WeibullPromotionTimeCure: ``rmst`` (offered 1)
- WeibullPromotionTimeCure[bayes]: ``cb`` (refused 1)
- WeibullPromotionTimeCure[bayes]: ``cure_cri`` (offered 1)
- WeibullPromotionTimeCure[bayes]: ``function_cri`` (offered 1)
- WeibullPromotionTimeCure[bayes]: ``param_cb`` (refused 1)
- WeibullPromotionTimeCure[bayes]: ``quantile_cb`` (refused 1)
- WeibullZeroInflated: ``rmst`` (offered 1)
- WeibullZeroInflated[bayes]: ``cb`` (refused 1)
- WeibullZeroInflated[bayes]: ``doa_cri`` (offered 1)
- WeibullZeroInflated[bayes]: ``function_cri`` (offered 1)
- WeibullZeroInflated[bayes]: ``param_cb`` (refused 1)
- WeibullZeroInflated[bayes]: ``quantile_cb`` (refused 1)
- Weibull[MPP]: ``cs_cb`` (offered 2, refused 4)
- Weibull[MPP]: ``mean_cb`` (offered 2, refused 4)
- Weibull[MPP]: ``mrl_cb`` (offered 2, refused 4)
- Weibull[MPP]: ``rmst`` (refused 1)
- Weibull[MPP]: ``rmst_cb`` (offered 2, refused 4)
- Weibull[bayes]: ``cb`` (refused 1)
- Weibull[bayes]: ``mean_cb`` (refused 1)
- Weibull[bayes]: ``param_cb`` (refused 1)
- Weibull[bayes]: ``quantile_cb`` (refused 1)
- Weibull[complete]: ``rmst`` (offered 1)
- Weibull[lfp-counts]: ``rmst`` (offered 1)
- Weibull[lfp]: ``rmst`` (offered 1)
- Weibull[offset]: ``rmst`` (offered 1)
- Weibull[xcnt]: ``rmst`` (offered 1)
- Weibull[zi]: ``rmst`` (offered 1)
- YamadaDelayedS: ``next_failure_mean_cb`` (offered 5, refused 1)
- YamadaDelayedS: ``next_failure_qf_cb`` (offered 5, refused 1)

Not called
----------

Public methods of a fit that take a level or are named like a bound, that the matrix does not call, and why: a method the conformance suite leaves out of its sweep (its reason, from ``test_options.NOT_SWEPT``), or a bound method whose arguments the matrix does not make. By method and reason, with the cases.

- ``R_cb`` (4 cases: FlemingHarrington, KaplanMeier, NelsonAalen, Turnbull): reading it raised AttributeError
- ``activation_energy`` (67 cases: ExponentialAFT, ExponentialAH, ExponentialDistributional, ExponentialMixtureCure (+63 more)): left out of the conformance sweep (NOT_SWEPT): the life model's parameter's param_cb (swept) scaled by Boltzmann's constant, refused for a life model that is not thermally activated; checked in regression/test_accelerated_life.py
- ``baseline`` (10 cases: CauseSpecificProportionalIntensity, CoxPH[bayes], DiscreteTimeCompetingRisks, DiscreteTimeCompetingRisks[logit,constant] (+6 more)): left out of the conformance sweep (NOT_SWEPT): a Bayesian Cox fit's posterior of the baseline's cumulative hazard at its own cuts (a table, not a function of the case's times): checked against the exact posterior by numerical integration in tests/bayes/test_cox_bayes.py
- ``bootstrap_cb`` (4 cases: FlemingHarrington, KaplanMeier, NelsonAalen, Turnbull): reading it raised AttributeError
- ``bound_check`` (120 cases: Bernoulli, Beta, Beta4, Beta4[interior] (+116 more)): left out of the conformance sweep (NOT_SWEPT): a check of one of the model's bounds (param_cb, cb, quantile_cb, mean_cb, each swept) by a refit with it held there: alpha_ci and bound are passed on to that bound, not an interval of its own; checked in conformance/test_bound_check.py, univariate/parametric/test_bound_check.py and univariate/parametric/test_function_bound_check.py
- ``cb_tvc`` (72 cases: CauseSpecificProportionalIntensity, DiscreteTimeCompetingRisks, DiscreteTimeCompetingRisks[logit,constant], ExponentialAFT (+68 more)): left out of the conformance sweep (NOT_SWEPT): needs a covariate path; checked against cb along a constant path, for every bound and on=, in conformance/test_tvc.py (#172)
- ``coefficients`` (11 cases: CauseSpecificAndersenGill, CauseSpecificFrailty, CauseSpecificPanelCountRegression, CauseSpecificProportionalIntensity (+7 more)): left out of the conformance sweep (NOT_SWEPT): a table of each cause's coefficients with their Wald intervals (param_cb's, of each cause's own model); checked against them in recurrent/test_cause_specific_proportional_intensity.py
- ``compare`` (25 cases: ARA[bayes], ARI[bayes], CoxPH[bayes], CrowAMSAA[bayes] (+21 more)): left out of the conformance sweep (NOT_SWEPT): a table of a Bayesian fit's prior, posterior (param_cri, swept) and maximum-likelihood (param_cb, swept) intervals
- ``concordance`` (91 cases: AalenAdditive, AdditiveHazards, BuckleyJames, CoxAalen (+87 more)): left out of the conformance sweep (NOT_SWEPT): a validation metric of the model's risk scores on data, with its own standard error and interval, not a bound on a function of the model; checked against R's survival and lifelines in reference/test_concordance_references.py and in metrics/test_concordance_estimate.py
- ``coverage_check`` (120 cases: Bernoulli, Beta, Beta4, Beta4[interior] (+116 more)): left out of the conformance sweep (NOT_SWEPT): a simulation of the coverage of one of the model's bounds (cb, param_cb, quantile_cb, mean_cb, each swept): alpha_ci and bound are passed on to that bound, not an interval of its own; checked in univariate/parametric/test_coverage_check.py and, for the parametric regressions, univariate/regression/test_coverage_check.py
- ``diagnose`` (212 cases: ARA, ARA[bayes], ARI, ARI[bayes] (+208 more)): left out of the conformance sweep (NOT_SWEPT): checks of the model's assumptions: alpha_ci is the level each check's test is judged at, not an interval's; checked in tests/diagnostics
- ``forecast`` (12 cases: CauseSpecificFrailty, CauseSpecificNHPP, CauseSpecificNHPP[HPP], CauseSpecificProportionalIntensity (+8 more)): left out of the conformance sweep (NOT_SWEPT): a prediction interval of a count (surpyval.forecast), where alpha_ci is its level, not a confidence bound's; checked in recurrent/test_event_marks.py
- ``frailties`` (26 cases: CauseSpecificFrailty, CompetingRisksFrailty, CompetingRisksFrailty[entry], CoxFrailty (+22 more)): left out of the conformance sweep (NOT_SWEPT): a table of each cluster's predicted frailty with the interval of its distribution given the cluster's history (not a confidence bound on a function; checked against the gamma posterior and by quadrature in recurrent/test_shared_frailty.py)
- ``get_plot_data`` (58 cases: Bernoulli, Beta, Beta4, Beta4[interior] (+54 more)): left out of the conformance sweep (NOT_SWEPT): collects the bounds of a swept method for plot
- ``growth`` (3 cases: CauseSpecificNHPP, CauseSpecificNHPP[HPP], CauseSpecificProportionalIntensity): left out of the conformance sweep (NOT_SWEPT): a table of each cause's trend parameter (param_cb's interval), its test and the cause's iif_cb / mtbf_cb (swept) at one time; checked against them in recurrent/test_event_marks.py
- ``hazard_ratios`` (1 cases: CoxPH[bayes]): left out of the conformance sweep (NOT_SWEPT): a Bayesian Cox fit's hazard ratios: exp of each coefficient's posterior median and of its param_cri (swept), checked against them in tests/bayes/test_cox_bayes.py
- ``infinite_count_test`` (10 cases: ARA, ARI, GeneralizedOneRenewal, GeneralizedRenewal (+6 more)): left out of the conformance sweep (NOT_SWEPT): a hypothesis test: alpha_ci is the level its verdict rejects at, and of the parameter's interval printed beside it, which is param_cb's (swept)
- ``life_parameter_covariance`` (3 cases: DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline]): left out of the conformance sweep (NOT_SWEPT): a covariance, not an interval
- ``likelihood_contour`` (53 cases: Bernoulli, Beta, Beta4, Beta4[interior] (+49 more)): left out of the conformance sweep (NOT_SWEPT): a joint confidence region of two parameters, not an interval; checked against WeibullR's MLEcontour in parametric/test_likelihood_contour.py
- ``next_failure`` (13 cases: ChangePoint, CoxLewis, CrowAMSAA, Duane (+9 more)): left out of the conformance sweep (NOT_SWEPT): the next failure's answers in one call, as plain data (a dictionary for each unit), whose bounds are those of next_failure_qf_cb, next_failure_mean_cb and next_failure_sf_cb (or Jelinski-Moranda's mtbf_cb), checked against them in recurrent/test_next_failure_bounds.py
- ``parameter_cb`` (23 cases: ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated (+19 more)): reading it raised AttributeError
- ``plot`` (178 cases: ARA, ARI, AalenAdditive, AndersenGill (+174 more)): left out of the conformance sweep (NOT_SWEPT): draws the bounds of a swept method
- ``plot_life_stress`` (67 cases: ExponentialAFT, ExponentialAH, ExponentialDistributional, ExponentialMixtureCure (+63 more)): left out of the conformance sweep (NOT_SWEPT): draws the bounds of the life at each stress, mean_cb and quantile_cb's (swept)
- ``plot_parameter`` (23 cases: ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated (+19 more)): left out of the conformance sweep (NOT_SWEPT): draws the bounds of param_cb(name, Z=...), a swept method
- ``plot_partial_effects`` (77 cases: CompetingRisksProportionalHazards[Cox], CompetingRisksProportionalHazards[Fine-Gray], CoxPH, CoxPH[case-cohort] (+73 more)): left out of the conformance sweep (NOT_SWEPT): draws the bounds of cb, a swept method (#876)
- ``reading`` (12 cases: ExponentialEquivalence, ExponentialServiceAgeing, GammaEquivalence, GammaServiceAgeing (+8 more)): left out of the conformance sweep (NOT_SWEPT): a sentence quoting param_cb('k')'s interval (swept)
- ``release_time_cb`` (5 cases: CrowAMSAA, Duane, HPP, MusaOkumoto (+1 more)): needs the argument 'test_cost', which is not made
- ``repair_test`` (10 cases: ARA, ARI, GeneralizedOneRenewal, GeneralizedRenewal (+6 more)): left out of the conformance sweep (NOT_SWEPT): a hypothesis test: alpha_ci is the level its conclusion about the repair is drawn at, not an interval's
- ``rmst_diff`` (67 cases: ExponentialAFT, ExponentialAH, ExponentialDistributional, ExponentialMixtureCure (+63 more)): left out of the conformance sweep (NOT_SWEPT): a comparison of two covariate rows' restricted means (a difference and its test), not a bound on the model's own quantity
- ``summary`` (218 cases: ARA, ARA[bayes], ARI, ARI[bayes] (+214 more)): left out of the conformance sweep (NOT_SWEPT): a table of the parameters' Wald intervals (param_cb's for the baseline; checked in regression/test_summary.py, #484)
- ``table`` (2 cases: LandmarkCox, RelativeSurvival): left out of the conformance sweep (NOT_SWEPT): the dynamic prediction table: cb's bounds (swept) at each landmark and covariate profile
- ``time_to_intensity_cb`` (2 cases: HPP, SplineNHPP): needs the argument 'target', which is not made
- ``time_to_reliability_cb`` (2 cases: HPP, SplineNHPP): needs the argument 'target', which is not made
- ``total_cb_tvc`` (1 cases: CauseSpecificProportionalIntensity): left out of the conformance sweep (NOT_SWEPT): needs a covariate schedule; checked against total_cif_cb / total_iif_cb (swept) along a constant schedule, and against the causes' cb_tvc, in recurrent/test_cause_specific_proportional_intensity.py
- ``trend_test`` (25 cases: ARA, ARI, CauseSpecificProportionalIntensity, ChangePoint (+21 more)): left out of the conformance sweep (NOT_SWEPT): a hypothesis test: alpha_ci is the level its trend is concluded at (#481), not an interval's

Finished when timed alone
-------------------------

Calls still running at the limit during the collection that finished when called again alone, and how long they took; their cells show what they returned.

- Beta: mrl_cb ``lr``: 107 s, offered
- Beta4[interior]: cb(on='sf') ``lr``: 95 s, offered
- Beta4[interior]: cb(on='hf') ``lr``: 130 s, offered
- BetaGeometric: mrl_cb ``lr``: 187 s, offered
- GeneralizedF: cb(on='sf') ``lr``: 49 s, offered
- GeneralizedGamma: cb(on='sf') ``lr``: 60 s, offered
- JointFrailty: sf_cb ``bca``: 43 s, offered
- LogNormal[offset]: mrl_cb ``lr``: 63 s, offered
- PanelMultiStateRegression[misclassification]: cb(on='occupancy') ``bca``: 82 s, offered
- PanelMultiStateRegression[misclassification]: sojourn_cb ``bca``: 103 s, offered
- PanelMultiStateRegression[misclassification_covariates]: cb(on='occupancy') ``bca``: 189 s, offered
- PanelMultiStateRegression[misclassification_covariates]: sojourn_cb ``bca``: 190 s, offered
- RoystonParmarPH: rmst_cb ``lr``: 176 s, offered
- RoystonParmarPO: rmst_cb ``lr``: 299 s, offered
- SplineNHPP: next_failure_mean_cb ``lr``: 150 s, offered
- WeibullJointAFT[causes]: cb(on='sf') ``lr``: 70 s, offered
- WeibullJointAFT[causes]: cb(on='sf') ``bca``: 108 s, offered
- WeibullJointAFT[causes]: cb(on='ff') ``lr``: 56 s, offered
- WeibullJointAFT[causes]: cb(on='ff') ``bca``: 102 s, offered
- WeibullJointAFT[causes]: quantile_cb ``bca``: 124 s, offered

Bootstraps called again with more replicates
--------------------------------------------

A resampled kind that gave no finite number at 5 replicates, called again at the registry's n_boot for that bound, or 200 where it sets none; its cell shows the second call.

- CoxPH[right-truncated]: param_cb ``bootstrap`` at n_boot = 200: n/a (an aliased coefficient)
- GeneralizedF: param_cb ``bootstrap`` at n_boot = 200: slow (still running after 60 s)
- GeneralizedF: param_cb ``bca`` at n_boot = 200: slow (still running after 60 s)

What a user can check
---------------------

Offered cells whose coverage a user can measure on their own fit with ``coverage_check`` (:doc:`Coverage`, "Checking a bound's coverage yourself"): it simulates data sets of the fit's design from the fit, refits each and counts the bounds that hold the fit's value. By model class, the offered cells, those it can check, and why it cannot check the others (with the cases). A mark is per bound function and kind, as the matrix's rows are: the check itself may still refuse a particular parameter or time with the bound's own message (a Wald bound on an Exponential offset's ``gamma``, say), as the bound does on the fit.

- AalenAdditiveModel: 0 of 8 offered cells
  - AalenAdditiveModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (AalenAdditive)
- AdditiveHazardsModel: 0 of 14 offered cells
  - AdditiveHazardsModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (AdditiveHazards)
- BayesianCauseSpecific: 0 of 4 offered cells
  - BayesianCauseSpecific has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificNHPP[bayes])
- BayesianCompetingRisks: 0 of 10 offered cells
  - BayesianCompetingRisks has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricCompetingRisks[bayes], ParametricCompetingRisks[interval, bayes])
- BayesianCompetingRisksRegression: 0 of 5 offered cells
  - BayesianCompetingRisksRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricCompetingRisksRegression[bayes])
- BayesianCox: 0 of 6 offered cells
  - BayesianCox has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxPH[bayes])
- BayesianDegradation: 0 of 6 offered cells
  - BayesianDegradation has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (DegradationAnalysis[bayes])
- BayesianFrailty: 0 of 7 offered cells
  - BayesianFrailty has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (WeibullFrailty[bayes])
- BayesianJelinskiMoranda: 0 of 7 offered cells
  - BayesianJelinskiMoranda has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (JelinskiMoranda[bayes])
- BayesianLittlewoodVerrall: 0 of 5 offered cells
  - BayesianLittlewoodVerrall has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (LittlewoodVerrall[bayes])
- BayesianMixtureCure: 0 of 16 offered cells
  - BayesianMixtureCure has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (WeibullMixtureCure[bayes], WeibullPromotionTimeCure[bayes])
- BayesianMultiState: 0 of 3 offered cells
  - BayesianMultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricMultiState[bayes])
- BayesianMultiStateRegression: 0 of 3 offered cells
  - BayesianMultiStateRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricMultiStateRegression[bayes])
- BayesianPanelMultiState: 0 of 4 offered cells
  - BayesianPanelMultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricPanelMultiState[bayes])
- BayesianPanelMultiStateRegression: 0 of 4 offered cells
  - BayesianPanelMultiStateRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricPanelMultiStateRegression[bayes])
- BayesianParametric: 0 of 14 offered cells
  - BayesianParametric has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (Exponential[bayes], Weibull[bayes])
- BayesianProportionalIntensity: 0 of 6 offered cells
  - BayesianProportionalIntensity has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ProportionalIntensityHPP[bayes])
- BayesianRecurrence: 0 of 12 offered cells
  - BayesianRecurrence has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CrowAMSAA[bayes], HPP[bayes])
- BayesianRegression: 0 of 35 offered cells
  - BayesianRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ExponentialAH[bayes], RoystonParmarPH[bayes], WeibullDistributional[bayes], WeibullPH[bayes] (+1 more))
- BayesianRenewal: 0 of 12 offered cells
  - BayesianRenewal has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ARA[bayes], ARI[bayes], GeneralizedOneRenewal[bayes], GeneralizedRenewal[bayes])
- BayesianRoystonParmar: 0 of 7 offered cells
  - BayesianRoystonParmar has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (RoystonParmar[bayes])
- BayesianZeroInflated: 0 of 8 offered cells
  - BayesianZeroInflated has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (WeibullZeroInflated[bayes])
- BivariateNonParametric: 0 of 15 offered cells
  - BivariateNonParametric has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (Dabrowska, Dabrowska[lin-ying], Dabrowska[prentice-cai])
- BivariateTurnbullModel: 0 of 2 offered cells
  - BivariateTurnbullModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (BivariateTurnbull)
- BuckleyJamesModel: 0 of 9 offered cells
  - BuckleyJamesModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (BuckleyJames)
- CaseCohortModel: 0 of 5 offered cells
  - CaseCohortModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxPH[case-cohort])
- CauseSpecificAndersenGill: 0 of 4 offered cells
  - CauseSpecificAndersenGill has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificAndersenGill)
- CauseSpecificFrailty: 0 of 24 offered cells
  - CauseSpecificFrailty has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificFrailty)
- CauseSpecificMCF: 0 of 2 offered cells
  - CauseSpecificMCF has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificMCF)
- CauseSpecificNHPP: 0 of 65 offered cells
  - CauseSpecificNHPP has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificNHPP, CauseSpecificNHPP[HPP])
- CauseSpecificPanelCountMCF: 0 of 2 offered cells
  - CauseSpecificPanelCountMCF has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificPanelCountMCF)
- CauseSpecificPanelCountRegression: 0 of 2 offered cells
  - CauseSpecificPanelCountRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificPanelCountRegression)
- CauseSpecificProportionalIntensity: 0 of 30 offered cells
  - CauseSpecificProportionalIntensity has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CauseSpecificProportionalIntensity)
- CompetingRisks: 0 of 33 offered cells
  - CompetingRisks has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CompetingRisks[Kaplan-Meier], CompetingRisks[Nelson-Aalen], CompetingRisks[interval], CompetingRisks[tl])
- CompetingRisksFrailty: 0 of 56 offered cells
  - CompetingRisksFrailty has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CompetingRisksFrailty, CompetingRisksFrailty[entry])
- CompetingRisksProportionalHazards: 0 of 19 offered cells
  - CompetingRisksProportionalHazards has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CompetingRisksProportionalHazards[Cox], CompetingRisksProportionalHazards[Fine-Gray])
- CopulaModel: 0 of 237 offered cells
  - CopulaModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (AMHCopula, ClaytonCopula, ClaytonCopula[D=3], ClaytonCopula[margins=KaplanMeier] (+15 more))
- CopulaRegressionModel: 0 of 40 offered cells
  - CopulaRegressionModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CopulaRegression, CopulaRegression[dependence])
- CoxAalenModel: 0 of 12 offered cells
  - CoxAalenModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxAalen)
- CoxFrailtyModel: 0 of 45 offered cells
  - CoxFrailtyModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxFrailty, CoxFrailty[inverse_gaussian], CoxFrailty[positive_stable])
- CoxMixedEffectsModel: 0 of 12 offered cells
  - CoxMixedEffectsModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxMixedEffects)
- CoxNPMLEModel: 0 of 19 offered cells
  - CoxNPMLEModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxPH[interval], CoxPH[interval, causes], CoxPH[right-truncated])
- DegradationModel: 0 of 44 offered cells
  - DegradationModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (DegradationAnalysis[linear], DegradationAnalysis[power], DegradationAnalysis[spline])
- DestructiveDegradationModel: 0 of 24 offered cells
  - DestructiveDegradationModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (DestructiveDegradation)
- DiscreteTimeCompetingRisksModel: 0 of 56 offered cells
  - DiscreteTimeCompetingRisksModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (DiscreteTimeCompetingRisks, DiscreteTimeCompetingRisks[logit,constant])
- DiscreteTimeMultiState: 0 of 45 offered cells
  - DiscreteTimeMultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (DiscreteTimeMultiState, DiscreteTimeMultiState[free], DiscreteTimeMultiState[logit,log,reset])
- DiscreteTimeRegressionModel: 0 of 40 offered cells
  - DiscreteTimeRegressionModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (DiscreteTimeRegression, DiscreteTimeRegression[logit,constant])
- DistributionalRegressionModel: 0 of 983 offered cells
  - DistributionalRegressionModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ExponentialDistributional, ExponentialMixtureCure, ExponentialPromotionTimeCure, ExponentialZeroInflated (+19 more))
- EquivalenceModel: 0 of 168 offered cells
  - EquivalenceModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ExponentialEquivalence, GammaEquivalence, LogLogisticEquivalence, LogNormalEquivalence (+2 more))
- ExcessHazard: 0 of 16 offered cells
  - ExcessHazard has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ExcessHazard)
- FineGrayModel: 0 of 28 offered cells
  - FineGrayModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (FineGray, FineGray[cluster], FineGray[strata], FineGray[tl])
- FrailtyModel: 0 of 324 offered cells
  - FrailtyModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ExponentialFrailty, GammaFrailty, LogNormalFrailty, WeibullFrailty (+5 more))
- GammaProcessModel: 0 of 25 offered cells
  - GammaProcessModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (GammaProcess)
- GhoshLinModel: 0 of 6 offered cells
  - GhoshLinModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (GhoshLin)
- IntervalCoxPHModel: 0 of 6 offered cells
  - IntervalCoxPHModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (IntervalCoxPH)
- JelinskiMorandaModel: 0 of 18 offered cells
  - JelinskiMorandaModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (JelinskiMoranda)
- JointFrailtyModel: 0 of 19 offered cells
  - JointFrailtyModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (JointFrailty)
- JointModel: 0 of 124 offered cells
  - JointModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (WeibullJointAFT, WeibullJointAFT[causes], WeibullJointPH, WeibullJointPH[causes] (+9 more))
- LandmarkCox: 0 of 8 offered cells
  - LandmarkCox has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (LandmarkCox)
- LittlewoodVerrallModel: 0 of 18 offered cells
  - LittlewoodVerrallModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (LittlewoodVerrall)
- MixtureModel: 0 of 36 offered cells
  - MixtureModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (MixtureModel)
- MultiState: 0 of 2 offered cells
  - MultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (MultiState)
- MultiStateProportionalHazards: 0 of 5 offered cells
  - MultiStateProportionalHazards has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (MultiStateProportionalHazards, MultiStateProportionalHazards[reset], MultiStateProportionalHazards[shared])
- NestedCaseControlModel: 0 of 5 offered cells
  - NestedCaseControlModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxPH[nested case-control])
- NestedFrailtyModel: 0 of 32 offered cells
  - NestedFrailtyModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CrowAMSAA[frailty=gamma,nested], ProportionalIntensityNHPP[frailty=gamma,nested])
- NonParametric: 0 of 110 offered cells
  - NonParametric has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (FlemingHarrington, KaplanMeier, NelsonAalen, Turnbull)
- NonParametricCounting: 0 of 2 offered cells
  - NonParametricCounting has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (NonParametricCounting)
- PanelCountMCF: 0 of 1 offered cells
  - PanelCountMCF has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (PanelCountMCF)
- PanelCountRegression: 0 of 2 offered cells
  - PanelCountRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (PanelCountRegression)
- PanelMultiState: 0 of 24 offered cells
  - PanelMultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (PanelMultiState, PanelMultiState[misclassification])
- PanelMultiStateRegression: 0 of 33 offered cells
  - PanelMultiStateRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (PanelMultiStateRegression, PanelMultiStateRegression[misclassification], PanelMultiStateRegression[misclassification_covariates])
- Parametric: 966 of 2097 offered cells
  - coverage_check does not yet simulate a discrete distribution: its data are not the lifetimes and right-censoring the check reproduces. To check a coverage there, simulate data sets with model.random (or random_data), censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the data as they are. (Bernoulli, BetaGeometric, Binomial, DiscreteWeibull (+5 more))
  - coverage_check does not take cs_cb yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (Beta, Beta4[interior], BirnbaumSaunders, ExpoWeibull (+27 more))
  - coverage_check does not take mrl_cb on mrl yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (Beta, Beta4[interior], BirnbaumSaunders, ExpoWeibull (+25 more))
  - coverage_check does not take rmst_cb yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (Beta, Beta4[interior], BirnbaumSaunders, ExpoWeibull (+27 more))
  - coverage_check does not take rmst yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (Beta, Beta4[interior], BirnbaumSaunders, ExpoWeibull (+24 more))
  - coverage_check does not yet simulate a custom distribution: its data are not the lifetimes and right-censoring the check reproduces. To check a coverage there, simulate data sets with model.random (or random_data), censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the data as they are. (ConformanceGompertz)
  - coverage_check does not yet simulate a limited-failure (lfp=True) model: its never-failing or dead-on-arrival units need a design of their own. Use random_data to simulate it by hand and refit each data set, or a bootstrap bound (method='bootstrap'). (Exponential[lfp], Gamma[lfp], LogNormal[lfp], Weibull[lfp-counts] (+1 more))
  - coverage_check does not yet simulate a zero-inflated model: its never-failing or dead-on-arrival units need a design of their own. Use random_data to simulate it by hand and refit each data set, or a bootstrap bound (method='bootstrap'). (Exponential[zi], Gamma[zi], LogNormal[zi], Weibull[zi])
  - coverage_check does not take mrl_cb yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (LogNormal[MPP], Weibull[MPP])
  - coverage_check does not yet reproduce left- or interval-censored data: their inspection times are a design the data do not record. To check a coverage there, simulate data sets with model.random (or random_data), censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the data as they are. (Weibull[xcnt])
- ParametricCompetingRisks: 0 of 64 offered cells
  - ParametricCompetingRisks has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricCompetingRisks, ParametricCompetingRisks[interval])
- ParametricCompetingRisksRegression: 0 of 56 offered cells
  - ParametricCompetingRisksRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricCompetingRisksRegression, ParametricCompetingRisksRegression[interval])
- ParametricMultiState: 0 of 44 offered cells
  - ParametricMultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricMultiState, ParametricMultiState[interval], ParametricMultiState[reset], ParametricMultiState[truncated])
- ParametricMultiStateRegression: 0 of 31 offered cells
  - ParametricMultiStateRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricMultiStateRegression, ParametricMultiStateRegression[interval], ParametricMultiStateRegression[reset])
- ParametricPanelMultiState: 0 of 12 offered cells
  - ParametricPanelMultiState has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricPanelMultiState)
- ParametricPanelMultiStateRegression: 0 of 11 offered cells
  - ParametricPanelMultiStateRegression has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ParametricPanelMultiStateRegression)
- ParametricRecurrenceModel: 0 of 657 offered cells
  - ParametricRecurrenceModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ChangePoint, CoxLewis, CrowAMSAA, Duane (+8 more))
- ParametricRegressionModel: 479 of 1752 offered cells
  - coverage_check does not take cs_cb yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (ExponentialAFT, ExponentialPH, GammaAFT, GammaPH (+11 more))
  - coverage_check does not take rmst_cb yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (ExponentialAFT, ExponentialPH, GammaAFT, GammaPH (+11 more))
  - coverage_check does not take rmst yet (it checks cb on sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb) (ExponentialAFT, ExponentialPH, GammaAFT, GammaPH (+11 more))
  - coverage_check does not yet simulate an Additive Hazard regression; it simulates the proportional hazards and accelerated failure time families. To check a coverage there, simulate data sets with model.random at the data's covariate rows, censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the units as they are. (ExponentialAH, GammaAH, GumbelAH, LogNormalAH (+3 more))
  - coverage_check does not yet simulate a Proportional Odds regression; it simulates the proportional hazards and accelerated failure time families. To check a coverage there, simulate data sets with model.random at the data's covariate rows, censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the units as they are. (ExponentialPO, GammaPO, GumbelPO, LogNormalPO (+5 more))
  - coverage_check does not yet simulate an Accelerated Life regression; it simulates the proportional hazards and accelerated failure time families. To check a coverage there, simulate data sets with model.random at the data's covariate rows, censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the units as they are. (NormalAL[GeneralLinear], WeibullAL[DualExponential], WeibullAL[DualPower], WeibullAL[Exponential] (+8 more))
  - coverage_check does not yet simulate a discrete baseline (as for the plain models: its draws and refits are not checked here). To check a coverage there, simulate data sets with model.random at the data's covariate rows, censor them as your study was, refit each and count the bounds that hold the model's value; or use a bootstrap bound (method='bootstrap'), which resamples the units as they are. (PH[DiscreteWeibull])
- ProportionalIntensityModel: 0 of 30 offered cells
  - ProportionalIntensityModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ProportionalIntensityHPP, ProportionalIntensityNHPP)
- ProportionalOddsModel: 0 of 11 offered cells
  - ProportionalOddsModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ProportionalOdds)
- QuantileRegressionModel: 0 of 10 offered cells
  - QuantileRegressionModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (QuantileRegression, QuantileRegression[portnoy])
- RankAFTModel: 0 of 18 offered cells
  - RankAFTModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (RankAFT, RankAFT[logrank])
- RecurrentCoxFrailtyModel: 0 of 14 offered cells
  - RecurrentCoxFrailtyModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (RecurrentCoxFrailty, RecurrentCoxFrailty[lognormal])
- RecurrentCoxModel: 0 of 20 offered cells
  - RecurrentCoxModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (AndersenGill, PrenticeWilliamsPeterson, PrenticeWilliamsPeterson[gap], WeiLinWeissfeld)
- RelativeSurvival: 0 of 6 offered cells
  - RelativeSurvival has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (RelativeSurvival)
- RenewalModel: 0 of 67 offered cells
  - RenewalModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ARA, ARI, GeneralizedOneRenewal, GeneralizedRenewal (+1 more))
- RenewalRegressionModel: 0 of 67 offered cells
  - RenewalRegressionModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ProportionalIntensityARA, ProportionalIntensityARI, ProportionalIntensityG1Renewal, ProportionalIntensityRenewal (+1 more))
- RoystonParmarModel: 0 of 24 offered cells
  - RoystonParmarModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (RoystonParmar)
- SemiParametricRegressionModel: 0 of 24 offered cells
  - SemiParametricRegressionModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxPH, CoxPH[strata])
- ServiceAgeingModel: 0 of 216 offered cells
  - ServiceAgeingModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (ExponentialServiceAgeing, GammaServiceAgeing, LogLogisticServiceAgeing, LogNormalServiceAgeing (+2 more))
- SharedFrailtyModel: 0 of 96 offered cells
  - SharedFrailtyModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (CoxLewis[frailty=gamma], CrowAMSAA[frailty=gamma], CrowAMSAA[frailty=inverse_gaussian], Duane[frailty=lognormal] (+2 more))
- TerminalMCF: 0 of 2 offered cells
  - TerminalMCF has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (TerminalMCF)
- WienerProcessModel: 0 of 25 offered cells
  - WienerProcessModel has no coverage_check yet (plain parametric models and parametric regressions first; the other families follow, DECISIONS.md, 18 Dec 2026): simulate data sets from the fit by hand, refit each and count (WienerProcess)

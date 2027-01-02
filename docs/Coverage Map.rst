.. This page is written by scripts/coverage_map.py; do not edit it
   by hand.

Coverage Map
============

Which of the bounds SurPyval offers have a study of their coverage: one that draws many samples from a known truth and counts how often the bound holds it. :doc:`Coverage` has the results of the studies, :doc:`Bounds Matrix` which bounds each model offers, and :doc:`Trusting a Bound` how to check one on your own data.

A *bound* here is one model of the conformance suite, one bound method, one function and one ``method=``: the Wald bound of a Weibull's ``cb(on='sf')`` is one. A *study* covers what it declares, on the models and the sample sizes it draws and not on every one; a few check part of a bound (some of the parameters), which the list of studies says. *The same as one* is a bound that is a studied one transformed, end for end: ``ff`` is one less ``sf`` and ``Hf`` is minus its log, so their bounds hold the truth exactly when that of ``sf`` does, which the conformance suite checks case by case. *No study yet* does not say that a bound is wrong; what is missing is the measurement. For 2,868 of the 6,877 a study covers the same bound method and ``method=`` on another model of the class.

Totals
------

.. list-table::
   :header-rows: 1

   * - Kind of bound
     - Declared
     - With a study
     - The same as one
     - No study yet
   * - Wald
     - 2023
     - 583
     - 72
     - 1368
   * - Likelihood ratio
     - 1763
     - 305
     - 22
     - 1436
   * - Exact
     - 60
     - 24
     - 12
     - 24
   * - Guaranteed
     - 10
     - 6
     - 4
     - none
   * - Bootstrap
     - 2278
     - 151
     - 9
     - 2118
   * - BCa
     - 1910
     - 27
     - 0
     - 1883
   * - Credible
     - 143
     - 110
     - 3
     - 30
   * - Band
     - 18
     - 2
     - 2
     - 14
   * - Only one
     - 6
     - 2
     - 0
     - 4
   * - **All**
     - 8211
     - 1210
     - 124
     - 6877

.. list-table::
   :header-rows: 1

   * - Models
     - Declared
     - With a study
     - The same as one
     - No study yet
   * - parametric univariate
     - 2507
     - 679
     - 25
     - 1803
   * - regression
     - 3015
     - 140
     - 38
     - 2837
   * - non-parametric
     - 116
     - 18
     - 17
     - 81
   * - semi-parametric
     - 194
     - 38
     - 21
     - 135
   * - recurrent
     - 1123
     - 78
     - 0
     - 1045
   * - multistate / competing risks
     - 534
     - 68
     - 6
     - 460
   * - copulas / multivariate
     - 256
     - 42
     - 0
     - 214
   * - degradation
     - 114
     - 30
     - 14
     - 70
   * - Bayesian
     - 139
     - 106
     - 3
     - 30
   * - other
     - 213
     - 11
     - 0
     - 202
   * - **All**
     - 8211
     - 1210
     - 124
     - 6877

*Exact* gathers ``exact``, ``pivotal`` and ``jeffreys``; *bootstrap* the case and the parametric bootstrap; *band* the simultaneous bands; *only one* the bound methods that take no ``method=``.

By model
--------

For each class of model and each of its bounds, how many of the declared bounds have a study or are the same as one that has: a class has as many as the conformance suite has models of it (in brackets). A blank is a kind the bound does not have.

Parametric univariate
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Exact
     - Guaranteed
     - Bootstrap
     - BCa
   * - ``EquivalenceModel`` (6)
     - ``cb``: Hf, ff, sf
     - 0 of 6
     - 0 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``cb_at_usage``
     - 1 of 6
     - 0 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``mean_cb_at_usage``
     - 1 of 6
     - 1 of 6
     -
     -
     - 1 of 6
     - 0 of 6
   * -
     - ``param_cb``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``quantile_cb_at_usage``
     - 1 of 6
     - 0 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * - ``MixtureModel`` (1)
     - ``cb``: Hf, df, ff, hf, sf
     - 0 of 1
     - 0 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``cs_cb``
     - 1 of 1
     - 1 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``mean_cb``
     - 1 of 1
     - 1 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``mrl_cb``: mrl
     - 0 of 1
     - 0 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 0 of 1
     - 0 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     - 0 of 1
     - 0 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``rmst_cb``
     - 0 of 1
     - 0 of 1
     -
     -
     - 0 of 1
     - 0 of 1
   * - ``Parametric`` (51)
     - ``cb``: Hf
     - 25 of 45
     - 25 of 46
     - 6 of 7
     - 2 of 2
     - 10 of 48
     - 2 of 48
   * -
     - ``cb``: df
     - 25 of 45
     - 22 of 46
     -
     -
     - 10 of 46
     - 2 of 46
   * -
     - ``cb``: ff
     - 25 of 45
     - 25 of 46
     - 6 of 7
     - 2 of 2
     - 13 of 48
     - 2 of 48
   * -
     - ``cb``: hf
     - 25 of 45
     - 22 of 46
     - 0 of 1
     -
     - 10 of 46
     - 2 of 46
   * -
     - ``cb``: sf
     - 25 of 45
     - 25 of 46
     - 6 of 7
     - 2 of 2
     - 13 of 48
     - 5 of 48
   * -
     - ``cs_cb``
     - 25 of 46
     - 22 of 46
     - 0 of 1
     -
     - 0 of 46
     - 0 of 46
   * -
     - ``mean_cb``
     - 25 of 45
     - 22 of 46
     - 0 of 2
     -
     - 0 of 46
     - 0 of 46
   * -
     - ``mrl_cb``: mrl
     - 25 of 45
     - 11 of 46
     - 0 of 1
     -
     - 10 of 46
     - 2 of 46
   * -
     - ``param_cb``
     - 29 of 48
     - 30 of 49
     - 10 of 13
     - 2 of 2
     - 13 of 51
     - 5 of 51
   * -
     - ``quantile_cb``: qf
     - 25 of 45
     - 22 of 46
     - 6 of 7
     - 2 of 2
     - 13 of 48
     - 5 of 48
   * -
     - ``rmst_cb``
     - 20 of 39
     - 8 of 40
     - 0 of 1
     -
     - 10 of 40
     - 2 of 40
   * - ``ServiceAgeingModel`` (6)
     - ``ageing_rate_cb``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``cb``: Hf, ff, sf
     - 0 of 6
     - 0 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``cb_at_interval``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``interval_effect_cb``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``mean_cb_at_interval``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``param_cb``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``quantile_cb_at_interval``
     - 1 of 6
     - 1 of 6
     -
     -
     - 0 of 6
     - 0 of 6

Regression
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - BCa
   * - ``DiscreteTimeRegressionModel`` (2)
     - ``cb``: Hf, ff, hf, sf
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * - ``DistributionalRegressionModel`` (23)
     - ``cb``: Hf, ff, sf
     - 4 of 23
     - 0 of 23
     - 0 of 23
     - 0 of 23
   * -
     - ``cb``: df, hf
     - 0 of 23
     - 0 of 23
     - 0 of 23
     - 0 of 23
   * -
     - ``cs_cb``
     - 0 of 23
     - 0 of 23
     - 0 of 23
     - 0 of 23
   * -
     - ``mean_cb``
     - 0 of 23
     - 0 of 23
     - 0 of 23
     - 0 of 23
   * -
     - ``param_cb``
     - 5 of 23
     - 1 of 23
     - 1 of 23
     - 0 of 23
   * -
     - ``quantile_cb``: qf
     - 0 of 23
     - 0 of 23
     - 0 of 23
     - 0 of 23
   * -
     - ``rmst_cb``
     - 0 of 23
     - 0 of 23
     - 0 of 23
     - 0 of 23
   * - ``ExcessHazard`` (1)
     - ``cb``: Hf, ff, sf
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * - ``FrailtyModel`` (9)
     - ``cb``: Hf, ff
     - 1 of 9
     -
     - 0 of 9
     - 0 of 9
   * -
     - ``cb``: df
     - 0 of 9
     -
     - 0 of 9
     - 0 of 9
   * -
     - ``cb``: hf
     - 1 of 9
     - 1 of 9
     - 0 of 9
     - 0 of 9
   * -
     - ``cb``: sf
     - 1 of 9
     - 1 of 9
     - 1 of 9
     - 0 of 9
   * -
     - ``cs_cb``
     - 1 of 9
     - 1 of 9
     - 0 of 9
     - 0 of 9
   * -
     - ``kendall_tau_cb``
     - 1 of 9
     - 1 of 9
     - 0 of 9
     - 0 of 9
   * -
     - ``param_cb``
     - 2 of 9
     - 0 of 9
     - 0 of 9
     - 0 of 9
   * -
     - ``quantile_cb``: qf
     - 1 of 9
     - 1 of 9
     - 1 of 9
     - 0 of 9
   * - ``ParametricRegressionModel`` (44)
     - ``cb``: Hf, ff
     - 12 of 44
     - 2 of 39
     - 0 of 44
     - 0 of 44
   * -
     - ``cb``: df, hf
     - 12 of 44
     - 1 of 39
     - 0 of 44
     - 0 of 44
   * -
     - ``cb``: sf
     - 12 of 44
     - 3 of 39
     - 1 of 44
     - 0 of 44
   * -
     - ``cs_cb``
     - 12 of 44
     - 0 of 39
     - 0 of 44
     - 0 of 44
   * -
     - ``mean_cb``
     - 12 of 44
     - 0 of 39
     - 0 of 44
     - 0 of 44
   * -
     - ``param_cb``
     - 12 of 44
     - 2 of 39
     - 0 of 44
     - 0 of 44
   * -
     - ``quantile_cb``: qf
     - 12 of 44
     - 1 of 39
     - 0 of 44
     - 0 of 44
   * -
     - ``rmst_cb``
     - 12 of 44
     - 0 of 39
     - 0 of 44
     - 0 of 44
   * - ``RoystonParmarModel`` (1)
     - ``cb``: Hf, ff, sf
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``mean_cb``
     - 1 of 1
     - 1 of 1
     - 1 of 1
     - 0 of 1
   * -
     - ``mrl_cb``: mrl
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 1 of 1
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     - 1 of 1
     - 1 of 1
     - 1 of 1
     - 0 of 1
   * -
     - ``rmst_cb``
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1

Non-parametric
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - Band
   * - ``NonParametric`` (4)
     - ``band``: Hf
     -
     -
     - 0 of 3
     - 0 of 6
   * -
     - ``band``: ff, sf
     -
     -
     - 1 of 3
     - 2 of 6
   * -
     - ``cb``: Hf, ff, sf
     - 3 of 4
     - 3 of 3
     - 0 of 4
     -
   * -
     - ``cs_cb``
     - 0 of 3
     - 0 of 3
     - 0 of 4
     -
   * -
     - ``mean_cb``
     - 1 of 4
     - 1 of 1
     - 0 of 4
     -
   * -
     - ``median_cb``
     - 1 of 4
     - 1 of 3
     - 0 of 4
     -
   * -
     - ``quantile_cb``: qf
     - 1 of 4
     - 1 of 3
     - 0 of 4
     -
   * -
     - ``rmst``
     - 1 of 4
     - 1 of 1
     - 0 of 4
     -
   * - ``RelativeSurvival`` (1)
     - ``cb``: Hf, ff, sf
     - 1 of 1
     -
     - 0 of 1
     -

Semi-parametric
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - BCa
   * - ``AalenAdditiveModel`` (1)
     - ``cb``: Hf, ff, sf
     - 1 of 1
     -
     - 0 of 1
     -
   * - ``AdditiveHazardsModel`` (1)
     - ``cb``: Hf, ff
     - 1 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``cb``: sf
     - 1 of 1
     -
     - 1 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     - 1 of 1
     -
     - 1 of 1
     -
   * - ``BuckleyJamesModel`` (1)
     - ``cb``: Hf
     -
     -
     - 0 of 1
     -
   * -
     - ``cb``: ff
     -
     -
     - 1 of 1
     -
   * -
     - ``cb``: sf
     -
     -
     - 1 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``quantile_cb``: qf
     -
     -
     - 1 of 1
     -
   * - ``CaseCohortModel`` (1)
     - ``cb``: Hf, ff, sf
     - 1 of 1
     -
     -
     -
   * -
     - ``param_cb``
     - 0 of 1
     -
     -
     -
   * -
     - ``quantile_cb``: qf
     - 0 of 1
     -
     -
     -
   * - ``CoxAalenModel`` (1)
     - ``cb``: Hf, ff, sf
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``quantile_cb``: qf
     - 1 of 1
     -
     - 1 of 1
     -
   * - ``CoxFrailtyModel`` (3)
     - ``cb``: Hf
     -
     -
     - 0 of 3
     - 0 of 3
   * -
     - ``cb``: ff, sf
     -
     -
     - 1 of 3
     - 0 of 3
   * -
     - ``kendall_tau_cb``
     - 0 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``param_cb``
     - 2 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``quantile_cb``: qf
     -
     -
     - 1 of 3
     -
   * - ``CoxMixedEffectsModel`` (1)
     - ``cb``: Hf
     -
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``cb``: ff, sf
     -
     -
     - 1 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     -
     -
     - 1 of 1
     -
   * - ``CoxNPMLEModel`` (3)
     - ``cb``: Hf, ff, sf
     - 0 of 1
     -
     - 0 of 3
     -
   * -
     - ``cb``: cif
     -
     -
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 1 of 3
     - 0 of 3
     - 0 of 3
     -
   * - ``IntervalCoxPHModel`` (1)
     - ``cb``: Hf, ff, sf
     -
     -
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     -
   * - ``LandmarkCox`` (1)
     - ``cb``: Hf, ff, sf
     - 1 of 1
     -
     - 0 of 1
     -
   * - ``NestedCaseControlModel`` (1)
     - ``cb``: Hf, ff, sf
     - 1 of 1
     -
     -
     -
   * -
     - ``param_cb``
     - 0 of 1
     -
     -
     -
   * -
     - ``quantile_cb``: qf
     - 0 of 1
     -
     -
     -
   * - ``ProportionalOddsModel`` (1)
     - ``cb``: Hf
     -
     -
     - 0 of 1
     -
   * -
     - ``cb``: ff
     -
     -
     - 1 of 1
     -
   * -
     - ``cb``: sf
     -
     -
     - 1 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     -
     -
     - 1 of 1
     -
   * - ``QuantileRegressionModel`` (2)
     - ``cb``: Hf, ff, sf
     -
     -
     - 0 of 2
     -
   * -
     - ``param_cb``
     -
     -
     - 0 of 2
     -
   * -
     - ``quantile_cb``: qf
     -
     -
     - 0 of 2
     -
   * - ``RankAFTModel`` (2)
     - ``cb``: Hf
     -
     -
     - 0 of 2
     -
   * -
     - ``cb``: ff
     -
     -
     - 1 of 2
     -
   * -
     - ``cb``: sf
     -
     -
     - 1 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 2 of 2
     -
     - 0 of 2
     -
   * -
     - ``quantile_cb``: qf
     -
     -
     - 1 of 2
     -
   * - ``SemiParametricRegressionModel`` (2)
     - ``cb``: Hf, ff, sf
     - 2 of 2
     -
     - 0 of 2
     -
   * -
     - ``param_cb``
     - 1 of 2
     - 1 of 2
     - 1 of 2
     - 0 of 2
   * -
     - ``quantile_cb``: qf
     - 1 of 2
     -
     - 1 of 2
     -

Recurrent
~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Exact
     - Bootstrap
     - BCa
   * - ``CauseSpecificAndersenGill`` (1)
     - ``cif_cb``: cif
     - 1 of 1
     -
     -
     - 0 of 1
     -
   * -
     - ``total_cif_cb``: total_cif
     - 1 of 1
     -
     -
     - 0 of 1
     -
   * - ``CauseSpecificFrailty`` (1)
     - ``cif_cb``: cif
     - 1 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``correlation_cb``
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``iif_cb``: iif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``total_cif_cb``: total_cif
     - 1 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``total_iif_cb``: total_iif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * - ``CauseSpecificMCF`` (1)
     - ``mcf_cb``: mcf
     - 1 of 1
     -
     -
     - 0 of 1
     -
   * - ``CauseSpecificNHPP`` (2)
     - ``cif_cb``: cif
     - 0 of 2
     - 0 of 2
     - 0 of 1
     - 0 of 4
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 4
     - 0 of 2
   * -
     - ``mtbf_cb``: mtbf
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 4
     - 0 of 2
   * -
     - ``total_cif_cb``: total_cif
     - 1 of 2
     - 0 of 2
     -
     - 0 of 4
     - 0 of 2
   * -
     - ``total_iif_cb``: total_iif
     - 1 of 2
     - 0 of 2
     -
     - 0 of 4
     - 0 of 2
   * -
     - ``total_mtbf_cb``: total_mtbf
     - 0 of 2
     - 0 of 2
     -
     - 0 of 4
     - 0 of 2
   * - ``CauseSpecificPanelCountMCF`` (1)
     - ``mcf_cb``: mcf
     -
     -
     -
     - 0 of 1
     -
   * -
     - ``total_mcf_cb``: total_mcf
     -
     -
     -
     - 1 of 1
     -
   * - ``CauseSpecificPanelCountRegression`` (1)
     - ``cif_cb``: cif
     -
     -
     -
     - 0 of 1
     -
   * -
     - ``total_cif_cb``: total_cif
     -
     -
     -
     - 1 of 1
     -
   * - ``CauseSpecificProportionalIntensity`` (1)
     - ``cif_cb``: cif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * -
     - ``iif_cb``: iif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * -
     - ``mtbf_cb``: mtbf
     - 0 of 1
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * -
     - ``total_cif_cb``: total_cif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * -
     - ``total_iif_cb``: total_iif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * -
     - ``total_mtbf_cb``: total_mtbf
     - 0 of 1
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * - ``GhoshLinModel`` (1)
     - ``mcf_cb``: mcf
     - 1 of 1
     -
     -
     - 1 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     -
     -
     - 1 of 1
     - 0 of 1
   * - ``JelinskiMorandaModel`` (1)
     - ``current_rate_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``mtbf_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``next_failure_mean_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``next_failure_sf_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``remaining_faults_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * - ``JointFrailtyModel`` (1)
     - ``cif_cb``: cif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``iif_cb``: iif
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``mcf_cb``: mcf
     - 1 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     - 0 of 1
   * -
     - ``sf_cb``: sf
     - 1 of 1
     - 0 of 1
     -
     - 0 of 1
     - 0 of 1
   * - ``LittlewoodVerrallModel`` (1)
     - ``current_rate_cb``
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``mtbf_cb``
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``next_failure_mean_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * -
     - ``next_failure_qf_cb``
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``next_failure_sf_cb``
     - 1 of 1
     - 1 of 1
     -
     - 1 of 1
     -
   * -
     - ``param_cb``
     - 0 of 1
     - 0 of 1
     -
     - 0 of 1
     -
   * - ``NestedFrailtyModel`` (2)
     - ``cif_cb``: cif
     - 1 of 2
     - 1 of 2
     -
     - 0 of 2
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 0 of 2
     - 0 of 2
     -
     - 0 of 2
     - 0 of 2
   * -
     - ``mcf_cb``: mcf
     - 0 of 2
     - 0 of 2
     -
     - 0 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 1 of 2
     - 1 of 2
     -
     - 0 of 2
     - 0 of 2
   * - ``NonParametricCounting`` (1)
     - ``mcf_cb``: mcf
     - 1 of 1
     -
     -
     - 0 of 1
     -
   * - ``PanelCountMCF`` (1)
     - ``mcf_cb``: mcf
     -
     -
     -
     - 1 of 1
     -
   * - ``PanelCountRegression`` (1)
     - ``mcf_cb``: mcf
     -
     -
     -
     - 0 of 1
     -
   * -
     - ``param_cb``
     -
     -
     -
     - 1 of 1
     -
   * - ``ParametricRecurrenceModel`` (12)
     - ``cif_cb``: cif
     - 5 of 12
     - 1 of 12
     - 0 of 1
     - 0 of 24
     - 0 of 12
   * -
     - ``expected_events_cb``
     - 0 of 12
     - 0 of 12
     -
     - 0 of 24
     - 0 of 12
   * -
     - ``iif_cb``: iif
     - 5 of 12
     - 1 of 12
     - 0 of 2
     - 0 of 24
     - 0 of 12
   * -
     - ``mtbf_cb``: mtbf
     - 0 of 12
     - 0 of 12
     - 1 of 2
     - 0 of 24
     - 0 of 12
   * -
     - ``next_failure_mean_cb``
     - 1 of 4
     - 1 of 4
     - 0 of 1
     - 0 of 8
     - 0 of 4
   * -
     - ``next_failure_qf_cb``
     - 1 of 5
     - 1 of 5
     - 0 of 1
     - 0 of 10
     - 0 of 5
   * -
     - ``next_failure_sf_cb``
     - 1 of 12
     - 0 of 12
     -
     - 0 of 24
     - 0 of 12
   * -
     - ``param_cb``
     - 6 of 12
     - 0 of 12
     - 1 of 1
     - 0 of 24
     - 0 of 12
   * -
     - ``release_time_cb``
     - 1 of 7
     - 0 of 7
     -
     - 0 of 14
     - 0 of 7
   * -
     - ``remaining_faults_cb``: remaining_faults
     - 1 of 7
     - 0 of 7
     -
     - 0 of 14
     - 0 of 7
   * -
     - ``time_to_intensity_cb``
     - 1 of 10
     - 0 of 10
     -
     - 0 of 20
     - 0 of 10
   * -
     - ``time_to_reliability_cb``
     - 1 of 10
     - 0 of 10
     -
     - 0 of 20
     - 0 of 10
   * - ``ProportionalIntensityModel`` (2)
     - ``cif_cb``: cif
     - 0 of 2
     - 0 of 2
     -
     - 0 of 4
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 0 of 2
     - 0 of 2
     -
     - 0 of 4
     - 0 of 2
   * -
     - ``param_cb``
     - 0 of 2
     - 0 of 2
     -
     - 0 of 4
     - 0 of 2
   * - ``RecurrentCoxFrailtyModel`` (2)
     - ``cif_cb``: cif
     - 0 of 2
     -
     -
     - 0 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 0 of 2
     - 0 of 2
     -
     - 0 of 2
     - 0 of 2
   * - ``RecurrentCoxModel`` (4)
     - ``cif_cb``: cif
     - 2 of 4
     -
     -
     - 0 of 4
     -
   * -
     - ``param_cb``
     - 1 of 4
     -
     -
     - 1 of 4
     - 0 of 4
   * - ``RenewalModel`` (5)
     - ``next_failure_qf_cb``
     - 1 of 5
     - 1 of 5
     -
     - 0 of 10
     - 0 of 5
   * -
     - ``next_failure_sf_cb``
     - 1 of 5
     - 1 of 5
     -
     - 0 of 10
     - 0 of 5
   * -
     - ``param_cb``
     - 0 of 5
     - 0 of 5
     -
     - 0 of 10
     - 0 of 5
   * - ``RenewalRegressionModel`` (5)
     - ``next_failure_qf_cb``
     - 0 of 5
     - 0 of 5
     -
     - 0 of 10
     - 0 of 5
   * -
     - ``next_failure_sf_cb``
     - 0 of 5
     - 0 of 5
     -
     - 0 of 10
     - 0 of 5
   * -
     - ``param_cb``
     - 0 of 5
     - 0 of 5
     -
     - 0 of 10
     - 0 of 5
   * - ``SharedFrailtyModel`` (6)
     - ``cif_cb``: cif
     - 1 of 6
     - 0 of 6
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``iif_cb``: iif
     - 0 of 6
     - 0 of 6
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``mcf_cb``: mcf
     - 0 of 6
     - 0 of 6
     -
     - 0 of 6
     - 0 of 6
   * -
     - ``param_cb``
     - 2 of 6
     - 1 of 6
     -
     - 0 of 6
     - 0 of 6
   * - ``TerminalMCF`` (1)
     - ``mcf_cb``: mcf
     - 0 of 1
     -
     -
     - 0 of 1
     -

Multistate / competing risks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - BCa
   * - ``CompetingRisks`` (4)
     - ``cb``: Hf
     - 2 of 3
     -
     - 0 of 3
     -
   * -
     - ``cb``: cif
     - 1 of 4
     -
     - 0 of 4
     -
   * -
     - ``cb``: ff, sf
     - 2 of 4
     -
     - 0 of 4
     -
   * -
     - ``rmtl``
     - 1 of 3
     -
     - 0 of 3
     -
   * - ``CompetingRisksFrailty`` (2)
     - ``cb``: Hf, ff, sf
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``cb``: cif
     - 0 of 2
     - 0 of 1
     - 0 of 2
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 1 of 2
     - 1 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``quantile_cb``: qf
     - 1 of 2
     - 1 of 2
     - 0 of 2
     - 0 of 2
   * - ``CompetingRisksProportionalHazards`` (2)
     - ``cb``: Hf, ff
     -
     -
     - 0 of 1
     -
   * -
     - ``cb``: cif
     - 0 of 1
     -
     - 1 of 2
     -
   * -
     - ``cb``: sf
     - 0 of 1
     -
     - 0 of 2
     - 0 of 1
   * -
     - ``param_cb``
     - 0 of 2
     - 0 of 1
     - 0 of 2
     - 0 of 2
   * - ``DiscreteTimeCompetingRisksModel`` (2)
     - ``cb``: Hf, cif, ff, hf, sf
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 1 of 2
     - 1 of 2
     - 1 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * - ``DiscreteTimeMultiState`` (3)
     - ``cb``: occupancy
     - 1 of 3
     - 0 of 3
     - 1 of 3
     - 0 of 3
   * -
     - ``length_of_stay_cb``: length_of_stay
     - 1 of 3
     - 0 of 3
     - 1 of 3
     - 0 of 3
   * -
     - ``param_cb``
     - 0 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``probability_of_reaching_cb``: probability_of_reaching
     - 1 of 3
     - 0 of 3
     - 1 of 3
     - 0 of 3
   * - ``FineGrayModel`` (4)
     - ``cb``: cif
     - 4 of 4
     -
     - 2 of 4
     -
   * -
     - ``cb``: sf
     - 0 of 4
     -
     - 0 of 4
     -
   * -
     - ``param_cb``
     - 1 of 4
     -
     - 1 of 4
     - 0 of 4
   * - ``MultiState`` (1)
     - ``cb``: occupancy
     - 1 of 1
     -
     - 0 of 1
     -
   * - ``MultiStateProportionalHazards`` (3)
     - ``cb``: occupancy
     - 2 of 2
     -
     - 1 of 3
     -
   * - ``PanelMultiState`` (2)
     - ``cb``: occupancy
     - 2 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 2 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``sojourn_cb``
     - 2 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * - ``PanelMultiStateRegression`` (3)
     - ``cb``: occupancy
     - 0 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``param_cb``
     - 0 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``sojourn_cb``
     - 0 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * - ``ParametricCompetingRisks`` (2)
     - ``cb``: Hf, cif, ff
     - 1 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``cb``: sf
     - 1 of 2
     - 1 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 1 of 2
     - 1 of 2
     - 1 of 2
     - 0 of 2
   * -
     - ``mean_cb``
     - 1 of 2
     - 1 of 2
     - 1 of 2
     - 0 of 2
   * -
     - ``quantile_cb``: qf
     - 1 of 2
     - 1 of 2
     - 1 of 2
     - 0 of 2
   * -
     - ``rmtl``
     - 1 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * - ``ParametricCompetingRisksRegression`` (2)
     - ``cb``: Hf, cif, ff, sf
     - 0 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``iif_cb``: iif
     - 1 of 2
     - 1 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``mean_cb``
     - 1 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``quantile_cb``: qf
     - 1 of 2
     - 1 of 2
     - 0 of 2
     - 0 of 2
   * - ``ParametricMultiState`` (4)
     - ``cb``: occupancy
     - 2 of 4
     - 0 of 4
     - 0 of 4
     - 0 of 4
   * -
     - ``length_of_stay_cb``: length_of_stay
     - 1 of 4
     - 0 of 4
     - 0 of 4
     - 0 of 4
   * -
     - ``param_cb``
     - 1 of 4
     - 1 of 4
     - 1 of 4
     - 0 of 4
   * - ``ParametricMultiStateRegression`` (3)
     - ``cb``: occupancy
     - 1 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``length_of_stay_cb``: length_of_stay
     - 0 of 3
     - 0 of 3
     - 0 of 3
     - 0 of 3
   * -
     - ``param_cb``
     - 1 of 3
     - 1 of 3
     - 1 of 3
     - 0 of 3
   * - ``ParametricPanelMultiState`` (1)
     - ``cb``: occupancy
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``length_of_stay_cb``: length_of_stay
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
   * - ``ParametricPanelMultiStateRegression`` (1)
     - ``cb``: occupancy
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``length_of_stay_cb``: length_of_stay
     - 0 of 1
     - 0 of 1
     - 0 of 1
     - 0 of 1
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1

Copulas / multivariate
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - BCa
   * - ``BivariateNonParametric`` (3)
     - ``cb``: ff
     - 0 of 3
     -
     - 0 of 3
     -
   * -
     - ``cb``: sf
     - 3 of 3
     -
     - 1 of 3
     -
   * -
     - ``kendall_tau_cb``
     -
     -
     - 0 of 3
     -
   * - ``BivariateTurnbullModel`` (1)
     - ``cb``: ff, sf
     -
     -
     - 0 of 1
     -
   * - ``CopulaModel`` (19)
     - ``cb``: ff
     - 0 of 16
     - 0 of 1
     - 0 of 17
     -
   * -
     - ``cb``: sf
     - 14 of 16
     - 0 of 1
     - 1 of 17
     - 0 of 17
   * -
     - ``kendall_tau_cb``
     - 0 of 10
     - 0 of 1
     - 0 of 10
     - 0 of 10
   * -
     - ``param_cb``
     - 16 of 19
     - 0 of 1
     - 1 of 19
     - 0 of 19
   * -
     - ``spearman_rho_cb``
     - 0 of 10
     - 0 of 1
     - 0 of 10
     - 0 of 10
   * - ``CopulaRegressionModel`` (2)
     - ``cb``: ff
     - 0 of 2
     -
     -
     -
   * -
     - ``cb``: sf
     - 2 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``kendall_tau_cb``
     - 1 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``param_cb``
     - 2 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2
   * -
     - ``spearman_rho_cb``
     - 1 of 2
     - 0 of 2
     - 0 of 2
     - 0 of 2

Degradation
~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - BCa
     - Only one
   * - ``DegradationModel`` (3)
     - ``cb``: Hf, ff, sf
     - 1 of 3
     -
     - 0 of 3
     - 0 of 3
     -
   * -
     - ``induced_cb``: induced_ff
     - 0 of 1
     - 0 of 2
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``predict_rul``
     -
     -
     -
     -
     - 1 of 3
   * -
     - ``quantile_cb``: qf
     - 1 of 3
     -
     - 0 of 3
     - 0 of 3
     -
   * - ``DestructiveDegradationModel`` (1)
     - ``cb``: Hf
     - 1 of 1
     - 1 of 1
     -
     -
     -
   * -
     - ``cb``: ff, sf
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``mean_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``quantile_cb``: qf
     - 1 of 1
     - 1 of 1
     - 1 of 1
     - 0 of 1
     -
   * - ``GammaProcessModel`` (1)
     - ``cb``: Hf
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``cb``: ff, sf
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``mean_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``predict_rul``
     -
     -
     -
     -
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     - 1 of 1
     - 1 of 1
     - 1 of 1
     - 0 of 1
     -
   * - ``WienerProcessModel`` (1)
     - ``cb``: Hf
     - 1 of 1
     - 1 of 1
     -
     - 0 of 1
     -
   * -
     - ``cb``: ff, sf
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``mean_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``param_cb``
     - 1 of 1
     - 1 of 1
     - 0 of 1
     - 0 of 1
     -
   * -
     - ``predict_rul``
     -
     -
     -
     -
     - 0 of 1
   * -
     - ``quantile_cb``: qf
     - 1 of 1
     - 1 of 1
     - 1 of 1
     - 0 of 1
     -

Bayesian
~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Credible
   * - ``BayesianCauseSpecific`` (1)
     - ``cri``: cif, iif, mtbf
     - 0 of 1
   * -
     - ``param_cri``
     - 0 of 1
   * - ``BayesianCompetingRisks`` (2)
     - ``cri``: cif, ff, sf
     - 1 of 2
   * -
     - ``param_cri``
     - 1 of 2
   * -
     - ``quantile_cri``: qf
     - 1 of 2
   * - ``BayesianCompetingRisksRegression`` (1)
     - ``cri``: cif, ff, sf
     - 0 of 1
   * -
     - ``param_cri``
     - 0 of 1
   * -
     - ``quantile_cri``: qf
     - 0 of 1
   * - ``BayesianCox`` (1)
     - ``cri``: Hf
     - 0 of 1
   * -
     - ``cri``: ff, sf
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * -
     - ``quantile_cri``: qf
     - 0 of 1
   * - ``BayesianFrailty`` (1)
     - ``cri``: Hf, df, ff, sf
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * -
     - ``quantile_cri``: qf
     - 1 of 1
   * - ``BayesianJelinskiMoranda`` (1)
     - ``cri``: cif, iif
     - 1 of 1
   * -
     - ``current_rate_cri``
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * -
     - ``quantile_cri``
     - 1 of 1
   * -
     - ``remaining_faults_cri``
     - 1 of 1
   * - ``BayesianLittlewoodVerrall`` (1)
     - ``cri``: next_failure_sf
     - 1 of 1
   * -
     - ``current_rate_cri``
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * -
     - ``quantile_cri``
     - 1 of 1
   * - ``BayesianMixtureCure`` (2)
     - ``cri``: Hf, df, ff, sf
     - 2 of 2
   * -
     - ``param_cri``
     - 2 of 2
   * -
     - ``quantile_cri``: qf
     - 2 of 2
   * - ``BayesianMultiState`` (1)
     - ``length_of_stay_cri``: length_of_stay
     - 0 of 1
   * -
     - ``occupancy_cri``: occupancy
     - 0 of 1
   * -
     - ``param_cri``
     - 0 of 1
   * - ``BayesianMultiStateRegression`` (1)
     - ``length_of_stay_cri``: length_of_stay
     - 0 of 1
   * -
     - ``occupancy_cri``: occupancy
     - 0 of 1
   * -
     - ``param_cri``
     - 0 of 1
   * - ``BayesianPanelMultiState`` (1)
     - ``length_of_stay_cri``: length_of_stay
     - 1 of 1
   * -
     - ``occupancy_cri``: occupancy
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * - ``BayesianPanelMultiStateRegression`` (1)
     - ``length_of_stay_cri``: length_of_stay
     - 1 of 1
   * -
     - ``occupancy_cri``: occupancy
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * - ``BayesianParametric`` (2)
     - ``cri``: Hf, df, ff, sf
     - 2 of 2
   * -
     - ``mean_cri``
     - 2 of 2
   * -
     - ``param_cri``
     - 2 of 2
   * -
     - ``quantile_cri``: qf
     - 2 of 2
   * - ``BayesianProportionalIntensity`` (1)
     - ``cri``: cif, iif, mtbf
     - 1 of 1
   * -
     - ``mtbf_cri``
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * - ``BayesianRecurrence`` (2)
     - ``cri``: cif, iif, mtbf
     - 2 of 2
   * -
     - ``mtbf_cri``
     - 2 of 2
   * -
     - ``param_cri``
     - 2 of 2
   * - ``BayesianRegression`` (5)
     - ``cri``: Hf, df
     - 4 of 5
   * -
     - ``cri``: ff, sf
     - 5 of 5
   * -
     - ``param_cri``
     - 4 of 5
   * -
     - ``quantile_cri``: qf
     - 4 of 5
   * - ``BayesianRenewal`` (4)
     - ``param_cri``
     - 4 of 4
   * - ``BayesianRoystonParmar`` (1)
     - ``cri``: Hf, df
     - 0 of 1
   * -
     - ``cri``: ff, sf
     - 1 of 1
   * -
     - ``param_cri``
     - 0 of 1
   * -
     - ``quantile_cri``: qf
     - 0 of 1
   * - ``BayesianZeroInflated`` (1)
     - ``cri``: Hf, df, ff, sf
     - 1 of 1
   * -
     - ``param_cri``
     - 1 of 1
   * -
     - ``quantile_cri``: qf
     - 1 of 1

Other
~~~~~

.. list-table::
   :header-rows: 1

   * - Model
     - Bound
     - Wald
     - Likelihood ratio
     - Bootstrap
     - BCa
     - Credible
     - Only one
   * - ``BayesianDegradation`` (1)
     - ``cri``: ff, sf
     -
     -
     -
     -
     - 1 of 1
     -
   * -
     - ``param_cri``
     -
     -
     -
     -
     - 1 of 1
     -
   * -
     - ``predict_rul``
     -
     -
     -
     -
     -
     - 1 of 1
   * -
     - ``quantile_cri``
     -
     -
     -
     -
     - 1 of 1
     -
   * - ``JointModel`` (13)
     - ``cb``: ff, sf
     - 0 of 13
     - 0 of 13
     - 0 of 13
     - 0 of 13
     -
     -
   * -
     - ``param_cb``
     - 5 of 13
     - 0 of 13
     - 0 of 13
     - 0 of 13
     -
     -
   * -
     - ``quantile_cb``: qf
     - 1 of 13
     - 0 of 13
     - 0 of 13
     - 0 of 13
     -
     -

The studies
-----------

What each study declares, by its file in ``surpyval/tests/calibration``: the model of the conformance suite, the bounds and their ``method=``.

``test_coverage_aalen``
   - AalenAdditive: ``cumulative_coefficients_cb`` (wald)

``test_coverage_additive_hazards_lr``
   - WeibullAH: ``param_cb``, ``cb:sf``, ``cb:hf`` (lr); n = 200
   - WeibullAH: ``param_cb``, ``cb:sf``, ``cb:hf`` (lr); n = 40
   - WeibullAH: ``param_cb`` (lr); a coefficient of 0 with shape 2, n = 200: a shortfall is expected
   - WeibullAH: ``param_cb`` (lr); a coefficient of 0 with shape 2, n = 40: a shortfall is expected
   - ExponentialAH: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (lr)

``test_coverage_bootstrap``
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bca)
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bca)

``test_coverage_cause_frailty``
   - CauseSpecificFrailty: ``param_cb``, ``cif_cb:cif``, ``total_cif_cb:total_cif``, ``correlation_cb`` (wald)
   - CauseSpecificFrailty: ``param_cb`` (lr); theta
   - CauseSpecificFrailty: ``correlation_cb`` (lr)

``test_coverage_cause_rates``
   - DiscreteTimeCompetingRisks: ``iif_cb:iif`` (wald)
   - DiscreteTimeCompetingRisks: ``iif_cb:iif`` (lr)
   - DiscreteTimeCompetingRisks: ``iif_cb:iif`` (bootstrap)
   - CompetingRisksFrailty: ``quantile_cb:qf``, ``iif_cb:iif`` (wald)
   - CompetingRisksFrailty: ``quantile_cb:qf``, ``iif_cb:iif`` (lr)

``test_coverage_competing_risks_interval``
   - ParametricCompetingRisks[interval]: ``cb:cif``, ``cb:sf`` (wald)
   - ParametricCompetingRisks[interval]: ``cb:sf`` (lr); the net survival of each cause

``test_coverage_copula``
   - ClaytonCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - ClaytonCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - ClaytonCopula: ``param_cb``, ``cb:sf`` (wald); right-censored pairs
   - GumbelCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - GumbelCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - FrankCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - FrankCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - GaussianCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - GaussianCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - JoeCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - JoeCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - AMHCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - AMHCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - StudentTCopula: ``param_cb``, ``cb:sf`` (wald); how='IFM'
   - StudentTCopula: ``param_cb``, ``cb:sf`` (wald); how='MLE'
   - ClaytonCopula[margins=KaplanMeier]: ``param_cb`` (wald)
   - ClaytonCopula[margins=KaplanMeier]: ``param_cb``, ``cb:sf`` (bootstrap)

``test_coverage_copula_nd``
   - GaussianCopula[D=3]: ``param_cb``, ``cb:sf`` (wald)
   - GaussianCopula[D=3,exchangeable]: ``param_cb``, ``cb:sf`` (wald)
   - StudentTCopula[D=3]: ``param_cb``, ``cb:sf`` (wald)
   - ClaytonCopula[D=3]: ``param_cb``, ``cb:sf`` (wald)
   - GumbelCopula[D=3]: ``param_cb``, ``cb:sf`` (wald)
   - FrankCopula[D=3]: ``param_cb``, ``cb:sf`` (wald)
   - JoeCopula[D=3]: ``param_cb``, ``cb:sf`` (wald)

``test_coverage_copula_regression``
   - CopulaRegression: ``param_cb``, ``cb:sf``, ``kendall_tau_cb``, ``spearman_rho_cb`` (wald)
   - CopulaRegression[dependence]: ``param_cb``, ``cb:sf`` (wald)

``test_coverage_cox_aalen``
   - CoxAalen: ``param_cb``, ``cumulative_coefficients_cb`` (wald)

``test_coverage_cox_coefficients``
   - CoxPH: ``param_cb``, ``quantile_cb:qf`` (wald)
   - CoxPH: ``param_cb`` (lr)
   - CoxPH: ``param_cb``, ``quantile_cb:qf`` (bootstrap)

``test_coverage_cox_mixed_effects``
   - CoxMixedEffects: ``param_cb`` (wald); the coefficient
   - CoxMixedEffects: ``variance_cb`` (default)

``test_coverage_cox_npmle``
   - CoxPH[interval, causes]: ``param_cb`` (wald); with delayed entry

``test_coverage_cox_sampled``
   - CoxPH[case-cohort]: ``cb:sf`` (wald)
   - CoxPH[nested case-control]: ``cb:sf`` (wald)

``test_coverage_cured_share``
   - PromotionTime(Weibull): ``param_cb`` (wald); everyone followed past every life; with a short follow-up it falls short, a known failure
   - PromotionTime(Weibull): ``param_cb`` (lr)

``test_coverage_curve_quantiles``
   - CoxAalen: ``quantile_cb:qf`` (wald)
   - DegradationAnalysis[linear]: ``quantile_cb:qf`` (wald)
   - WeibullJointPH: ``quantile_cb:qf`` (wald)
   - FineGray: ``param_cb`` (wald)
   - AndersenGill: ``param_cb`` (wald)
   - CoxAalen: ``quantile_cb:qf`` (bootstrap)
   - FineGray: ``param_cb`` (bootstrap)
   - AndersenGill: ``param_cb`` (bootstrap)

``test_coverage_dabrowska``
   - Dabrowska: ``cb:sf`` (wald)
   - Dabrowska: ``cb:sf`` (bootstrap)

``test_coverage_dabrowska_pc_ly``
   - Dabrowska[prentice-cai]: ``cb:sf`` (wald)
   - Dabrowska[lin-ying]: ``cb:sf`` (wald)

``test_coverage_degradation``
   - DegradationAnalysis[linear]: ``cb:sf`` (wald)
   - DegradationAnalysis[linear]: ``predict_rul`` (default); the interval of the failure time

``test_coverage_degradation_bayes``
   - DegradationAnalysis[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``quantile_cri`` (credible)
   - DegradationAnalysis[bayes]: ``predict_rul`` (default); the interval of the failure time

``test_coverage_degradation_life``
   - WienerProcess: ``quantile_cb:qf``, ``mean_cb`` (wald)
   - GammaProcess: ``quantile_cb:qf``, ``mean_cb`` (wald)
   - WienerProcess: ``quantile_cb:qf``, ``mean_cb`` (lr)
   - GammaProcess: ``quantile_cb:qf``, ``mean_cb`` (lr)
   - DestructiveDegradation: ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (wald)
   - DestructiveDegradation: ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (lr)
   - WienerProcess: ``quantile_cb:qf`` (bootstrap)
   - GammaProcess: ``quantile_cb:qf`` (bootstrap)
   - DestructiveDegradation: ``quantile_cb:qf`` (bootstrap)

``test_coverage_degradation_processes``
   - WienerProcess: ``cb:sf``, ``param_cb`` (wald)
   - WienerProcess: ``cb:sf``, ``param_cb`` (lr)
   - GammaProcess: ``cb:sf``, ``param_cb`` (wald)
   - GammaProcess: ``cb:sf``, ``param_cb`` (lr)
   - DestructiveDegradation: ``cb:sf`` (wald)
   - DestructiveDegradation: ``cb:sf`` (lr)

``test_coverage_distributional``
   - WeibullDistributional: ``cb:sf``, ``param_cb`` (wald)
   - WeibullDistributional: ``param_cb`` (lr); two of the three coefficients
   - WeibullDistributional: ``param_cb`` (bootstrap); one coefficient, on the shape
   - LogNormalDistributional: ``param_cb`` (wald)

``test_coverage_equivalence``
   - WeibullEquivalence: ``param_cb``, ``cb_at_usage``, ``quantile_cb_at_usage`` (wald)
   - WeibullEquivalence: ``param_cb`` (lr); the parameter k

``test_coverage_everyday_curves``
   - KaplanMeier: ``median_cb``, ``quantile_cb:qf``, ``mean_cb``, ``rmst`` (wald)
   - KaplanMeier: ``median_cb``, ``quantile_cb:qf``, ``mean_cb``, ``rmst`` (lr)
   - CoxPH: ``cb:sf`` (wald)
   - CoxPH[strata]: ``cb:sf`` (wald)
   - AalenAdditive: ``cb:sf`` (wald)
   - CoxAalen: ``cb:sf`` (wald)
   - CompetingRisks[Nelson-Aalen]: ``cb:sf`` (wald)
   - CompetingRisks[Kaplan-Meier]: ``cb:sf`` (wald)
   - MultiState: ``cb:occupancy`` (wald)
   - MultiStateProportionalHazards: ``cb:occupancy`` (wald)
   - NonParametricCounting: ``mcf_cb:mcf`` (wald)
   - CauseSpecificMCF: ``mcf_cb:mcf`` (wald)
   - CauseSpecificAndersenGill: ``cif_cb:cif``, ``total_cif_cb:total_cif`` (wald)

``test_coverage_exact``
   - Exponential[complete]: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - Rayleigh: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - Weibull[complete]: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - Normal: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - Uniform: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - LogNormal[complete]: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - Gumbel[complete]: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact)
   - Poisson: ``param_cb`` (exact)
   - HPP: ``param_cb`` (exact)

``test_coverage_extra_parameters``
   - Weibull[lfp]: ``param_cb``, ``cb:sf`` (lr)
   - Weibull[lfp]: ``param_cb``, ``cb:sf`` (lr); the true lfp_p at 1
   - Weibull[zi]: ``param_cb``, ``cb:sf`` (lr)
   - Weibull[offset]: ``param_cb``, ``cb:sf`` (lr)
   - Weibull[lfp]: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - Weibull[zi]: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - LogNormal[lfp]: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bootstrap); a recorded shortfall
   - Weibull[lfp]: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bca); the true lfp_p at 1
   - LogNormal[lfp]: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (bca)

``test_coverage_fine_gray_cif_strata_cluster``
   - FineGray[strata]: ``cb:cif`` (wald)
   - FineGray[strata]: ``cb:cif`` (wald); strata_censoring='common'
   - FineGray[cluster]: ``cb:cif`` (wald)

``test_coverage_fine_gray_entry``
   - FineGray[tl]: ``cb:cif`` (wald)
   - FineGray[tl]: ``cb:cif`` (bootstrap)

``test_coverage_first_failure``
   - ParametricCompetingRisks: ``quantile_cb:qf``, ``mean_cb``, ``iif_cb:iif`` (wald)
   - ParametricCompetingRisks: ``quantile_cb:qf``, ``mean_cb``, ``iif_cb:iif`` (lr)
   - ParametricCompetingRisks: ``quantile_cb:qf``, ``mean_cb``, ``iif_cb:iif`` (bootstrap)
   - ParametricCompetingRisksRegression: ``quantile_cb:qf``, ``mean_cb``, ``iif_cb:iif`` (wald)
   - ParametricCompetingRisksRegression: ``quantile_cb:qf``, ``iif_cb:iif`` (lr)

``test_coverage_frailty_curves``
   - WeibullFrailty: ``cb:sf``, ``cb:hf``, ``quantile_cb:qf``, ``cs_cb``, ``kendall_tau_cb`` (wald)
   - WeibullFrailty: ``cb:sf``, ``cb:hf``, ``quantile_cb:qf``, ``cs_cb``, ``kendall_tau_cb`` (lr)
   - WeibullFrailty: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)

``test_coverage_gamma_lognormal``
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); truncated data
   - Gamma: ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Gamma: ``rmst_cb``, ``mrl_cb:mrl`` (lr); right data
   - Gamma: ``rmst_cb``, ``mrl_cb:mrl``, ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); interval data
   - Gamma: ``rmst_cb``, ``mrl_cb:mrl``, ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); truncated data
   - LogNormal: ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - LogNormal: ``rmst_cb``, ``mrl_cb:mrl`` (lr); right data
   - LogNormal: ``rmst_cb``, ``mrl_cb:mrl``, ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); interval data
   - LogNormal: ``rmst_cb``, ``mrl_cb:mrl``, ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); truncated data
   - LogNormal[complete]: ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); right data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); truncated data
   - LogNormal: ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); right data
   - LogNormal[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data

``test_coverage_generalized_gamma``
   - GeneralizedGamma: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (wald)
   - GeneralizedGamma: ``param_cb`` (lr)

``test_coverage_ghosh_lin``
   - GhoshLin: ``param_cb``, ``mcf_cb:mcf`` (wald)
   - GhoshLin: ``param_cb``, ``mcf_cb:mcf`` (bootstrap)

``test_coverage_growth_answers``
   - GoelOkumoto: ``remaining_faults_cb:remaining_faults``, ``next_failure_sf_cb``, ``time_to_intensity_cb``, ``time_to_reliability_cb``, ``release_time_cb`` (wald)

``test_coverage_guaranteed``
   - Weibull: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (guaranteed)
   - Weibull[complete]: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (guaranteed)

``test_coverage_interval_cox``
   - IntervalCoxPH: ``param_cb`` (wald)
   - IntervalCoxPH: ``param_cb`` (lr)

``test_coverage_joint``
   - WeibullJointPH: ``param_cb`` (wald); the intervals of summary(), which are param_cb's

``test_coverage_joint_causes``
   - WeibullJointPH[causes]: ``param_cb`` (wald); the intervals of summary(), which are param_cb's

``test_coverage_joint_frailty``
   - JointFrailty: ``param_cb``, ``sf_cb:sf``, ``mcf_cb:mcf`` (wald)
   - JointFrailty: ``param_cb`` (lr); theta and alpha

``test_coverage_joint_lag``
   - WeibullJointPH[lag]: ``param_cb`` (wald); the intervals of summary(), which are param_cb's

``test_coverage_joint_marker_causes``
   - WeibullJointPH[markers+causes]: ``param_cb`` (wald); the intervals of summary(), which are param_cb's

``test_coverage_joint_unknown_modes``
   - WeibullJointPH[causes]: ``param_cb`` (wald); the intervals of summary(), which are param_cb's; some modes unknown

``test_coverage_joint_weight``
   - WeibullJointPH[weight]: ``param_cb`` (wald); the intervals of summary(), which are param_cb's

``test_coverage_landmark``
   - LandmarkCox: ``cb:ff`` (wald)

``test_coverage_laplace``
   - Weibull[bayes]: ``param_cri``, ``quantile_cri:qf`` (credible); the Laplace engine

``test_coverage_laplace_families``
   - WeibullDistributional[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf`` (credible)
   - WeibullZeroInflated[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf``, ``doa_cri`` (credible)
   - WeibullPromotionTimeCure[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf``, ``cure_cri`` (credible)
   - WeibullFrailty[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf`` (credible)
   - RoystonParmar[bayes]: ``cri:sf`` (credible)
   - RoystonParmarPH[bayes]: ``cri:sf`` (credible)

``test_coverage_laplace_frailty``
   - WeibullFrailty[inverse_gaussian]: ``param_cb`` (wald)
   - WeibullFrailty[positive_stable]: ``param_cb`` (wald)
   - CoxFrailty[inverse_gaussian]: ``param_cb`` (wald)
   - CoxFrailty[positive_stable]: ``param_cb`` (wald)
   - CrowAMSAA[frailty=inverse_gaussian]: ``param_cb`` (wald)

``test_coverage_laplace_regression``
   - WeibullPH[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf`` (credible)
   - WeibullPO[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf`` (credible)
   - ExponentialAH[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf`` (credible)

``test_coverage_life_summaries``
   - MixtureModel: ``mean_cb``, ``cs_cb`` (wald)
   - MixtureModel: ``mean_cb``, ``cs_cb`` (lr)
   - RoystonParmar: ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (wald)
   - RoystonParmar: ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (lr)
   - WeibullEquivalence: ``mean_cb_at_usage`` (wald)
   - WeibullEquivalence: ``mean_cb_at_usage`` (lr)
   - RoystonParmar: ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (bootstrap)
   - WeibullEquivalence: ``mean_cb_at_usage`` (bootstrap)

``test_coverage_mcf_few_items``
   - NonParametricCounting: ``mcf_cb:mcf`` (wald); 3 to 30 items, and ages where few are still watched; the default (jackknife, t on its count), (B), (H) and variance='robust'
   - NonParametricCounting: ``mcf_cb:mcf`` (wald); a long stretch watched by 2 to 5 of 5 to 30 items
   - NonParametricCounting: ``mcf_cb:mcf`` (wald); 10 or 30 items with staggered ends, gamma rates of variance 0.5 and 2

``test_coverage_mixture_cure``
   - WeibullMixtureCure: ``cb:sf``, ``param_cb`` (wald)

``test_coverage_mixture_cure_bayes``
   - WeibullMixtureCure[bayes]: ``param_cri``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``quantile_cri:qf`` (credible)

``test_coverage_multistate_cox``
   - MultiStateProportionalHazards[shared]: ``cb:occupancy`` (wald)

``test_coverage_multistate_cox_reset``
   - MultiStateProportionalHazards[reset]: ``cb:occupancy`` (bootstrap)

``test_coverage_multistate_discrete``
   - DiscreteTimeMultiState[free]: ``cb:occupancy``, ``length_of_stay_cb:length_of_stay``, ``probability_of_reaching_cb:probability_of_reaching`` (wald)
   - DiscreteTimeMultiState[free]: ``cb:occupancy``, ``length_of_stay_cb:length_of_stay``, ``probability_of_reaching_cb:probability_of_reaching`` (bootstrap)

``test_coverage_multistate_panel``
   - PanelMultiState: ``param_cb``, ``cb:occupancy``, ``sojourn_cb`` (wald)

``test_coverage_multistate_panel_misclassification``
   - PanelMultiState[misclassification]: ``param_cb``, ``cb:occupancy``, ``sojourn_cb`` (wald)

``test_coverage_multistate_parameters``
   - ParametricMultiState[reset]: ``param_cb`` (wald)
   - ParametricMultiStateRegression[reset]: ``param_cb`` (wald)
   - ParametricMultiState[reset]: ``param_cb`` (lr)
   - ParametricMultiStateRegression[reset]: ``param_cb`` (lr)
   - ParametricPanelMultiState: ``param_cb`` (wald)
   - ParametricPanelMultiStateRegression: ``param_cb`` (wald)
   - ParametricPanelMultiState: ``param_cb`` (lr)
   - ParametricPanelMultiStateRegression: ``param_cb`` (lr)
   - ParametricMultiState[reset]: ``param_cb`` (bootstrap)
   - ParametricMultiStateRegression[reset]: ``param_cb`` (bootstrap)

``test_coverage_multistate_parametric``
   - ParametricMultiState: ``cb:occupancy`` (wald)
   - ParametricMultiStateRegression: ``cb:occupancy`` (wald)

``test_coverage_nested_frailty``
   - CrowAMSAA[frailty=gamma,nested]: ``param_cb``, ``cif_cb:cif`` (wald)
   - CrowAMSAA[frailty=gamma,nested]: ``param_cb`` (lr); theta_cluster and theta_item
   - CrowAMSAA[frailty=gamma,nested]: ``cif_cb:cif`` (lr)

``test_coverage_new_families``
   - Gompertz: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (wald)
   - InverseGaussian: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb`` (wald)
   - Gompertz: ``param_cb`` (lr)
   - InverseGaussian: ``param_cb`` (lr)
   - GeneralizedF: ``param_cb`` (lr)
   - GeneralizedF: ``param_cb`` (wald); a recorded shortfall

``test_coverage_next_failure``
   - CrowAMSAA: ``next_failure_qf_cb``, ``next_failure_mean_cb`` (wald); the median time to the next failure, and the mean, of one system at the end of its test
   - CrowAMSAA: ``next_failure_qf_cb``, ``next_failure_mean_cb`` (lr); the median time to the next failure, and the mean, of one system at the end of its test

``test_coverage_next_failure_bounds``
   - LittlewoodVerrall: ``next_failure_sf_cb``, ``next_failure_qf_cb``, ``current_rate_cb``, ``mtbf_cb`` (lr)
   - LittlewoodVerrall: ``next_failure_sf_cb``, ``next_failure_qf_cb``, ``current_rate_cb``, ``mtbf_cb`` (wald)
   - LittlewoodVerrall: ``next_failure_sf_cb`` (parametric_bootstrap)
   - GeneralizedRenewal: ``next_failure_sf_cb``, ``next_failure_qf_cb`` (lr)
   - GeneralizedRenewal: ``next_failure_sf_cb``, ``next_failure_qf_cb`` (wald)

``test_coverage_nonparametric``
   - KaplanMeier: ``cb:sf`` (wald)
   - KaplanMeier: ``cb:sf`` (wald); every other bound_type
   - NelsonAalen: ``cb:sf`` (wald)
   - FlemingHarrington: ``cb:sf`` (wald)
   - KaplanMeier: ``cb:sf`` (lr)
   - NelsonAalen: ``cb:sf`` (lr)
   - FlemingHarrington: ``cb:sf`` (lr)
   - Turnbull: ``cb:sf`` (lr)
   - KaplanMeier: ``band:sf`` (hall-wellner)
   - KaplanMeier: ``band:sf`` (nair)
   - KaplanMeier: ``band:sf`` (bootstrap)
   - CompetingRisks[Nelson-Aalen]: ``cb:cif``, ``rmtl`` (wald)
   - ParametricCompetingRisks: ``rmtl`` (wald)

``test_coverage_panel_count``
   - PanelCountMCF: ``mcf_cb:mcf`` (bootstrap)
   - PanelCountRegression: ``param_cb`` (bootstrap); the coefficient

``test_coverage_panel_count_causes``
   - CauseSpecificPanelCountMCF: ``total_mcf_cb:total_mcf`` (bootstrap)
   - CauseSpecificPanelCountRegression: ``total_cif_cb:total_cif`` (bootstrap)

``test_coverage_parametric``
   - LogNormal: ``param_cb``, ``cb:sf`` (lr)
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb`` (wald)
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb`` (wald)
   - Weibull: ``param_cb``, ``cb:sf`` (lr)

``test_coverage_pivotal``
   - Weibull[MPP]: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (pivotal)

``test_coverage_plain_families``
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``rmst_cb``, ``mrl_cb:mrl`` (bca); complete data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - LogNormal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - LogNormal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - GeneralizedGamma: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - GeneralizedGamma: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Gompertz: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Gompertz: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - InverseGaussian: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - InverseGaussian: ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``param_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Gompertz: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - InverseGaussian: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); interval data
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); truncated data
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); interval data
   - LogNormal: ``param_cb``, ``cb:sf``, ``quantile_cb:qf``, ``mean_cb``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); truncated data
   - Weibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Weibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); right data
   - Weibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); interval data
   - Weibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); truncated data
   - Weibull[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Weibull[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Weibull[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); interval data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); truncated data
   - Exponential[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); right data
   - Exponential[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Exponential: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); right data
   - Exponential[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); interval data
   - Gamma: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); truncated data
   - LogNormal[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - LogNormal[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - LogLogistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - LogLogistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - LogLogistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - LogLogistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - ExpoWeibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - ExpoWeibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - BirnbaumSaunders: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - BirnbaumSaunders: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - BirnbaumSaunders: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - BirnbaumSaunders: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - Rayleigh: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Rayleigh: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Rayleigh: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Rayleigh: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (lr); right data
   - Rayleigh: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Normal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Normal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Normal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Normal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - Normal: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); right data
   - Gumbel: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Gumbel: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Gumbel[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Gumbel: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Gumbel: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - Gumbel[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - GumbelLEV: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - GumbelLEV: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - GumbelLEV: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - GumbelLEV: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - Logistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Logistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); right data
   - Logistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Logistic: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); right data
   - Uniform: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Uniform: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bootstrap); complete data
   - Beta: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Beta: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb`` (lr); complete data
   - Beta4: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Poisson: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Poisson: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); right data
   - Poisson: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Poisson: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (lr); right data
   - Geometric: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); complete data
   - Geometric: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); right data
   - Geometric: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (lr); complete data
   - Geometric: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (lr); right data
   - NegativeBinomial: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); complete data
   - NegativeBinomial: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); right data
   - DiscreteWeibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); complete data
   - DiscreteWeibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); right data
   - DiscreteWeibull: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (lr); right data
   - BetaGeometric: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); complete data
   - BetaGeometric: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``mrl_cb:mrl`` (wald); right data
   - Weibull[complete]: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``rmst_cb``, ``mrl_cb:mrl`` (bca); complete data
   - Bernoulli: ``param_cb`` (exact)
   - Bernoulli: ``param_cb`` (wald)
   - Bernoulli: ``param_cb`` (lr)
   - Bernoulli: ``param_cb`` (jeffreys)
   - Binomial: ``param_cb`` (exact)
   - Binomial: ``param_cb`` (wald)
   - Binomial: ``param_cb`` (lr)
   - Binomial: ``param_cb`` (jeffreys)

``test_coverage_promotion_time_cure``
   - WeibullPromotionTimeCure: ``cb:sf``, ``param_cb`` (wald)

``test_coverage_rank_aft``
   - RankAFT: ``param_cb`` (wald)
   - RankAFT[logrank]: ``param_cb`` (wald)

``test_coverage_recurrent``
   - CrowAMSAA: ``cif_cb:cif``, ``iif_cb:iif``, ``param_cb`` (wald)
   - CoxLewis: ``cif_cb:cif``, ``iif_cb:iif``, ``param_cb`` (wald)
   - GoelOkumoto: ``cif_cb:cif``, ``iif_cb:iif``, ``param_cb`` (wald)
   - MusaOkumoto: ``cif_cb:cif``, ``iif_cb:iif``, ``param_cb`` (wald)
   - Duane: ``param_cb`` (wald)
   - CauseSpecificNHPP: ``total_cif_cb:total_cif``, ``total_iif_cb:total_iif`` (wald)
   - CrowAMSAA: ``mtbf_cb:mtbf`` (exact); the two one-sided bounds

``test_coverage_recurrent_cox``
   - AndersenGill: ``cif_cb:cif`` (wald)
   - PrenticeWilliamsPeterson[gap]: ``cif_cb:cif`` (wald)

``test_coverage_regression``
   - FineGray: ``cb:cif`` (wald)
   - FineGray: ``cb:cif`` (bootstrap)
   - ProportionalOdds: ``param_cb`` (wald)
   - WeibullPH: ``param_cb`` (wald)
   - WeibullAFT: ``param_cb`` (wald)
   - LogNormalAFT: ``param_cb`` (wald)
   - WeibullPO: ``param_cb`` (wald)
   - WeibullAH: ``param_cb`` (wald)
   - WeibullAFT: ``cb:sf`` (wald); at an extrapolated use condition
   - WeibullAFT: ``cb:sf`` (lr); at an extrapolated use condition
   - WeibullAFT: ``cb:sf`` (bootstrap); at an extrapolated use condition

``test_coverage_regression_functions``
   - WeibullPH: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - WeibullAFT: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - LogNormalAFT: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - WeibullPO: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - WeibullAH: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - ExponentialPH: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - GammaPH: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - GammaAFT: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - LogNormalPO: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - ExponentialAH: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - WeibullAL[Power]: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - WeibullAL[InverseExponential]: ``param_cb``, ``cb:sf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``rmst_cb``, ``cs_cb`` (wald)
   - ExponentialPH: ``cb:df`` (lr); near one over the rate, where the Wald bound is too narrow

``test_coverage_relative_survival``
   - RelativeSurvival: ``cb:sf`` (wald)
   - ExcessHazard: ``param_cb`` (wald); the coefficient

``test_coverage_resampled_curves``
   - AdditiveHazards: ``cb:sf``, ``quantile_cb:qf`` (wald)
   - ProportionalOdds: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - BuckleyJames: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - RankAFT: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - AdditiveHazards: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - CompetingRisksProportionalHazards[Cox]: ``cb:cif`` (bootstrap)
   - CoxFrailty: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)
   - CoxMixedEffects: ``cb:sf``, ``quantile_cb:qf`` (bootstrap)

``test_coverage_semimarkov``
   - ParametricMultiState[reset]: ``cb:occupancy``, ``length_of_stay_cb:length_of_stay`` (wald)

``test_coverage_service_ageing``
   - WeibullServiceAgeing: ``param_cb``, ``cb_at_interval``, ``quantile_cb_at_interval``, ``mean_cb_at_interval``, ``interval_effect_cb``, ``ageing_rate_cb`` (wald)
   - WeibullServiceAgeing: ``param_cb``, ``cb_at_interval``, ``quantile_cb_at_interval``, ``mean_cb_at_interval``, ``ageing_rate_cb`` (lr)
   - WeibullServiceAgeing: ``interval_effect_cb`` (lr); the ratio of two B10 lives

``test_coverage_shared_frailty``
   - CrowAMSAA[frailty=gamma]: ``param_cb``, ``cif_cb:cif`` (wald)
   - CrowAMSAA[frailty=gamma]: ``param_cb`` (lr); theta

``test_coverage_spline_nhpp``
   - SplineNHPP: ``cif_cb:cif``, ``iif_cb:iif``, ``param_cb`` (wald)
   - SplineNHPP: ``cif_cb:cif``, ``iif_cb:iif``, ``param_cb`` (wald); with two interior knots, given
   - SplineNHPP: ``cif_cb:cif``, ``iif_cb:iif`` (lr)

``test_coverage_vine_censored``
   - VineCopula[D=3,censored]: ``param_cb`` (wald); censored in the vine's ends

``test_coverage_vine_censored_anywhere``
   - VineCopula[D=3,censored]: ``param_cb`` (wald); censored in every series

``test_coverage_weights``
   - Weibull: ``param_cb``, ``cb:sf`` (bootstrap); with sampling weights
   - KaplanMeier: ``cb:sf`` (wald); with sampling weights
   - NelsonAalen: ``cb:sf`` (wald); with sampling weights
   - FlemingHarrington: ``cb:sf`` (wald); with sampling weights
   - Weibull: ``param_cb``, ``cb:sf``, ``quantile_cb:qf`` (wald); with sampling weights

``test_coverage_zero_inflated``
   - WeibullZeroInflated: ``cb:sf``, ``param_cb`` (wald)
   - WeibullZeroInflated: ``cb:sf``, ``param_cb`` (wald); both parts fitted together

``test_cox_bayes_ties``
   - CoxPH[bayes]: ``param_cri`` (credible); tied times, each tie method

``test_sbc_bayes``
   - Weibull[bayes]: ``param_cri``, ``quantile_cri:qf``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``mean_cri`` (credible)
   - Exponential[bayes]: ``param_cri``, ``quantile_cri:qf``, ``cri:sf``, ``cri:ff``, ``cri:Hf``, ``cri:df``, ``mean_cri`` (credible)

``test_sbc_competing_risks_bayes``
   - ParametricCompetingRisks[bayes]: ``cri:cif``, ``quantile_cri:qf``, ``cri:sf``, ``cri:ff``, ``param_cri`` (credible)

``test_sbc_cox_bayes``
   - CoxPH[bayes]: ``param_cri``, ``cri:sf`` (credible); with a proper prior on the baseline

``test_sbc_recurrent_bayes``
   - CrowAMSAA[bayes]: ``param_cri``, ``cri:cif``, ``cri:iif``, ``cri:mtbf``, ``mtbf_cri`` (credible)
   - HPP[bayes]: ``param_cri``, ``cri:cif``, ``cri:iif``, ``cri:mtbf``, ``mtbf_cri`` (credible)
   - ProportionalIntensityHPP[bayes]: ``param_cri``, ``cri:cif``, ``cri:iif``, ``cri:mtbf``, ``mtbf_cri`` (credible)

``test_sbc_region_bayes``
   - JelinskiMoranda[bayes]: ``param_cri`` (credible); phi; N with its whole numbers spread evenly over plus or minus a half
   - LittlewoodVerrall[bayes]: ``param_cri``, ``cri:next_failure_sf``, ``current_rate_cri``, ``quantile_cri`` (credible)
   - ParametricPanelMultiState[bayes]: ``param_cri``, ``occupancy_cri:occupancy``, ``length_of_stay_cri:length_of_stay`` (credible)
   - ParametricPanelMultiStateRegression[bayes]: ``param_cri``, ``occupancy_cri:occupancy``, ``length_of_stay_cri:length_of_stay`` (credible)
   - JelinskiMoranda[bayes]: ``cri:cif``, ``cri:iif``, ``remaining_faults_cri``, ``current_rate_cri``, ``quantile_cri`` (credible)

``test_sbc_renewal_bayes``
   - GeneralizedRenewal[bayes]: ``param_cri`` (credible)
   - GeneralizedOneRenewal[bayes]: ``param_cri`` (credible)
   - ARA[bayes]: ``param_cri`` (credible)
   - ARI[bayes]: ``param_cri`` (credible)

Studied, and not in the count
-----------------------------

Bounds with a study that the conformance registry does not declare, so that the tables above leave out:

- AalenAdditive: ``cumulative_coefficients_cb`` (wald): the model offers it; the registry does not declare it.
- CoxAalen: ``cumulative_coefficients_cb`` (wald): the model offers it; the registry does not declare it.
- CoxMixedEffects: ``variance_cb`` (default): the model offers it; the registry does not declare it.
- Rayleigh: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact): the registry's case is censored, and the exact bound is for complete data.
- Normal: ``param_cb``, ``quantile_cb:qf``, ``cb:sf`` (exact): the registry's case is censored, and the exact bound is for complete data.
- Poisson: ``param_cb`` (exact): the registry's case is censored, and the exact bound is for complete data.
- WeibullPromotionTimeCure[bayes]: ``cure_cri`` (credible): the model offers it; the registry does not declare it.
- WeibullZeroInflated[bayes]: ``doa_cri`` (credible): the model offers it; the registry does not declare it.
- Turnbull: ``cb:sf`` (lr): the bound is for current-status data, which the registry's case is not.
- Beta4: ``param_cb``, ``cb:sf``, ``cb:ff``, ``cb:Hf``, ``cb:hf``, ``cb:df``, ``quantile_cb:qf``, ``mean_cb``, ``cs_cb``, ``rmst_cb``, ``mrl_cb:mrl`` (wald): the registry's fit of the case is on the edge of its range, where it has no Wald bounds.

No study yet
------------

The bounds themselves, one line a model and function, are listed in ``surpyval/tests/calibration/coverage_exemptions.json``. A bound that is declared, has no study and is not on that list fails the tests, so a new one is always written down.

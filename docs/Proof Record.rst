.. This page is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it by
   hand.

Proof Record
============

A fit looks for the parameter values that are the best by some measure, the likelihood most often. Two things can be asked of it: whether any values are the best at all, and whether the fit's are. This page is the record of what is proven of both, for every model and measure. :doc:`Parametric Estimation` explains the proofs, under "Proof of the maximum".

A model says the same of its own fit. ``model.maximum`` is ``'verified'`` where the fit is proven to be the best, and ``model.maximum_exists`` is ``True`` where some values are proven to be, ``False`` where none are, and ``None`` where neither is known. ``model.maximum_check()`` tries a proof that is too slow for every fit, where the model has one, and says what it found.

*Is there a best answer?*

- *Always*: there is one, on any data that the fit takes.
- *Tested before the fit*: the data are tested before the fit, and refused where they leave none. Where the data do not settle it, the fit has to be better than every simpler law that it could run to.
- *Known where the fit is proven*: a fit that is proven to be the best shows that there is one. Of any other it is not known.
- *The data decide it*: there is none on some data, where other values are always better. The model says so: its ``maximum`` is ``'local maximum'`` and its ``maximum_exists`` is ``False``. The fit is then the usual estimate, a peak.
- *No*: other values are always better, whatever the data.
- *Not known*: no proof either way. It is no sign of a fault.

*Is the fit proven to be it?* *Yes* is on the data that the row names, wherever they have a best answer. *No* does not say that the fit is wrong: it passed the checks where the search stopped, or it says that it did not.

*Is a peak near it proven?* is asked where there can be no best answer: whether the fit is proven to be at a peak all the same, and in which region that is the highest.

Totals
------

The models of the conformance suite, by the two answers for the data that each is registered with, and by whether the fit is proven. Those that maximise nothing are left out.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Is there a best answer?
     - Yes
     - On some data
     - No
     - Models
   * - Tested before the fit
     - 36
     - 14
     - 5
     - 55
   * - Known where the fit is proven
     - 35
     - 55
     - 0
     - 90
   * - The data decide it
     - 0
     - 0
     - 10
     - 10
   * - Not known
     - 0
     - 0
     - 141
     - 141

One sample, by maximum likelihood
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - With truncation, any censoring
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Poisson, Geometric
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: counts that are all at the first value have none, and are fitted with a warning
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - BirnbaumSaunders
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - InverseGaussian
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: exact for failures and right censored rows; with others some data are left to the fit
     - On some data: failures and right censored rows
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - On some data: failures
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: with left and right censored rows alone, some data are left to the fit
     - On some data: failures and right censored rows
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Failures, without weights
     - Likelihood
     - Tested before the fit
     - On some data: all but near a tie with a law that the family tends to
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_generalized_gamma_maximum.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Any other
     - Likelihood
     - Not known
     - No
     -
     -
   * - NegativeBinomial, BetaGeometric
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: where the data do not settle it, the fit has to beat the simpler laws
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``
   * - Hypoexponential, two stages
     - Failures and right censored rows
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - Discretize of a family above
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - ExpoWeibull, GeneralizedF, Beta4, a CustomDistribution, a PromotionTime
     - Without windows, any censoring
     - Likelihood
     - Not known
     - No
     -
     -
   * - Uniform, Binomial, Bernoulli, FixedEventProbability, ExactEventTime
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - On some data: the fits by a formula
     -
     - ``univariate/parametric/fitters/closed_form.py``, ``univariate/parametric/distributions/binomial.py``, :doc:`Parametric Estimation`
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - With truncation, any censoring
     - Likelihood
     - Tested before the fit: where the rows do not settle it, the fit has to beat the simpler laws
     - On some data: Weibull and Gumbel: failures and right censored rows, with left truncation; Normal and LogNormal: failures, truncated on either side, or failures and right censored rows, with left truncation
     -
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - With truncation
     - Likelihood
     - Known where the fit is proven
     - On some data: failures and right censored rows, with left truncation
     -
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta, BirnbaumSaunders, InverseGaussian and the other families
     - With truncation
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     -

One sample, with an option
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - With a limited share (``lfp=True``): Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, Exponential, Rayleigh, Gamma, Beta, InverseGaussian, Gompertz
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: not for an InverseGaussian, nor for a Gamma, Beta or Gompertz without an exact failure
     - On some data: any censoring for the first nine; failures and right censored rows for the Gamma, Beta and InverseGaussian
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With zeros (``zi=True``)
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: where the zeros split off, or for a Weibull, LogNormal or LogLogistic with an exact failure above 0
     - On some data: any family, on the data that it is proven on without zeros, but for a left censored row or an interval from 0; any censoring for the Weibull, LogNormal, LogLogistic, Exponential and Rayleigh
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With both
     - No left censored row and no interval from 0
     - Likelihood
     - Tested before the fit
     - On some data: the families of a limited share, on its data
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With an offset: Weibull, Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF
     - Without windows, any censoring
     - Likelihood
     - The data decide it: none where the first failure is exact and no unit is known to have failed by then, as the likelihood rises without limit while the offset closes on it
     - No
     - No
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
   * - With an offset: Exponential, Rayleigh, Gompertz
     - Failures and right censored rows
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - With an offset: InverseGaussian
     - Failures
     - Likelihood
     - Tested before the fit: where the data do not settle it, the fit has to beat the limits
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - With the position or the spread ``fixed``: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - MixtureModel
     - Any
     - Likelihood
     - The data decide it: none where a component can shrink onto one exact failure, which that of an Exponential or a Rayleigh cannot
     - No
     - No
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
   * - RoystonParmar
     - Any censoring
     - Likelihood
     - Known where the fit is proven
     - On some data: where the fitted spline rises everywhere; with ``df=1`` also failures and right censored rows with left truncation
     -
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`

Parametric regression
---------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``WeibullPH``, ``WeibullAFT``, ``ExponentialPH``, ``ExponentialAFT``, ``GumbelPH``, ``PH(Geometric)``
     - Any censoring; or failures and right censored rows with left truncation
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``LogNormalAFT``, ``AFT(LogLogistic)``, ``LogisticPO``, ``PH(DiscreteWeibull)``
     - Any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``GammaAFT``
     - Any
     - Likelihood
     - Known where the fit is proven: data proven to have none are refused
     - On some data: failures; with the shape ``fixed``, any censoring
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Weibull or an Exponential with a life model whose log life is a sum (all but ``Linear`` and ``GeneralLinear``), and of a Gumbel with one of those two
     - Any censoring; or failures and right censored rows with left truncation
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a LogNormal with a life model whose log life is a sum, and of a Normal with ``Linear`` or ``GeneralLinear``
     - Any censoring; or failures, truncated on either side
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Logistic with ``Linear`` or ``GeneralLinear``
     - Any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Gamma with a life model whose log life is a sum
     - Any
     - Likelihood
     - Known where the fit is proven
     - On some data: failures; with the shape ``fixed``, any censoring
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` with any other life model
     - Any
     - Likelihood
     - Known where the fit is proven
     - On some data: at as many different stresses as the life model has parameters, of a distribution and on data in the rows above
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``RoystonParmar`` on any scale with covariates, ``RoystonParmarPH``, ``RoystonParmarPO``
     - Any censoring
     - Likelihood
     - Known where the fit is proven: data proven to have none are refused
     - On some data: where the fitted spline rises everywhere; on the hazard scale with ``df=1`` also failures and right censored rows with left truncation
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - The other proportional hazards, accelerated failure time and proportional odds models
     - Any
     - Likelihood
     - Not known: data proven to have none are refused
     - No
     -
     - ``univariate/regression/_no_maximum.py``
   * - ``ExponentialAH``, ``AH(Rayleigh)``
     - Any censoring and truncation
     - Likelihood
     - Known where the fit is proven
     - On some data: any censoring, with or without left truncation, unless the baseline is estimated at 0; for ``ExponentialAH`` with any truncation where the rate and every row's hazard are above 0
     -
     - ``univariate/regression/additive_hazards/_proof.py``, :doc:`Parametric Estimation`
   * - The other parametric additive hazards models
     - Any
     - Likelihood
     - The data decide it: none, on most data, where the baseline can gather at the last failure and the likelihood rises without limit
     - No
     - No
     - ``univariate/regression/additive_hazards/_ridge.py``
   * - ``Distributional`` regressions
     - Any
     - Likelihood
     - Known where the fit is proven: with covariates on the spread there can be none
     - On some data: with covariates on the parameter that sets the life and no other: any censoring for all but the Gamma, and for a Weibull, Exponential or Gumbel also failures and right censored rows with left truncation; failures for a Gamma
     -
     - ``univariate/regression/distributional/_concave.py``, :doc:`Parametric Estimation`
   * - ``WeibullPromotionTimeCure``, and that of a LogNormal, Gamma or Exponential
     - Failures and right censored rows
     - Likelihood
     - Known where the fit is proven
     - On some data: with covariates on ``theta``; with left truncation too, but for the Weibull
     -
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_one_shape.py``, :doc:`Parametric Estimation`
   * - ``WeibullMixtureCure``, and that of a LogNormal, Gamma or Exponential
     - Failures and right censored rows
     - Likelihood
     - Known where the fit is proven
     - On some data: with covariates that only name groups
     -
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_one_shape.py``, :doc:`Mixture-Cure Regression`, :doc:`Parametric Estimation`
   * - ``LogLogisticMixtureCure``, ``LogLogisticPromotionTimeCure``
     - Any
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``WeibullZeroInflated``, and that of a LogNormal, LogLogistic or Exponential
     - Any censoring that leaves it said which units failed at 0
     - Likelihood
     - Known where the fit is proven
     - On some data: with covariates on ``f0`` and the life
     -
     - ``univariate/regression/distributional/_concave.py``, :doc:`Parametric Estimation`
   * - ``GammaZeroInflated``
     - Any
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``BinomialRegression``, ``DiscreteTimeRegression``, with any link
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/trials_maximum.py``, :doc:`On-Demand Failure Regression`, :doc:`Discrete-Time Hazard Regression`
   * - Equivalent time scales
     - Any
     - Likelihood
     - Not known
     - No
     -
     -
   * - Service ageing
     - Any
     - Likelihood
     - Not known: some fits find that there is none, and say so
     - No
     -
     -
   * - ``ExcessHazard``
     - Any
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     - ``univariate/regression/_no_maximum.py``

Semi-parametric regression
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``CoxPH``, with any ties, strata, late entry and weights
     - Any that it takes
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``univariate/regression/proportional_hazards/cox_separation.py``, :doc:`Parametric Estimation`
   * - ``CoxPH.fit_case_cohort``, with any of its methods, and ``fit_nested_case_control``
     - Any that they take
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``utils/maximum_proof.py``, :doc:`Parametric Estimation`
   * - ``CoxPH`` by its full likelihood, ``IntervalCoxPH``
     - Interval censored or right truncated
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``ProportionalOdds``
     - Any that it takes
     - Likelihood
     - Not known
     - No
     -
     -

Frailty
-------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - Shared frailty with a parametric baseline
     - Any that it takes
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``CoxFrailty``
     - Any that it takes
     - Likelihood
     - Not known
     - No: the Cox fit without a frailty is proven, not the fit with one
     -
     -
   * - ``CoxMixedEffects``
     - Any that it takes
     - Partial likelihood
     - Not known
     - No
     -
     -
   * - Frailty models of recurrent events
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -

Non-parametric curves
---------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``KaplanMeier``, ``NelsonAalen``, ``FlemingHarrington``, ``CompetingRisks``, ``MultiState``, the mean cumulative functions, ``Dabrowska``, ``RelativeSurvival``
     - Any that they take
     - None
     - Nothing is maximised
     - estimates by a formula
     -
     -
   * - ``Turnbull``, and ``CompetingRisks`` of interval censored data
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -

Recurrent events
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis``, and ``ProportionalIntensityNHPP`` with one of them as its baseline
     - Failures at known ages, with or without late entry; covariates may change with time
     - Likelihood
     - Known where the fit is proven: data proven to have none are refused
     - Yes
     -
     - ``utils/intensity_proof.py``, ``recurrent/parametric/nhpp_fitter.py``, :doc:`Parametric Estimation`
   * - ``HPP``, ``ProportionalIntensityHPP``
     - Any but right truncated
     - Likelihood
     - Known where the fit is proven: data proven to have none are refused
     - Yes
     -
     - ``utils/intensity_proof.py``, ``recurrent/parametric/hpp.py``, :doc:`Parametric Estimation`
   * - ``SplineNHPP``, without covariates or a frailty
     - Any but right truncated, with every system watched from 0
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``recurrent/parametric/spline_nhpp.py``, :doc:`Parametric Estimation`
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``InflectionS``, ``MusaOkumoto``, ``RayleighDefects``, ``EffortClock``, ``LittlewoodVerrall``
     - Any that they take
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     - :doc:`Software Reliability Growth`
   * - ``ChangePoint``
     - At a time that is estimated
     - Likelihood
     - Not known: for some of them there is none: a burst at one failure
     - No: at a time that is given, a constant rate that changes has a formula
     -
     - ``recurrent/parametric/clocks.py``
   * - ``JelinskiMoranda``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``recurrent/software/jelinski_moranda.py``, :doc:`Parametric Estimation`
   * - ``CauseSpecificNHPP``, ``CauseSpecificProportionalIntensity``
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - On some data: where the fit of each cause is, in the rows above
     -
     - ``utils/maximum_check.py``, ``utils/intensity_proof.py``, :doc:`Parametric Estimation`
   * - ``AndersenGill``, ``PrenticeWilliamsPeterson``, ``WeiLinWeissfeld``, ``CauseSpecificAndersenGill``
     - Any that they take
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``GhoshLin``
     - Any that it takes
     - Partial likelihood
     - Known where the fit is proven
     - Yes: with the weights of the units that had the terminal event held as estimated
     -
     - ``recurrent/regression/ghosh_lin.py``, :doc:`Parametric Estimation`
   * - Renewal and imperfect repair
     - Any that they take
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     - ``recurrent/renewal/_no_maximum.py``
   * - ``ProportionalIntensityG1Renewal``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - On some data: where the regression of the gaps that it is fitted by is, in the rows above
     -
     - ``recurrent/renewal/renewal_regression.py``
   * - ``PanelCountMCF``, ``CauseSpecificPanelCountMCF``, ``PanelCountRegression``, ``CauseSpecificPanelCountRegression``
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -

Competing risks and multi-state
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``ParametricCompetingRisks``, ``ParametricCompetingRisksRegression``, ``ParametricMultiState``, ``ParametricMultiStateRegression``
     - Fitted a cause or a transition at a time
     - Likelihood
     - Known where the fit is proven: where each part is known to have one
     - On some data: where the fit of each part is, in the rows above
     -
     - ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - The same models
     - With causes or transitions fitted together (interval or left censored)
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``CompetingRisksProportionalHazards``, ``FineGray``, with strata, late entry and weights
     - Any that they take
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/competing_risks/regression/fine_gray.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``MultiStateProportionalHazards``
     - Any that it takes
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/regression/proportional_hazards/cox_ph.py``, :doc:`Parametric Estimation`
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/competing_risks/regression/_no_maximum.py``, :doc:`Parametric Estimation`
   * - ``CompetingRisksFrailty``
     - Any that it takes
     - Likelihood
     - Not known
     - No
     -
     -
   * - Panel multi-state models
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -

Copulas and other multivariate models
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Known where the fit is proven
     - On some data: most data, where the fits of the margins are proven too
     -
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The Gaussian copula of more series, and a ``Vine`` whose later trees are independence
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Known where the fit is proven
     - On some data: every row observed in every series, where the fits of the margins are proven too
     -
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The other copulas, and ``CopulaRegression``
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``BivariateTurnbull``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - On some data: where the search ends within 0.000001 of the maximum
     -
     - ``multivariate/nonparametric/bivariate_turnbull.py``, :doc:`Multivariate Modelling with SurPyval`

Degradation and joint models
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``WienerProcess``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - On some data: without stresses
     -
     - ``degradation/process_models.py``, :doc:`Parametric Estimation`
   * - ``GammaProcess``, ``DestructiveDegradation``
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -
   * - Joint models of a marker and a life
     - Any that they take
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     -

Other measures
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - Every family with ``how="MPS"``
     - Any that it takes
     - MPS
     - Not known
     - No
     -
     -
   * - Every family with ``how="MSE"``
     - Any that it takes
     - MSE
     - Not known
     - No
     -
     -
   * - Every family with ``how="MOM"``
     - Failures
     - MOM
     - Not known
     - No
     -
     -
   * - Every family with ``how="MPP"``
     - Any that it takes
     - MPP
     - Not known
     - No
     -
     -
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``
     - Any that they take
     - Estimating equations
     - Not known
     - No
     -
     -
   * - ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Any that they take
     - Estimating equations
     - Not known
     - No
     -
     -
   * - Intensity models with ``how="MSE"``
     - Any that they take
     - MSE
     - Not known
     - No
     -
     -
   * - ``DegradationAnalysis``: the paths
     - Any that it takes
     - MSE
     - Not known
     - No
     -
     -

Models that maximise nothing
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``NeverOccurs``, ``InstantlyOccurs``, ``InducedFailureDistribution``
     - Nothing is fitted
     - None
     - Nothing is maximised
     -
     -
     -
   * - Survival trees and forests
     - Any that they take
     - None
     - Nothing is maximised
     - a tree is grown a split at a time, each the best at its node
     -
     -
   * - Bayesian fits
     - Any that they take
     - None
     - Nothing is maximised
     - the answer is the posterior, not a highest value
     -
     -

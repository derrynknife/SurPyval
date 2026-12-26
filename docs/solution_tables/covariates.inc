.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: By maximum likelihood (Cox models: by the partial likelihood)
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - ``WeibullPH``, ``WeibullAFT``, ``ExponentialPH``, ``ExponentialAFT``, ``GumbelPH``, ``PH(Geometric)``
     - No such direction. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running. Where every unit entered late, the likelihood must rise from the best law whose hazard is constant in the log age. *Exact, argued.*
     - Condition checked, fit argued: any censoring; failures and running units with left truncation. Other truncation: open
   * - ``LogNormalAFT``, ``AFT(LogLogistic)``, ``LogisticPO``, ``PH(DiscreteWeibull)``
     - As above. *Exact, argued.*
     - Condition checked, fit argued: any censoring. Truncation: open
   * - ``AcceleratedLife`` of a Weibull, Exponential or LogNormal, with a life model whose log life is a sum; of a Gumbel, Normal or Logistic with ``Linear`` or ``GeneralLinear``
     - As above, with the terms of the life model as covariates. With one stress, failures at two stresses, and at two ages at one of them, are enough. *Exact, argued.*
     - Condition checked, fit argued: any censoring. With truncation: a Weibull, an Exponential and a Gumbel on failures and running units that entered late, a LogNormal and a Normal on failures only; else open
   * - ``AcceleratedLife`` with any other life model
     - Not known in advance
     - Fit argued at as many different stresses as the life model has parameters, for the distributions and data of the line above. Else open
   * - ``GammaAFT``, and ``AcceleratedLife`` of a Gamma
     - *None* where there is such a direction
     - Fit argued on failures only, and on any censoring with the shape ``fixed``. Else open
   * - The other proportional hazards, accelerated failure time and proportional odds models, ``RoystonParmar``
     - *None* where there is such a direction
     - Open (``RoystonParmar``, with or without covariates: argued where the fitted spline rises everywhere)
   * - Additive hazards: ``ExponentialAH``, ``AH(Rayleigh)``
     - Not known in advance
     - Fit argued for most data: any censoring, with or without left truncation, and for ``ExponentialAH`` any truncation
   * - The other parametric additive hazards models
     - *None* where no unit outlives the last failure and some coefficients give a hazard above 0 at every other one, and no unit a cumulative hazard below 0: the baseline can gather at that failure
     - Known, and said (``"local maximum"``). Else open
   * - ``Distributional`` regressions
     - Not known. With covariates on the spread some data have *none*: the spread shrinks to 0 at one end of a covariate
     - Fit argued with covariates on the life only. Else open
   * - Zero-inflated regressions (``WeibullZeroInflated``, ...)
     - Not known in advance
     - Fit argued for the Weibull, LogNormal, LogLogistic and Exponential, where it is said which units failed at 0. ``GammaZeroInflated``: open
   * - Cure models (``WeibullMixtureCure``, ``WeibullPromotionTimeCure``, ...)
     - *None* where the covariates explain every failure age, or no unit was still running
     - Fit argued with covariates on ``theta`` (promotion time), or that only name groups (mixture). Else open
   * - ``BinomialRegression``, ``DiscreteTimeRegression``
     - No combination of the coefficients separates the outcomes. *Exact, argued.*
     - Condition checked, fit argued
   * - ``CoxPH``, any ties, strata, late entry and weights; ``CompetingRisksProportionalHazards``, ``FineGray``, ``MultiStateProportionalHazards``, ``AndersenGill`` and the other stacked models
     - An event, and no combination of the covariates for which, at every event time, those that fail have the largest value of all at risk, and some other unit once a smaller one. (With exact or Kalbfleisch-Prentice ties: each that fails has a value at least that of every unit that survives it.) *Exact, argued.*
     - Condition checked, fit argued
   * - ``CoxPH.fit_case_cohort`` and ``fit_nested_case_control``
     - As for ``CoxPH``, but not worked out in advance
     - Fit argued
   * - ``IntervalCoxPH``, ``CoxPH`` by its full likelihood
     - No combination of the covariates separates the units known to have failed by some time from those known to be running then or later. *Exact* without truncation (proven: :doc:`Theorem 1 </proofs/semiparametric>`); with late entry, for failures at known ages (proven: :doc:`Theorem 2 </proofs/semiparametric>`). Else *enough*, with each failure compared only with units running through its whole interval (proven: :doc:`Theorem 5 </proofs/semiparametric>`)
     - Condition checked. Fit shown to be the best (proven: :doc:`Theorem 3 </proofs/semiparametric>`, :doc:`Theorem 3a </proofs/semiparametric>`, :doc:`Theorem 3b </proofs/semiparametric>`, :doc:`Theorem 7 </proofs/semiparametric>`), but where a unit entered inside the interval of a failure (then by ``maximum_check()``, with one covariate or two: proven: :doc:`Theorem 5 </proofs/semiparametric>`, :doc:`Theorem 9 </proofs/semiparametric>`), where a failure of another cause may lie in it, or with right truncation: open
   * - ``ProportionalOdds``
     - No combination of the covariates separates the failures from the units at risk with them. *Exact* without entries after the first failure (proven: :doc:`Theorem 4 </proofs/semiparametric>`). Else *enough*, with units that entered before the first failure (proven: :doc:`Theorem 6 </proofs/semiparametric>`)
     - Condition checked. Fit shown to be the best without entries after the first failure (proven: :doc:`Theorem 8 </proofs/semiparametric>`). Else open
   * - Frailty models, ``CoxMixedEffects``
     - Not known
     - Open
   * - ``ExcessHazard``, equivalent time scales, service ageing
     - Not known; some data have *none*
     - Open

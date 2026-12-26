.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 38 62

   * - Model
     - What the argument covers
   * - Gamma, Beta, Gompertz, ``GammaAFT``
     - The answer, with any censoring
   * - GeneralizedGamma, ExpoWeibull
     - The condition, and the answer, with any censoring
   * - GeneralizedF
     - That there is an answer, on some data
   * - Beta4
     - That there is *none* with any failure at a known age: the likelihood has no upper limit
   * - ``Discretize``, NegativeBinomial, BetaGeometric, Hypoexponential of two stages, ``PromotionTime``
     - The condition, and the answer, with any censoring
   * - The families of a position and a spread, with truncation
     - The answer, and more of the data that have none
   * - Gamma, Beta, InverseGaussian, BirnbaumSaunders and Gompertz, with truncation
     - The answer, with any censoring
   * - Exponential, Rayleigh, Gompertz and InverseGaussian with an ``offset``; a known hazard ratio
     - The answer
   * - Weibull, LogNormal and LogLogistic with an ``offset``
     - Every peak, and data that have none
   * - Mixtures of Exponentials, Rayleighs, Geometrics or Poissons
     - The answer, where no mixture of more parts is better
   * - Proportional hazards, accelerated failure time and proportional odds models with other baselines
     - The answer
   * - Additive hazards, ``Distributional``, ``AcceleratedLife`` with a life that is a line in the stress, ``ExcessHazard``
     - The answer, and some data that have none
   * - ``IntervalCoxPH``, ``CoxPH`` by its full likelihood, ``ProportionalOdds``
     - The answer
   * - Frailty models, of single and of recurrent events
     - The answer, and whether there is one
   * - ``Turnbull``, competing risks of interval censored data, panel counts
     - The answer
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``, ``MusaOkumoto``, ``InflectionS``, ``LittlewoodVerrall``, ``ChangePoint``; ``CrowAMSAA``, ``Duane`` and ``CoxLewis`` on counts
     - The answer, or that there is none
   * - ``GeneralizedOneRenewal``, ``GeneralizedRenewal``, ``ARA`` and ``ARI`` with a Weibull, Exponential or Rayleigh life (``ARI``: any of its rates)
     - The condition, and the answer, for most data; with at most one covariate that is a number
   * - Equivalent time scales, service ageing
     - The answer
   * - Competing risks and panel multi-state models with constant rates; two causes with intervals
     - The condition, and the answer
   * - Copulas of three and more series, ``CopulaRegression``
     - The answer, and data that have none
   * - Gamma and Wiener processes, destructive degradation, joint models
     - Whether there is an answer, and for the processes the answer
   * - ``MPS``, ``MSE``, ``MPP``, ``MOM``; ``RankAFT``, ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``, ``QuantileRegression``
     - When there is a best answer, and for most the answer

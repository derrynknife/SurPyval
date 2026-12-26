.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: By maximum likelihood, without truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 28 18 18 18 18

   * - Family
     - Failures only
     - Failures and running units
     - Any mix with an exact failure or an interval
     - Only units found failed or still running
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - Tested, proven
     - Tested, proven
     - Tested, proven
     - Tested, proven
   * - Exponential, Rayleigh, Poisson, Geometric, BirnbaumSaunders
     - Tested, proven
     - Tested, proven
     - Tested, proven
     - Tested, proven
   * - InverseGaussian
     - Tested, proven
     - Tested, proven
     - Mostly tested
     - Mostly tested
   * - Gamma, Beta
     - Tested, proven
     - Tested
     - Tested
     - Tested
   * - Gompertz
     - Tested, proven
     - Tested, proven
     - Tested
     - Mostly tested
   * - GeneralizedGamma
     - Tested, proven (but for near ties with a limit, and with weights)
     - Open
     - Open
     - Open
   * - Hypoexponential, two stages
     - Tested
     - Tested
     - Open
     - Open
   * - NegativeBinomial
     - Tested
     - Mostly tested
     - Mostly tested
     - Mostly tested
   * - BetaGeometric
     - Mostly tested
     - Mostly tested
     - Mostly tested
     - Mostly tested
   * - ``Discretize`` of a family with a condition
     - Tested
     - Tested
     - Tested
     - Tested (as the family)
   * - Uniform
     - Tested, proven
     - Not taken
     - Not taken
     - Not taken
   * - ExpoWeibull, GeneralizedF, Beta4, a Hypoexponential of more stages, ``PromotionTime``, a ``CustomDistribution``
     - Open
     - Open
     - Open
     - Open

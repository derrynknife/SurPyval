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
     - Tested, argued
     - Tested, argued
     - Tested, argued
     - Tested, argued
   * - Exponential, Rayleigh, Poisson, Geometric, BirnbaumSaunders
     - Tested, argued
     - Tested, argued
     - Tested, argued
     - Tested, argued
   * - InverseGaussian
     - Tested, argued
     - Tested, argued
     - Mostly tested
     - Mostly tested
   * - Gamma, Beta
     - Tested, argued
     - Tested
     - Tested
     - Tested
   * - Gompertz
     - Tested, argued
     - Tested, argued
     - Tested
     - Mostly tested
   * - GeneralizedGamma
     - Tested, argued (but for near ties with a limit, and with weights)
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
     - Tested, argued
     - Not taken
     - Not taken
     - Not taken
   * - ExpoWeibull, GeneralizedF, Beta4, a Hypoexponential of more stages, ``PromotionTime``, a ``CustomDistribution``
     - Open
     - Open
     - Open
     - Open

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
     - Condition checked (:doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit proven (:doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (:doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit proven (:doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (:doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit proven (:doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (:doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit proven (:doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
   * - Exponential, Rayleigh, Poisson, Geometric, BirnbaumSaunders
     - Condition checked; fit argued
     - Condition checked; fit argued
     - Condition checked; fit argued
     - Condition checked; fit argued
   * - InverseGaussian
     - Condition checked (:doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`)
     - Condition checked (:doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`)
     - Condition mostly checked (:doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`)
     - Condition mostly checked (:doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`)
   * - Gamma, Beta
     - Condition checked (:doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`)
     - Condition checked (:doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`)
     - Condition checked (:doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`)
     - Condition checked (:doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`) (but for a Beta without failures at two different ages)
   * - Gompertz
     - Condition checked (:doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`)
     - Condition checked (:doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`)
     - Condition checked (:doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`)
     - Condition mostly checked (:doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit proven (:doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`)
   * - GeneralizedGamma
     - Condition checked; fit argued (but for near ties with a limit, and with weights)
     - Open
     - Open
     - Open
   * - Hypoexponential, two stages
     - Condition checked
     - Condition checked
     - Open
     - Open
   * - NegativeBinomial
     - Condition checked
     - Condition mostly checked
     - Condition mostly checked
     - Condition mostly checked
   * - BetaGeometric
     - Condition mostly checked
     - Condition mostly checked
     - Condition mostly checked
     - Condition mostly checked
   * - ``Discretize`` of a family with a condition
     - Condition checked
     - Condition checked
     - Condition checked
     - Condition checked (as the family)
   * - Uniform
     - Condition checked; fit argued
     - Not taken
     - Not taken
     - Not taken
   * - ExpoWeibull, GeneralizedF, Beta4, a Hypoexponential of more stages, ``PromotionTime``, a ``CustomDistribution``
     - Open
     - Open
     - Open
     - Open

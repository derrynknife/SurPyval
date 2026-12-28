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
     - Condition checked (proven: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit shown to be the best (proven: :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (proven: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit shown to be the best (proven: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (proven: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`); fit shown to be the best (proven: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (proven: :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`); fit shown to be the best (proven: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
   * - Exponential, Rayleigh, BirnbaumSaunders
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
   * - Poisson, Geometric
     - Condition checked (proven: :doc:`Theorem 1 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
   * - InverseGaussian
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`)
   * - Gamma
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`)
   * - Beta
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`) (with failures at two ages)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`) (with failures at two ages)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`)
   * - Gompertz
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit shown to be the best (argued)
     - Condition checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`); fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`)
   * - GeneralizedGamma
     - Condition checked (argued); fit shown to be the best (argued) (but for near ties with a limit, and with weights)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Open
   * - ExpoWeibull
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Condition mostly checked (proven: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Open
   * - Beta4
     - No solution (proven: :doc:`Theorem 14 </proofs/larger_families>`)
     - No solution (proven: :doc:`Theorem 14 </proofs/larger_families>`)
     - No solution (proven: :doc:`Theorem 14 </proofs/larger_families>`) (but where a unit is known to have failed before the first exact failure and one to have lasted past the last)
     - Open
   * - Hypoexponential, two stages
     - Condition checked (proven: :doc:`Theorem 10 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15c </proofs/counts>`)
     - Condition checked (proven: :doc:`Theorem 10 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15c </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 9 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15c </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 9 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15c </proofs/counts>`)
   * - NegativeBinomial
     - Condition checked (proven: :doc:`Theorem 4 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15a </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 3 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15a </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 3 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15a </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 3 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15a </proofs/counts>`)
   * - BetaGeometric
     - Condition mostly checked (proven: :doc:`Theorem 6 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15b </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 6 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15b </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 6 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15b </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 6 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 15b </proofs/counts>`)
   * - ``Discretize`` of a family with a condition
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued) (as the family)
   * - Uniform
     - Condition checked (proven: :doc:`Theorem 1 </proofs/uniform_any>`); fit shown to be the best (proven: :doc:`Theorem 1 </proofs/uniform_any>`)
     - Condition checked (proven: :doc:`Theorem 3 </proofs/uniform_any>`); fit shown to be the best (proven: :doc:`Theorem 3 </proofs/uniform_any>`, :doc:`Theorem 7 </proofs/uniform_any>`, :doc:`Theorem 8 </proofs/uniform_any>`, :doc:`Theorem 9 </proofs/uniform_any>`)
     - Condition checked (proven: :doc:`Theorem 3 </proofs/uniform_any>`); fit shown to be the best (proven: :doc:`Theorem 3 </proofs/uniform_any>`, :doc:`Theorem 7 </proofs/uniform_any>`, :doc:`Theorem 8 </proofs/uniform_any>`, :doc:`Theorem 9 </proofs/uniform_any>`)
     - Condition checked (proven: :doc:`Theorem 3 </proofs/uniform_any>`); fit shown to be the best (proven: :doc:`Theorem 3 </proofs/uniform_any>`, :doc:`Theorem 7 </proofs/uniform_any>`, :doc:`Theorem 8 </proofs/uniform_any>`, :doc:`Theorem 9 </proofs/uniform_any>`)
   * - GeneralizedF, a Hypoexponential of more stages, ``PromotionTime``, a ``CustomDistribution``
     - Open
     - Open
     - Open
     - Open

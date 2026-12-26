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
   * - Exponential, Rayleigh, Poisson, Geometric, BirnbaumSaunders
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
   * - InverseGaussian
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
   * - Gamma, Beta
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued)
     - Condition checked (argued)
     - Condition checked (argued)
   * - Gompertz
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued)
     - Condition mostly checked (argued)
   * - GeneralizedGamma
     - Condition checked (argued); fit shown to be the best (argued) (but for near ties with a limit, and with weights)
     - Condition mostly checked (written, not read: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Condition mostly checked (written, not read: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Open
   * - ExpoWeibull
     - Condition mostly checked (written, not read: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Condition mostly checked (written, not read: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Condition mostly checked (written, not read: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`)
     - Open
   * - Beta4
     - No solution (written, not read: :doc:`Theorem 14 </proofs/larger_families>`)
     - No solution (written, not read: :doc:`Theorem 14 </proofs/larger_families>`)
     - No solution (written, not read: :doc:`Theorem 14 </proofs/larger_families>`) (but where a unit is known to have failed before the first exact failure and one to have lasted past the last)
     - Open
   * - Hypoexponential, two stages
     - Condition checked (argued)
     - Condition checked (argued)
     - Open
     - Open
   * - NegativeBinomial
     - Condition checked (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
   * - BetaGeometric
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
   * - ``Discretize`` of a family with a condition
     - Condition checked (argued)
     - Condition checked (argued)
     - Condition checked (argued)
     - Condition checked (argued) (as the family)
   * - Uniform
     - Condition checked (argued); fit shown to be the best (argued)
     - Not taken
     - Not taken
     - Not taken
   * - GeneralizedF, a Hypoexponential of more stages, ``PromotionTime``, a ``CustomDistribution``
     - Open
     - Open
     - Open
     - Open

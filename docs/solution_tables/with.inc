.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: By maximum likelihood, with truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 28 24 24 24

   * - Family
     - Left truncation (late entry)
     - Right truncation
     - Both
   * - Exponential, Rayleigh
     - Fit shown to be the best (argued)
     - Fit shown to be the best (argued)
     - Fit shown to be the best (argued)
   * - Weibull, Gumbel
     - Condition mostly checked (argued); fit shown to be the best on failures and running units (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
   * - LogNormal, Normal
     - Condition mostly checked (argued); fit shown to be the best on failures and running units (argued)
     - Condition mostly checked (argued); fit shown to be the best on failures only (argued)
     - Condition mostly checked (argued); fit shown to be the best on failures only (argued)
   * - LogLogistic, Logistic, GumbelLEV, DiscreteWeibull
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
   * - Gompertz
     - Fit shown to be the best on failures and running units (argued), else open
     - Open
     - Open
   * - Uniform (failures only)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
   * - BetaGeometric
     - Condition mostly checked (written, not read: :doc:`Theorem 27 </proofs/counts>`); fit shown to be the best (written, not read: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>`)
     - Condition mostly checked (written, not read: :doc:`Theorem 27 </proofs/counts>`); fit shown to be the best (written, not read: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>`)
     - Condition mostly checked (written, not read: :doc:`Theorem 27 </proofs/counts>`); fit shown to be the best (written, not read: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>`)
   * - Every other family
     - Open
     - Open
     - Open

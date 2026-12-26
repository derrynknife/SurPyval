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
     - *Failures only:* Fit shown to be the best (argued). *Failures and running units:* Fit shown to be the best (argued). *Any mix with an exact failure or an interval:* Fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`). *Only units found failed or still running:* Open
     - Open
     - Open
   * - Uniform (failures only)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
   * - Every other family
     - Open
     - Open
     - Open

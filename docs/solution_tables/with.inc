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
     - Fit argued
     - Fit argued
     - Fit argued
   * - Weibull, Gumbel
     - Condition mostly checked; fit argued on failures and running units
     - Condition mostly checked
     - Condition mostly checked
   * - LogNormal, Normal
     - Condition mostly checked; fit argued on failures and running units
     - Condition mostly checked; fit argued on failures only
     - Condition mostly checked; fit argued on failures only
   * - LogLogistic, Logistic, GumbelLEV, DiscreteWeibull
     - Condition mostly checked
     - Condition mostly checked
     - Condition mostly checked
   * - Gompertz
     - Fit proven (:doc:`Theorem 12 </proofs/gamma_beta_gompertz>`)
     - Open
     - Open
   * - Uniform (failures only)
     - Condition checked; fit argued
     - Condition checked; fit argued
     - Condition checked; fit argued
   * - Every other family
     - Open
     - Open
     - Open

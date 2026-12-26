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
     - Proven
     - Proven
     - Proven
   * - Weibull, Gumbel
     - Mostly tested; proven on failures and running units
     - Mostly tested
     - Mostly tested
   * - LogNormal, Normal
     - Mostly tested; proven on failures and running units
     - Mostly tested; proven on failures only
     - Mostly tested; proven on failures only
   * - LogLogistic, Logistic, GumbelLEV, DiscreteWeibull
     - Mostly tested
     - Mostly tested
     - Mostly tested
   * - Gompertz
     - Proven on failures and running units, else open
     - Open
     - Open
   * - Uniform (failures only)
     - Tested, proven
     - Tested, proven
     - Tested, proven
   * - Every other family
     - Open
     - Open
     - Open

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
   * - Weibull, Gumbel, GumbelLEV
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`)
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`)
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`)
   * - LogNormal, Normal
     - *Failures only:* Condition mostly checked (argued); fit shown to be the best (argued). *Failures and running units:* Condition mostly checked (argued); fit shown to be the best (argued). *Any mix with an exact failure or an interval:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`). *Only units found failed or still running:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`)
     - *Failures only:* Condition mostly checked (argued); fit shown to be the best (argued). *Failures and running units:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`). *Any mix with an exact failure or an interval:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`). *Only units found failed or still running:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`)
     - *Failures only:* Condition mostly checked (argued); fit shown to be the best (argued). *Failures and running units:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`). *Any mix with an exact failure or an interval:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`). *Only units found failed or still running:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`)
   * - LogLogistic, Logistic
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 4 </proofs/logistic_peaks>`, :doc:`Theorem 5 </proofs/logistic_peaks>`, :doc:`Theorem 6 </proofs/logistic_peaks>`, :doc:`Theorem 7 </proofs/logistic_peaks>`, :doc:`Theorem 8 </proofs/logistic_peaks>`)
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 4 </proofs/logistic_peaks>`, :doc:`Theorem 5 </proofs/logistic_peaks>`, :doc:`Theorem 6 </proofs/logistic_peaks>`, :doc:`Theorem 7 </proofs/logistic_peaks>`, :doc:`Theorem 8 </proofs/logistic_peaks>`)
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 4 </proofs/logistic_peaks>`, :doc:`Theorem 5 </proofs/logistic_peaks>`, :doc:`Theorem 6 </proofs/logistic_peaks>`, :doc:`Theorem 7 </proofs/logistic_peaks>`, :doc:`Theorem 8 </proofs/logistic_peaks>`)
   * - DiscreteWeibull
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
     - Condition mostly checked (argued)
   * - Gompertz
     - *Failures only:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`). *Failures and running units:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`). *Any mix with an exact failure or an interval:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`). *Only units found failed or still running:* Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`)
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`)
     - Condition mostly checked (argued); fit shown to be the best (proven: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`)
   * - Uniform (failures only)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
     - Condition checked (argued); fit shown to be the best (argued)
   * - BetaGeometric
     - Condition mostly checked (proven: :doc:`Theorem 27 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 27 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>`)
     - Condition mostly checked (proven: :doc:`Theorem 27 </proofs/counts>`); fit shown to be the best (proven: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>`)
   * - Every other family
     - Open
     - Open
     - Open

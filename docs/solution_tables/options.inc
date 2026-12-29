.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: With an option, by maximum likelihood, without truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 24 46 30

   * - Option
     - What the data need
     - In the package
   * - A limited share, ``lfp=True``
     - With a failure at a known age: no single time explains every unit *that failed*. Those still running count for nothing here, as they may never fail. (An Exponential and a Rayleigh need one failure at a known age.) Without one, some member has to be at least as likely as the best law whose units fail at one age or never.
     - *Failures at known ages and running units:* condition checked for the Normal and LogNormal (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/limited_share>`), the Exponential and Rayleigh (worked out, not checked by Lean: :doc:`Theorem 3 </proofs/limited_share>`), and the Gamma and Beta (worked out, not checked by Lean: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`); fit shown to be the best for these six and the InverseGaussian (worked out, not checked by Lean: :doc:`Theorem 6 </proofs/limited_share>`). *Any other rows with a failure at a known age, and on any with one the Weibull, LogLogistic, Logistic, Gumbel and GumbelLEV:* condition checked (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/limited_share>`; Exponential and Rayleigh: worked out, not checked by Lean: :doc:`Theorem 3 </proofs/limited_share>`), fit argued. *With none:* condition mostly checked, as some data are settled only by the fit (worked out, not checked by Lean: :doc:`Theorem 2 </proofs/limited_share>`; Exponential and Rayleigh: worked out, not checked by Lean: :doc:`Theorem 4 </proofs/limited_share>`), fit argued where some row is an interval, and open where every unit was only looked at once. *Gamma, Beta and Gompertz* on other rows: condition checked with a failure at a known age, and mostly checked without (worked out, not checked by Lean: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`); fit open. Others open.
   * - Zeros, ``zi=True``
     - Where only the zeros can be zeros: the other rows are what they would have to be without zeros, and some unit that did not fail at 0 was seen from the start. Where a unit found failed can have been a zero too, for a Weibull, LogNormal or LogLogistic with an exact failure above 0: no single time explains the rows that cannot be zeros.
     - Condition checked as said; fit argued for each family on the data that it is argued on without zeros. Where a unit found failed can have been a zero, fit argued for the Exponential and Rayleigh, and for the Weibull, LogNormal and LogLogistic with an exact failure above 0; else open.
   * - An ``offset``: Exponential, Rayleigh, Gompertz
     - Exponential and Rayleigh: some unit lasted beyond the first failure. Gompertz: failures at two different ages.
     - Condition checked, on failures and running units.
   * - A limited share with zeros, ``lfp=True, zi=True``
     - The rows that are not zeros are what a limited share needs, and some unit that did not fail at 0 was seen from the start.
     - Condition checked where only the zeros can be zeros; argued as a limited share is.
   * - An ``offset``: InverseGaussian
     - More than three failures for each one at the first age, and ages skewed to the right, are *enough*. Fewer than three for each: none.
     - Condition mostly checked, on failures.
   * - An ``offset``: Weibull, LogNormal, LogLogistic, Gamma, BirnbaumSaunders, GeneralizedGamma, ExpoWeibull, GeneralizedF
     - There is *no* solution where the first failure is at a known age and no unit is known to have failed by then: the likelihood rises without limit as the offset closes on it. The fit returns a lower peak.
     - Known, and said (``"local maximum"``, or ``"no finite maximum"`` where the search found no lower peak).
   * - The spread ``fixed`` (``beta``, ``sigma``)
     - Some unit is known to have failed, and some to have been running at some age.
     - Condition checked, fit argued: the seven families from Weibull to GumbelLEV.
   * - The position ``fixed`` (``alpha``, ``mu``)
     - A failure at the fixed value does not explain every row; and, with no exact failure and no interval, the chance of failure rises with age about it (units all looked at once, at that age, leave a whole curve).
     - The same.
   * - A parameter of a Gamma, a Beta, a Gompertz or an InverseGaussian ``fixed``
     - Some unit was running at some age. For the first three, some unit is known to have failed. For an InverseGaussian, a failure at its fixed mean does not explain every row; or, with ``lam`` fixed, not too many units outlasted the failures.
     - Condition checked (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/gamma_beta_gompertz>`). Fit argued, but for a shape of a Beta held below 1 beside censored rows.
   * - A parameter of another family ``fixed``
     - No condition is worked out in advance
     - Fit argued on some data: a BirnbaumSaunders with ``beta`` fixed, on failures and running units. Else open.
   * - ``MixtureModel``
     - *No* solution where a component can shrink onto one exact failure; those of an Exponential, a Rayleigh, a Hypoexponential and a discrete family cannot.
     - Known, and said (``"local maximum"``).

.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - Parametric competing risks and multi-state models, fitted a cause or a transition at a time
     - What each fit needs by itself, with the units that left another way as still running
     - As each fit
   * - The same, fitted together (interval or left censored rows); panel multi-state models
     - Not known
     - Open
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - No combination of the coefficients separates the outcomes. *Exact, argued.*
     - Condition checked, fit argued
   * - Two-series copulas (Clayton, Gumbel, Frank, Joe, AMH, Gaussian), given the margins
     - *None* where both series are at the same fitted probability in every row, or every row is likeliest at perfect dependence
     - Fit argued for most data
   * - Other copulas, vines, ``CopulaRegression``
     - Not known
     - Open (the Gaussian copula of more series: argued on complete rows)
   * - ``GammaProcess``, ``WienerProcess``
     - Two increments of different rates on every stress clock; with increments of 0 and stresses, some more
     - Condition checked (written, not read: :doc:`Theorem 1 </proofs/degradation_joint>`, :doc:`Theorem 8 </proofs/degradation_joint>`). Fit checked (written, not read: :doc:`Theorem 4 </proofs/degradation_joint>`, :doc:`Theorem 5 </proofs/degradation_joint>`, :doc:`Theorem 6 </proofs/degradation_joint>`, :doc:`Theorem 7 </proofs/degradation_joint>`, :doc:`Theorem 8 </proofs/degradation_joint>`, :doc:`Theorem 10 </proofs/degradation_joint>`): without stresses and, for the Wiener process, with one covariate; else with ``maximum_check()``. ``gauge=``: open
   * - ``DestructiveDegradation``
     - Three exact readings at two times or more, not all on one path; or censored ones that hold the path
     - Normal, LogNormal, Logistic, Gumbel, GumbelLEV: condition and fit checked (written, not read: :doc:`Theorem 11 </proofs/degradation_joint>`). Weibull, LogLogistic: a condition that is enough, fit checked at two times (written, not read: :doc:`Theorem 12 </proofs/degradation_joint>`). Other responses: open
   * - Joint models
     - Not known; some data have *none*, such as a marker without noise
     - Open; only the lifetime's parameters can run off (written, not read: :doc:`Theorem 20 </proofs/degradation_joint>`)
   * - ``Turnbull``
     - Not known
     - Open (``BivariateTurnbull``: argued where the search ends close enough to the maximum)
   * - ``KaplanMeier``, ``NelsonAalen`` and the other estimates by a formula
     - Nothing: they are not found by a search
     - --
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``, ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Not known
     - Open

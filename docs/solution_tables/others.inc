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
     - With constant rates: some unit known to have spent time in each state that is left, and for most ways back a little more. With shapes: failures from each cause that no one age fits. Not known for wrongly recorded states and most other data
     - Condition checked where one is known; the fit for most constant rates, and for two causes on request
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - No combination of the coefficients separates the outcomes. *Exact, argued.*
     - Condition checked, fit argued
   * - Two-series copulas (Clayton, Gumbel, Frank, Joe, AMH, Gaussian), given the margins
     - *None* where both series are at the same fitted probability in every row, or every row is likeliest at perfect dependence
     - Fit argued for most data
   * - Other copulas, vines, ``CopulaRegression``
     - Not known
     - Open (the Gaussian copula of more series: argued on complete rows)
   * - ``WienerProcess`` without stresses
     - Not known in advance
     - Fit argued
   * - ``GammaProcess``, ``DestructiveDegradation``, joint models
     - Not known; some data have *none*
     - Open
   * - ``Turnbull``
     - Not known
     - Open (``BivariateTurnbull``: argued where the search ends close enough to the maximum)
   * - ``KaplanMeier``, ``NelsonAalen`` and the other estimates by a formula
     - Nothing: they are not found by a search
     - --
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``, ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Not known
     - Open

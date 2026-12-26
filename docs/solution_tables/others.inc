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
     - No combination of the coefficients separates the outcomes. *Exact.*
     - Condition checked, fit argued
   * - Two-series copulas (Clayton, Gumbel, Frank, Joe, AMH, Gaussian), given the margins
     - One row that cannot have the same fitted probability in both series; for the Frank and the Gaussian also one whose two cannot add up to 1. The AMH needs nothing. Without such a row there is *none* where some row is seen in both series, but for rare ties
     - Condition checked, fit argued for most data
   * - Clayton, Gumbel, Frank and Joe copulas of more series, given the margins
     - One row that cannot have the same fitted probability in all its series. Without it there is *none* where some row is seen in two series or more, but for rare ties
     - Condition checked, fit argued for complete rows; for most others with ``maximum_check()``
   * - Gaussian copula of more series, given the margins
     - As many complete rows as series, whose normal scores are not all in one plane through the origin. *Enough.*
     - Fit argued where few rows are censored
   * - Student-t copula, given the margins
     - Of two series: *none* where the rows at one fitted probability in both outnumber all that rule it out. Of more: not known
     - That case is refused; else open
   * - ``CopulaRegression``, given the regressions
     - With one dependence for every row, as for the copulas of two series, each age at its row's covariates
     - Condition checked, fit argued with ``maximum_check()``
   * - Margins and copula fitted together (``how='MLE'``)
     - Two series and margins of one kind: more than half of the rows seen in both series off any one line. *Enough.* Else not known, and some data have *none*
     - Open, but for that condition
   * - Vines
     - Not known, but where every later tree is independence: there as for each pair
     - Open, but for that case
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

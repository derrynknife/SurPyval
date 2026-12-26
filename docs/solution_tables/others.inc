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
   * - ``Turnbull`` with ``turnbull_estimator='Kaplan-Meier'``, without truncation or with it on one side; ``BivariateTurnbull``; ``CompetingRisks`` of interval censored data
     - Nothing without truncation. With late entry: no unit may have failed at a time, before the last entry, that none who had entered by then is known to have outlived, if it is known to have failed before the latest time that some unit reached. *Exact.*
     - Proven
   * - ``Turnbull`` in the same way, truncated on both sides
     - Failures alone: of the times that units link, however they are split in two, some unit that failed in each part could have been seen failing in the other. *Exact.* With censoring: enough conditions only, as the counts can decide
     - Proven for failures alone; with censoring open, and there can be two peaks
   * - ``KaplanMeier``, ``MultiState``, and ``CompetingRisks`` of failures and running units
     - At no time does every unit being watched fail while another enters then or later (``MultiState``: nothing). *Exact.*
     - Proven
   * - ``NelsonAalen`` and the other estimates by a formula
     - Nothing: they are not found by a search, and maximise no likelihood
     - --
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``, ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Not known
     - Open

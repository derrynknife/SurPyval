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
     - One row that cannot have the same fitted probability in both series; for the Frank and the Gaussian also one whose two cannot add up to 1. The AMH needs nothing. Without such a row there is *none* where some row is seen in both series, but for rare ties (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/copulas>`, :doc:`Theorem 2 </proofs/copulas>`).
     - Condition checked, fit for most data (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/copulas>`)
   * - Clayton, Gumbel, Frank and Joe copulas of more series, given the margins
     - One row that cannot have the same fitted probability in all its series. Without it there is *none* where some row is seen in two series or more, but for rare ties (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/copulas>`).
     - Condition checked, fit for complete rows (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/copulas>`); for most others with ``maximum_check()``
   * - Gaussian copula of more series, given the margins
     - As many complete rows as series, whose normal scores are not all in one plane through the origin. *Enough* (worked out, not checked by Lean: :doc:`Theorem 6 </proofs/copulas>`).
     - Fit where few rows are censored (worked out, not checked by Lean: :doc:`Theorem 7 </proofs/copulas>`, :doc:`Theorem 8 </proofs/copulas>`)
   * - Student-t copula, given the margins
     - Of two series: *none* where the rows at one fitted probability in both outnumber all that rule it out (worked out, not checked by Lean: :doc:`Theorem 9 </proofs/copulas>`). Of more: not known
     - That case is refused; else open
   * - ``CopulaRegression``, given the regressions
     - With one dependence for every row, as for the copulas of two series, each age at its row's covariates (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/copulas>`).
     - Condition checked, fit argued with ``maximum_check()``
   * - Margins and copula fitted together (``how='MLE'``)
     - Two series and margins of one kind: more than half of the rows seen in both series off any one line. *Enough* (worked out, not checked by Lean: :doc:`Theorem 14 </proofs/copulas>`). Else not known, and some data have *none*
     - Open, but for that condition
   * - Vines
     - Not known, but where every later tree is independence: there as for each pair (worked out, not checked by Lean: :doc:`Theorem 10 </proofs/copulas>`).
     - Open, but for that case
   * - ``GammaProcess``, ``WienerProcess``
     - Two increments of different rates on every stress clock; with increments of 0 and stresses, some more
     - Condition checked (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/degradation_joint>`, :doc:`Theorem 8 </proofs/degradation_joint>`). Fit checked (worked out, not checked by Lean: :doc:`Theorem 4 </proofs/degradation_joint>`, :doc:`Theorem 5 </proofs/degradation_joint>`, :doc:`Theorem 6 </proofs/degradation_joint>`, :doc:`Theorem 7 </proofs/degradation_joint>`, :doc:`Theorem 8 </proofs/degradation_joint>`, :doc:`Theorem 10 </proofs/degradation_joint>`): without stresses and, for the Wiener process, with one covariate; else with ``maximum_check()``. ``gauge=``: open
   * - ``DestructiveDegradation``
     - Three exact readings at two times or more, not all on one path; or censored ones that hold the path
     - Normal, LogNormal, Logistic, Gumbel, GumbelLEV: condition and fit checked (worked out, not checked by Lean: :doc:`Theorem 11 </proofs/degradation_joint>`). Weibull, LogLogistic: a condition that is enough, fit checked at two times (worked out, not checked by Lean: :doc:`Theorem 12 </proofs/degradation_joint>`, worked out, not checked by Lean: :doc:`Theorem 26 </proofs/degradation_joint>`). Other responses: open
   * - Joint models
     - Not known; some data have *none*, such as a marker without noise
     - Open; only the lifetime's parameters can run off (worked out, not checked by Lean: :doc:`Theorem 20 </proofs/degradation_joint>`)
   * - ``Turnbull`` with ``turnbull_estimator='Kaplan-Meier'``, without truncation or with it on one side; ``BivariateTurnbull``; ``CompetingRisks`` of interval censored data
     - Nothing without truncation (proven: :doc:`Theorem 1 </proofs/nonparametric>`). With late entry: no unit may have failed at a time, before the last entry, that none who had entered by then is known to have outlived, if it is known to have failed before the latest time that some unit is known to have reached. *Exact* (proven: :doc:`Theorem 10 </proofs/nonparametric>`).
     - Condition checked; fit shown to be the best without truncation (proven: :doc:`Theorem 3 </proofs/nonparametric>`) and with it (worked out, not checked by Lean: :doc:`Theorem 14 </proofs/nonparametric>`)
   * - ``Turnbull`` in the same way, truncated on both sides
     - Failures alone: of the times that units link, however they are split in two, some unit that failed in each part could have been seen failing in the other. *Exact* (proven: :doc:`Theorem 11 </proofs/nonparametric>`). With censoring: enough conditions only (proven: :doc:`Theorem 9 </proofs/nonparametric>`), as the counts can decide (worked out, not checked by Lean: :doc:`Theorem 13 </proofs/nonparametric>`)
     - Failures alone: condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 15 </proofs/nonparametric>`). With censoring: open, and there can be two peaks (worked out, not checked by Lean: :doc:`Theorem 16 </proofs/nonparametric>`); ``maximum_check()`` settles most data with a few different windows (worked out, not checked by Lean: :doc:`Theorem 31 </proofs/nonparametric>`)
   * - ``KaplanMeier``, ``MultiState``, and ``CompetingRisks`` of failures and running units
     - At no time does every unit being watched fail while another enters then or later. *Exact* (proven: :doc:`Theorem 6 </proofs/nonparametric>`, :doc:`Theorem 7 </proofs/nonparametric>`). ``MultiState``: nothing (worked out, not checked by Lean: :doc:`Theorem 8 </proofs/nonparametric>`)
     - Condition checked, and a formula that gives the best answer (proven: :doc:`Theorem 6 </proofs/nonparametric>`, :doc:`Theorem 7 </proofs/nonparametric>`; ``MultiState``: worked out, not checked by Lean: :doc:`Theorem 8 </proofs/nonparametric>`)
   * - ``NelsonAalen`` and the other estimates by a formula
     - Nothing: they are not found by a search, and maximise no likelihood
     - --
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``, ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Not known
     - Open

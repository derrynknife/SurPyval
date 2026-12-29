.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: By maximum likelihood (Cox models: by the partial likelihood)
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - ``WeibullPH``
     - No such direction. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running. Where every unit entered late, the likelihood must rise from the best law whose hazard is constant in the log age. *Exact.*
     - Condition checked (proven: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`), and one best answer at most (proven: :doc:`Theorem 2 </proofs/regressions>`); fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/regressions>`): any censoring. Failures and running units with left truncation: condition checked (proven: :doc:`Theorem 11 </proofs/truncated_regressions>`), fit argued. Left truncation with any other rows: condition checked where a unit watched from the start failed at a known age (proven: :doc:`Corollary 4 </proofs/truncated_regressions>`), the fit only on request. Other truncation: open, or on request
   * - ``WeibullAFT``, ``ExponentialPH``, ``ExponentialAFT``, ``GumbelPH``, ``PH(Geometric)``
     - No such direction. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running. Where every unit entered late, the likelihood must rise from the best law whose hazard is constant in the log age. *Exact.*
     - Condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`, :doc:`Theorem 4 </proofs/regressions>`, :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`): any censoring. Failures and running units with left truncation: condition checked, fit argued. Left truncation with any other rows, for a Weibull and a Gumbel: condition checked where a unit watched from the start failed at a known age (worked out, not checked by Lean: :doc:`Corollary 4 </proofs/truncated_regressions>`), the fit only on request. Other truncation: open, or on request
   * - ``AFT(LogLogistic)``
     - As above. *Exact.*
     - Condition checked, fit shown to be the best (proven: :doc:`Theorem 1 </proofs/logistic_solved>`, :doc:`Theorem 2 </proofs/logistic_solved>`, :doc:`Theorem 4 </proofs/logistic_solved>`): any censoring. Truncation: open
   * - ``PO(LogLogistic)``, ``LogisticPO``
     - As above. *Exact.*
     - Condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/logistic_solved>`, :doc:`Theorem 2 </proofs/logistic_solved>`, :doc:`Theorem 4 </proofs/logistic_solved>`): any censoring. Truncation: open
   * - ``LogNormalAFT``, ``PH(DiscreteWeibull)``
     - As above. *Exact.*
     - Condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`, :doc:`Theorem 4 </proofs/regressions>`, :doc:`Theorem 5 </proofs/regressions>`): any censoring. Truncation: open
   * - ``AcceleratedLife`` of a Weibull, Exponential or LogNormal, with a life model whose log life is a sum; of a Gumbel, Normal or Logistic with ``Linear`` or ``GeneralLinear``
     - As above, with the terms of the life model as covariates. With one stress, failures at two stresses, and at two ages at one of them, are enough. *Exact, argued.*
     - Condition checked, fit argued: any censoring. With truncation: a Weibull, an Exponential and a Gumbel on failures and running units that entered late, a LogNormal and a Normal on failures only; else open
   * - ``AcceleratedLife`` of a Weibull, Exponential or LogNormal with ``Linear``, or ``GeneralLinear`` of one stress
     - Enough: at the lowest and at the highest stress a unit that failed or was still running, and at a stress other than each one that failed or was found failed, and no line through every failure (an Exponential does not need the last) (worked out, not checked by Lean: :doc:`Theorem L4 </proofs/additive_distributional>`)
     - Fit shown to be the best: any censoring but intervals, without windows (worked out, not checked by Lean: :doc:`Theorem L1 </proofs/additive_distributional>`, :doc:`Theorem L2 </proofs/additive_distributional>`, :doc:`Theorem L3 </proofs/additive_distributional>`). Else open
   * - ``AcceleratedLife`` with any other life model
     - Not known in advance
     - Fit argued at as many different stresses as the life model has parameters, for the distributions and data of the line above. Else open
   * - ``GammaAFT``, and ``AcceleratedLife`` of a Gamma
     - *None* where there is such a direction
     - Fit argued on failures only, and on any censoring with the shape ``fixed``. Else open
   * - ``PH(Rayleigh)``, ``AFT(Rayleigh)``, ``PO(LogLogistic)``; ``PH(Gompertz)``
     - As above. *Exact.*
     - Condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`, :doc:`Theorem 7 </proofs/regressions>`): any censoring; for the Gompertz failures and running units. Else open
   * - ``NormalAFT``, ``LogisticAFT``, ``GumbelAFT``, ``AFT(GumbelLEV)``
     - With covariates that only name groups, and a failure in each: no age in each group, all above 0 or all below it, explains every row, and the age 0 explains no group. *Exact.*
     - Condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 8 </proofs/regressions>`) for such covariates. With a measured covariate: open
   * - ``LogNormalPO``, ``WeibullPO``, ``NormalPO``, ``GumbelPO``, ``ExponentialPO``, ``PO(Rayleigh)``, ``PO(GumbelLEV)``
     - A failure at a known age, two ages, and no rising function of the age that some mix of the covariates cancels at every failure. *Enough*
     - Known from the data (worked out, not checked by Lean: :doc:`Theorem 9 </proofs/regressions>`, :doc:`Theorem 10 </proofs/regressions>`), and most fits shown to be the best (worked out, not checked by Lean: :doc:`Theorem 15 </proofs/regressions>`), by ``model.maximum_check()`` only: any censoring. Truncation: open
   * - ``LogNormalPH``, ``NormalPH``, ``LogisticPH``, ``PH(LogLogistic)``, ``PH(GumbelLEV)``
     - As for the odds, and that the covariates do not set the first failures apart from every later unit. *None* where they do: the first failure at a covariate of 0 and the later ones at about 1, say
     - Known from the data (worked out, not checked by Lean: :doc:`Theorem 10 </proofs/regressions>`, :doc:`Theorem 11 </proofs/regressions>`, :doc:`Theorem 12 </proofs/regressions>`), and most fits shown to be the best (worked out, not checked by Lean: :doc:`Theorem 15 </proofs/regressions>`), by ``model.maximum_check()`` only: any censoring. Where there is none the fit says ``"local maximum"``. Truncation: open
   * - The other proportional hazards, accelerated failure time and proportional odds models, ``RoystonParmar``
     - *None* where there is such a direction
     - Open (``RoystonParmar``, with or without covariates: argued where the fitted spline rises everywhere)
   * - Additive hazards: ``ExponentialAH``, ``AH(Rayleigh)``
     - Without right truncation, enough: every unit was seen alive for a time, and a failure is among units whose covariates are 0 or cancel (worked out, not checked by Lean: :doc:`Theorem A13 </proofs/additive_distributional>`). Else not known in advance
     - Fit, for most data: any censoring, with or without left truncation (worked out, not checked by Lean: :doc:`Theorem A14 </proofs/additive_distributional>`), and for ``ExponentialAH`` right truncation too (worked out, not checked by Lean: :doc:`Theorem A15 </proofs/additive_distributional>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`)
   * - The other parametric additive hazards models
     - *None* where no unit outlives the last failure and some coefficients give a hazard above 0 at every other one, and no unit a cumulative hazard below 0: the baseline can gather at that failure (worked out, not checked by Lean: :doc:`Theorem A1 </proofs/additive_distributional>`, :doc:`Theorem A11 </proofs/additive_distributional>`). Enough, for failures and running units: two failures at different times, or a failure and a unit still running later, among units whose covariates are all 0 (a Weibull or a Gumbel: one of these seen as late as the last failure too) (worked out, not checked by Lean: :doc:`Theorem A3 </proofs/additive_distributional>`)
     - Known, and said (``"local maximum"``). ``maximum_check()`` can show that no fit with a baseline up to a stated shape is better (argued), and for a Weibull or a Gompertz that none at all is (worked out, not checked by Lean: :doc:`Theorem 6 </proofs/additive_weibull>`, :doc:`Theorem 10 </proofs/additive_weibull>`), with late entry too (worked out, not checked by Lean: :doc:`Theorem 17 </proofs/additive_weibull>`). Else open
   * - ``Distributional`` regressions
     - Where the covariates name groups, what each group needs by itself (worked out, not checked by Lean: :doc:`Theorem D1 </proofs/additive_distributional>`). Else some data have *none*: every failure on one side of the middle of a covariate of the spread, and at it, is at the age that one line in the covariates of the life gives it (worked out, not checked by Lean: :doc:`Theorem D3 </proofs/additive_distributional>`)
     - Fit argued with covariates on the life only, and in groups. With one covariate on the spread, small samples of failures and running units, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem D4 </proofs/additive_distributional>`, :doc:`Theorem D5 </proofs/additive_distributional>`, :doc:`Theorem D6 </proofs/additive_distributional>`). Else open
   * - Zero-inflated regressions (``WeibullZeroInflated``, ...)
     - Not known in advance
     - Fit argued for the Weibull, LogNormal, LogLogistic and Exponential, where it is said which units failed at 0. ``GammaZeroInflated``: open
   * - Cure models (``WeibullMixtureCure``, ``WeibullPromotionTimeCure``, ...)
     - *None* where the covariates explain every failure age, or no unit was still running
     - Fit argued with covariates on ``theta`` (promotion time), or that only name groups (mixture). Else open
   * - ``BinomialRegression``, ``DiscreteTimeRegression``
     - No combination of the coefficients separates the outcomes. *Exact, argued.*
     - Condition checked, fit argued
   * - ``CoxPH``, any ties, strata, late entry and weights; ``CompetingRisksProportionalHazards``, ``FineGray``, ``MultiStateProportionalHazards``, ``AndersenGill`` and the other stacked models
     - An event, and no combination of the covariates for which, at every event time, those that fail have the largest value of all at risk, and some other unit once a smaller one. (With exact or Kalbfleisch-Prentice ties: each that fails has a value at least that of every unit that survives it.) *Exact* (worked out, not checked by Lean: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`).
     - Condition checked, fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 7 </proofs/cox>`, :doc:`Theorem 8 </proofs/cox>`)
   * - ``CoxPH.fit_case_cohort`` and ``fit_nested_case_control``
     - As for ``CoxPH`` (worked out, not checked by Lean: :doc:`Theorem 4 </proofs/cox>`). With ``self-prentice`` and ``borgan-i``, no combination of the covariates by which the cases together gain at least as much as they lose, each measured from the highest of the subcohort at risk with it, unless the combination tells nothing (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/cox>`). Not worked out in advance
     - Data shown to have no best answer are refused. Fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 7 </proofs/cox>`)
   * - ``IntervalCoxPH``, ``CoxPH`` by its full likelihood
     - No combination of the covariates separates the units known to have failed by some time from those known to be running then or later. *Exact* without truncation (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/semiparametric>`); with late entry, for failures at known ages (worked out, not checked by Lean: :doc:`Theorem 2 </proofs/semiparametric>`). Else *enough*, with each failure compared only with units running through its whole interval (worked out, not checked by Lean: :doc:`Theorem 5 </proofs/semiparametric>`)
     - Condition checked. Fit shown to be the best (worked out, not checked by Lean: :doc:`Theorem 3 </proofs/semiparametric>`, :doc:`Theorem 3a </proofs/semiparametric>`, :doc:`Theorem 3b </proofs/semiparametric>`, :doc:`Theorem 7 </proofs/semiparametric>`), but where a unit entered inside the interval of a failure (then by ``maximum_check()``, with one covariate or two: worked out, not checked by Lean: :doc:`Theorem 5 </proofs/semiparametric>`, :doc:`Theorem 9 </proofs/semiparametric>`), where a failure of another cause may lie in it, or with right truncation: open
   * - ``ProportionalOdds``
     - No combination of the covariates separates the failures from the units at risk with them. *Exact* without entries after the first failure (worked out, not checked by Lean: :doc:`Theorem 4 </proofs/semiparametric>`). Else *enough*, with units that entered before the first failure (worked out, not checked by Lean: :doc:`Theorem 6 </proofs/semiparametric>`)
     - Condition checked. Fit shown to be the best without entries after the first failure (worked out, not checked by Lean: :doc:`Theorem 8 </proofs/semiparametric>`). Else open
   * - Shared frailty with a Weibull or an Exponential baseline (``WeibullFrailty``, ...), failures and right censored rows
     - A failure, and no combination of the covariates that separates the units. For the Exponential with a gamma or an inverse Gaussian frailty, and for the Weibull with an inverse Gaussian one, *exact* (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 3 </proofs/frailty>`, :doc:`Theorem 5 </proofs/frailty>`). Else *enough*, with a group in which a unit failed before the group's last age, that no combination of the covariates moves to its end (worked out, not checked by Lean: :doc:`Theorem 3 </proofs/frailty>`)
     - The fit, but for the positive stable frailty: with a gamma one up to 400 rows and where no frailty is among the answers, else by ``maximum_check()``, for a lognormal one up to a variance of about 3 (worked out, not checked by Lean: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>`). Inspected units and late entry: in part, see the :doc:`Proof Record </Proof Record>`. Another baseline: open
   * - ``CoxFrailty``, and ``CoxMixedEffects`` with one random intercept
     - What ``CoxPH`` without the frailty needs. *Exact*, but for a lognormal frailty and the random intercept (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 3 </proofs/frailty>`, :doc:`Theorem 5 </proofs/frailty>`, :doc:`Theorem 11 </proofs/frailty>`). For these *enough*, with a failure at which units of two groups are at risk, and for the random intercept without strata or late entry (worked out, not checked by Lean: :doc:`Theorem 13 </proofs/frailty>`)
     - The fit with a gamma frailty: where no frailty is best, else by ``maximum_check()`` (worked out, not checked by Lean: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 11 </proofs/frailty>`, :doc:`Theorem 12 </proofs/frailty>`). Else open
   * - Recurrent-event models with a gamma, log-normal or inverse Gaussian frailty
     - No covariate that separates the events, and, but for the inverse Gaussian, an event before the last age that its own cluster was watched to. *Enough.* worked out, not checked by Lean: :doc:`Theorem 2 </proofs/recurrent_frailty>`, :doc:`Theorem 4 </proofs/recurrent_frailty>`, :doc:`Theorem 19 </proofs/recurrent_frailty>`
     - Mostly tested
   * - ``ExcessHazard``
     - Without covariates nothing. With one interval and groups: in every group more events than the population's rates explain, or in none (worked out, not checked by Lean: :doc:`Theorem E3 </proofs/additive_distributional>`). Else *none* where the covariates separate the units with more events from the others (worked out, not checked by Lean: :doc:`Theorem E4 </proofs/additive_distributional>`)
     - Such data are refused. Fit shown to be the best without covariates, with one interval and groups, and where the likelihood is concave (worked out, not checked by Lean: :doc:`Theorem E2 </proofs/additive_distributional>`, :doc:`Theorem E3 </proofs/additive_distributional>`, :doc:`Theorem E5 </proofs/additive_distributional>`). Else open
   * - Equivalent time scales (``WeibullEquivalence``, ...)
     - A failure seen; no ``k``, nor the second clock alone, gives every failure one combined age that every other unit allows; some ``k`` does as well as the second clock alone; and the failures and the units running are not all at 0 on one of the clocks. *Exact*, without covariates and late entry (worked out, not checked by Lean: :doc:`Theorem 1 </proofs/equivalence_ageing>`, :doc:`Theorem 2 </proofs/equivalence_ageing>`, :doc:`Theorem 3 </proofs/equivalence_ageing>`). An Exponential doesn't need the first
     - Condition checked. The fit, worked out, not checked by Lean: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>`, :doc:`Theorem 14 </proofs/equivalence_ageing>`, but for a Gamma with units running, and most late entry
   * - Service ageing (``WeibullServiceAgeing``, ...)
     - With a failure seen and the exponential rate: a failure sooner after a service than its item's longest time without one, and, but for an Exponential, failed items that differ in that time and in their number of services, and no rate that gives every failure one effective age. *Enough* (worked out, not checked by Lean: :doc:`Theorem 6 </proofs/equivalence_ageing>`, :doc:`Theorem 7 </proofs/equivalence_ageing>`). With a power rate and ``p`` held, as for two clocks. *None* with both its numbers free where a failure is at the longest time since a service (worked out, not checked by Lean: :doc:`Theorem 9 </proofs/equivalence_ageing>`)
     - The fit, where one number of the rate is free, but for a Gamma with items running: worked out, not checked by Lean: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>`, :doc:`Theorem 14 </proofs/equivalence_ageing>`. Else open

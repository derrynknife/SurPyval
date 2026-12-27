Case-Cohort and Nested Case-Control
===================================

Sometimes the follow-up of a large cohort is cheap, but measuring the
covariates is not: a blood sample has to be assayed, old records read by
hand, a part sent to a laboratory. When the event is rare, almost all of
that cost would go on units that never have it, and they carry little of
the information about a hazard ratio. Two designs measure the covariates
on every case (each unit with the event) and only a sample of the
others.

- **Case-cohort.** At the start, a random *subcohort* is drawn from the
  whole cohort. The covariates are measured on the subcohort and on
  every case, whether in the subcohort or not. One subcohort serves for
  every outcome studied in the cohort.
- **Nested case-control.** Each time a unit has the event, a few
  *controls* are drawn at random from the units still at risk at that
  moment. The case and its controls form a *matched set*, and the
  covariates are measured on them.

Fitting an ordinary Cox model to such a sample would be wrong: the
cases are far more common in it than in the cohort, and the risk sets
are not the cohort's. SurPyval fits the estimators that correct for the
sampling.

In plain words
--------------

- **What is estimated.** The same hazard ratios as a Cox fit to the
  whole cohort would give (``exp(params)``), with standard errors and
  Wald intervals in ``summary()``.
- **Case-cohort.** At each event time the case is compared with the
  subcohort members still at risk, who stand in for everyone at risk.
  The estimators differ only in whether the case itself is in that risk
  set and how the members are weighted; in practice they agree closely.
  The standard errors have two parts: the usual one, from the events, and
  one for having sampled the subcohort, which vanishes when the subcohort
  is the whole cohort.
- **Nested case-control.** Each case is compared with its own matched
  set: given that one member of the set had the event then, how likely
  is it that it was this one, given everyone's covariates? This is the
  conditional logistic likelihood, the Cox partial likelihood on a
  sampled risk set.
- **Absolute risks.** A case-cohort sample knows the sampling fraction
  (the subcohort's size against the cohort's), so it can estimate the
  baseline hazard, and ``sf``, ``Hf`` and the other curves are given, with
  bounds. A nested case-control sample does not say how many of the
  cohort were at risk at each event. Tell it (``at_risk``), and it gives
  the curves and their bounds too; without it they refuse and say so.

A case-cohort fit
-----------------

The data are one row per unit sampled: its time ``x``, ``c`` (0 a case,
1 right censored), its covariates, and ``subcohort``, True for the
subcohort's members. A unit outside the subcohort must be a case.
``cohort_size`` is the size of the cohort the subcohort was drawn from.

.. code:: python

    import numpy as np
    from surpyval import CoxPH

    rng = np.random.default_rng(1)
    z = rng.normal(size=2000)                      # the whole cohort
    t = rng.exponential(1 / (0.02 * np.exp(0.7 * z)))
    x, c = np.minimum(t, 10.0), (t > 10.0).astype(int)
    sub = rng.random(2000) < 0.15                  # a 15% subcohort
    keep = sub | (c == 0)                          # and every case

    model = CoxPH.fit_case_cohort(
        x[keep], z[keep], subcohort=sub[keep], cohort_size=2000,
        c=c[keep],
    )
    model.params, model.standard_errors()
    # (array([0.7095]), array([0.0892]))

Here the whole cohort's fit gives 0.711 with a standard error of
0.048: the sample of 664 units recovers the hazard ratio, with the wider
interval its smaller size implies.

``method`` chooses the estimator, with the names of R's
``survival::cch``:

``"prentice"`` (the default)
    The risk set at a case's time is the subcohort at risk, plus the case
    if it is from outside the subcohort (Prentice 1986). Its variance is
    Self-Prentice's, evaluated at the Self-Prentice estimate, by
    ``cch``'s convention (the two share their large-sample variance).
``"self-prentice"``
    The subcohort at risk alone (Self and Prentice 1988). It has the
    same large-sample variance as Prentice's. A case from outside
    the subcohort is not in its own risk set, so in a small sample one
    case can gain what another loses, however far a coefficient goes.
    There is no best estimate then: the data are refused, saying so, and
    Prentice's fit of them has an estimate and no standard error.
``"lin-ying"``
    Every case while at risk, and each non-case of the subcohort
    weighted up to stand for the cohort's non-cases (Lin and Ying 1993).
    ``robust=True`` replaces the first (model-based) term of its
    variance by a robust one, as ``cch(..., robust = TRUE)``.
``"barlow"``
    A weighted Cox fit: a subcohort member counts as the inverse of the
    sampling fraction, a case counts once at its event, with the robust
    variance (Barlow 1994).
``"borgan-i"``, ``"borgan-ii"``
    For a subcohort drawn separately within strata (say, more from a
    rare exposure group): Self-Prentice and Lin-Ying with each stratum's
    own sampling fraction (Borgan et al. 2000). Give the stratum of each
    unit as ``sampling_strata`` and ``cohort_size`` as a dict of each
    stratum's size in the cohort. The model itself is not stratified.

Delayed entry (``tl``) is taken by every method. Each estimator's
estimating equation and variance, with its source, is in the API
reference of :func:`~surpyval.univariate.regression.proportional_hazards.case_cohort.fit_case_cohort`.

Bounds on a case-cohort curve
-----------------------------

``cb`` gives pointwise Wald bounds on ``sf``, ``ff`` and ``Hf``, as for
``CoxPH.fit``. Continuing the example, the chance of no event by time 5
for a unit with ``z = 1``:

.. code:: python

    model.sf(5.0, [1.0]).round(3), model.cb(5.0, [1.0]).round(3)
    # (np.float64(0.809), array([0.775, 0.838]))

They are wider than the whole cohort's would be, because the subcohort
is a sample. Another subcohort would have given other coefficients, and
also other risk sets, so another baseline. The variance counts both and
how they go together: for each member it works out how far the curve would
move if that member stood for a little more of the cohort, and adds up the
squares, about their mean, times the share of the cohort that was not
sampled. When the whole cohort is sampled nothing is added and the bounds
are ``CoxPH.fit``'s (with Breslow ties, as the baseline here is always
Breslow's). With delayed entry a member counts only while it is at risk.
The estimators and the coefficients' variances are the published ones;
this variance of the curve is SurPyval's own derivation. The formula is in
the reference of
:class:`~surpyval.univariate.regression.proportional_hazards.case_cohort.CaseCohortModel`.

- **Late in the study** the last cases may die when no other member of
  the subcohort is left. Nobody then stands for the units that were not
  sampled, and the variance cannot be estimated: the bounds are ``nan``
  from that death on, with a warning that says from when. For Borgan's
  methods this is so as soon as every sampled member of one stratum has
  left.
- **How well they hold.** In simulations of small studies (a cohort of
  800, a subcohort of 120, about 145 cases) 95% intervals held the average
  estimate 93 to 97% of the time, with delayed entry and heavy ties too.
  Borgan I at covariates far from the mean was the exception, 92.2 to
  94.2%.
  Against the true curve, in 1000 cohorts of 1000 with delayed entry and
  ties, Prentice, Lin-Ying, Borgan II and nested case-control bounds held
  it 94.2 to 96.4% of the time at two times and two covariate rows.
- ``method="bootstrap"`` is refused: a resample of the cohort needs the
  units that were never sampled.

What a case-cohort fit refuses
------------------------------

The estimators maximise a *pseudo*-likelihood, whose value is not the
likelihood of the data. So ``log_likelihood``, ``aic()``, ``bic()`` and
``likelihood_ratio_test()`` refuse; compare models by the Wald tests of
``summary()``. The residuals and ``diagnose()`` refuse too (the sample's
rows are not the cohort's units). Each refusal says why and what to use
instead.

The baseline is Breslow's, with each risk set weighted by the inverse of
each member's chance of being sampled: a subcohort member counts as the
cohort's size over the subcohort's (within its stratum for Borgan I), a
case counts once at its own event; for Lin-Ying and Borgan II, their own
weights.

A nested case-control fit
-------------------------

The data are one row per sampled unit: its covariates, ``case`` (True for
the case) and ``sets``, its matched set. No times are needed for the
hazard ratios.

.. code:: python

    model = CoxPH.fit_nested_case_control(Z, case, sets)
    model.summary()

The default ``tie_method="exact"`` is the exact conditional likelihood
(R's ``clogit``); where several cases share a set (tied event times)
``"efron"`` and ``"breslow"`` are its approximations, and with one case
per set the three agree. A set with no case or no control says nothing
about the hazard ratios and is left out, with a warning. The conditional
likelihood is a true likelihood, so ``log_likelihood``,
``likelihood_ratio_test()`` and the information criteria are given.

Absolute risks from a nested case-control sample
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give each set's event time ``x`` and how many of the whole cohort were
``at_risk`` then, the case included (the same value in every row of the
set). This is usually known: it needs only the cohort's entry and exit
times, not its covariates.

.. code:: python

    model = CoxPH.fit_nested_case_control(
        Z, case, sets, x=event_time, at_risk=number_at_risk
    )
    model.sf(5.0, z), model.cb(5.0, z)

A set of :math:`m` units drawn from :math:`n` at risk is weighted up by
:math:`n / m`, and its case adds one over the weighted risk sum to the
baseline (Borgan, Goldstein and Langholz 1995; Langholz and Borgan 1997).
The controls are drawn afresh at each event, so the bounds need no extra
term for the sampling. The coefficients do not change.

- **Every case of the cohort must be in the sample**, and the controls
  must be a random draw from everyone at risk, matched on nothing but
  time. Neither can be seen in the data, and the baseline is wrong
  without it. Controls matched on a group usually show as different
  ``at_risk`` values at one time, which are refused.
- **A case with no control** says nothing about the hazard ratios, but
  counts in the baseline.
- **Several cases in one set** (tied event times). The published estimator
  has one case a set. With several, weighting the whole set by
  :math:`n / m` counts the cases as if each stood for others, and made the
  curve 11 to 13% too low in simulations with heavy ties and two controls
  a case. SurPyval's own extension is used instead: for each case, the
  others in the set stand for themselves, and the case with the controls
  is weighted up to the rest of the risk set. With one case a set it is
  the published estimator, and with everyone at risk in the set it is
  Breslow's. It was within 1.5% of the whole cohort's curve in the same
  simulations. The bounds allow for what the cases of a set share: the
  same controls, and that both the curve and the hazard ratio turn on
  which of the set's units are the cases. With 6 to 7 cases a set, 95%
  bounds held the true curve 93 to 96% of the time with two controls a
  case and 92 to 95% with two controls a set. With a single control a set
  they are too wide (96 to 99%).

Saving a model
--------------

Both kinds of fit save and load like any other (``to_dict``,
``to_json``). The data are not stored, but what the bounds need is, so a
restored model gives the same curves and the same ``cb``.

Checked against
---------------

Every case-cohort estimator matches R's ``survival`` 3.8.12 (``cch``,
and ``coxph`` with Barlow's weights) on the National Wilms Tumor Study
example of ``?cch``, with and without delayed entry, to about 1e-9 in
the coefficients and the standard errors; the nested case-control fit
matches ``clogit`` on ``infert`` and on a nested case-control sample of
the same cohort, exact and Breslow. With the whole cohort taken as the
subcohort every estimator is the ordinary ``CoxPH.fit``. The script is
``scripts/reference/reference_r_case_cohort.R``.

The bounds of the case-cohort curves are checked against ``CoxPH.fit``'s
own where the whole cohort is sampled (to 1e-10), and against their
definition written out unit by unit on a small sample with delayed entry
and ties, each unit's influence taken by a numerical derivative. The
nested case-control baseline is checked in the same two ways.

References
----------

- Borgan, Ø., Goldstein, L. and Langholz, B. (1995). Methods for the
  analysis of sampled cohort data in the Cox proportional hazards model.
  *Annals of Statistics* 23, 1749-1778.
- Langholz, B. and Borgan, Ø. (1997). Estimation of absolute risk from
  nested case-control data. *Biometrics* 53, 767-774.
- Prentice, R. L. (1986). A case-cohort design for epidemiologic cohort
  studies and disease prevention trials. *Biometrika* 73, 1-11.
- Self, S. G. and Prentice, R. L. (1988). Asymptotic distribution
  theory and efficiency results for case-cohort studies. *Annals of
  Statistics* 16, 64-81.
- Lin, D. Y. and Ying, Z. (1993). Cox regression with incomplete
  covariate measurements. *JASA* 88, 1341-1349.
- Barlow, W. E. (1994). Robust variance estimation for the case-cohort
  design. *Biometrics* 50, 1064-1072.
- Therneau, T. M. and Li, H. (1999). Computing the Cox model for
  case-cohort designs. *Lifetime Data Analysis* 5, 99-112.
- Borgan, Ø., Langholz, B., Samuelsen, S. O., Goldstein, L. and Pogoda,
  J. (2000). Exposure stratified case-cohort designs. *Lifetime Data
  Analysis* 6, 39-58.
- Goldstein, L. and Langholz, B. (1992). Asymptotic theory for nested
  case-control sampling in the Cox regression model. *Annals of
  Statistics* 20, 1903-1928.

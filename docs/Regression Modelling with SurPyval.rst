
Regression Modelling with SurPyval
==================================

The time until an event — a failure, death, recovery — will almost always depend
on external factors. A bearing may last longer in a cool, clean environment than
in a hot, dirty one. A patient's survival may depend on age, dosage, and
comorbidities. The question regression modelling answers is: *how much* do these
factors matter, and in what direction?

For the concepts and mathematics behind the regression families used here — the
proportional-hazards, accelerated-failure-time, accelerated-life, proportional-odds
and additive-hazards models, the Cox partial likelihood and its tie corrections,
the Cox diagnostics, robust, stratified and frailty fits, time-varying
covariates, survival trees, and prediction-validation metrics — see the
:doc:`regression analysis` page. This page is the practical companion: every
example runs, and each section links back to the theory it relies on. The full
API reference is under :doc:`surpyval.regression`.

Regression survival modelling is fundamentally about capturing the relationship
between covariates :math:`Z` and the survival distribution. Unlike ordinary
regression, we must handle censored observations — items that had not yet failed
when we stopped watching them — and we want our model to remain valid as a
probability distribution (survival functions must start at 1 and decay to 0).

For the rest of this page we assume the following imports:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np
    from matplotlib import pyplot as plt

**How this page is organised.** It is long, and it builds up in four parts.
First, how the families differ and the conventions every fitter shares (the
data arguments and how predictions pair times with covariates). Second, the
*semi-parametric* models, which leave the baseline to the data: the Cox model
with its whole toolkit — tied times, delayed entry, DataFrames and formulas,
time-varying covariates, the proportional-hazards check, robust errors and
strata — then its accelerated-time counterpart Buckley-James, censored
quantile regression and the additive-hazards model. Third, the *parametric* families — proportional
hazards, accelerated failure time, proportional odds, their confidence bounds,
accelerated life testing, time-varying covariates across families and shared
frailty. Fourth, drawing what a fitted model says a covariate does, choosing
between fitted models, validating their predictions, and saving them. If you already know the question you are asking, the table
below points straight to the section that answers it.

.. list-table:: Which model, when
   :header-rows: 1
   :widths: 44 28 28

   * - If you want to ...
     - use
     - see
   * - estimate hazard ratios without assuming a lifetime distribution
     - ``CoxPH``
     - `Semi-Parametric — Cox Proportional Hazards`_
   * - predict the whole lifetime distribution, extrapolate beyond the data,
       or use left- or interval-censored data
     - ``WeibullPH``, ``PH(dist)``, and the other parametric families
     - `Parametric Proportional Hazards (PH)`_
   * - say "this factor costs a fraction of the life" (a time ratio)
     - ``WeibullAFT``, ``LogNormalAFT``; ``BuckleyJames`` with no
       distribution assumed
     - `Accelerated Failure Time (AFT)`_,
       `Semi-Parametric — Buckley-James (AFT)`_
   * - see how a covariate changes a quantile itself (the B10, the median),
       with no PH or AFT assumption
     - ``QuantileRegression``
     - `Semi-Parametric — Censored Quantile Regression`_
   * - carry accelerated-test results to use conditions through a physical
       stress-life law
     - ``AcceleratedLife(Weibull, life_models.Exponential)``, ...
     - `Accelerated Life (AL)`_
   * - model an effect that fades as time goes on
     - ``LogisticPO``, ``PO(dist)``; ``ProportionalOdds`` with no
       distribution assumed
     - `Proportional Odds (PO)`_,
       `Semi-Parametric — Proportional Odds`_
   * - report an excess risk (extra failures per unit time)
     - ``AdditiveHazards``, ``WeibullAH``
     - `Semi-Parametric — Additive Hazards`_
   * - use covariates that change during follow-up, or forecast along a
       planned covariate path
     - ``fit_tvc`` (Cox, PH, AH, PO, AFT); ``sf_tvc``, and ``cb_tvc`` /
       ``mean_tvc`` for the parametric families
     - `Time-Varying Covariates`_, `Time-varying covariates across families`_
   * - check that a hazard ratio really is constant
     - ``model.diagnose()``
     - `Checking the proportional-hazards assumption`_
   * - get honest standard errors for grouped or repeated data
     - ``model.robust_summary(cluster=...)``
     - `Cluster-robust standard errors`_
   * - model, and predict for, the variation between groups
     - ``WeibullFrailty``, ``Frailty(dist)``
     - `Shared-frailty models`_
   * - remove a nuisance factor that breaks proportional hazards
     - ``CoxPH.fit(..., strata=...)``
     - `Stratified Cox models`_
   * - find structure you cannot specify (thresholds, interactions)
     - ``RandomSurvivalForest`` (beta)
     - `Survival trees and random survival forests (beta)`_
   * - see what a fitted model says a covariate does to survival
     - ``model.plot_partial_effects(covariate, values)``
     - `Partial-effects plots`_
   * - draw the coefficients and their intervals (a forest plot)
     - ``surpyval.plot_coefficients(models)``
     - `Forest plots`_
   * - compare, validate or store fitted models
     - ``aic()``, ``surpyval.metrics``, ``to_dict()``
     - `Model Selection`_, `Validating a survival predictor`_,
       `Saving and loading a fitted model`_

.. contents:: On this page
   :local:
   :depth: 1


Choosing a regression model family
------------------------------------

There are four fundamentally different ways a covariate can affect a survival
distribution through a simple link, plus the physics-driven accelerated life
model. Each gives rise to a distinct model family:

**Proportional Hazards (PH)** — the covariate multiplies the *rate of dying*:

.. math::

    h(x \mid Z) = h_0(x) \cdot \phi(Z)

If :math:`\phi(Z) = 2`, an individual with that covariate value fails at twice
the rate at every instant in time. The *shape* of the hazard curve is unchanged;
only its level shifts. This is the most common choice in medical research.

**Accelerated Failure Time (AFT)** — the covariate stretches or compresses the
*time axis*:

.. math::

    H(x \mid Z) = H_0\!\left(\phi(Z) \cdot x\right)

If :math:`\phi(Z) = 2`, an individual "ages" at twice the normal rate — reaching
at age 10 the same cumulative risk that a baseline individual has at age 20. The
*entire* survival curve shifts left or right on the (log) time axis. This is often a
more natural framing in engineering and materials science.

**Proportional Odds (PO)** — the covariate scales the *odds of surviving*:

.. math::

    \frac{S(x \mid Z)}{F(x \mid Z)} = \frac{S_0(x)}{F_0(x)} \cdot \phi(Z)

The PO formulation is natural when you think about the problem in terms of *odds
ratios* rather than hazard ratios. A key practical difference from PH: the
covariate effect attenuates over time. Early in life, hazard ratios and odds
ratios behave similarly; at long follow-up times the PO effect fades as everyone
converges toward failure regardless of their covariates. When you believe the
PH assumption ("constant hazard ratio for all time") is too strong, PO is often
a better default.

**Additive Hazards (AH)** — the covariate *adds* to the hazard instead of
multiplying it:

.. math::

    h(x \mid Z) = h_0(x) + \beta' Z

Here :math:`\beta_j` is a *risk difference* — the change in the absolute hazard
per unit of covariate, constant over time — rather than a hazard *ratio*. This
is the natural scale when you care about *how many extra failures per unit time*
a factor causes: excess risk in epidemiology, or reliability settings where
hazards from independent mechanisms genuinely add. Because the effect is
additive rather than exponential it is not constrained to be positive, which is
both its interpretive appeal and its main caveat (discussed below).

**Accelerated Life (AL)** — the covariate substitutes the distribution's *life
parameter*:

.. math::

    \theta(Z) = \phi(Z), \quad F(x \mid Z) = F\!\left(x;\,\theta(Z),\,\text{other params}\right)

This is the standard approach in *accelerated life testing* (ALT) — reliability
testing under elevated stress (high temperature, voltage, humidity) to extract
failure data quickly, then extrapolating back to use conditions. The stress
relationship :math:`\phi(Z)` is chosen from domain knowledge: Arrhenius for
thermally-activated failure, Eyring for quantum-mechanical processes, Power Law
for voltage or mechanical loading.

For PH, AFT, and PO the covariate function is always the log-linear form,

.. math::

    \phi(Z) = e^{\beta_1 z_1 + \beta_2 z_2 + \cdots}

because the exponential guarantees :math:`\phi > 0` for any covariate value and
any β — no parameter constraints needed. For PH and AFT a positive β makes
failure faster and a negative one slower. **Proportional odds is the exception**:
its :math:`\phi` multiplies the odds of *survival*, so a positive β makes
failure *slower*. Expect a PO fit to report coefficients of the opposite sign to
a PH fit on the same data.

.. list-table:: What a positive coefficient means
   :header-rows: 1
   :widths: 40 60

   * - Model
     - A positive coefficient
   * - PH (``WeibullPH``, ``CoxPH``, ``RoystonParmarPH``, ...) and AFT
       (``WeibullAFT``, ``BuckleyJames``, ...)
     - a shorter life (a higher hazard, or faster ageing)
   * - PO (``PO(dist)``, ``ProportionalOdds``, ``RoystonParmarPO``)
     - higher survival odds: a longer life
   * - Distributional regression (``WeibullDistributional``, ...)
     - on a scale or a location, a shorter life, as AFT; on each
       parameter as ``model.coefficient_signs`` says

PO differs because it models the odds of *surviving*: a positive
coefficient multiplies those odds, so it lengthens life.

SurPyval supports all of these families, each available as pre-built instances
for every standard distribution and as factory functions for custom
combinations, together with semi-parametric versions that leave the baseline
unspecified, a frailty version for grouped data, and tree-based predictors:

.. list-table::
   :header-rows: 1
   :widths: 22 42 36

   * - Family
     - Effect of covariates
     - Ready-to-use examples
   * - Proportional Hazards (PH)
     - Multiplies the hazard rate :math:`h(x|Z) = h_0(x)\,\phi(Z)`
     - ``WeibullPH``, ``ExponentialPH``, …, ``PH(dist)``, and the
       semi-parametric ``CoxPH``
   * - Accelerated Failure Time (AFT)
     - Scales the time axis :math:`H(x|Z) = H_0(\phi(Z)\,x)`
     - ``WeibullAFT``, ``LogNormalAFT``, …, ``AFT(dist)``, and the
       semi-parametric ``BuckleyJames``
   * - Proportional Odds (PO)
     - Scales the survival odds :math:`O(x|Z) = O_0(x)\,\phi(Z)`
     - ``WeibullPO``, ``LogisticPO``, …, ``PO(dist)``, and the
       semi-parametric ``ProportionalOdds``
   * - Additive Hazards (AH)
     - Adds to the hazard rate :math:`h(x|Z) = h_0(x) + \beta'Z`
     - ``AdditiveHazards`` (semi-parametric), ``WeibullAH``, …, ``AH(dist)``
   * - Accelerated Life (AL)
     - Substitutes the life parameter with a physics-motivated function
     - ``AcceleratedLife(Weibull, life_models.Power)``,
       ``AcceleratedLife(Weibull, life_models.Eyring)``
   * - Shared frailty PH
     - PH with a random multiplier shared within a group
     - ``WeibullFrailty``, …, ``Frailty(dist)``, and the semi-parametric
       ``CoxFrailty``
   * - Survival trees and forests
     - No link: recursive splits on the covariates
     - ``SurvivalTree``, ``RandomSurvivalForest`` in ``surpyval.ml``

Data, covariates and predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every regression fitter takes the observed times ``x`` and a covariate matrix
``Z`` with one row per observation and one column per covariate (a
one-dimensional ``Z`` is read as a single covariate, one value per row) —
plus surpyval's usual optional arrays: the censoring flag ``c`` (``0`` observed,
``1`` right, ``-1`` left, ``2`` interval censored) and counts ``n``. What each
fitter accepts:

- the parametric families (PH, AFT, PO, AH and AL) accept every censoring
  type, and truncation through ``t`` (a two-column ``[tl, tr]`` array);
- so does ``CoxPH.fit`` (with left- or interval-censored rows, or right
  truncation ``tr``, by the full likelihood with a non-parametric baseline);
- the parametric frailty fitters accept every censoring type, with left
  truncation ``tl``;
- ``ProportionalOdds`` takes observed and right-censored data, with left
  truncation ``tl``;
- the Lin-Ying (``AdditiveHazards``), Buckley-James and ``CoxFrailty`` fitters
  take observed and right-censored data only, and say so if given anything else.

A row with a missing (``NaN``) or infinite covariate cannot enter any of
these likelihoods, so every fitter drops it — from the times, flags, counts
and truncation too — and warns with the number of rows dropped. The same
goes for ``fit_from_df``, with named columns or a ``formula``. (The
time-varying-covariate fits are the exception: dropping one interval would
change a subject's history, so they refuse a missing covariate instead.)
Predicting from a DataFrame row with a missing covariate -- numeric or
categorical -- gives ``nan`` for that row, in its place.

A covariate that separates the events from the survivors -- a level of a
factor with no events, say -- has no finite estimate: the likelihood keeps
increasing as its coefficient grows. The regressions refuse such data and name
the covariate (`When There Is No Best Fit`_). Where only the search shows it (a
``CoxPH`` with right truncation, say) the fit warns "No finite maximum" and returns the
model where the search stopped, whose value for that coefficient, its standard
error and its bounds mean nothing. Remove or coarsen the covariate (merge the
level with another), or fit a penalised model.

A covariate's units do not change the fit: multiplying a column by a
constant divides its coefficient by it and leaves the maximised likelihood
where it was. The search, and the check that it reached a maximum, measure
each coefficient in its covariate's units -- the change of
:math:`1/\mathrm{range}(Z_j)` that moves the linear predictor by 1 across
the data where that range is below 1 or above 100 (and 1 in between, so
nothing changes for a binary covariate or ordinary data) -- so a covariate
recorded in small units, such as the Arrhenius :math:`1/T` in kelvin (a
range of about :math:`3 \times 10^{-4}` over a test's temperatures), or in
large ones, such as a date in days, is fitted as well as one of order 1.
Measured in units of 1, a coefficient's gradient at its start of 0 is
proportional to its covariate's spread: a ``WeibullPH`` time-varying fit to
:math:`1/T` stopped there, after no iterations, and reported a verified
maximum 0.41 below the one it reached with :math:`1000/T` (#577); and with
every covariate in units of :math:`10^4`, 14 of the package's regression
fits stopped up to 0.023 short of their maximum, saying so (#612).

Each family also has a ``fit_from_df`` that names DataFrame columns instead
(see `Fitting from a DataFrame: formulas and categorical covariates`_).

Predictions — ``sf``, ``ff``, ``df``, ``hf`` and ``Hf`` — take times and
covariates. Given **one** covariate row they return the curve over all the
times; given ``n`` rows and ``n`` times they pair them **element-wise**, one
time per row, which is what you want for scoring a data set; any other number
of rows is refused with a ``ValueError``. For a curve per covariate row --
every time for every row, lifelines' ``predict_survival_function`` -- pass
``grid=True``: the result has shape ``(len(Z),) + x.shape``, row ``i`` for
row ``i`` of ``Z``. The survival tree and forest follow the same convention.
(The additive hazards, Buckley-James, rank, quantile and frailty models have no
``grid``: ask for one row at a time.)
A small simulated data set shows the three forms:

.. jupyter-execute::

    from surpyval import WeibullPH

    rng = np.random.default_rng(42)
    Z_demo = rng.binomial(1, 0.5, size=(300, 1)).astype(float)
    # Weibull(10, 2) baseline; exposure multiplies the hazard by e^0.7 ~ 2
    x_demo = 10 * rng.weibull(2.0, 300) * np.exp(-0.7 * Z_demo[:, 0] / 2.0)
    demo = WeibullPH.fit(x=x_demo, Z=Z_demo)
    print('alpha, beta, coef_0 :', demo.params.round(3))

    print('one row, three times :', demo.sf([5.0, 10.0, 15.0], Z=[1.0]).round(3))
    print('two rows, paired     :', demo.sf([5.0, 5.0], Z=[[0.0], [1.0]]).round(3))
    print('two rows, a grid     :')
    print(demo.sf([5.0, 10.0, 15.0], Z=[[0.0], [1.0]], grid=True).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _g = demo.sf([5.0, 10.0, 15.0], Z=[[0.0], [1.0]], grid=True)
    assert _g.shape == (2, 3)
    assert np.allclose(_g[1], demo.sf([5.0, 10.0, 15.0], Z=[1.0]))

The same covariate recorded in ten-thousandths gives the same model, its
coefficient multiplied by :math:`10^{4}` (see the units of a covariate,
above):

.. jupyter-execute::

    small = WeibullPH.fit(x=x_demo, Z=Z_demo * 1e-4)
    print('alpha, beta, coef_0 :', small.params.round(3), small.maximum)
    print('neg_ll              :', round(small.neg_ll(), 6), round(demo.neg_ll(), 6))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert small.maximum == "verified"
    assert abs(small.neg_ll() - demo.neg_ll()) < 1e-6
    assert np.allclose(small.params * [1, 1, 1e-4], demo.params, rtol=1e-4)

The parametric regression models have a quantile function, ``qf(p, Z)``,
with the same pairing of probabilities and rows (and ``grid=True``): the time
by which a proportion ``p`` of the units with covariates ``Z`` have failed,
inverted from the model's own cumulative hazard for every family. The B10 life
of a unit is ``qf(0.1, Z)``:

.. jupyter-execute::

    for z in [0.0, 1.0]:
        b10, median = demo.qf([0.1, 0.5], Z=[z])
        print(f'Z = {z:g}: B10 {b10:.2f}, median life {median:.2f}')

With a hazard ratio of about 2 and a Weibull shape of 2, the exposed median is
shorter by a factor of about :math:`2^{1/2}` — exactly what the PH/AFT
equivalence for the Weibull (see `Accelerated Failure Time (AFT)`_) predicts.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _med = demo.qf(0.5, Z=[[0.0], [1.0]])
    assert np.allclose(demo.sf(_med, Z=[[0.0], [1.0]]), 0.5, rtol=1e-10)
    _shape, _b0 = demo.params[1], demo.params[2]
    assert round(np.exp(_b0)) == 2 and round(_shape) == 2, demo.params
    assert np.isclose(_med[0] / _med[1], np.exp(_b0 / _shape), rtol=1e-9)
    assert abs(_med[0] / _med[1] - 2 ** 0.5) < 0.05, _med

``quantile_cb(p, Z)`` bounds them, as the univariate models' does: by
default the delta method on :math:`\log t_p`, and the likelihood-ratio bound
with ``method='lr'`` (see `Confidence Bounds`_ below):

.. jupyter-execute::

    print('B10 at Z = 1, 95% Wald :', demo.quantile_cb(0.1, Z=[1.0]).round(2))
    print('B10 at Z = 1, 95% LR   :',
          demo.quantile_cb(0.1, Z=[1.0], method='lr').round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b10 = demo.qf(0.1, Z=[1.0])
    for _m in ('wald', 'lr'):
        _lo, _hi = demo.quantile_cb(0.1, Z=[1.0], method=_m)
        assert _lo < _b10 < _hi

The restricted mean survival time (RMST) to a horizon ``tau`` is the
expected time a unit lives within the first ``tau`` of its life: the area
under its survival curve from 0 to ``tau``,
:math:`\int_0^\tau S(t \mid Z)\, dt`. Unlike a hazard ratio it reads in
units of time ("over the first 10 hours, units with ``Z = 1`` run 1.5 hours
less on average"), and it needs no assumption about how the covariates act.
``rmst(tau, Z)`` gives it with its delta-method standard error and 95%
interval, ``rmst_cb(tau, Z)`` the bounds alone (``method='lr'``, ``'bootstrap'`` and ``'bca'`` too),
and ``rmst_diff(tau, Z_a, Z_b)`` the difference between two covariate rows,
whose standard error accounts for both RMSTs coming from the same fitted
parameters:

.. jupyter-execute::

    print('RMST to 10 at Z = 0, 1:', demo.rmst(10.0, Z=[[0.0], [1.0]])['rmst'].round(3))
    print('95% bounds at Z = 1  :', demo.rmst_cb(10.0, Z=[1.0]).round(3))
    _d = demo.rmst_diff(10.0, [0.0], [1.0])
    print('difference (Z=0 - Z=1): %.3f, 95%% CI %.3f to %.3f'
          % (_d['difference'], _d['lower'], _d['upper']))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _r = demo.rmst(10.0, Z=[[0.0], [1.0]])
    assert np.all(_r['lower'] < _r['rmst']) and np.all(_r['rmst'] < _r['upper'])
    assert abs(_d['difference'] - (_r['rmst'][0] - _r['rmst'][1])) < 1e-12

A unit already in service has survived to its age. Every regression model
(the parametric families, Cox, the proportional odds, additive hazards,
Buckley-James and frailty models) has the univariate models' conditional
survival with covariates, ``cs(x, given, Z)``: the chance that a unit with
covariates ``Z`` that has survived to ``given`` survives a further ``x``,
:math:`S(given + x \mid Z) / S(given \mid Z)`. It is computed from the
cumulative hazard, so it stays exact far in the tail, where the ratio of
``sf`` values underflows to ``0 / 0``:

.. jupyter-execute::

    ages = np.array([2.0, 8.0, 250.0])
    print('cs(1 | age, Z=1) :', demo.cs(1.0, ages, Z=[1.0]))
    with np.errstate(invalid='ignore'):
        print('sf ratio         :',
              demo.sf(ages + 1, Z=[1.0]) / demo.sf(ages, Z=[1.0]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    with np.errstate(invalid='ignore'):
        _ratio = demo.sf(ages + 1, Z=[1.0]) / demo.sf(ages, Z=[1.0])
    assert np.allclose(demo.cs(1.0, ages[:2], Z=[1.0]), _ratio[:2])
    assert np.isnan(_ratio[2]) and 0 < demo.cs(1.0, 250.0, Z=[1.0]) < 1

The parametric regression models also bound it: ``cs_cb(x, given, Z)``
gives bounds on the conditional survival, and with ``on="ff"`` on the chance
of failing in the next ``x`` (for example, a motor that has run 12,000 h at its
load failing in the next 2,160 h). The bound is on the cumulative hazard over
the window, :math:`H(given + x \mid Z) - H(given \mid Z)`, carried to the
probability, by the delta method (``method="wald"``), the likelihood-ratio
search (``"lr"``) or the case bootstrap (``"bootstrap"`` for its percentile
interval, ``"bca"`` for its BCa interval):

.. jupyter-execute::

    print('P(fail in next 1 | age 2, Z=1):', 1 - demo.cs(1.0, 2.0, Z=[1.0]))
    print('95% bounds                    :', demo.cs_cb(1.0, 2.0, [1.0], on='ff'))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _c = demo.cs_cb(1.0, 2.0, [1.0], on='ff')
    assert _c[0] < 1 - demo.cs(1.0, 2.0, Z=[1.0]) < _c[1]

Summed over a fleet, this is the forecast of how many units will fail over the
next period, which :func:`surpyval.forecast` gives with a prediction interval
(see `Forecasting a fleet from its current ages`_).


Semi-Parametric — Cox Proportional Hazards
------------------------------------------

The Cox PH model is the most widely used survival regression model in any field.
Its central insight is that :math:`\beta` can be estimated *without* specifying
the shape of the baseline hazard :math:`h_0(x)`. The baseline cancels out of a
*partial likelihood*, leaving only the relative ordering of event times. This
means you can detect and quantify covariate effects even when you have no idea
what the baseline distribution looks like (the derivation is in the
:doc:`regression analysis` page).

The price you pay is that the model is *semi-parametric*: once you have β, the
baseline is estimated non-parametrically (a step function with jumps only at
observed times). This means predictions can only be made within the
observed time range, and extrapolation is not possible. If you need to predict
far beyond your observed data, a parametric PH model is more appropriate.

In this example we use data from Krivtsov et al., testing tires to failure with
seven measured characteristics. We want to know which characteristics
significantly affect tire life.

.. jupyter-execute::

    from surpyval.datasets import load_tires_data
    from surpyval import CoxPH

    tires = load_tires_data()
    x = tires['Survival']
    c = tires['Censoring']
    Z = tires[['Tire age', 'Wedge gauge', 'Interbelt gauge', 'EB2B', 'Peel force',
               'Carbon black (%)', 'Wedge gauge×peel force']]
    model = CoxPH.fit(x=x, Z=Z, c=c)
    model

``Z`` here is a ``DataFrame``, so the coefficients take its column names. Given
a plain array, they are named ``coef_0``, ``coef_1``, ... in the order of its
columns; to have them named, pass a ``DataFrame``, or use
``CoxPH.fit_from_df(df, x_col=..., c_col=..., Z_cols=[...])`` or a
``formula=``.

We can immediately check which coefficients are statistically significant:

.. jupyter-execute::

    print(model.p_values)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.flatnonzero(model.p_values > 0.05).tolist() == [0, 3, 5]
    assert len(x) == 34 and (c == 0).sum() == 11

Several covariates are not significant at the 5% level (the first, fourth and
sixth). We can re-fit with only the significant ones, which also improves
numerical stability — there are only 34 tires, 11 of them failures, so every
extra coefficient is expensive:

.. jupyter-execute::

    Z = tires[['Wedge gauge', 'Interbelt gauge', 'Peel force',
               'Wedge gauge×peel force']]
    model = CoxPH.fit(x=x, Z=Z, c=c)
    print(model.p_values)
    model

The first three coefficients are negative, meaning higher gauge and peel force
values *reduce* the hazard rate (improve life); the positive interaction term
captures a counteracting combined effect.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(model.beta[:3] < 0) and model.beta[3] > 0

A coefficient is a log hazard ratio per unit of its covariate. The fitted model
keeps the score and information closures of its partial likelihood
(``model.jac(beta)`` returns the pair), so the model-based standard errors are
the square roots of the diagonal of the inverse information:

.. jupyter-execute::

    info = model.jac(model.beta)[1]                 # observed information
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    for name, b, s, p in zip(Z.columns, model.beta, se, model.p_values):
        print(f'{name:24s} beta = {b:7.2f}  se = {s:5.2f}  p = {p:.3f}')

The ``p_values`` are exactly the Wald tests :math:`2(1 - \Phi(|\beta/\text{se}|))`
built from these standard errors. Because the model contains an interaction,
no single coefficient can be changed on its own — raising peel force also
raises the interaction column — so a hazard ratio is best computed between two
concrete tires. ``model.phi(Z)`` returns the multiplier :math:`e^{\beta'Z}`,
the hazard ratio against a tire with :math:`Z = 0`, whose hazard the baseline
``h0`` is, and the ratio of two multipliers is their hazard ratio at every
time. (The fit itself centres the covariates on their means, as R's
``coxph`` does, so a covariate far from zero cannot overflow
:math:`e^{\beta'Z}`; ``CoxPH.fit(..., center=True)`` keeps the baseline at
the means, ``model.center``, and ``phi`` is then the hazard ratio against a
tire there, :math:`e^{\beta'(Z - \bar Z)}`.)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    from scipy.stats import norm
    assert np.allclose(model.p_values,
                       2 * (1 - norm.cdf(np.abs(model.beta / se))))

``model.summary()`` gathers these into one table, as R's ``summary(coxph)``
and lifelines' ``summary`` do: the coefficient, the hazard ratio
``exp(coef)``, the standard error, 95% Wald intervals for both, ``z`` and the
p-value, one row per covariate (named by the columns for a model fitted with
``fit_from_df``). The model's printout shows the same table;
``summary(robust=True)`` uses the cluster-robust standard errors of
`Cluster-robust standard errors`_ instead. The parametric models'
``summary()`` has the same columns, with the baseline distribution's
parameters in rows of their own, above the coefficients, and takes
``robust=True`` and ``cluster=`` too (`Robust standard errors`_).

.. jupyter-execute::

    model.summary().round(3)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model.summary()['se(coef)'], se)
    assert np.allclose(model.summary()['p'], model.p_values)

``model.param_cb(name)`` gives the bounds on one coefficient, at any level and
one-sided or two-sided. Its default is the Wald interval of the table, which
is symmetric about the estimate. With few failures, or a strong effect, the
likelihood is not: ``method='lr'`` gives the values that the partial
likelihood-ratio test does not reject, the other coefficients refitted at each
(Cox 1972; Venzon and Moolgavkar 1988). ``method='bootstrap'`` and ``method='bca'`` resample the
units and refit. ``np.exp`` of the bounds are those on the hazard ratio:

.. jupyter-execute::

    name = model.parameter_names[0]
    print('Wald            :', model.param_cb(name).round(3))
    print('likelihood ratio:', model.param_cb(name, method='lr').round(3))

The table tests each covariate on its own. ``likelihood_ratio_test()`` asks whether the covariates,
taken together, explain anything: twice the gain in log-likelihood over the model with no
covariates, compared with a chi-squared distribution with one degree of freedom per coefficient
(the "Likelihood ratio test" line of R's ``summary(coxph)``). The parametric proportional hazards,
AFT, proportional odds and additive hazards models have it too, against their baseline
distribution fitted alone (the chi-squared of R's ``survreg``), the semi-parametric
``ProportionalOdds`` against its baseline odds alone, and so do the distributional
regressions, with a test of each parameter's covariates as well (see
:doc:`Distributional Regression`):

.. jupyter-execute::

    model.likelihood_ratio_test()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lrt = model.likelihood_ratio_test()
    assert _lrt['df'] == len(model.beta)
    assert np.isclose(_lrt['statistic'],
                      2 * (_lrt['log_likelihood'] - _lrt['log_likelihood_null']))

.. jupyter-execute::

    Z_mean = Z.mean().values
    for f in [0.9, 1.1]:
        hr = model.phi(Z_mean * f) / model.phi(Z_mean)
        print(f'every covariate x {f}: hazard ratio against the mean tire = '
              f'{hr:.2f}')

Survival curves can be evaluated at any covariate value. Here we compare the
mean tire against 10% above and below average:

.. jupyter-execute::

    plot_x = np.linspace(x.min(), x.max())
    for f in [0.9, 1.0, 1.1]:
        plt.step(plot_x, model.sf(plot_x, Z=Z_mean * f), label=f'{f:.0%}')
    plt.legend(title='Covariate scale')
    plt.xlabel('Survival time')
    plt.ylabel('S(x)')
    plt.show()

The step-function shape is the signature of the non-parametric baseline —
the model makes no smoothness assumptions about :math:`h_0(x)`. Keep the
evaluation times inside the observed range: the baseline is only estimated
there, and a Cox model's ``hf`` returns the size of the baseline *step* at the
latest observed time, not a smooth hazard rate, and 0 after the last
observed time, where the cumulative hazard is flat.

Confidence bounds on a predicted curve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A predicted survival curve is an estimate, and ``model.cb(x, Z)`` gives its
pointwise confidence bounds, as R's ``survfit(fit, newdata)`` does. The curve
is uncertain for two reasons. The baseline is estimated from the failures in
the data: each step is the deaths at that time over the (risk-weighted)
number still at risk, so a step taken when few are left is shaky. And the
coefficients that move the baseline to the covariates ``Z`` are estimates
too: the further ``Z`` is from the typical unit in the data, the more their
error matters. The bounds add the two. With few failures, or covariates far
from the data's, the bounds are wide, and they should be.

The standard error of the predicted cumulative hazard is the Tsiatis (1981)
and Link (1984) form, the ``std.err`` of R's ``survfit.coxph``:

.. math::

    \widehat{\mathrm{Var}}\,\hat H(t \mid Z) = e^{2\beta'(Z - c)}
    \Big[ \sum_{s \le t} \frac{dN(s)}{S_0(s)^2} + q(t)' V q(t) \Big],
    \qquad q(t) = \sum_{s \le t} \big(Z - \bar Z(s)\big)\, d\hat H_0(s),

where :math:`S_0(s)` sums :math:`e^{\beta'(Z_i - c)}` over the units at risk
at event time :math:`s`, :math:`\bar Z(s)` is their risk-weighted mean
covariate, :math:`dN(s)` the deaths at :math:`s` and :math:`V` the
coefficients' covariance. After an Efron fit (the default), each time's tied
deaths are spread over Efron's shrinking risk sets, as the baseline is; for a
stratified model the sums run over the stratum's units. A fit with weights
``w`` does not use this formula, and its bounds are not ``survfit``'s: they add
up each unit's squared influence on the curve (see :doc:`Weighted Data`).

The default is log-log, the same as Kaplan-Meier, so two curves on one chart
get bounds by the same rule; use ``bound_type="log"`` to match R's
``survfit`` printout. ``bound_type`` chooses the scale of the normal
interval, with R's ``conf.type`` names: ``'log-log'`` (the default:
:math:`H e^{\pm z\,\mathrm{se}/H}`, which keeps both bounds inside (0, 1),
the Kaplan-Meier and Nelson-Aalen default), ``'log'`` (R's default:
:math:`S e^{\pm z\,\mathrm{se}}`, the upper bound at most 1) or ``'plain'``
(:math:`S \pm z S\,\mathrm{se}`, cut to [0, 1]). ``on='ff'`` and
``on='Hf'`` bound the failure probability and the cumulative hazard. On each
scale the bounds agree with R's to rounding (see
``scripts/reference/reference_r_cox_curve.R``):

.. jupyter-execute::

    t_q = np.array([0.9, 1.0, 1.1])
    print('sf      :', model.sf(t_q, Z_mean).round(3))
    print('95% cb  :', model.cb(t_q, Z_mean).round(3).tolist())
    print('log (R) :', model.cb(t_q, Z_mean, bound_type='log').round(3).tolist())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b = model.cb(t_q, Z_mean)
    _s = model.sf(t_q, Z_mean)
    assert np.all((_b[:, 0] <= _s) & (_s <= _b[:, 1]))

With 11 failures among 34 tires and four coefficients, the bounds are wide;
the log bound's upper end reaches 1, the log-log bound's stays below it.
``plot_partial_effects(..., plot_bounds=True)`` draws these bounds around
each curve.

``model.quantile_cb(p, Z)`` turns them into bounds on a quantile of the life,
``p=0.5`` for the median: the times at which the curve's bounds hold
``1 - p`` (Brookmeyer and Crowley 1982), as R's
``quantile(survfit(fit, newdata))``. Where the data end before the curve's
upper bound has come down that far, the interval has no upper end, and it is
``nan``:

.. jupyter-execute::

    p_q = [0.05, 0.1, 0.5]
    print('quantiles:', model.qf(p_q, Z_mean).round(2))
    print('95% bounds:', model.quantile_cb(p_q, Z_mean).round(2).tolist())

The other models with a step baseline have ``cb`` and ``quantile_cb`` too:
``AdditiveHazards`` a Wald bound, from Lin and Ying's variance, and
``ProportionalOdds``, ``BuckleyJames``, ``RankAFT``, ``CoxFrailty`` and
``CoxMixedEffects`` the case
bootstrap alone (``n_boot`` refits from the seed ``random_state``), whole
groups drawn at a time where there are groups.
``CompetingRisksProportionalHazards`` has ``cb``, by the same bootstrap. A bound of a curve's end rests
on the few units that failed first, or that run longest, by any method. Past
the last observed time these models' bounds are ``nan``.

Tied event times
~~~~~~~~~~~~~~~~

When failure times are recorded coarsely — to the day, the shift, the
inspection — several units share a time and the partial likelihood needs a tie
convention, chosen with ``tie_method=``: ``'breslow'``, ``'efron'``, ``'exact'`` or
``'kalbfleisch-prentice'`` (``'kp'``). Every ``CoxPH`` fit defaults to Efron,
as R and lifelines do, and an Efron fit's baseline hazard takes the same tie
correction (the covariate-weighted Fleming-Harrington estimator). Below, fifty units have
continuous lifetimes that were recorded only to the whole day, so up to six
share a day; each method is compared with the fit to the unrounded times,
which is the answer rounding took away:

.. jupyter-execute::

    rng = np.random.default_rng(0)
    z_tie = rng.binomial(1, 0.5, 50).astype(float)
    t_true = 10 * rng.weibull(2, 50) * np.exp(-0.7 * z_tie / 2)  # true beta 0.7
    t_day = np.ceil(t_true)                        # recorded to the whole day

    counts = np.unique(t_day, return_counts=True)[1]
    print('distinct days:', counts.size, '  largest tie:', counts.max())
    print('unrounded times        : beta = %.3f'
          % CoxPH.fit(x=t_true, Z=z_tie).beta[0])
    tie_beta = {}
    for method in ['breslow', 'efron', 'exact', 'kalbfleisch-prentice']:
        m = CoxPH.fit(x=t_day, Z=z_tie, tie_method=method)
        tie_beta[method] = m.beta[0]
        print(f'{method:22s} : beta = {m.beta[0]:.3f}')

Breslow's approximation pulls the coefficient towards zero; Efron's recovers
almost all of what rounding lost, and ``'exact'`` — which averages the
likelihood over every order in which the tied failures could have happened —
lands closest to the unrounded fit, as it should for rounded continuous time.
``'kalbfleisch-prentice'`` (alias ``'kp'``) answers a different question: it
treats time as genuinely discrete, so its coefficient is a log *odds* ratio of
failing within a day rather than a log hazard ratio, and is larger here for
that reason, not because it is more accurate. Use it when time really is
discrete (a unit can only fail at an inspection), and compare it only with
other discrete-time fits. The two exact methods cost more than Efron — each
tie group is a recursion (``'kalbfleisch-prentice'``) or a numerical integral
(``'exact'``) rather than a closed form — but both grow only polynomially with
the size of a tie group, so they remain practical on heavily tied data. With
no ties all four agree.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _unrounded = CoxPH.fit(x=t_true, Z=z_tie).beta[0]
    assert len(t_true) == 50 and counts.max() == 6
    assert tie_beta['breslow'] < tie_beta['efron'] < _unrounded, tie_beta
    _err = {k: abs(tie_beta[k] - _unrounded)
            for k in ['breslow', 'efron', 'exact']}
    assert min(_err, key=_err.get) == 'exact', _err
    assert tie_beta['kalbfleisch-prentice'] > max(tie_beta.values()) - 1e-12
    assert tie_beta['kalbfleisch-prentice'] > _unrounded

Delayed entry (left truncation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A unit that only came under observation after it had already survived for a
while — equipment bought second-hand, patients enrolled some time after
diagnosis — must not be treated as if it had been watched from new: that would
credit it with survival it was never at risk of failing to show. Pass the entry
ages as ``tl`` to ``CoxPH.fit`` (for the parametric families, as the first
column of ``t``, or ``tl_col`` in ``fit_from_df``). Below, units whose failure
came before their entry age were never seen at all, as happens in practice:

.. jupyter-execute::

    rng = np.random.default_rng(1)
    z_all = rng.normal(size=900)
    T_all = 10 * rng.weibull(1.5, 900) * np.exp(-0.8 * z_all / 1.5)  # beta = 0.8
    entry_all = rng.uniform(0, 8, 900)
    seen = T_all > entry_all                   # the rest failed before entry
    x_le, z_le, tl_le = T_all[seen], z_all[seen].reshape(-1, 1), entry_all[seen]
    t_le = np.column_stack([tl_le, np.full(seen.sum(), np.inf)])

    naive = WeibullPH.fit(x=x_le, Z=z_le)
    trunc = WeibullPH.fit(x=x_le, Z=z_le, t=t_le)
    print('truth (alpha, beta, coef_0) : [10.    1.5   0.8]')
    print('WeibullPH ignoring entry    :', naive.params.round(3))
    print('WeibullPH with truncation   :', trunc.params.round(3))
    print('Cox ignoring / with tl      : %.3f / %.3f' % (
        CoxPH.fit(x=x_le, Z=z_le).beta[0],
        CoxPH.fit(x=x_le, Z=z_le, tl=tl_le).beta[0]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert naive.params[0] > trunc.params[0] and naive.params[1] > trunc.params[1]
    _shift = np.abs(naive.params / trunc.params - 1)
    assert _shift[2] < _shift[:2].min(), _shift   # coefficient affected less
    assert np.all(np.abs(trunc.params / [10, 1.5, 0.8] - 1) < 0.05)

Ignoring the entry ages badly distorts the *baseline* — the fitted life is too
long and the wear-out too steep, because the sample has been filtered towards
survivors — while the coefficient is affected less here because entry age is
unrelated to the covariate. If entry were related to the covariate the
coefficient would be biased too. Right truncation goes to ``CoxPH.fit`` as ``tr``: the
partial likelihood has no term for it, so such data are fitted by the full likelihood.
``CoxPH.fit_from_df`` takes the entry ages as a column, ``tl_col``:

.. jupyter-execute::

    import pandas as pd

    entry_df = pd.DataFrame({'age': x_le, 'z': z_le[:, 0], 'entry': tl_le})
    cox_df = CoxPH.fit_from_df(entry_df, x_col='age', Z_cols='z',
                               tl_col='entry', tie_method='breslow')
    print('Cox with tl_col : %.3f' % cox_df.beta[0])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(cox_df.beta[0], CoxPH.fit(x=x_le, Z=z_le, tl=tl_le).beta[0])

Fitting from a DataFrame: formulas and categorical covariates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every family has ``fit_from_df``, which names the columns of a pandas
DataFrame instead of passing arrays: ``x_col``, ``c_col``, ``n_col`` and the
covariates either as ``Z_cols`` (a list of numeric columns) or as a
``formula`` (a `formulaic <https://matthewwardrop.github.io/formulaic/>`__
formula such as ``"age + site"`` or ``"age * site"``). The fitted model
remembers its ``feature_names`` — and the formula's encoding — so it can
predict directly from a DataFrame of raw covariates. Beyond those, the
parametric families take ``tl_col`` / ``tr_col`` (truncation), ``init`` /
``fixed``, and interval-censored times as two columns, ``xl_col`` and
``xr_col`` in place of ``x_col`` (the two columns of the ``x`` that ``fit``
takes for them); ``CoxPH.fit_from_df`` takes these columns too, with
``tie_method`` and ``strata_col``; and the frailty fitter requires a
``group_col``. A DataFrame entry point takes every kind of data its ``fit``
does (the conformance suite checks it).

A **categorical** covariate (a string or categorical column) is expanded with
reference-level (treatment) coding: its first level is the baseline and each
other level gets a coefficient measuring its effect *relative to that
reference*. One level must be left out because the baseline hazard (or
baseline distribution) already plays the role of the intercept — a column for
every level would sum to one and be perfectly collinear with it, leaving the
coefficients non-identified. Here three sites have different risks:

.. jupyter-execute::

    import pandas as pd

    rng = np.random.default_rng(8)
    n_df = 300
    site = rng.choice(['A', 'B', 'C'], n_df)
    age = rng.uniform(20, 60, n_df)
    site_effect = np.select([site == 'A', site == 'B', site == 'C'],
                            [0.0, 0.5, -0.5])            # log-HR against site A
    T_df = 50 * rng.weibull(2.0, n_df) * np.exp(-(0.03 * (age - 40)
                                                  + site_effect) / 2.0)
    cens_df = rng.uniform(20, 90, n_df)
    patients = pd.DataFrame({'time': np.minimum(T_df, cens_df),
                             'censored': (T_df > cens_df).astype(int),
                             'age': age, 'site': site})

    cox_df = CoxPH.fit_from_df(patients, x_col='time', c_col='censored',
                               formula='age + site')
    for name, b in zip(cox_df.feature_names, cox_df.beta):
        print(f'{name:10s} {b:6.3f}')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert cox_df.feature_names == ['age', 'site[T.B]', 'site[T.C]']
    assert abs(cox_df.beta[0] - 0.03) < 0.01
    assert np.all(np.abs(cox_df.beta[1:] - [0.5, -0.5]) < 0.1), cox_df.beta

``site[T.B]`` and ``site[T.C]`` are the log hazard ratios of sites B and C
against site A (true values 0.5 and -0.5), and ``age`` the log hazard ratio per
year (true 0.03). The same call works for the parametric families, and the
fitted model predicts from a DataFrame of raw covariates — the new rows are
encoded exactly as at fit time:

.. jupyter-execute::

    weib_df = WeibullPH.fit_from_df(patients, x_col='time', c_col='censored',
                                    formula='age + site')
    new = pd.DataFrame({'age': [40, 40, 40], 'site': ['A', 'B', 'C']})
    print(weib_df.feature_names)
    print('S(40) at age 40, sites A, B, C:',
          weib_df.sf(np.full(3, 40.0), new).round(3))

A formula beginning with ``0 +`` asks for the full one-hot coding instead; with
a baseline distribution in the model that brings back the collinearity above,
so the last level is aliased (see below) and it is rarely what you want.

A covariate column the data cannot determine -- a constant column (the
baseline is the intercept: Cox's or Lin-Ying's baseline hazard, the
Buckley-James intercept, or the scale of a family whose scale absorbs a
constant, as for Weibull PH or any AFT family), one
constant within each stratum of a stratified Cox fit, or a column that is a
linear combination of the others -- is **aliased**, as R's ``coxph`` and
``lm`` do it: the fit runs on the other columns, whose estimates are what they
are without it, reports its coefficient, standard error and p-value as
``nan``, lists it in ``model.aliased``, and predicts as though its coefficient
were 0. One warning names the columns. The columns are taken in order, so of
two collinear columns it is the later one that is aliased:

.. jupyter-execute::

    import warnings

    doubled = np.column_stack([patients['age'], 2 * patients['age']])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        aliased = CoxPH.fit(patients['time'], doubled, patients['censored'])
    print(aliased.beta, aliased.aliased)
    print(str(caught[0].message)[:60])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _alone = CoxPH.fit(patients['time'], doubled[:, :1], patients['censored'])
    assert np.isnan(aliased.beta[1]) and list(aliased.aliased) == [1]
    assert abs(aliased.beta[0] - _alone.beta[0]) < 1e-10

Wrapped categoricals (``C(site)``, with
``levels=`` or contrasts such as ``contr.sum``) and data-dependent transforms
(``scale(x)``, ``center(x)``, ``poly(x, 2)``, ``bs(x, df=3)``) work too, and
are kept when the model is saved (see `Saving and loading a fitted model`_).

A categorical level the model was not fitted with has no coefficient, so a
prediction for it is undefined: it raises a ``ValueError`` naming the column
and the level. So does a level declared with ``C(site, levels=[...])`` (or
an unused category of a ``pd.Categorical`` column) that the fitted data has
no rows of: declaring the full list keeps the columns the same across data
splits, but nothing estimates that level's coefficient, so the fit warns,
naming the level, and a prediction for it raises. (The level's column is
all zeros, so it is aliased, without a second warning.) A
missing value is not a level: that row predicts ``nan``, as for a missing
numeric covariate. This holds for every family that takes a ``formula``,
before and after saving:

.. jupyter-execute::

    try:
        weib_df.sf([40.0], pd.DataFrame({'age': [40], 'site': ['D']}))
    except ValueError as err:
        print(str(err).split('. ')[0])
    print(weib_df.sf(np.full(2, 40.0),
                     pd.DataFrame({'age': [40, 40], 'site': ['B', None]})))

    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        declared = WeibullPH.fit_from_df(
            patients, x_col='time', c_col='censored',
            formula="age + C(site, levels=['A', 'B', 'C', 'D'])")
    print([str(w.message).split('. ')[0] for w in caught
           if 'no rows' in str(w.message)])
    try:
        declared.sf([40.0], pd.DataFrame({'age': [40], 'site': ['D']}))
    except ValueError as err:
        print(str(err).split('. ')[0])


Time-Varying Covariates
~~~~~~~~~~~~~~~~~~~~~~~~~

Sometimes a covariate changes *during* a subject's follow-up — a dose is
increased, a treatment begins, a machine is moved to a harsher environment.
Cox handles this through the **counting-process (start-stop) format**: each
subject contributes one row per interval :math:`(\text{start}, \text{stop}]`
on which its covariates are constant, and ``c`` is 0 only on the interval
that ends at the subject's failure. Because each interval is exactly a
delayed-entry (left-truncated) observation, the partial likelihood fits this
format directly — splitting a subject into intervals with the same covariates
leaves the fit unchanged.

Use :meth:`CoxPH.fit_tvc <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_tvc>` (arrays) or :meth:`CoxPH.fit_tvc_from_df <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_tvc_from_df>` (a
start-stop ``DataFrame``). The interval bounds follow surpyval's ``xl`` / ``xr``
naming and the status column ``c`` follows surpyval's censoring convention —
``c = 0`` for the terminal event, ``c = 1`` for a right-censored interval end
(a covariate change or administrative end). A subject may have at most one
``c = 0`` row, it must be its last interval, and its intervals must not overlap.
For R users: ``fit_tvc(i, xl, xr, c, Z)`` is ``coxph(Surv(start, stop,
status) ~ Z, id = i)`` with ``xl`` as ``start``, ``xr`` as ``stop`` and
``c = 1 - status`` (SurPyval's ``c = 1`` means censored, R's ``status = 1`` the
event).
The covariates are ``Z_cols`` (numeric columns) or, as in ``fit_from_df``, a
``formula=`` that codes categorical columns such as the ``"yes"`` / ``"no"``
columns of ``load_rossi_time_varying()``.
In the example below a covariate
``stress`` switches from 0 to 1 at a random time for each unit and genuinely
raises the hazard once it turns on; units that fail before the switch
contribute a single interval, those that survive it contribute two:

.. jupyter-execute::

    from surpyval import CoxPH
    from surpyval.univariate.regression import StepSchedule

    rng = np.random.default_rng(0)
    n, lam, beta = 2000, 0.5, 1.0
    switch = rng.uniform(0.3, 1.5, size=n)
    t_low = rng.exponential(1 / lam, size=n)
    t_high = switch + rng.exponential(1 / (lam * np.exp(beta)), size=n)
    T = np.where(t_low > switch, t_high, t_low)

    rows = []
    for i in range(n):
        if T[i] <= switch[i]:                    # failed before the switch
            rows.append((i, 0.0, T[i], 0, 0.0))     # c=0: event on one interval
        else:                                    # survived it: two intervals
            rows.append((i, 0.0, switch[i], 1, 0.0))  # c=1: covariate change
            rows.append((i, switch[i], T[i], 0, 1.0)) # c=0: terminal event
    df = pd.DataFrame(rows, columns=['id', 'xl', 'xr', 'c', 'stress'])

    model = CoxPH.fit_tvc_from_df(
        df, i_col='id', xl_col='xl', xr_col='xr', c_col='c', Z_cols='stress',
    )
    model

The fitted coefficient recovers the simulated log-hazard-ratio of the stress
(:math:`\beta \approx 1`) — a plain Cox fit that ignored the timing of the
switch could not.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(model.beta[0] - 1) < 0.1, model.beta

Writing intervals by hand is error-prone. A covariate *timeline* — one row per
covariate change per subject, each value holding until the subject's next row,
the first row's time being the entry and the last row carrying the exit time
and status — can be given instead with :meth:`CoxPH.fit_tvc_timeline <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_tvc_timeline>` or
:meth:`CoxPH.fit_tvc_timeline_from_df <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_tvc_timeline_from_df>`. The covariate on a subject's last row
is ignored, as is ``c`` on every row but the last. It is expanded to the same
intervals, so the fit is identical:

.. jupyter-execute::

    timeline = []
    for i in range(n):
        timeline.append((i, 0.0, 0.0, 1))                 # enters with stress 0
        if T[i] > switch[i]:
            timeline.append((i, switch[i], 1.0, 1))       # stress turns on
        timeline.append((i, T[i], np.nan, 0))             # fails (Z ignored)
    tl_df = pd.DataFrame(timeline, columns=['id', 'time', 'stress', 'c'])
    print(tl_df.head(5))

    model_tl = CoxPH.fit_tvc_timeline_from_df(
        tl_df, i_col='id', x_col='time', Z_cols='stress', c_col='c',
    )
    print('same fit:', np.allclose(model_tl.beta, model.beta))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model_tl.beta, model.beta)

Because survival now depends on the *whole* covariate path, evaluate it with
``sf_tvc``, describing the path as a
:class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` (or
``(xl, Z)`` arrays). This is the same ``sf_tvc`` interface every regression
family exposes (see `Time-varying covariates across families`_); with a single
constant segment it reduces exactly to ``sf``. Here a unit stressed from
``t = 1`` onward has visibly lower survival than one never stressed:

.. jupyter-execute::

    t = np.linspace(0.01, 3.0, 100)
    never = StepSchedule.constant([0.0])
    late = StepSchedule.from_changepoints([0.0, 1.0], [[0.0], [1.0]])
    plt.plot(t, model.sf_tvc(t, never), label='never stressed')
    plt.plot(t, model.sf_tvc(t, late), label='stressed after t=1')
    plt.legend()
    plt.xlabel('Time')
    plt.ylabel('S(t)')
    plt.show()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _never, _late = model.sf_tvc(t, never), model.sf_tvc(t, late)
    assert np.allclose(_late[t <= 1], _never[t <= 1])
    assert np.all(_late[t > 1.05] < _never[t > 1.05])

The older interval-oriented
:meth:`~surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel.predict_tvc`
— which returns the survival and cumulative hazard at the baseline jump times
along a subject's ``(xl, xr]`` intervals — remains available and agrees with
``sf_tvc`` exactly.

.. note::

   **Predicting along a future covariate path.** Some packages (lifelines, for
   one) deliberately *refuse* to produce a survival curve from a
   time-varying-covariate Cox model, reasoning that a subject's future
   covariate values are unknown: you cannot know :math:`Z(u)` for :math:`u` up
   to a future time :math:`t`, so an *observed* subject's survival past its
   last record is undefined. SurPyval takes a different view because ``sf_tvc``
   answers a different question. You *supply* the covariate path as a plan or a
   hypothesis — mission phases, a periodic duty cycle, a scheduled load
   increase — and given that stated :math:`Z(\cdot)` the survival
   :math:`S(t \mid Z(\cdot))` is exactly defined. This is scenario / what-if
   evaluation under an assumed trajectory, not a claim to know the future; the
   answer is only ever as good as the covariate plan you feed it. When the
   future schedule is genuinely unknown, that is a reason not to specify one —
   not a reason for the model to refuse an otherwise well-posed question.

Delayed entry is also supported here: a subject whose first interval starts
after 0 simply enters the risk sets late, and gaps between a subject's
intervals are allowed (it is not at risk in the gap). The cluster-robust
standard errors of a start-stop fit (below) cluster the rows by subject
automatically.


Checking the proportional-hazards assumption
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Cox fit is only trustworthy if its central assumption holds: that each
covariate multiplies the baseline hazard by a *constant* factor over time. When
a coefficient is really drifting with time — a treatment that helps early but
not late, say — the single number Cox reports is a time-average that can hide
the effect entirely.

The standard check is the **Grambsch-Therneau test**, built on the scaled
Schoenfeld residuals, in the exact score-test form R's ``cox.zph`` has used
since version 3.0. A fitted model runs it, with the other checks of a Cox fit,
in ``model.diagnose()``, whose
``tables['proportional_hazards']`` is the test as R's ``cox.zph`` prints it: a
1-d.f. test for each covariate and a joint ``GLOBAL`` test on the last row; a
*small* ``p``-value is evidence *against* proportional hazards. (Until v0.26
this table came from ``model.check_ph()``, removed in v0.28.) We fit the tires model
with :meth:`CoxPH.fit_from_df <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_from_df>` so the report carries the covariate names:

.. jupyter-execute::

    cols = ['Wedge gauge', 'Interbelt gauge', 'Peel force',
            'Wedge gauge×peel force']
    model = CoxPH.fit_from_df(tires, x_col='Survival', Z_cols=cols,
                              c_col='Censoring')

    d = model.diagnose()
    ph = d.tables['proportional_hazards']
    ph.round(3)

Here every ``p``-value is large, so there is no evidence against proportional
hazards — the Cox coefficients can be read as constant hazard ratios. (With 11
failures the test has little power, so "no evidence" is not strong evidence of
proportionality either.) The statistics are R's ``cox.zph`` (survival 3.0 and
later), under Efron and Breslow ties alike. lifelines, and R before 3.0,
compute Grambsch and Therneau's approximation of the same test, as SurPyval
did until v0.24; it can differ in small samples. The rows of ``d.table`` judge
the test on the ``km`` and ``rank`` scales, with the other checks of a Cox fit,
and ``d.advice`` says what to do about a failure (see :doc:`Model
Diagnostics`).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (ph['p'] > 0.3).all()  # R's cox.zph: smallest 0.309
    assert (tires['Censoring'] == 0).sum() == 11

To see what a violation looks like, simulate a covariate whose effect
*reverses*: exposed units have three times the baseline hazard before
:math:`t = 0.5` and a third of it afterwards. The Cox coefficient averages the
two into something unremarkable, but the test is emphatic, and the scaled
Schoenfeld residuals — which estimate :math:`\beta(t)` at each failure — show
the effect falling over time:

.. jupyter-execute::

    rng = np.random.default_rng(11)
    z_rev = rng.binomial(1, 0.5, 400).astype(float)
    e = rng.exponential(size=400)       # unit-exponential "cumulative hazard"
    # exposed: H(t) = 3t before t = 0.5, then 1.5 + (t - 0.5) / 3
    t_exposed = np.where(e < 1.5, e / 3, 0.5 + 3 * (e - 1.5))
    t_rev = np.where(z_rev == 1, t_exposed, e)
    rev = pd.DataFrame({'x': np.minimum(t_rev, 3.0),
                        'c': (t_rev > 3.0).astype(int), 'z': z_rev})

    m_rev = CoxPH.fit_from_df(rev, x_col='x', Z_cols='z', c_col='c')
    print('averaged beta :', m_rev.beta.round(3))
    for transform in ['km', 'rank', 'identity', 'log']:
        ph = m_rev.diagnose(transform=transform).tables['proportional_hazards']
        p = ph.loc['GLOBAL', 'p']
        print(f'diagnose(transform={transform!r:10s}) GLOBAL p = {p:.1e}')

    scaled = m_rev.compute_residuals('scaled_schoenfeld')[:, 0]
    event_times = rev['x'][rev['c'] == 0].to_numpy()   # same order as residuals
    plt.plot(event_times, scaled, '.', alpha=0.4)
    plt.axhline(m_rev.beta[0], color='k', label='fitted constant beta')
    plt.xlabel('failure time'); plt.ylabel('scaled Schoenfeld residual')
    plt.legend()
    plt.show()

The residuals sit high early and low late, straddling the constant fit. The
``transform`` argument of ``diagnose()`` chooses the function of time the residuals are tested
against: ``"km"`` (the default, :math:`1 -` the left-continuous Kaplan-Meier
estimate) spreads the failures
evenly and is the usual choice; ``"rank"``, ``"identity"`` and ``"log"`` are the
alternatives from ``cox.zph``. A violation like this one calls for
a time-varying coefficient (next), stratification (below), a time-varying
covariate, or a different family.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _early = scaled[event_times < 0.5].mean()
    _late = scaled[event_times >= 0.5].mean()
    assert _early > m_rev.beta[0] > _late, (_early, _late)
    for _tr in ['km', 'rank', 'identity', 'log']:
        _ph = m_rev.diagnose(transform=_tr).tables['proportional_hazards']
        assert _ph.loc['GLOBAL', 'p'] < 1e-10

The residuals underlying the test (and several others) are available directly
through
:meth:`~surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel.compute_residuals`,
with ``kind`` one of ``"schoenfeld"``, ``"scaled_schoenfeld"``,
``"martingale"``, ``"deviance"``, ``"score"`` or ``"dfbeta"``. Schoenfeld
residuals come one row per failure, in the order the failures appear in the
fitted data (as in the plot above); the others one row per observation, in
input order (for a start-stop fit, in the fit's internal order, sorted by
subject and entry time). They follow the tie method of a Breslow or Efron
fit; after an ``'exact'`` or ``'kalbfleisch-prentice'`` fit the Breslow forms
are used. Martingale
residuals plotted against a covariate reveal non-linear functional form;
deviance residuals highlight poorly-predicted individuals; dfbeta residuals
show how far each observation moves each coefficient:

.. jupyter-execute::

    martingale = model.compute_residuals('martingale')
    print('martingale residuals sum to zero:',
          np.isclose(martingale.sum(), 0.0))
    dfbeta = model.compute_residuals('dfbeta')
    most = np.abs(dfbeta).argmax(axis=0)
    print('most influential tire per coefficient:', most)

Schoenfeld, score and martingale residuals all sum to zero at the maximum of
the partial likelihood — a useful sanity check that the fit has converged.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    for _kind in ['schoenfeld', 'score', 'martingale']:
        _r = model.compute_residuals(_kind)
        assert np.allclose(_r.sum(axis=0), 0, atol=1e-6), _kind


Time-varying coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the test above fails for a covariate, its effect is not one number: it
changes over follow-up. Rather than report an average that hides that, let
the coefficient itself depend on time. The simplest choice is a straight line
in :math:`\log t` (or in :math:`t`): the covariate's log hazard ratio starts
at one level and drifts steadily, and the size and direction of the drift
are estimated from the data. Pass ``time_interaction`` to
:meth:`CoxPH.fit <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit>`
(or ``fit_from_df``), naming the covariate and the function of time:
``"log"``, ``"t"``, or any function ``g(t)`` you write.

In symbols, covariate :math:`j` gets the coefficient

.. math::
    \beta_j(t) = \beta_j + \gamma_j\, g(t),

so the hazard is :math:`h_0(t)\, e^{\beta_j(t) Z_j + \dots}`. This is the same
as adding the covariate :math:`Z_j g(t)`, which changes with time; SurPyval
splits each unit's follow-up at the event times and fits the pieces as
start-stop rows (as ``fit_tvc`` does), which is exactly R's
``coxph(Surv(time, status) ~ z + tt(z), tt = function(z, t, ...) z * log(t))``.
As everywhere, a positive coefficient means a higher hazard, so a shorter
life: a positive :math:`\gamma_j` means the covariate becomes more harmful as
time goes on, a negative one that its harm fades (or reverses).

On the reversing effect above:

.. jupyter-execute::

    m_tv = CoxPH.fit_from_df(rev, x_col='x', Z_cols='z', c_col='c',
                             time_interaction={'z': 'log'})
    m_tv.summary()[['coef', 'se(coef)', 'p']].round(4)

The row ``z:log(t)`` is :math:`\gamma`: clearly negative, and its Wald test
is itself a test of proportional hazards for ``z`` against :math:`\log t`.
``time_varying_effect`` gives :math:`\beta(t)` at any times, with its Wald
standard error :math:`\sqrt{a' V a}` (:math:`a = (1, g(t))`, :math:`V` the
covariance of :math:`(\beta, \gamma)`) and bounds, and draws it:

.. jupyter-execute::

    effect = m_tv.time_varying_effect('z', [0.1, 0.25, 0.5, 1.0, 2.0])
    print(effect.to_frame().round(3))
    m_tv.time_varying_effect('z').plot()
    plt.show()

Early on exposure triples the hazard; by :math:`t = 0.5` the effect has
crossed zero and later it protects -- what the simulation built in, which a
single coefficient averaged away. Predictions at fixed covariates use
:math:`\beta(t)` at every time, :math:`H(t \mid Z) = \sum_{u \le t} h_0(u)
e^{\beta(u)' Z}`, so ``sf``, ``ff``, ``Hf``, ``qf`` and ``random`` take the
covariates as given to the fit (``z`` alone here, not the interaction). A
single hazard ratio ``phi(Z)`` no longer exists and is refused, as are the
concordance, ``diagnose()``, saving to a dict, and predictions along a
covariate path.

.. jupyter-execute::

    print(m_tv.sf([0.25, 1.0, 2.0], [[0.0], [1.0]], grid=True).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _g = m_tv.params[1]
    assert _g < 0 and m_tv.p_values[1] < 1e-6, m_tv.params
    assert effect.beta[0] > 0 > effect.beta[-1]
    assert m_tv.parameter_names == ['z', 'z:log(t)']

Cluster-robust standard errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The model-based standard errors -- ``standard_errors()``, the square roots of
the diagonal of ``covariance()``, the inverse of the observed information, as
on every model -- assume every observation is independent. When
the data are *clustered* — several failures from the same machine, repeated
events on the same subject, items drawn in grouped batches — that assumption is
wrong and the naive errors are too small. The **Lin-Wei sandwich** (or
"robust") variance corrects for it, using the dfbeta residuals grouped by
cluster.

Pass a ``cluster`` label per observation to
:meth:`~surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel.robust_summary`
(or ``robust_covariance`` for the matrix);
with no cluster argument each observation is its own cluster (the ordinary
robust variance):

.. jupyter-execute::

    summary = model.robust_summary()
    for name, se, p in zip(summary['covariate'], summary['se'],
                           summary['p_value']):
        print(f"  {name:24s} robust SE = {se:8.3f}   p = {p:.3f}")

To see why clustering matters, imagine every tire had been measured *twice* and
both rows entered the fit as if independent. Ignoring that would understate the
standard errors by exactly :math:`\sqrt{2}`; passing the shared ``cluster``
label recovers the correct value. (We use Breslow ties so that duplicating the
data leaves the coefficients exactly unchanged; Efron's correction treats the
duplicates as extra ties.)

.. jupyter-execute::

    twice = pd.concat([tires, tires], ignore_index=True)
    tire_id = np.tile(np.arange(len(tires)), 2)
    once = CoxPH.fit_from_df(tires, x_col='Survival', Z_cols=cols,
                             c_col='Censoring', tie_method='breslow')
    dup = CoxPH.fit_from_df(twice, x_col='Survival', Z_cols=cols,
                            c_col='Censoring', tie_method='breslow')

    naive_se = lambda m: np.sqrt(np.diag(np.linalg.inv(m.jac(m.beta)[1])))
    print('naive SE, once / twice :', (naive_se(once) / naive_se(dup)).round(3))
    print('robust SE, once        :', once.robust_summary()['se'].round(3))
    print('robust SE, twice, clustered by tire:',
          dup.robust_summary(cluster=tire_id)['se'].round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(once.beta, dup.beta)
    assert np.allclose(naive_se(once) / naive_se(dup), np.sqrt(2))
    assert np.allclose(once.robust_summary()['se'],
                       dup.robust_summary(cluster=tire_id)['se'])


Stratified Cox models
~~~~~~~~~~~~~~~~~~~~~~~

When proportional hazards fails for a *nuisance* covariate — a study site, a
batch, a device generation you do not want to model explicitly — the standard
remedy is **stratification**: fit a separate baseline hazard for each stratum
while sharing the coefficients :math:`\beta`. Risk sets never cross a stratum
boundary, so the comparison is always within-stratum.

Pass ``strata`` (a label per observation) to :meth:`CoxPH.fit <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit>`, or
``strata_col`` to :meth:`CoxPH.fit_from_df <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_from_df>`. The example below is deliberately
adversarial: the baseline hazard differs by an order of magnitude across three
sites *and* the covariate is correlated with the site. An ordinary Cox fit is
badly confounded; the stratified fit recovers the true coefficient:

.. jupyter-execute::

    st_rng = np.random.default_rng(0)
    n_st = 600
    site = st_rng.integers(0, 3, n_st)
    Z_st = st_rng.normal(site.astype(float), 1.0).reshape(-1, 1)   # confounded
    baseline = np.array([1.0, 6.0, 30.0])[site]
    x_st = st_rng.exponential(baseline / np.exp(0.8 * Z_st[:, 0]))  # true 0.8
    c_st = (st_rng.random(n_st) < 0.15).astype(int)

    pooled = CoxPH.fit(x=x_st, Z=Z_st, c=c_st)
    stratified = CoxPH.fit(x=x_st, Z=Z_st, c=c_st, strata=site)
    print(f"true beta   = 0.80")
    print(f"pooled      = {pooled.beta[0]:.3f}   (confounded by site)")
    print(f"stratified  = {stratified.beta[0]:.3f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(stratified.beta[0] - 0.8) < 0.1
    assert abs(pooled.beta[0] - 0.8) > 0.5

An observation whose stratum label is missing (``None``, ``NaN`` or pandas
``NA``) has no baseline to belong to, so it is dropped with a warning giving
the count, just as a row with a missing covariate is.

Prediction on a stratified model needs a ``stratum`` argument to pick the right
baseline — one of ``stratified.strata_labels``, here the site codes 0, 1 and
2; ``sf``, ``Hf``, ``hf``, ``ff`` and ``df`` all accept it, and refuse to
guess if it is left out. A missing label (``NaN`` or ``NA``) predicts ``nan``,
as a missing covariate does:

.. jupyter-execute::

    stratified.sf(x=1.0, Z=[[0.0]], stratum=0)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert list(stratified.strata_labels) == [0, 1, 2]

The residual diagnostics, the proportional-hazards test, ``diagnose()`` and
the robust standard errors above work on a stratified model too, each within
its own stratum's risk sets, as R's ``residuals``, ``cox.zph`` and
``coxph(..., robust = TRUE)`` compute them for a fit with ``strata()``; the
scaled Schoenfeld residuals and dfbeta use the covariance and number of events
of the whole fit. ``concordance()`` forms pairs within each stratum only and
pools them, as R's ``concordance`` does (a risk score ranks subjects only
within its stratum); to score new data pass ``strata=`` with ``x``, ``c`` and
``Z``. A stratified model is saved with ``to_dict`` / ``to_json`` with one
baseline per stratum (schema 4: an older SurPyval refuses it rather than read
one stratum's baseline as the model's); like every restored Cox model it
predicts but keeps no rows for the residuals:

.. jupyter-execute::

    print(stratified.diagnose().table[["check", "covariates", "p", "verdict"]].head(3))
    print("concordance within strata:", round(stratified.concordance(), 3))
    restored = surv.from_json(stratified.to_json())
    print(restored.sf(x=1.0, Z=[[0.0]], stratum=0))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(restored.sf(x=[0.5, 1.0], Z=[[0.0]], stratum=2),
                       stratified.sf(x=[0.5, 1.0], Z=[[0.0]], stratum=2))

Along a covariate path, ``sf_tvc``, ``Hf_tvc`` and ``predict_tvc`` take the
same ``stratum`` argument.
Start-stop (time-varying covariate) data stratify the same way:
``CoxPH.fit_tvc(..., strata=...)`` takes a label per row, and
``CoxPH.fit_tvc_from_df(..., strata_col=...)`` a column.


Semi-Parametric — Buckley-James (AFT)
-------------------------------------

Cox leaves the baseline *hazard* unspecified; Buckley-James is its
accelerated-time counterpart, leaving the error *distribution* unspecified:

.. math::

    \log T = \beta' Z + \varepsilon,

with :math:`\varepsilon` drawn from an arbitrary distribution estimated from the
data. It is fitted by the Buckley-James iteration — repeatedly imputing each
censored log-time by its conditional expectation under the Kaplan-Meier of the
current residuals, then re-fitting by least squares, until the coefficients stop
moving. Coefficients are reported in surpyval's accelerated-failure sign, the
same as ``WeibullAFT``: a *positive* coefficient shortens life (it is the
negative of the slope in the equation above).

.. jupyter-execute::

    from surpyval import BuckleyJames

    # log T = 3 - 0.8 Z + noise, right-censored: higher Z shortens life, so
    # the accelerated-failure coefficient is +0.8.
    rng = np.random.default_rng(0)
    Z_bj = rng.normal(size=(400, 1))
    T_bj = np.exp(3.0 - 0.8 * Z_bj[:, 0] + rng.normal(0, 0.5, size=400))
    cens = np.exp(3.6)
    c_bj = (T_bj > cens).astype(int)
    x_bj = np.minimum(T_bj, cens)

    model = BuckleyJames.fit(x=x_bj, Z=Z_bj, c=c_bj)
    model

The ``Converged`` line reports whether the iteration came to a solution of its
equations (``model.converged`` and ``model.n_iter``). They need not have one:
the imputed values jump where two residuals change places, and the iteration
can then go round a cycle. ``converged`` is then ``False``, and a warning says how
far apart the values of the cycle are, also for the standard error. ``False`` with
no warning: the values are less than 0.01 standard errors apart. Of two values the middle is reported. A
fit that still moves after ``max_iter`` iterations (default 100, with step
tolerance ``tol=1e-5``) warns too. The coefficients are ``model.beta`` (also ``model.coef``).
Only observed and right-censored data with positive times are accepted.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.converged and abs(model.beta[0] - 0.8) < 0.1, model.beta

The default bounds are a percentile bootstrap — resampling, refitting, and
taking coefficient percentiles:

.. jupyter-execute::

    model.param_cb(n_boot=200, random_state=1)

``method="wald"`` gives the Wald bounds from Buckley and James's own (1979)
standard errors, as R's ``rms::bj`` reports them: the least-squares variance
of the uncensored rows. Lai and Ying (1991) showed that this variance is not
a consistent estimate of the estimator's, so these bounds need not reach
their stated coverage; that is why the bootstrap is the default.

.. jupyter-execute::

    model.param_cb(method="wald")

Predictions use the fitted residual distribution directly,
:math:`S(t \mid Z) = S_\varepsilon(\log t + \beta' Z)`, so the survival curves
shift with the covariate (``sf``, ``ff`` and ``Hf`` are available; being a
step function, the model has no density or hazard rate). Given one covariate
row, a call returns the curve at every time given:

.. jupyter-execute::

    t = np.linspace(1, 60, 200)
    for z in [-1.0, 0.0, 1.0]:
        plt.step(t, model.sf(t, Z=[z]), where='post', label=f'Z = {z:g}')
    plt.legend()
    plt.xlabel('Time')
    plt.ylabel('S(t)')
    plt.show()

``cb`` and ``quantile_cb`` bound the curve and its quantiles by the same
bootstrap, each refit's residual distribution with its coefficients:

.. jupyter-execute::

    how = dict(n_boot=200, random_state=1)
    print('median life:', model.qf(0.5, [0.0]).round(1),
          model.quantile_cb(0.5, [0.0], **how).round(1))
    print('sf at 20   :', model.sf(20, [0.0]).round(3),
          model.cb(20, [0.0], **how).round(3))

``BuckleyJames.fit_from_df`` accepts ``Z_cols`` or a ``formula``, exactly as the
other families do.


Semi-Parametric — Censored Quantile Regression
----------------------------------------------

Every model above says how a covariate changes the whole distribution
through one number: a hazard ratio, a time ratio. A reliability question is
often about one quantile -- *how does the load change the B10 life?* -- and
a covariate need not act on the early failures as it acts on the median: a
harsh environment can widen the spread of the lives as well as shorten them.
Censored quantile regression models the quantiles directly. For each level
:math:`\tau`,

.. math::

    \log Q_T(\tau \mid Z) = \beta_0(\tau) + \beta(\tau)' Z,

with coefficients of its own at every level and no proportional hazards or
accelerated failure time assumption (an AFT model is the special case where
the slopes are the same at every level). :math:`e^{\beta_k(\tau)}` is the
factor by which a unit of covariate :math:`k` multiplies the :math:`\tau`
quantile: above 1 it lengthens that life.

Here the load shortens the median life by a factor :math:`e^{-0.4}` per unit,
but it also widens the spread, so its effect on the B10 life is stronger,
:math:`-0.4 - 0.15 \times 1.28 \approx -0.59` on the log scale; the coating
lengthens every quantile by the same :math:`e^{0.3}`. The test is stopped at
40 hours.

.. jupyter-execute::

    from surpyval import QuantileRegression

    rng = np.random.default_rng(1)
    load = rng.uniform(0, 2, 400)
    coated = rng.integers(0, 2, 400)
    life = np.exp(
        3.0 - 0.4 * load + 0.3 * coated
        + (0.25 + 0.15 * load) * rng.normal(size=400)
    )
    x_qr = np.minimum(life, 40.0)
    c_qr = (life > 40.0).astype(int)
    Z_qr = np.column_stack([load, coated])

    qr = QuantileRegression.fit(x_qr, Z_qr, c=c_qr)
    qr

The printout gives the coefficients at five levels. The load's coefficient
runs from about -0.65 at the B10 to -0.2 at the 90th percentile: it hurts the
early failures most. A log-normal AFT model has one coefficient for the load,
about -0.43, right for the median but not for the tails: it puts the B10 of
an unloaded unit at 11.4 hours, against a true 14.6, where the quantile
regression has 14.9.

.. jupyter-execute::

    from scipy.stats import norm

    print(qr.coefficients([0.1, 0.5, 0.9]).round(3))
    aft = surv.LogNormalAFT.fit(x_qr, Z_qr, c=c_qr)
    rows = [[0.0, 0], [2.0, 0]]
    loads = np.array([0.0, 2.0])
    true_b10 = np.exp(3.0 - 0.4 * loads + (0.25 + 0.15 * loads) * norm.ppf(0.1))
    print("B10 by quantile regression:", qr.qf(0.1, rows).round(2))
    print("B10 by log-normal AFT:     ", aft.qf(0.1, rows).round(2))
    print("true B10:                  ", true_b10.round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b = qr.coefficients([0.1, 0.5, 0.9])
    assert round(_b[0, 1], 2) == -0.65 and round(_b[2, 1], 1) == -0.2, _b
    assert round(-aft.params[2], 2) == -0.43, aft.params
    _qr10, _aft10 = qr.qf(0.1, rows), aft.qf(0.1, rows)
    assert round(_aft10[0], 1) == 11.4 and round(true_b10[0], 1) == 14.6
    assert round(_qr10[0], 1) == 14.9, _qr10

The whole coefficient process shows the same thing: the load's effect
weakens steadily up the distribution, while the coating's stays around 0.3.
``model.taus`` are the levels fitted, ``model.intercepts`` the intercept at
each and ``model.coefs`` the coefficients, a row per level.

.. jupyter-execute::

    fig, ax = plt.subplots()
    ax.step(qr.taus, qr.coefs[:, 0], where="post", label="load")
    ax.step(qr.taus, qr.coefs[:, 1], where="post", label="coated")
    ax.axhline(-aft.params[2], ls="--", color="grey", label="AFT, load")
    ax.set_xlabel("Quantile level")
    ax.set_ylabel("Coefficient (log time)")
    ax.legend();

There is no closed-form standard error, so the intervals are percentile
bootstrap intervals: the units are resampled, the process refitted, and the
percentiles of the refits taken. ``summary(tau, n_boot=...)`` tabulates
one level with two-sided intervals (here 90%), and ``quantile_cb`` bounds a
quantile itself: the one-sided 90% lower bound on the B10 life at no load
and at full load. Calls with the same ``n_boot`` and integer
``random_state`` share one set of refits.

.. jupyter-execute::

    b10_lower = qr.quantile_cb(
        0.1, rows, alpha_ci=0.1, bound="lower", n_boot=100, random_state=1
    )
    print("B10:", qr.qf(0.1, rows).round(2))
    print("90% lower bound:", b10_lower.round(2))
    qr.summary(0.1, alpha_ci=0.1, n_boot=100, random_state=1)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _table = qr.summary(0.1, alpha_ci=0.1, n_boot=100, random_state=1)
    assert (_table["coef upper 90%"].iloc[1] < -0.4), _table
    assert np.all(b10_lower < qr.qf(0.1, rows)), b10_lower

The upper end of the load's 90% interval at the B10 is below -0.4, the
median's coefficient: the data say the load acts more strongly on the early
failures than on the median.

A few things to know:

- **The estimators.** ``method="peng-huang"`` (the default) solves Peng and
  Huang's (2008) martingale estimating equations; ``method="portnoy"`` is
  Portnoy's (2003) recursively reweighted quantile regression. Both are R's
  ``quantreg::crq`` methods and agree closely when the censoring does not
  depend on the covariates; with no covariates they are the Nelson-Aalen
  and Kaplan-Meier quantiles. Both are fitted on a grid of levels,
  ``step=0.01`` by default; a finer grid follows the estimator more
  closely, at a linear programme per level.
- **How far up it goes.** The process stops at ``model.tau_max``, the last
  level at which some units' quantile is still within the data. Where the
  censoring is heavy, a level near ``tau_max`` may be within the data only
  for the units most at risk, and the linear model carries it to the
  others: read high quantiles with care, and look at the bootstrap
  intervals. Above ``tau_max`` ``qf`` is ``nan`` and ``ff`` holds
  ``tau_max``.
- **Predictions.** ``ff``, ``sf`` and ``Hf`` are those of the step
  distribution each unit's quantiles give (rearranged into order where the
  fitted quantiles of two levels cross), so they and ``qf`` agree; the model
  has no density or hazard rate. Rows of ``Z`` pair with the times as in
  the other regression models.
- **What it takes.** Observed and right-censored lives (``c`` of 0 or 1),
  positive times and counts ``n``; ``fit_from_df`` takes ``Z_cols`` or a
  ``formula``. It has no likelihood, so no ``aic()``; compare it with other
  models on their predictions.


Semi-Parametric — Additive Hazards
----------------------------------

The Lin & Ying additive hazards model is the additive-scale companion to Cox.
Like Cox it leaves the baseline hazard :math:`h_0(x)` completely unspecified,
but the covariate effect is a *risk difference* rather than a hazard *ratio*:

.. math::

    h(x \mid Z) = h_0(x) + \beta' Z

Its practical convenience is that, unlike Cox's iterative partial likelihood,
the coefficient estimator is *closed form* — a ratio of sums accumulated over
the risk sets — so there is no optimisation and nothing to converge. Standard
errors come from the Lin-Ying sandwich estimator. We can reuse the tire data
and the significant covariates from the Cox fit above:

.. jupyter-execute::

    from surpyval import AdditiveHazards

    model = AdditiveHazards.fit(x=x, Z=Z, c=c)
    model

.. jupyter-execute::

    print(model.p_values)
    print(model.standard_errors())

The coefficients read as risk differences: a one-unit change in a covariate
shifts the absolute hazard by :math:`\beta` at every time. As in the Cox fit,
higher gauge and peel-force values reduce the hazard (improving life) while the
interaction term counteracts — the same story, told on the additive scale.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(model.beta[:3] < 0) and model.beta[3] > 0

The model's ``Hf``, ``sf`` and ``ff`` use the step baseline
:math:`\hat H_0(t) + t\,\beta'Z`. A hazard *rate* needs a smooth baseline, so
``hf`` (and ``df``) kernel-smooth the baseline increments; the ``bandwidth``
argument of ``hf`` controls the smoothing (by default a normal-reference rule on
the event times), and estimates near the ends of the observed range are
attenuated. The additive model has no multiplier, so ``phi()`` is not defined
for it.

``cb`` bounds the predicted curve, ``quantile_cb`` its quantiles and
``param_cb`` a coefficient, by Wald (from Lin and Ying's variance, which adds
the baseline's uncertainty to the coefficients') or by the case bootstrap
(``method="bootstrap"``). The Wald bounds of the curve are not on Cox's
log-log scale by default: at a unit of low hazard, at the edge of a covariate,
a 95% band on it held the truth in 85% of samples, and can be 0 to 1 at an
estimate of 0.98. ``bound_type="mixed"``, the default of the three additive
models, takes the upper end of the survival from ``"log"`` and the lower end
from ``"log-log"``, held where that would fall to 0;
:doc:`regression/additive_band_scale` has what was measured, and what it
costs in width.

.. note::

   An additive hazard can go **negative** when :math:`\beta' Z` is sufficiently
   negative — nothing constrains :math:`h_0(x) + \beta' Z > 0` — and the
   Lin-Ying estimate also dips between the event times, where its baseline
   drifts down by :math:`\beta'\bar Z(t)`. ``AdditiveHazards`` therefore
   predicts with the running maximum of its estimate from time 0: ``Hf`` is
   held where the estimate falls, ``hf`` is 0 there, and ``sf`` stays in
   :math:`[0, 1]` and never rises. Where ``Hf`` is held for long (a flat
   survival curve), the model says the covariate value's hazard is negative
   there: the additive model is a poor description at that covariate value,
   or you are outside the range where it is well behaved. When covariate
   effects are strongly protective, a proportional-hazards model — whose
   exponential form keeps the hazard positive — is often the safer choice.
   The parametric ``AH`` models below keep their own values where the
   hazard is negative (survival above 1, a negative density), and every
   prediction there warns once that it is so.

Just as Cox has parametric proportional-hazards counterparts (the next
section), there is also a *parametric* additive-hazards model — a parametric
baseline hazard with the same additive covariate term, ``h(x|Z) = h_0(x;θ) +
β'Z``, fit by maximum likelihood. It is available as the ``AH(distribution)``
factory and as pre-built ``WeibullAH``, ``ExponentialAH``, … instances, and
gives a smooth, extrapolatable version of what ``AdditiveHazards`` estimates
non-parametrically. Below, a Weibull wear-out hazard has an exposure that adds
0.05 failures per unit time on top of it:

.. jupyter-execute::

    from surpyval import WeibullAH

    rng = np.random.default_rng(4)
    z_ah = rng.binomial(1, 0.5, 500).astype(float)
    # H(x) = (x / 10)^2 + 0.05 z x  -> solve H(x) = E for a unit exponential E
    E = rng.exponential(size=500)
    x_ah = (-0.05 * z_ah + np.sqrt((0.05 * z_ah) ** 2 + 0.04 * E)) / 0.02
    c_ah = (x_ah > 25).astype(int)
    x_ah = np.minimum(x_ah, 25)

    wah = WeibullAH.fit(x=x_ah, Z=z_ah.reshape(-1, 1), c=c_ah)
    print('WeibullAH (alpha, beta, coef_0):', wah.params.round(3))
    print('standard errors                :', wah.standard_errors().round(3))
    ly = AdditiveHazards.fit(x=x_ah, Z=z_ah.reshape(-1, 1), c=c_ah)
    print('Lin-Ying coef_0 = %.3f (se %.3f)' % (ly.beta[0], ly.standard_errors()[0]))

Both estimators recover the risk difference to within about two standard
errors (0.035 and 0.046 against a true 0.05), and the Weibull baseline
(scale 10, shape 2) is recovered too. The parametric fit is more efficient
when its baseline is right; Lin-Ying makes no assumption about the baseline.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b, _se = wah.params[2], wah.standard_errors()[2]
    assert round(_b, 3) == 0.035 and round(ly.beta[0], 3) == 0.046
    assert abs(_b - 0.05) < 2 * _se and abs(ly.beta[0] - 0.05) < 2 * ly.standard_errors()[0]
    assert np.all(np.abs(wah.params[:2] / [10, 2] - 1) < 0.05)

The positivity caveat above bites differently here. The likelihood needs
``log(h)`` at every failure, so the optimiser only accepts parameter values
that keep :math:`h_0(x) + \beta'Z` positive at every observed failure. When
the data would prefer a negative hazard — a strongly protective covariate —
the fit returns a model that stays positive, pressed against that
boundary (the fitted hazard of the protected units is then close to zero at
their earliest failures, and the baseline is bent to compensate), and warns
that it has done so; it raises only if the optimiser cannot end at a
positive-hazard point. Treat that warning as a sign that the model does not
suit the data, not as a failed fit: the model is the best one on the boundary,
or, where the search cannot show that, the warning says so. Prefer a proportional-hazards model when
effects are strongly protective.


Non-Parametric — Aalen's Additive Hazards
-----------------------------------------

The Lin & Ying model holds each covariate's added hazard constant over
time. Aalen's additive model lets it change freely:

.. math::

    h(x \mid Z) = b_0(x) + b_1(x) Z_1 + \dots + b_p(x) Z_p

Nothing is assumed about the shape of any :math:`b_j`. What the data
estimate well are the *cumulative* effects
:math:`B_j(x) = \int_0^x b_j(s)\,ds`, by a least-squares fit of the
events on the covariates of the units at risk at each event time. Read a
plot of :math:`B_j` by its slope: a straight line through 0 is a constant
effect (what Lin & Ying assume), a line that flattens is an effect that
fades, and the slope at a time is the covariate's added hazard then.

On the Rossi recidivism data (432 released prisoners followed for a year;
``week`` of arrest, financial aid ``fin``, ``age`` and prior convictions
``prio``):

.. jupyter-execute::

    from surpyval import AalenAdditive
    from surpyval.datasets import load_rossi_static

    rossi = load_rossi_static()
    rossi["censored"] = 1 - rossi["arrest"]
    aalen = AalenAdditive.fit_from_df(
        rossi, x_col="week", c_col="censored", Z_cols=["fin", "age", "prio"]
    )
    aalen.summary()[["coef", "se(coef)", "coef lower 95%", "coef upper 95%", "p"]]

``summary()`` gives the cumulative effects at the last event time (week
52; ``at=`` chooses another): by then each prior conviction has added
about 0.04 to the cumulative hazard of arrest, and each year of age has
taken about 0.015 from it.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _t = aalen.summary()
    assert round(_t.loc["prio", "coef"], 2) == 0.04, _t
    assert round(_t.loc["age", "coef"], 3) == -0.015, _t

.. jupyter-execute::

    axes = aalen.plot(terms=["fin", "age", "prio"])

The band is pointwise 95%. ``prio``'s line rises steadily, while
``age``'s stays near 0 for the first six months (-0.001 by week 26) and
falls only after (to -0.015 by week 52): older prisoners were arrested
less often, but mainly in the second half of the year.

The fit goes on for as long as the units at risk can tell the covariates
apart. Once every unit of one arm has left, for example, nothing is left to
estimate the arm's effect from: the fit stops there and warns,
``stopped_at`` is the time, and predictions after it are ``nan``. When that
is does not depend on the units, the origin or the coding of the covariates.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _B = aalen.cumulative_coefficients([26, 52])["age"]
    assert round(_B[26], 3) == -0.001 and round(_B[52], 3) == -0.015, _B

``constant_effects_test()`` asks the question formally, by how far each
:math:`B_j` strays from the straight line to its last value, with the
distribution of that distance under a constant effect simulated by
resampling (it takes a seed):

.. jupyter-execute::

    aalen.constant_effects_test(random_state=1).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _c = aalen.constant_effects_test(random_state=1)
    assert _c.loc["age", "KS p"] < 0.01, _c
    assert _c.loc["prio", "KS p"] > 0.5, _c

A constant effect is rejected for ``age`` (p below 0.01) and not for
``prio`` (p above 0.5). The resampled null is a large-sample result: with
a few hundred units the test holds its level, and with about a hundred it
rejects a constant effect less often than the level says (it is
conservative).

A unit's survival is :math:`\exp(-H)` with
:math:`H(x \mid Z) = B_0(x) + B(x)'Z`, with Wald bounds, on the scale of
the additive models (:doc:`regression/additive_band_scale`):

.. jupyter-execute::

    unit = [0, 25, 3]  # no aid, aged 25, three prior convictions
    print(aalen.sf([13, 26, 52], unit).round(3))
    print(aalen.cb([13, 26, 52], unit).round(3))

Nothing keeps an additive hazard positive, so as for ``AdditiveHazards``
the model predicts with the running maximum of :math:`H` from time 0, and
``sf`` never rises. The hazard rate ``hf`` uses the kernel-smoothed
:math:`b_j(t)` (``smoothed_coefficients``, with a ``bandwidth``), and
``penalizer`` adds a ridge penalty on the covariates' increments (each
scaled by the covariate's variance; the baseline is not penalised), which
keeps the fit going where few units remain at risk at the price of
shrinking the effects. It was ``coef_penalty`` before v0.27 (removed in
v0.28). :math:`B(t)` and its variance agree with R's
``timereg::aalen`` (with ``robust = 0``).

Sampling or inverse-probability weights go in ``w`` (``w_col`` in
``fit_from_df``): each increment is then a weighted least-squares fit, and
every standard error and bound uses the robust variance, which does not
depend on the weights' scale (R's ``timereg::aalen(..., weights = w,
robust = 1)``). ``constant_effects_test()`` refuses a weighted fit; see
:doc:`Weighted Data`.


Parametric Proportional Hazards (PH)
--------------------------------------

When you are confident about the shape of the baseline distribution — or when
you need to extrapolate beyond the observed time range — a fully parametric PH
model is preferable. It estimates the same β as the Cox model, but also
estimates the baseline distribution parameters, giving a smooth, continuous
survival function.

SurPyval provides pre-built parametric PH instances for every standard
distribution: ``ExponentialPH``, ``NormalPH``, ``WeibullPH``, ``GumbelPH``,
``LogisticPH``, ``LogNormalPH``, and ``GammaPH``. The Weibull is the most
common choice in reliability engineering — its shape parameter lets it capture
increasing, constant, or decreasing hazard rates.

.. jupyter-execute::

    from surpyval import WeibullPH

    model = WeibullPH.fit(x=x, Z=Z, c=c)
    model

Notice the coefficients are close to the Cox model's, each within 10% of it —
this is expected when the Weibull is a reasonable fit to the baseline. The parameters are listed in
the order ``model.parameter_names`` gives: the distribution's own parameters
first, then one coefficient per covariate column, named by the column where
the fit has its name (a formula, ``fit_from_df`` or a DataFrame ``Z``) and
``coef_0``, ``coef_1``, ... otherwise. (A name that is already a
parameter's, such as a column called ``alpha``, gets a suffix: ``alpha.1``.
Before v0.23 the coefficients were ``beta_0``, ``beta_1``, ..., beside the
Weibull's shape ``beta``; a model saved with those names loads with the new
ones.)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _cox = CoxPH.fit(x=x, Z=Z, c=c)
    assert np.all(np.abs(model.params[2:] / _cox.beta - 1) < 0.1), _cox.beta

If none of the pre-built distributions suit your data, the ``PH`` factory creates
a parametric PH model for any surpyval distribution:

.. jupyter-execute::

    from surpyval import LogNormal
    from surpyval import PH

    model = PH(LogNormal).fit(x=x, Z=Z, c=c)
    model

The log-normal is a natural choice when the log of the survival time is expected
to be normally distributed — common in medical and biological data. (A
log-normal *PH* model multiplies a log-normal hazard; it is not the same as the
log-normal *AFT* model below, which is linear regression on log time.)

Fixed parameters, censoring and simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The PH, AFT, PO, AH and accelerated-life fitters accept ``fixed={name: value}``
to hold any parameter —
a distribution parameter or a coefficient — at a known value, for instance a
Weibull shape known from experience with the failure mode. The fixed parameter
is excluded from the covariance (its standard error is zero):

.. jupyter-execute::

    fixed_shape = WeibullPH.fit(x=x, Z=Z, c=c, fixed={'beta': 15})
    print(fixed_shape.parameter_names)
    print(fixed_shape.params.round(3))
    print(fixed_shape.standard_errors().round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert fixed_shape.params[1] == 15
    assert fixed_shape.standard_errors()[1] == 0

The parametric fitters use surpyval's full likelihood, so every observation
type can be mixed in one fit: ``c = -1`` (left censored), ``c = 2`` (interval
censored, with ``x`` given as ``[left, right]`` pairs) and truncation through
``t``. Here the demo data set from the top of the page is re-recorded as an
inspection study — each unit checked every 2 time units, so a failure is only
known to lie in the interval between inspections — and the interval-censored fit
recovers the same parameters as the exact times:

.. jupyter-execute::

    left_edge = np.floor(x_demo / 2) * 2
    x_int = np.column_stack([left_edge, left_edge + 2])
    x_int[left_edge == 0, 0] = 1e-6          # first interval starts at ~0
    c_int = np.full(len(x_demo), 2)
    interval_fit = WeibullPH.fit(x=x_int, Z=Z_demo, c=c_int)
    print('exact times         :', demo.params.round(3))
    print('inspection intervals:', interval_fit.params.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(interval_fit.params, demo.params, rtol=0.05)

``phi(Z)`` returns the fitted hazard multiplier :math:`e^{\beta'Z}` (for AFT
it is the acceleration factor, for PO the odds multiplier, for accelerated
life the modelled life; an additive model has none). ``random(size, Z)``
draws lifetimes from the fitted model — useful for simulation studies and for
checking a fit against its own simulated data. It exists for every
parametric family (PH, AFT, PO, parametric AH, accelerated life,
Royston-Parmar and distributional) and for the Cox and Aalen models. Each
draw is exact inverse-transform sampling: a uniform ``U`` becomes the time at
which the row's survival falls to ``U`` (for AFT the baseline's time divided
by the acceleration factor; for PO the time at which the baseline's odds,
multiplied by ``phi``, are ``U / (1 - U)``). A regression model returns
``size`` draws for each covariate row, in the order given, together with the
matching covariate rows; an accelerated life model does the same for each
*distinct* stress, in sorted order. The Cox and Aalen models draw from their
step survival curves, so every draw is one of the event times, and a draw
beyond the last time the curve is estimated at is ``inf`` (the unit outlives
the data), as often as ``sf`` at that time says; a stratified Cox model takes
``stratum=``; so do the Lin-Ying additive model and the semi-parametric
proportional odds model. The frailty, Buckley-James, rank and quantile models
have no ``random``. As everywhere in SurPyval,
``random_state`` seeds the draw (``None``, the default, draws from numpy's
global generator, so ``np.random.seed`` reproduces it):

.. jupyter-execute::

    print('hazard multipliers at Z = 0, 1:', demo.phi([[0.0], [1.0]]).round(3))
    sim_x, sim_Z = demo.random(5, [[0.0], [1.0]], random_state=0)
    print(sim_x.round(2))
    print(sim_Z.ravel())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(demo.phi([[0.0], [1.0]]), [1, np.exp(demo.params[2])])
    assert sim_Z.ravel().tolist() == [0.0] * 5 + [1.0] * 5

A discrete baseline: lives in whole counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lives counted in cycles, landings or shifts can take a discrete baseline:
``PH`` and ``PO`` accept ``DiscreteWeibull``, ``Geometric``,
``NegativeBinomial``, ``BetaGeometric``, ``Poisson`` and
``Discretize(distribution)``. A failure at count :math:`k` then has the
probability

.. math::

   P(T = k \mid Z) = S(k - 1 \mid Z) - S(k \mid Z),
   \qquad S(k \mid Z) = S_0(k)^{e^{\beta'Z}} \text{ for PH},

and ``df`` is that probability, ``hf`` the chance of failing at a count
having survived the ones before it, ``qf`` the first count by which the
fraction ``p`` has failed, and ``random`` draws whole counts.

.. jupyter-execute::

    from surpyval import PH, DiscreteWeibull

    rng = np.random.default_rng(1)
    hot = rng.integers(0, 2, 300)
    # S(k | Z) = 0.9 ** (exp(0.6 Z) k ** 1.4)
    H = -np.log(rng.random(300)) * np.exp(-0.6 * hot)
    cycles = np.ceil((H / -np.log(0.9)) ** (1 / 1.4))

    counts = PH(DiscreteWeibull).fit(cycles, Z=hot)
    print('q, beta, coef_0:', counts.params.round(3))
    print('P(T = 1..4 | hot):', counts.df([1, 2, 3, 4], Z=[1]).round(3))
    print('median life, hot:', counts.qf(0.5, Z=[1]),
          'cycles, 95% bounds', counts.quantile_cb(0.5, Z=[1]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(counts.params, [0.919, 1.494, 0.615], atol=2e-3)
    assert np.isclose(counts.df(np.arange(1, 200), Z=[1]).sum(), 1.0)

It is the *cumulative* hazard that :math:`e^{\beta'Z}` multiplies: the
probability of failing at a count, :math:`1 - (1 - h_0(k))^{e^{\beta'Z}}`,
cannot be multiplied and stay below 1. So ``PH(DiscreteWeibull)`` is
``WeibullPH`` fitted with each failure at count :math:`k` as the interval
:math:`(k - 1, k]`, and ``PH(Geometric)`` is ``DiscreteTimeRegression`` with
``baseline="constant"``; use :doc:`Discrete-Time Hazard Regression` for a
baseline left free. As their likelihoods are those of the continuous
regressions, these two are proven to be at their maximum
(``counts.maximum`` is ``"verified"``) on the same data; the other discrete
baselines, and ``PO``, are ``"not proven"``. A group in which nothing failed is
refused with any of them.

``Poisson`` counts from 0, so a row of ``fit_tvc`` that enters at 0 has
survived count 0 (a warning says so); give ``xl=-1`` to one that could have
failed at it. The rest count from 1.

The data must be whole numbers, and so must the times at which a covariate
changes in ``fit_tvc`` and the ``_tvc`` predictions. Every bound (Wald,
``"lr"``, ``"bootstrap"``) is available; those on ``qf`` are the counts at
which the bounds on ``ff`` reach ``p``. The other families (AFT, additive
hazards, shared frailty) refuse a discrete baseline, as do ``fit_bayes``,
``diagnose``, ``mean_tvc`` and ``qf_tvc``, each saying what to use instead.

A custom covariate function
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The log-linear :math:`e^{\beta'Z}` is a choice, not a requirement. Some fields
use other forms — radiation epidemiology, for example, often models an
*excess relative risk* that grows linearly with dose,
:math:`\phi(z) = 1 + \beta z`, so that :math:`\beta` is the extra risk per unit
dose. ``ProportionalHazardsFitter`` builds a PH fitter around any
:math:`\phi(Z, *\text{params})` written with ``autograd.numpy``. Its arguments
are a name, the baseline distribution, ``phi``, a display name for it, the
parameter bounds and the parameter-name map (each either fixed or a function of
``Z``), and optionally a starting value. The bounds are how you keep
:math:`\phi` positive — here :math:`\beta > 0`:

.. jupyter-execute::

    import autograd.numpy as anp
    from surpyval import ProportionalHazardsFitter, Weibull

    def linear_rr(Z, *params):                  # phi(Z) = 1 + beta'Z
        return 1.0 + anp.dot(Z, anp.array(params))

    WeibullLinearRR = ProportionalHazardsFitter(
        'WeibullLinearRR', Weibull, linear_rr, "Linear [1 + beta'Z]",
        phi_bounds=lambda Z: ((0, None),) * Z.shape[1],
        phi_param_map=lambda Z: {f'beta_{i}': i for i in range(Z.shape[1])},
        phi_init=lambda Z: np.full(Z.shape[1], 0.5),
    )

    rng = np.random.default_rng(0)
    dose = rng.uniform(0, 4, 400)
    # Weibull(10, 2) baseline; each unit of dose adds 50% to the hazard
    x_rr = 10 * (-np.log(rng.uniform(size=400)) / (1 + 0.5 * dose)) ** (1 / 2)
    rr = WeibullLinearRR.fit(x=x_rr, Z=dose)
    print('alpha, beta, beta_0:', rr.params.round(3))
    print('standard errors    :', rr.standard_errors().round(3))

The excess relative risk per unit dose, 0.60 (standard error 0.17), is within
one standard error of the true 0.5. Everything else — predictions, bounds,
``fit_from_df`` — works as for the pre-built models, but a custom covariate
function cannot be rebuilt from a name, so such a model cannot be serialised.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b, _se = rr.params[2], rr.standard_errors()[2]
    assert round(_b, 2) == 0.60 and round(_se, 2) == 0.17, (_b, _se)
    assert abs(_b - 0.5) < _se


Accelerated Failure Time (AFT)
--------------------------------

The AFT model has a different and often more interpretable structure than PH.
Rather than saying "this covariate increases your hazard rate by X%", it says
"this covariate makes you age X% faster". Formally, if the baseline survival
time is :math:`T_0`, then the survival time given covariates is:

.. math::

    T \mid Z \;=\; \frac{T_0}{\phi(Z)} \;=\; T_0 \cdot e^{-\beta' Z}

A positive :math:`\beta_j` means covariate :math:`z_j` compresses time
(accelerates failure). A negative :math:`\beta_j` stretches time (prolongs
life). The median survival time simply scales by :math:`e^{-\beta' Z}` —
a direct and intuitive interpretation.

The relationship to the cumulative hazard is:

.. math::

    H(x \mid Z) = H_0\!\left(e^{\beta'Z} \cdot x\right)

An important practical note: the **Weibull** (and its special case the
Exponential) is the one distribution for which AFT and PH are the same model.
A Weibull-AFT and a Weibull-PH fit to the same data have identical likelihoods,
and their coefficients differ only by the Weibull shape,
:math:`\beta_{PH} = \text{shape} \times \beta_{AFT}`. For every other
distribution — log-normal included — AFT and PH are genuinely distinct models.

.. jupyter-execute::

    from surpyval import WeibullAFT

    model = WeibullAFT.fit(x=x, Z=Z, c=c)
    model

Checking the Weibull equivalence numerically against the ``WeibullPH`` fit:

.. jupyter-execute::

    ph_fit = WeibullPH.fit(x=x, Z=Z, c=c)
    shape = model.params[1]
    print('shape x AFT coefficients:', (shape * model.params[2:]).round(3))
    print('PH coefficients         :', ph_fit.params[2:].round(3))
    print('neg log-likelihoods     :', round(model.neg_ll(), 4),
          round(ph_fit.neg_ll(), 4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(shape * model.params[2:], ph_fit.params[2:], rtol=1e-3)
    assert np.isclose(model.neg_ll(), ph_fit.neg_ll())

The ``AFT`` factory works with any distribution. Log-Normal AFT is a
particularly common choice — it corresponds to ordinary linear regression on
:math:`\log T` with censored observations, and is the parametric counterpart
of the Buckley-James model above:

.. jupyter-execute::

    from surpyval import LogNormalAFT

    model_ln = LogNormalAFT.fit(x=x, Z=Z, c=c)
    model_ln

For distributions not in the pre-built list:

.. jupyter-execute::

    from surpyval import Gamma
    from surpyval import AFT

    model = AFT(Gamma).fit(x=x, Z=Z, c=c)
    model

On a baseline defined below 0 (``Normal``, ``Gumbel``, ``Logistic``) the
rescaling is about 0, :math:`S(x \mid Z) = S_0(\phi(Z)\, x)`, so where 0 is
matters: put it at a real origin, such as the start of service. Moving 0
changes the fit, as it would for a Weibull. A model in which the covariates
shift the distribution's location, :math:`\mu = a + bV`, is an accelerated
life model, ``AcceleratedLife(Normal, life_models.Linear)`` (or
``life_models.GeneralLinear`` for several covariates), and does not depend
on where 0 is; R's ``survreg`` calls it a gaussian (or logistic) AFT.
Additive hazards on these baselines likewise counts the covariate's effect
from 0.

We can visualise the "time shift" interpretation by plotting survival curves.
The entire curve moves left (shorter life) or right (longer life) on the time
axis as the covariates change — a hallmark of the AFT model:

.. jupyter-execute::

    model = WeibullAFT.fit(x=x, Z=Z, c=c)
    Z_mean = Z.mean().values
    plot_x = np.linspace(x.min(), x.max())
    for f in [0.9, 1.0, 1.1]:
        plt.plot(plot_x, model.sf(plot_x, Z=Z_mean * f), label=f'{f:.0%}')
    plt.legend(title='Covariate scale')
    plt.xlabel('Survival time')
    plt.ylabel('S(x)')
    plt.show()

Compare this with the Cox PH survival curves above. Under PH the curves are
powers of one another, :math:`S(x \mid Z) = S_0(x)^{\phi(Z)}`; under AFT they
are the same curve shifted along the log-time axis, so on a log-time plot they
are parallel. Neither family lets two curves cross. (For these Weibull fits the
two descriptions coincide, as shown above.)


Without the likelihood: moments and spacings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If every unit has failed, ``WeibullAFT``, ``WeibullPH``, ``LogNormalAFT`` and
``AFT(LogLogistic)`` can also be fitted by moments (``how="MOM"``) and by product
of spacings (``how="MPS"``), as a single sample can. Each has one answer, which is
found without a search or a start. For a Weibull:

- *The coefficients,* for both. The covariates move the mean age and leave the
  relative spread as it is. So the coefficients are those for which the ages,
  each divided by its fitted mean, are 1 on average and have nothing to do with
  any covariate. They are the coefficients of an Exponential regression.
- *The baseline.* By moments its shape is that of the Weibull with the same
  relative spread as these ratios. By spacings the ages are brought to one value
  of the covariates, and the baseline is fitted to them by product of spacings.

The other two laws go the same way but for this. By spacings their coefficients
are those of least squares on the logs of the ages, which for these laws is more
precise than moments are; for a Weibull it is the other way round. And for a
LogNormal, moments are those of the logs of the ages, as in ``LogNormal.fit``: the
answer is that of maximum likelihood (both divide by the number of units, for
``sigma`` too), so ``how="MOM"`` adds nothing there.

.. jupyter-execute::

    import numpy as np
    import surpyval as surv

    rng = np.random.default_rng(1)
    load = rng.normal(size=(40, 1))
    hours = 100 * rng.weibull(2.0, 40) * np.exp(-0.5 * load[:, 0])

    by_spacings = surv.WeibullAFT.fit(hours, load, how="MPS")
    by_spacings

.. jupyter-execute::

    for how in ("MLE", "MOM", "MPS"):
        print(how, surv.WeibullAFT.fit(hours, load, how=how).params.round(3))

Such a model predicts as any other. It has no standard errors, tests or
likelihood-ratio bounds, as it maximises no likelihood. Its bounds are those of
the bootstrap, which refits by the same method:

.. jupyter-execute::

    by_spacings.param_cb("coef_0", method="bootstrap", random_state=1).round(3)

``model.maximum`` is ``"not applicable"``, a word about the likelihood.
``model.maximum_check()`` answers for the method itself: by moments, that the model
is the one with the moments of the data; by spacings, that with its coefficients no
other baseline has a higher product of spacings. Other coefficients can have one,
and whether some coefficients are the best of all is not known, so
``maximum_exists`` is ``None`` there:

.. jupyter-execute::

    by_spacings.maximum_check()

*When to use them.* The coefficients are about as good as those of maximum
likelihood: with 60 units and two covariates their spread from sample to sample
was between equal to it and a tenth larger, for shapes from 0.7 to 3.5. The
shape is where they differ, most of all with few units. In 2,000 samples of 20
units with two covariates and a true shape of 2 its mean was 2.32 by maximum
likelihood, 2.28 by moments and 1.99 by spacings, with a spread of 0.46, 0.44 and
0.39. So ``"MPS"`` is worth a look for few units. By moments the shape is a poor
estimate where it is low: at 0.7 and 60 units its spread is nearly a third larger than
that of maximum likelihood, and its mean 12% too high. With many covariates for
the units (ten for 20) the shape is far too high by all three.

A LogLogistic by moments always has a shape above 2, as only those have a
variance. With 200 units and a true shape of 1.5 it came out near 2.2, and its
coefficients spread twice as much as those of maximum likelihood. So use
``"MLE"`` or ``"MPS"`` for ages that scatter widely. By spacings a LogNormal's
``sigma`` is less far off with few units: with 20 units, two covariates and a true
``sigma`` of 1 its mean was 1.03, and 0.90 by maximum likelihood.

Units still running, delayed entry, weights, a penalty and parameters held fixed
need the likelihood: ``how="MLE"``, the default. Data whose ages the covariates
explain exactly are refused, as no spread is left that would tell the shape (or
``sigma``).


Flexible parametric (spline) regression
---------------------------------------

A Weibull baseline draws a straight line for the log cumulative hazard
against log time; a Royston-Parmar baseline draws a restricted cubic
spline, which follows a hazard that rises, falls or bends while staying
smooth and parametric. ``RoystonParmarPH`` adds covariates as proportional
hazards,

.. math::

    \log H(t \mid Z) = s(\log t; \gamma) + \beta' Z,

so :math:`e^{\beta}` are hazard ratios, as in a Cox model, but with a
smooth baseline that can be extrapolated, handles every kind of censoring
and truncation, and gives every bound. ``RoystonParmarPO`` puts the spline
on the log odds of failure and multiplies the survival odds by
:math:`e^{\beta' Z}`, as every proportional odds model here.
The coefficients have the sign of the model they belong to: on the hazard
scale that of ``PH`` (a positive coefficient raises the hazard, a shorter
life), on the odds scale that of every SurPyval ``PO`` model (a positive
coefficient raises the survival odds, a longer life). R's
``flexsurvspline`` agrees on the hazard scale; on the odds scale its
coefficients add to the log odds of failure, so they are SurPyval's with
the sign changed.
``RoystonParmarRegression(df=..., scale=..., knots=...)`` sets the spline's
degrees of freedom (``df - 1`` internal knots, at quantiles of the log
event times; three by default) or its knots. ``df=1`` on the hazard scale
is the Weibull proportional hazards model, and on the odds scale the
log-logistic proportional odds model, ``PO(LogLogistic)``, with the same
coefficients. The fits agree with R's ``flexsurvspline`` to its printed
digits.

.. jupyter-execute::

    from surpyval import RoystonParmarRegression
    from surpyval.datasets import load_rossi_static

    rossi = load_rossi_static()
    rossi['censored'] = 1 - rossi['arrest']
    rp_fits = {
        k: RoystonParmarRegression(df=k).fit_from_df(
            rossi, x_col='week', c_col='censored',
            Z_cols=['fin', 'age', 'prio'])
        for k in (1, 2, 3)
    }
    for k, m in rp_fits.items():
        print(k, 'df: AIC', round(m.aic(), 2),
              ' hazard ratios', np.exp(m.params[-3:]).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _aic = {k: m.aic() for k, m in rp_fits.items()}
    assert min(_aic, key=_aic.get) == 1, _aic

Here the extra knots do not earn their place: the Weibull (``df=1``) has
the lowest AIC, and the hazard ratios barely move. The model is a
``ParametricRegressionModel`` on the ``PH`` (or ``PO``) family, so its
``summary``, ``cb`` and ``param_cb`` (Wald, likelihood-ratio and
bootstrap), ``fit_from_df`` with a formula, and saving all work as for
``WeibullPH``; the bounds hold the knots where the fit placed them. A
shift on the normal (probit) scale is neither proportional hazards nor
proportional odds, so ``scale="normal"`` is refused with covariates
(``RoystonParmar`` fits it without them, ``LogNormalAFT`` with them).


Proportional Odds (PO)
-----------------------

The proportional odds model is less common than PH or AFT but has an important
niche: it is the right model when you believe the *relative odds* of failure are
constant across covariate values, rather than the relative hazard rates.

The survival odds at time :math:`x` are :math:`O(x) = S(x) / F(x)`. A PO model
assumes these are scaled by :math:`\phi(Z)`:

.. math::

    \frac{S(x \mid Z)}{F(x \mid Z)} = \frac{S_0(x)}{F_0(x)} \cdot e^{\beta' Z}

Rearranging, the survival function is:

.. math::

    S(x \mid Z) = \frac{e^{\beta' Z} \cdot S_0(x)}{F_0(x) + e^{\beta' Z} \cdot S_0(x)}

Because :math:`e^{\beta'Z}` multiplies the odds of *surviving*, a positive
coefficient here means a *longer* life — the opposite of the PH and AFT sign
convention. To compare with a PH fit, negate the PO coefficients.

The key difference from PH becomes clear at long follow-up: as :math:`x \to
\infty`, :math:`S_0(x) \to 0`, and the ratio :math:`F_0 + \phi S_0 \to 1`, so
the covariate effect *fades away*. Everyone eventually fails, and the PO model
respects that by letting the hazard ratio converge to 1 over time. Under PH,
the hazard ratio is constant forever — a stronger and often unrealistic
assumption for long studies.

PO is the natural companion to the Logistic and Log-Logistic distributions:
with a logistic baseline the odds multiplier is a shift of the location, and
with a log-logistic baseline it is a rescaling of time, so the model is also an
AFT model (see the :doc:`regression analysis` page).

.. jupyter-execute::

    from surpyval import LogisticPO

    model = LogisticPO.fit(x=x, Z=Z, c=c)
    model

The tire coefficients have the opposite signs to the PH and AFT fits — the same
conclusions, in the survival-odds convention. The ``PO`` factory accepts any
distribution:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.sign(model.params[2:]) == -np.sign(ph_fit.params[2:]))

.. jupyter-execute::

    from surpyval import Weibull
    from surpyval import PO

    model = PO(Weibull).fit(x=x, Z=Z, c=c)
    model

The Weibull baseline tells the same story as the logistic one: every
coefficient has the opposite sign to the PH fit, as the survival-odds
convention requires. With 11 failures and four covariates, though, none of
these fits is well determined, and `Model Selection`_ below shows the data
cannot separate the PO description from the PH/AFT one.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.sign(model.params[2:]) == -np.sign(ph_fit.params[2:]))

The origin of a covariate matters with any baseline but those two. A Weibull
baseline at :math:`Z = 0` is no Weibull at another :math:`Z`, so on a calendar
year or a temperature in kelvin the baseline fitted lies at the year 0, or at 0 K,
far from every life in the data. The likelihood can then have a peak near where
the search starts that shows next to no effect of the covariate, and a higher one
far away. SurPyval searches from both. Where the higher one cannot be reached in
floating point the fit is ``"unverified"``, and the warning says what to use: the
same model with ``center=True``, which has the baseline at the covariate means
(``model.center``), where that describes the data better, or else the model that
the baseline comes to be so far out, such as a log-logistic one. The centred model
is the better one for such a covariate as a rule, but it is another model, and not
always. The same goes for a PH fit whose baseline is not a Weibull, Exponential,
Rayleigh, Gompertz or Gumbel.

A PO model with a baseline on the whole line (Normal, Gumbel, Logistic) has the
same trouble where the rows were seen in a window (``tl=``, ``tr=``): fitted
without the covariates, where the search starts, such a baseline can lie far below
every life in the data. Where that search reaches no maximum, SurPyval searches
from the baseline fitted without the windows. Where it reaches one, and there is
a higher one that way, the fit stays, and warns of ``"A local maximum"`` with the
``init=`` of the higher one.

The fading effect is easiest to see on data simulated from a PO model. Below,
a log-logistic baseline has its survival odds multiplied by :math:`e^{1}` for
exposed units. The hazard ratio of exposed to unexposed units starts near
:math:`e^{-1} \approx 0.37` and climbs towards 1:

.. jupyter-execute::

    from surpyval import LogLogistic

    rng = np.random.default_rng(2)
    z_po = rng.binomial(1, 0.5, 400).astype(float)
    U = rng.uniform(size=400)
    # invert F(x|z) = U for survival odds (x/10)^-3 * e^z
    x_po = 10 * (np.exp(z_po) * U / (1 - U)) ** (1 / 3)
    po = PO(LogLogistic).fit(x=x_po, Z=z_po.reshape(-1, 1))
    print('alpha, beta, coef_0:', po.params.round(3))

    times = np.array([1.0, 5.0, 10.0, 20.0, 40.0])
    print('hazard ratio at', times, ':',
          (po.hf(times, [1.0]) / po.hf(times, [0.0])).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _hr = po.hf(times, [1.0]) / po.hf(times, [0.0])
    assert abs(_hr[0] - np.exp(-1)) < 0.03 and np.all(np.diff(_hr) > 0)
    assert _hr[-1] > 0.95, _hr

A practical rule of thumb: if the Kaplan-Meier curves for different covariate
groups converge at long times (rather than remaining parallel on the log-hazard
scale), PO is likely a better fit than PH.

A fitted PO model can be evaluated along a covariate path that changes over
time. Its hazard, :math:`h_0(x) / (F_0(x) + e^{\beta' Z} S_0(x))`, depends
only on the time and the covariate value at that time, so ``sf_tvc`` adds up
the cumulative-hazard increment of each constant-covariate segment exactly as
it does for PH, and for the same reason ``fit_tvc`` fits start-stop data (see
`Time-varying covariates across families`_). Here the
unit is unexposed until :math:`t = 10` and exposed afterwards:

.. jupyter-execute::

    from surpyval.univariate.regression import StepSchedule

    switch = StepSchedule.from_changepoints([0.0, 10.0], [[0.0], [1.0]])
    at = np.array([5.0, 10.0, 15.0, 30.0])
    print('never exposed  :', po.sf(at, [0.0]).round(3))
    print('exposed from 10:', po.sf_tvc(at, switch).round(3))
    print('always exposed :', po.sf(at, [1.0]).round(3))

Up to :math:`t = 10` the unit follows the unexposed curve. After the switch
its hazard becomes the exposed one, but its survival does not jump up to the
exposed curve: it starts from the survival it has already reached (0.5) and
falls more slowly from there, ending between the other two curves.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _never, _switch, _always = (po.sf(at, [0.0]), po.sf_tvc(at, switch),
                                po.sf(at, [1.0]))
    assert np.allclose(_switch[:2], _never[:2])
    assert round(_switch[1], 2) == 0.5, _switch
    assert np.all((_never[2:] < _switch[2:]) & (_switch[2:] < _always[2:]))


Semi-Parametric — Proportional Odds
-----------------------------------

``ProportionalOdds`` is to the PO models what ``CoxPH`` is to the PH ones:
the covariates multiply the survival odds as above, but the baseline is left
to the data. Its failure odds :math:`G_0(x) = F_0(x) / S_0(x)` are a
non-decreasing step function that jumps at the event times:

.. math::

    S(x \mid Z) = \frac{1}{1 + G_0(x)\, e^{-\beta' Z}}

Unlike Cox's, this baseline does not drop out of the likelihood, so it is
estimated together with :math:`\beta` by nonparametric maximum likelihood
(Murphy, Rossini and van der Vaart, 1997): for each :math:`\beta` the jumps
of :math:`G_0` are solved for exactly, and :math:`\beta` maximises the
resulting *profile* likelihood, whose curvature gives the standard errors.
The model takes observed and right-censored data, with left truncation
through a 1-D ``tl``. The sign convention is the parametric PO models': a
positive coefficient means a *longer* life. (R's ``timereg::prop.odds`` and
``mets::logitSurv`` model the odds of failure, so their coefficients are the
negatives of these.)

Fitted to the log-logistic data above, it recovers the coefficient the
parametric ``PO(LogLogistic)`` fit found, with nearly the same standard
error, and a baseline that tracks the log-logistic one without assuming it:

.. jupyter-execute::

    from surpyval import ProportionalOdds

    spo = ProportionalOdds.fit(x=x_po, Z=z_po.reshape(-1, 1))
    spo

.. jupyter-execute::

    print('semi-parametric coef_0: %.3f (se %.3f)' % (spo.beta[0], spo.standard_errors()[0]))
    print('PO(LogLogistic) coef_0: %.3f (se %.3f)'
          % (po.params[2], po.standard_errors()[2]))
    t = np.array([5.0, 10.0, 20.0])
    print('baseline survival, semi-parametric:', spo.sf(t, [0.0]).round(3))
    print('baseline survival, log-logistic   :', po.sf(t, [0.0]).round(3))

Both put the true coefficient of 1 well inside their intervals (1.007 with
a standard error of 0.179, against 1.035 and 0.180), and the two baseline
survival curves are within 0.02 of each other and 0.025 of the truth
:math:`1 / (1 + (x/10)^3)`: 0.889, 0.5 and 0.111. The parametric fit is the
better choice when its baseline is right; ``ProportionalOdds`` is the one to
use when the shape of the baseline is what you cannot commit to.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(spo.beta[0], 3) == 1.007 and round(spo.standard_errors()[0], 3) == 0.179
    assert round(po.params[2], 3) == 1.035
    assert round(po.standard_errors()[2], 3) == 0.180
    _truth = 1 / (1 + (t / 10) ** 3)
    assert np.all(np.abs(spo.sf(t, [0.0]) - po.sf(t, [0.0])) < 0.02)
    assert np.all(np.abs(spo.sf(t, [0.0]) - _truth) < 0.025)
    assert np.all(np.abs(po.sf(t, [0.0]) - _truth) < 0.02)

The fitted model has the Cox model's interface: ``sf``, ``ff`` and ``Hf`` at
covariate rows (``grid=True`` for a curve per row), ``hf`` and ``df`` as the
jumps at the event times, ``summary()``, ``param_cb`` (Wald, or with
``method='lr'`` the profile-likelihood interval of the coefficient, the
baseline profiled out), ``cb`` and ``quantile_cb`` (the case bootstrap's
bounds on the curve and its quantiles), ``concordance`` and ``to_dict`` /
``from_dict``; ``fit_from_df`` takes ``Z_cols`` or a ``formula``. Before the first event time the survival is 1, and after the
last observed time it holds its last value. A covariate that separates the
events from the survivors (a level with no events) leaves the likelihood
without a maximum, and the fit refuses the data (`When There Is No Best Fit`_).


When There Is No Best Fit
-------------------------

Sixty units from three suppliers are watched for 900 hours, and none of the
third supplier's fail. How much longer do its units last? The data can't say:
twice as long explains them, ten times explains them a little better, and so on
for ever. No coefficient is the best one, so the likelihood has no maximum.

The parametric proportional hazards, proportional odds and accelerated failure
time regressions check for this before they fit, and refuse such data by name
(:doc:`Proof Record` has what each model's data need):

.. jupyter-execute::

    import numpy as np
    import pandas as pd
    import surpyval as surv

    supplier_rng = np.random.default_rng(4)
    supplier = np.repeat(["A", "B", "C"], 20)
    hours_run = np.round(1000 * supplier_rng.weibull(2.0, 60)) + 1
    hours_run[supplier == "C"] = 5000
    suppliers = pd.DataFrame({
        "hours": np.minimum(hours_run, 900),
        "running": (hours_run > 900).astype(int),
        "supplier_B": (supplier == "B").astype(float),
        "supplier_C": (supplier == "C").astype(float),
    })
    try:
        surv.WeibullPH.fit_from_df(
            suppliers, x_col="hours", c_col="running",
            Z_cols=["supplier_B", "supplier_C"],
        )
    except ValueError as error:
        print(error)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    try:
        surv.WeibullPH.fit_from_df(
            suppliers, x_col="hours", c_col="running",
            Z_cols=["supplier_B", "supplier_C"],
        )
    except surv.utils.no_maximum.NoFiniteMaximumError as error:
        assert "'supplier_C' grows without bound" in str(error)
    else:
        raise AssertionError("not refused")

A penalty is one way on. It keeps the coefficient finite, at the price of an
estimate pulled towards 0 and no confidence bounds:

.. jupyter-execute::

    held_back = surv.WeibullPH.fit(
        suppliers["hours"],
        suppliers[["supplier_B", "supplier_C"]],
        c=suppliers["running"],
        penalizer=0.1,
    )
    print(held_back)

The same check refuses data that one law and the covariates explain exactly (as
many covariates as failures, say), and units each looked at once whose failures
don't come with age. Where the baseline has a shape, failures that are all at one
age are refused too if no unit ran past it: the law tightens around that age
without end, unless its shape is given (``fixed={"beta": 2}``).

What the check proves is this: some way of moving the parameters never lowers any
unit's likelihood, and raises one. No fit can then be the best, because moving on
from it is better. The error is a ``NoFiniteMaximumError``, a kind of
``ValueError``.

It also refuses what the baseline alone would be refused for in
truncated data: a failure at the very end of its own window (``x``
equal to its ``tr``), under a ``GeneralizedGamma``, ``GeneralizedF``,
``ExpoWeibull`` or ``Uniform`` baseline, where the data prove that
the likelihood has no upper limit. With every coefficient at 0 the
regression is that baseline. Give such a failure as an interval that
ends there.

Accelerated life models are checked too, with the life model's terms in place of
the covariates. Failures at one stress alone say nothing of how life changes with
stress, so they are refused, and the error names the life model's parameter.

``ExponentialAH`` adds each covariate's effect to a constant hazard. A group in
which nothing failed has a best answer there: a hazard of 0. The fit warns that
it ended on that boundary. A group in which every unit was found failed, and none
is known to have been running at any age, has none, as any higher hazard explains
it better, and is refused.

Sometimes there is a highest likelihood, but laws of many spreads reach it. That
is so where all you know of each group is the share that failed by one age, or in
one stretch of ages (``tl`` to the inspection). The refusal then says "No single
best fit". Look at units of a group at more than one age, or give the law's shape
or spread (``fixed={"beta": 2}``): with it held the fit goes through.

The frailty, distributional, cure and zero-inflated regressions refuse a group
that separates in the same way, where no unit's window is truncated (the frailty
models with late entry too, but see :ref:`how the units entered
<frailty-entry>`). So do the
joint models, the excess hazard model and the accelerated failure time fits with
time-varying covariates. Where the check can't tell, the fit runs and warns "No
finite maximum" if its search runs off. A
bootstrap doesn't stop at a resample with no maximum: it keeps that resample's
coefficient at its limit, and says how many there were.

The Cox model refuses them too. It has no baseline to fit, so what counts is
only who failed among the units at risk: if every failure had the highest (or
the lowest) value of a covariate among the units then at risk, a larger
coefficient always fits better.

.. jupyter-execute::

    import numpy as np
    import pandas as pd
    from surpyval import CoxPH

    # Nothing failed on the coated units
    trial = pd.DataFrame({
        "hours":  [120, 180, 210, 260, 300, 340, 400, 400, 400, 400],
        "failed": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        "load":   [1.2, 0.7, 1.1, 0.4, 0.9, 0.8, 1.0, 0.6, 1.3, 0.5],
        "coated": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    })
    trial["running"] = 1 - trial["failed"]
    try:
        CoxPH.fit_from_df(trial, "hours", ["load", "coated"], c_col="running")
    except ValueError as err:
        print(err)

Each way out that the message names works on the data it refused. Firth's fit
keeps the coefficient finite, and tests it:

.. jupyter-execute::

    kept = CoxPH.fit(trial["hours"], trial[["load", "coated"]],
                     c=trial["running"], firth=True)
    kept.summary()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.isfinite(kept.params)) and kept.params[1] < 0

The same goes for the fits built on the Cox model: stratified, weighted,
time-varying and competing-risks fits, ``FineGray``, ``CoxFrailty``,
``CoxMixedEffects``, ``LandmarkCox``, the recurrent-event models
(``AndersenGill`` and its relatives), multi-state and case-cohort fits. And it
goes for those that fit a free baseline with the coefficients
(``IntervalCoxPH``, ``CoxPH`` with interval-censored rows,
``ProportionalOdds``, ``PanelCountRegression``), where a unit known to have
failed by an age is compared with those known to be running then.

- The refusal is a proof, worked out exactly from the covariates as you typed
  them. A covariate that falls short of separating the events by a hair is
  fitted, and the fit warns if its coefficient has run off.
- Two groups that were only ever inspected at different ages leave a free
  baseline to explain any difference between them. Then every coefficient from
  some point on fits equally well, and the refusal says "No single best fit".
- A penalised fit is refused only if the penalty leaves that covariate alone
  (a ``penalizer`` of 0).
- With right truncation, or late entry in ``ProportionalOdds``, some such data
  can't be told beforehand. Those fits warn "No finite maximum".


Confidence Bounds
-----------------

A point estimate is only half the story. The parametric regression models (PH,
AFT, PO, AH and AL) carry the full parameter covariance — the inverse of the
Hessian of the negative log-likelihood at the fit — so every coefficient and every
predicted curve comes with an interval. The Hessian is the exact one the fit
computes (with autograd) to check that it reached a maximum; a model without one
(an AFT time-varying fit, a fit with no finite maximum,
or one whose Hessian is not positive definite there) uses a numerical Hessian
instead. After a fit, the parameter covariance (``covariance()``) and standard
errors are available directly, and are computed once:

.. jupyter-execute::

    from surpyval import WeibullPH

    rng = np.random.default_rng(0)
    Z_cb = rng.normal(size=(300, 1))
    x_cb = 10.0 * (
        -np.log(rng.uniform(size=300)) / np.exp(Z_cb[:, 0] * 0.8)
    ) ** (1 / 2.0)
    m_cb = WeibullPH.fit(x=x_cb, Z=Z_cb, c=np.zeros(300, dtype=int))

    print(m_cb.parameter_names)
    print(m_cb.standard_errors())

``param_cb`` gives a Wald confidence bound on a single parameter, computed on a
scale chosen from the parameter's support (log for a positive scale, natural for
an unbounded coefficient) so the interval always stays valid:

.. jupyter-execute::

    m_cb.param_cb('coef_0')      # 95% CI for the covariate coefficient

``cb`` propagates the parameter covariance through a predicted function by the
delta method, returning a confidence *band*. The band on ``sf``, ``ff`` and
``Hf`` is formed on the baseline family's probability-plot scale, as for the
univariate models (:doc:`Parametric Estimation`): :math:`\ln H` for a
Weibull, Exponential, Rayleigh or Gumbel baseline, the normal quantile of
:math:`F` for a Normal or LogNormal one, and the logit of :math:`F` for the
rest. A model with its coefficients fixed at 0 then gives the univariate band,
and the band rises with time wherever the shape's own interval excludes 0
(before v0.22 every regression band was on the logit of the survival, and on
small samples it could turn back in a tail). Here is the survival at a
covariate value with its 95% band:

.. jupyter-execute::

    x_grid = np.linspace(1, 40, 200)
    band = m_cb.cb(x_grid, Z=[0.5], on='sf')      # (n, 2): [lower, upper]
    sf = m_cb.sf(x_grid, Z=[0.5])
    plt.plot(x_grid, sf, 'b', label='S(x | Z=0.5)')
    plt.fill_between(x_grid, band[:, 0], band[:, 1], alpha=0.2,
                     label='95% confidence band')
    plt.legend()
    plt.xlabel('Time')
    plt.ylabel('S(x)')
    plt.show()

``cb`` takes ``Z`` as ``sf`` does and accepts ``on='ff'``,
``'Hf'``, ``'hf'`` or ``'df'``, one- or two-sided bounds via ``bound=``, and
any ``alpha_ci``. A one-sided bound is what a reliability demonstration
usually needs — for example the lower 90% bound on the reliability at time 5:

.. jupyter-execute::

    m_cb.cb([5.0], Z=[0.5], on='sf', bound='lower', alpha_ci=0.1)

The convenience method ``model.plot()`` draws the fitted survival at the mean
covariate, with this band, against a non-parametric estimate of the pooled
data (the exponentiated Nelson-Aalen estimate) — a quick visual check, though
the pooled curve ignores the covariates. The bounds here are Wald /
delta-method bounds, the default. ``cb`` and ``param_cb`` also take
``method="lr"``, the likelihood-ratio bounds of the univariate parametric
fits: the extreme of the function (or the parameter) over the parameters'
likelihood region, which is where its profile deviance reaches the
:math:`\chi^2_1` critical value. They take a search of the likelihood
(a second or so a bound, against milliseconds), and are the ones to use
where the Wald bound is least reliable: far outside the covariates of the
data, as at an accelerated life test's use condition (`Accelerated Life
(AL)`_ below). An additive hazards model has them only on an Exponential
baseline (``ExponentialAH``), a Rayleigh (``AH(Rayleigh)``), a Weibull
(``WeibullAH``) and a Gompertz (``AH(Gompertz)``), a known gap: those are the
baselines where they were checked against an independent search of the region.
On every other one compared the search could stop
short of the region's extreme with no warning (95% bounds were found 21%
short on ``NormalAH``, 7.3% on ``LogisticAH``, 17% on ``LogNormalAH`` and 23%
on ``GammaAH``, and a 99% bound 4.5% off on ``GumbelAH``).
Every ``method='lr'`` on another baseline, one of your own included, or on
a competing-risks or multi-state model built on any but an Exponential,
raises a ``ValueError`` naming the bootstrap (``method='bootstrap'`` or
``'bca'``) instead.

.. jupyter-execute::

    m_cb.param_cb('coef_0', method='lr')   # the profile-likelihood interval

Robust standard errors
~~~~~~~~~~~~~~~~~~~~~~

The model-based standard errors assume the model is right and the rows are
independent. ``robust_standard_errors()`` (and ``robust_covariance()`` for
the matrix) gives the **sandwich** ones instead, which stay valid when the
baseline distribution is the wrong shape and, given a ``cluster`` label per
row, when rows in a cluster are correlated: several units from one batch,
repeated tests on one rig. They are the model-based covariance wrapped
around the spread of the scores (one per unit, or one per cluster), the
HC0 form of R's ``sandwich`` package and lifelines' ``robust=True``, with
no small-sample factor (R's ``survey`` package multiplies by
:math:`\sqrt{n/(n-1)}`: about 0.5% larger at 100 units, 5% at 10; see
:doc:`Weighted Data`), and counts ``n`` read as frequency weights (a row
with ``n = 3`` is three units); the estimates do not change. ``summary(robust=True, cluster=...)`` gives the
table on them. Here twenty batches of six items share a batch effect the
model does not have:

.. jupyter-execute::

    from surpyval import WeibullAFT

    rng = np.random.default_rng(3)
    batch = np.repeat(np.arange(20), 6)
    shared = rng.gamma(4.0, 0.25, 20)[batch]       # one effect per batch
    Z_b = rng.normal(size=(120, 1))
    x_b = 12 * rng.weibull(1.8, 120) * np.exp(-0.4 * Z_b[:, 0]) / shared
    m_b = WeibullAFT.fit(x_b, Z_b)

    print('model-based:', m_b.standard_errors().round(3))
    print('robust     :', m_b.robust_standard_errors().round(3))
    print('by batch   :', m_b.robust_standard_errors(cluster=batch).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _se = m_b.standard_errors()
    _batch_se = m_b.robust_standard_errors(cluster=batch)
    assert _batch_se[0] > _se[0], (_se, _batch_se)

The batch effect makes the scale's standard error larger once the rows of
a batch are counted together. Robust is all or none: give
``robust=True`` (and the same ``cluster``) to ``cb``, ``quantile_cb`` and
``param_cb``, and read ``robust_p_values()``, and every interval and
p-value rests on the robust covariance, the numbers
``summary(robust=True)`` shows; without it they all stay on the
model-based one. What has no robust form refuses rather than mixing the
two: the likelihood-ratio and bootstrap bounds (``method='lr'`` or
``'bootstrap'``), which use no covariance, a model restored from a dict,
which keeps no data for the sandwich, and a fit with time-varying
covariates (``fit_tvc``), whose likelihood is over each unit's history
rather than over independent rows (it points to the bootstrap and
likelihood-ratio bounds).

.. jupyter-execute::

    print('robust interval on coef_0:',
          m_b.param_cb('coef_0', robust=True, cluster=batch).round(3))
    print('robust p-value           :',
          f"{m_b.robust_p_values(cluster=batch)[-1]:.2g}")
    print('robust band at 10        :',
          m_b.cb(10.0, [0.0], robust=True, cluster=batch).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _t = m_b.summary(robust=True, cluster=batch)
    assert np.allclose(
        _t.iloc[-1][['coef lower 95%', 'coef upper 95%']].astype(float),
        m_b.param_cb('coef_0', robust=True, cluster=batch))
    assert np.isclose(_t['p'].iloc[-1],
                      m_b.robust_p_values(cluster=batch)[-1])

The bounds of the semi-parametric and the frailty models are in the sections on
those models.


The life of one unit: ``at(Z)`` and ``with_params``
---------------------------------------------------

Most questions put to a regression are about one unit: the life of *this*
pump at *this* load. ``model.at(Z)`` answers them as a plain life model. It
binds one covariate row to the fitted regression, and its ``sf``, ``ff``,
``df``, ``hf``, ``Hf`` and ``qf`` take times (or probabilities) only, as a
``Weibull`` model's do; each is the regression's own at that row, so
``model.at(Z).sf(x)`` is exactly ``model.sf(x, Z)``. Where the regression has
them, ``mean()``, ``rmst(tau)`` and the confidence bounds ``cb`` and
``quantile_cb`` are there too. ``random(n)`` draws ``qf(U)`` for uniform ``U``,
as ``Parametric.random`` does, so the same seed gives common random numbers
across models. Hand it to any code that expects a life model. It is a view on
the regression, not a copy: save the regression and the row.

.. jupyter-execute::

    from surpyval import WeibullPH

    rng = np.random.default_rng(1)
    load = rng.uniform(0.5, 2.0, 200)
    x_pump = 1000.0 * rng.weibull(1.5, 200) / load ** (1 / 1.5)
    pumps = WeibullPH.fit(x_pump, load)

    pump = pumps.at(1.2)               # a pump at a load of 1.2
    print(pump.sf(500.0), pumps.sf(500.0, [1.2]))   # the same number
    print(pump.qf(0.1))                # its B10 life
    print(pump.mean())                 # its mean life
    print(pump.cb([500.0]))            # 95% bounds on its reliability at 500

It takes one row: for several units, call it once per row,
``[pumps.at(z) for z in loads]``. A Cox model's ``at(Z, stratum=...)`` takes
the stratum of a stratified fit; it has no ``mean`` (its baseline stops at the
last observed time), so use ``qf(0.5)``, or ``rmst(tau)``, the life within the
first ``tau`` (the area under the curve up to there, without a bound).

``with_params`` is the other half: the same regression at other parameter
values, given as one flat vector in the order of ``covariance_names`` (the
rows of ``covariance()``). Everything else is kept: the distribution, the
covariate names and formula (so a DataFrame row still works), the centre of
a ``center=True`` fit, and fixed parameters. The new model has no data,
covariance or likelihood, so the bounds and information criteria refuse on
it. Its use is to carry the fit's parameter uncertainty into anything
computed from it: draw parameters from the covariance, make each draw a
model, and compute what you need with each. Draws of a positive parameter
can fall below 0 when its standard error is large, which ``with_params``
refuses; a fit with ``center=True``, whose baseline is at the covariate means,
keeps the baseline well determined.

.. jupyter-execute::

    pumps_c = WeibullPH.fit(x_pump, load, center=True)
    draws = np.random.default_rng(2).multivariate_normal(
        pumps_c._estimates(), pumps_c.covariance(), size=1000
    )
    b10 = [pumps_c.with_params(d).at(1.2).qf(0.1) for d in draws]
    print(np.percentile(b10, [2.5, 97.5]))   # the B10 life's spread
    print(pumps_c.quantile_cb(0.1, [1.2]))   # its Wald interval

The semi-parametric proportional odds and Lin-Ying additive hazards models
have ``with_params`` too. Their baseline is left to the data, so at other
coefficients it is re-estimated as the fit would have estimated it there (the
profile likelihood's baseline odds; Lin and Ying's baseline, which is linear
in the coefficients), from the data the fitted model holds: call it on the
fitted model, not on one restored from a dict.


.. _accelerated-life:

Accelerated Life (AL)
----------------------

Accelerated life testing (ALT) is a branch of reliability engineering where
products are tested under *elevated stress conditions* — higher temperature,
voltage, humidity, or load — to generate failure data faster than would be
possible at normal operating conditions. The failures observed at high stress
are then extrapolated back to normal conditions using a physical model for how
the stress affects the life of the product.

This is fundamentally different from the regression models above. In PH, AFT,
and PO, the covariates are measured characteristics of each unit (e.g. tire
gauge, patient age). In AL, the covariate is a controlled experimental condition
(stress level), and there are typically only two or three distinct levels. The
relationship between stress and life is not statistical but physical, and the
choice of life model reflects domain knowledge about the failure mechanism.

The AL model substitutes the life parameter :math:`\theta` of a distribution
with a stress function :math:`\phi(Z)`:

.. math::

    F(x \mid Z) = F\!\left(x;\; \phi(Z),\; \text{other params}\right)

For example, in a Weibull AL model the scale parameter :math:`\alpha` becomes
:math:`\phi(Z)`, while the shape parameter :math:`\beta` is estimated globally
across all stress levels (the assumption being that the failure mechanism is the
same at all stresses, just faster or slower). Which parameter is the "life"
for each distribution — and how the Exponential, Log-Normal and Gamma convert
between a life and their own parameter — is tabulated on the
:doc:`regression analysis` page. Weibull, Exponential, Normal, Log-Normal,
Gamma, Gumbel and Logistic are supported.

Available life models
~~~~~~~~~~~~~~~~~~~~~~

The life models are in ``surpyval.life_models`` (``from surpyval import
life_models``); until v0.22 they were importable from ``surpyval`` itself,
where the exponential one was ``ExponentialLifeModel``. The choice of life
model depends on the physical failure mechanism. The
letters in each formula are the parameter names the fitted model reports, and
:math:`Z_1, Z_2` are the two columns of ``Z`` for the two-stress models
(:math:`Z_0, Z_1, \ldots` its columns for ``GeneralLogLinear``, numbered from
0 as its coefficients are):

.. list-table::
   :header-rows: 1
   :widths: 26 38 36

   * - Life model
     - Formula :math:`\phi(Z)`
     - Typical use
   * - ``Exponential``
     - :math:`b \cdot e^{a/Z}` (Arrhenius)
     - Thermally-activated (chemical, diffusion, electromigration)
   * - ``Eyring``
     - :math:`Z^{-1} e^{-(b - a/Z)}`
     - Temperature, from reaction-rate (transition-state) theory: Arrhenius
       with a :math:`1/Z` pre-factor
   * - ``InversePower``
     - :math:`1 / (a \cdot Z^n)`
     - Voltage, electrical field, mechanical fatigue
   * - ``Power``
     - :math:`a \cdot Z^n`
     - The same law written directly as a life; with :math:`n < 0` life
       falls as stress rises
   * - ``Linear``
     - :math:`a + b \cdot Z`
     - Simple first-order approximation; valid over narrow stress ranges
   * - ``DualExponential``
     - :math:`c \cdot e^{a/Z_1} e^{b/Z_2}`
     - Two thermal stresses
   * - ``DualPower``
     - :math:`c \cdot Z_1^m Z_2^n`
     - Two non-thermal stresses
   * - ``PowerExponential``
     - :math:`c \cdot e^{a/Z_1} Z_2^n`
     - One thermal + one non-thermal
   * - ``InverseEyring``
     - :math:`Z e^{c - a/Z}`, the reciprocal of Eyring
     - Inverse Eyring relationship
   * - ``InverseExponential``
     - :math:`1 / (b \cdot e^{a/Z})`, the reciprocal of Arrhenius
     - Inverse Arrhenius relationship
   * - ``GeneralLogLinear``
     - :math:`c \cdot e^{\beta_0 Z_0 + \beta_1 Z_1 + \cdots}`, one
       coefficient per column of ``Z`` (named by the column, or
       ``coef_j``)
     - Any number of stresses, each entering as given (pass ``1 / T`` or
       ``log V`` as the column for an Arrhenius or power term); with a
       Weibull or LogNormal it is that distribution's AFT model
   * - ``GeneralLinear``
     - :math:`a + \beta_0 Z_0 + \beta_1 Z_1 + \cdots`, one coefficient per
       column of ``Z`` (named by the column, or ``coef_j``)
     - ``Linear`` for any number of covariates; meant for a location
       (``mu`` of ``Normal``, ``Gumbel``, ``Logistic``), see `A location
       model with several covariates`_

A note on units: the stress variable :math:`Z` for Arrhenius and Eyring should
be in Kelvin (absolute temperature), not Celsius. The accelerated life fitter
takes the same ``c``, ``n``, ``t``, ``init`` and ``fixed`` arguments as the
other parametric families (the life-model parameters can be held with
``fixed`` too), and has a ``fit_from_df``.

A location model with several covariates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some quantities live on the whole real line and have no natural zero: a
level in decibels, a temperature in °C, a margin that can go negative. For
them the covariates should *move* the distribution rather than stretch
time, so that where zero sits does not matter. ``GeneralLinear`` does this
with any number of covariates: on the ``mu`` of ``Normal``, ``Gumbel`` or
``Logistic`` each covariate shifts the whole distribution by a fixed amount
per unit, and adding a constant to every time moves the constant ``a``
alone. In formulas,

.. math::

    \mu(Z) = a + \beta_0 Z_0 + \beta_1 Z_1 + \cdots,

with the spread :math:`\sigma` the same for every unit. A positive
coefficient means a later (longer) life, as for every life model. This is
the model R's ``survreg(..., dist = "gaussian")`` (or ``"logistic"``, or
``"extreme"`` for the Gumbel) fits to the times themselves, with the same
signs: its intercept and coefficients are ``a`` and the :math:`\beta_j`,
and its ``scale`` is :math:`\sigma`. With one covariate it is ``Linear``.

On a scale parameter (the ``alpha`` of ``Weibull``) the plane can reach
zero or negative life outside the stresses tested, where a life is
undefined, as ``Linear``'s can; use ``GeneralLogLinear`` there.

.. jupyter-execute::

    from surpyval import AcceleratedLife, Normal, life_models

    rng = np.random.default_rng(3)
    Z_loc = np.column_stack([rng.normal(size=80), rng.integers(0, 2, 80)])
    y = -5 + 2.0 * Z_loc[:, 0] - 1.5 * Z_loc[:, 1] + rng.normal(0, 1.5, 80)
    c_loc = (y > -3).astype(int)       # right censored at -3
    y = np.minimum(y, -3.0)
    loc = AcceleratedLife(Normal, life_models.GeneralLinear).fit(
        y, Z=Z_loc, c=c_loc)
    shifted = AcceleratedLife(Normal, life_models.GeneralLinear).fit(
        y + 40, Z=Z_loc, c=c_loc)
    print(loc.phi_params.round(3))
    print(shifted.phi_params.round(3))    # a moves by 40, the rest stays

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(shifted.phi_params[0], loc.phi_params[0] + 40)
    assert np.allclose(shifted.phi_params[1:], loc.phi_params[1:], rtol=1e-5)

Using the factory
~~~~~~~~~~~~~~~~~

The example simulates a classic temperature test: twenty units at each of
85 °C, 105 °C and 125 °C, with an activation energy of 0.7 eV, and a test that
is stopped at 6,000 hours so that most of the coolest units are still running
(right censored):

.. jupyter-execute::

    from surpyval import AcceleratedLife, Weibull, life_models

    # Discrete stress levels — three temperatures in Kelvin
    stress = np.repeat([358., 378., 398.], 20)   # 85°C, 105°C, 125°C
    Ea, k = 0.7, 8.617e-5   # activation energy eV, Boltzmann constant eV/K
    rng = np.random.default_rng(42)
    true_life = 1.4e-6 * np.exp(Ea / (k * stress))   # Arrhenius, in hours
    T_al = true_life * rng.weibull(2.5, stress.size)
    test_end = 6000.0
    x_al = np.minimum(T_al, test_end)
    c_al = (T_al > test_end).astype(int)            # still running at the end
    print('censored at each stress:',
          [int(c_al[stress == s].sum()) for s in (358., 378., 398.)])

    # Weibull + Arrhenius (the Exponential life model): the most common ALT
    # model
    model_arr = AcceleratedLife(Weibull, life_models.Exponential).fit(
        x_al, Z=stress, c=c_al)
    model_arr

Notice that the Weibull shape parameter :math:`\beta` is estimated globally —
it is the same for all stress levels — while the scale parameter :math:`\alpha`
varies with stress via the Arrhenius relationship. This is the key assumption of
ALT: the failure mechanism does not change with stress, only the rate. The
report shows ``alpha`` as ``L(Z)``, not as a value: the life parameter
(``model_arr.life_parameter``) is replaced by the life model at each stress, so
it is not estimated. Its slot in ``params`` (named by ``model_arr.parameter_names``)
holds a placeholder 1 that carries no information: it is listed in
``model_arr.fixed``, is not counted as a parameter in the AIC, and ``param_cb``
refuses it. The Arrhenius parameter ``a`` is :math:`E_a / k_B`, so the fit
estimates the activation energy directly:

.. jupyter-execute::

    print('activation energy (eV)  : %.3f' % (model_arr.params[2] * k))
    print('95% CI on a, in eV      :', (model_arr.param_cb('a') * k).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert c_al[stress == 358.].sum() > 10          # most of the coolest
    assert 'alpha' in model_arr.fixed and model_arr.params[0] == 1
    assert model_arr.life_parameter == 'alpha'
    assert model_arr.parameter_names == ['alpha', 'beta', 'a', 'b']
    assert 'alpha: L(Z) of the' in repr(model_arr)
    assert np.isclose(model_arr.aic(), 2 * 3 + 2 * model_arr.neg_ll())
    assert round(model_arr.params[2] * k, 2) == 0.67
    _lo, _hi = model_arr.param_cb('a') * k
    assert _lo < 0.7 < _hi

``activation_energy()`` does the conversion, with Boltzmann's constant
exact in the SI (:math:`8.617333262 \times 10^{-5}` eV/K), and gives the
interval of ``param_cb('a')`` by any of its methods; the printed model
reports it too:

.. jupyter-execute::

    energy = model_arr.activation_energy()
    print('Ea = %.3f eV, 95%% interval %.3f to %.3f eV'
          % (energy['activation_energy'], energy['lower'], energy['upper']))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert energy['lower'] < 0.7 < energy['upper']
    assert 'Activation energy' in repr(model_arr)

.. jupyter-execute::

    # Power law — a common choice for voltage or load acceleration
    model_power = AcceleratedLife(Weibull, life_models.Power).fit(
        x_al, Z=stress, c=c_al
    )
    model_power

Over a narrow range of temperatures a steep power law mimics Arrhenius (hence
the extreme exponent), and the two fit the test data about equally well. They
part company as soon as they extrapolate — here by about 20% at a use
temperature only 30 °C below the coolest test — which is why the life model
should come from the physics rather than from the fit statistics alone:

.. jupyter-execute::

    use = 328.0                                  # 55°C use condition
    for name, m in [('Arrhenius', model_arr), ('Power', model_power)]:
        print(f'{name:10s} AIC = {m.aic():7.2f}'
              f'   characteristic life at 55°C = {m.phi([use])[0]:7.0f} h')
    print('true characteristic life at 55°C = %7.0f h'
          % (1.4e-6 * np.exp(Ea / (k * use))))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _true = 1.4e-6 * np.exp(Ea / (k * use))
    _arr, _pow = model_arr.phi([use])[0], model_power.phi([use])[0]
    assert abs(model_arr.aic() - model_power.aic()) < 1
    assert 0.15 < _arr / _pow - 1 < 0.25, (_arr, _pow)   # "about 20%"
    assert _pow < _arr < _true

Both models under-predict the true use life. The fitted activation energy,
0.67 eV against a true 0.70 eV, is well within its confidence interval, but an
error in the slope of the stress-life line is multiplied by the distance of the
extrapolation — a reminder to report the uncertainty of an extrapolated life
(for example ``model_arr.cb`` at the use stress), not just its point estimate.
The power law, whose form is wrong for this mechanism, is further off still.

To use the fitted model for extrapolation, pass the operating stress to any
of the survival functions:

.. jupyter-execute::

    # Predict life at the 55°C use condition, outside the tested range
    x_pred = np.linspace(0, 200000, 500)
    Z_use = np.array([[use]])   # operating condition

    band = model_arr.cb(x_pred, Z=Z_use, on='sf')        # 95% delta-method band
    plt.plot(x_pred, model_arr.sf(x_pred, Z=Z_use), label='Predicted at 55°C (328K)')
    plt.fill_between(x_pred, band[:, 0], band[:, 1], alpha=0.2, label='95% band')
    plt.plot(x_pred, Weibull.sf(x_pred, 1.4e-6 * np.exp(Ea / (k * use)), 2.5),
             'k--', label='true reliability')
    plt.xlabel('Time (hours)')
    plt.ylabel('Reliability')
    plt.legend()
    plt.title('Extrapolated life at operating conditions')
    plt.show()

The band is wide — sixty units tested for at most 6,000 hours say only so much
about lives of tens of thousands of hours — and it is the band, which here
contains the true curve, rather than the point estimate that should drive a
decision.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _true_sf = Weibull.sf(x_pred, 1.4e-6 * np.exp(Ea / (k * use)), 2.5)
    assert len(x_al) == 60 and x_al.max() <= 6000
    assert np.all((band[:, 0] <= _true_sf + 1e-9)
                  & (_true_sf <= band[:, 1] + 1e-9))

The mean life (MTTF) at the use stress has its bounds too, ``mean_cb``, by
the delta method on the log of the mean (or ``method="lr"``, ``"bootstrap"`` or
``"bca"``); the
true MTTF, about 70,800 hours, is inside them. ``common_shape_test()``
checks the assumption that the shape is the same at every stress: each
level is fitted with its own shape, and all of them with one, and the
likelihood ratio is :math:`\chi^2` with two degrees of freedom for three
levels; here it finds no evidence against a common shape (p about 0.18).
``plot_life_stress`` draws a life (the median by default, a B-life with
``p=``, or the mean with ``p=None``) against stress with its bounds, the
test stresses marked with their failures and censored units:

.. jupyter-execute::

    from scipy.special import gamma

    print('MTTF at 55°C : %.0f h' % model_arr.mean(use),
          model_arr.mean_cb(use).round(0))
    shape_test = model_arr.common_shape_test()
    print('common shape : statistic %.2f on %d df, p = %.2f'
          % (shape_test['statistic'], shape_test['df'],
             shape_test['p_value']))
    model_arr.plot_life_stress(p=0.1, stresses=[use])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _mttf = 1.4e-6 * np.exp(Ea / (k * use)) * gamma(1 + 1 / 2.5)
    assert round(_mttf, -2) == 70800, _mttf
    _lo, _hi = model_arr.mean_cb(use)
    assert _lo < _mttf < _hi
    assert shape_test['df'] == 2 and round(shape_test['p_value'], 2) == 0.18

The band is the Wald (delta-method) band, which assumes the reliability is
near linear in the parameters over their uncertainty, an assumption that
weakens as the use condition moves away from the test stresses. ``cb`` also
gives the likelihood-ratio bounds, which Meeker and Escobar use for
accelerated tests, with ``method="lr"``: the extreme of the reliability over
the parameters' likelihood region. Each is a search of the likelihood, about
a second a bound, so ask for the times you need:

.. jupyter-execute::

    x_use = np.array([20000., 50000., 100000.])
    print('likelihood ratio:\n', model_arr.cb(x_use, Z=Z_use, method='lr').round(3))
    print('Wald:\n', model_arr.cb(x_use, Z=Z_use).round(3))
    print('true:', Weibull.sf(x_use, 1.4e-6 * np.exp(Ea / (k * use)), 2.5).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lr = model_arr.cb(x_use, Z=Z_use, method='lr')
    _wald = model_arr.cb(x_use, Z=Z_use)
    _est = model_arr.sf(x_use, Z=Z_use)
    assert np.all((_lr[:, 0] <= _est) & (_est <= _lr[:, 1]))
    assert np.all(_lr[:, 1] >= _wald[:, 1])   # wider above, here

Here the two differ by a few hundredths, the likelihood-ratio band reaching
higher; ``param_cb(..., method='lr')`` gives the profile-likelihood
intervals on the life model's parameters in the same way. Both are
large-sample bounds, and the likelihood-ratio one is not more exact with few
failures. In a simulation of a two-stress test (#583:
``AcceleratedLife(Weibull, life_models.PowerExponential)``, three
temperatures by two voltages, twelve units a cell, the use condition 40 °C
below the coolest cell) the 90% bounds on the five-year reliability at use
covered 0.897 (Wald) and 0.893 (likelihood ratio) of 1,000 repetitions with
46 failures on average, and 0.877 and 0.866 of 900 with 11; Wald stays the
default.

``method="bootstrap"`` gives a third bound, the case (unit) bootstrap
(Efron, 1981; Davison and Hinkley, 1997, sections 3.5 and 7.2): the units
are drawn with replacement, each with its own stress, time or interval,
censoring, truncation window and weight, the model is refitted to each of
``n_boot`` resamples, and the bound is the percentile interval of the refits'
values. ``method="bca"`` is the BCa interval of the same refits (Efron's
bias-corrected and accelerated percentiles, the acceleration from the
jackknife on the same units). Nothing is simulated from the model, so left-
and interval-censored data are resampled as they are. Neither is chosen over
the other by its coverage; both are offered. They assume neither
that the reliability is near linear in the parameters nor that the
likelihood ratio is near its large-sample distribution, and cost ``n_boot``
refits, so ask for every time you need at once; the calls with the same
``n_boot`` and an integer ``random_state`` share one set of refits:

.. jupyter-execute::

    boot = model_arr.cb(x_use, Z=Z_use, method='bootstrap', n_boot=100,
                        random_state=1)
    print('bootstrap:\n', boot.round(3))
    print('95% CI on a, in eV:',
          (model_arr.param_cb('a', method='bootstrap', n_boot=100,
                              random_state=1) * k).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all((boot[:, 0] <= _est) & (_est <= boot[:, 1]))
    assert model_arr._bootstrap_refits[(100, 1)].params.shape[0] == 100

A hundred refits keep the example short; use a thousand or more for a bound
you will act on. The coverage of the case bootstrap's bounds is measured by
the calibration studies (``calibration/test_coverage_regression.py``): on
the two-stress test above (46 failures on average, 200 data sets, 200
refits each), the 90% percentile bound on the five-year reliability at use
covered 0.890 (10 December 2026, #1630). On the same design, 1000 data
sets (#617), the Wald bound covered 0.880 and the likelihood-ratio bound
0.875.

With 11 failures on average no bound holds. In 28% of the repetitions the
failures all fell at stresses that leave the activation energy or the
voltage exponent without a finite estimate. Such data are refused now; when
the study ran the fit warned, and the bootstrap bounds from it were
about that meaningless estimate. Over all the repetitions the
Wald bound covered 0.87 (it is near [0, 1] or ``nan`` for those fits) and
the likelihood-ratio bound 0.85; where the estimate exists, they covered
0.917 and 0.934. The remedy there is a design with more failures, not
another bound.

Two stresses at once
~~~~~~~~~~~~~~~~~~~~

The dual life models take a two-column ``Z``, one column per stress. A
common design tests every combination of two temperatures and two voltages;
``PowerExponential`` then combines an Arrhenius term in temperature with a
power law in voltage, :math:`c\, e^{a/Z_1} Z_2^{n}`:

.. jupyter-execute::

    from surpyval.life_models import PowerExponential

    rng = np.random.default_rng(0)
    temp = np.repeat([358., 378., 358., 378.], 25)       # kelvin
    volts = np.repeat([10., 10., 20., 20.], 25)
    true_life2 = 2e-4 * np.exp(Ea / (k * temp)) * volts ** -1.5
    x_2s = true_life2 * rng.weibull(2.5, 100)

    model_2s = AcceleratedLife(Weibull, PowerExponential).fit(
        x_2s, Z=np.column_stack([temp, volts]))
    for name, value in zip(model_2s.parameter_names, model_2s.params):
        if name != model_2s.life_parameter:   # alpha is given by the life model
            print(f'{name:5s} = {value:.4g}')
    energy_2s = model_2s.activation_energy()
    print('activation energy (eV): %.3f, 95%% interval %.3f to %.3f'
          % (energy_2s['activation_energy'], energy_2s['lower'],
             energy_2s['upper']))

``activation_energy()`` reads the temperature term, the first column of
``Z`` (in kelvin), and gives its interval as for the Arrhenius model; held
at one voltage, the fit gives the Arrhenius fit's activation energy and
interval.

The fit separates the two effects — an activation energy of 0.67 eV against
the true 0.7, and a voltage exponent ``n`` of -1.44 against the true -1.5 —
because the design varies each stress while the other is held fixed. Had voltage been raised only
together with temperature, the two columns would be collinear and no fit
could tell their effects apart. The fit then says so: where the terms the
log-life is linear in (:math:`1/Z` for an exponential term, :math:`\log Z`
for a power term) are collinear, or one is constant, the later stress's
parameter is aliased -- ``nan``, with one warning naming its column -- and
the others are those of the fit without it, as for a regression coefficient
the data cannot determine. Two equal stress columns of ``DualPower``, say,
give the ``Power`` fit, with ``n`` aliased.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _names = model_2s.parameter_names
    _p = dict(zip(_names, model_2s.params))
    assert round(_p['a'] * k, 2) == 0.67 and round(_p['n'], 2) == -1.44, _p
    assert energy_2s['lower'] < 0.7 < energy_2s['upper']

Creating a custom life model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If none of the built-in life models matches your failure physics, you can define
your own by subclassing ``LifeModel``. Its constructor takes a ``name``, a
``phi_param_map`` naming the parameters in order, and their ``phi_bounds``. The
two methods you must implement are:

- ``phi(Z, *params)`` — the stress relationship. Use ``autograd.numpy`` so that
  gradients are available for the optimiser.
- ``phi_init(life, Z)`` — a closed-form or least-squares initialiser for the
  model parameters. ``life`` is a vector of estimated life parameters at each
  unique stress level; ``Z`` is the corresponding stress values. Good
  initialisation is important for convergence.

.. jupyter-execute::

    from surpyval import AcceleratedLife
    from surpyval.life_models import LifeModel
    from surpyval import Weibull
    import autograd.numpy as anp

    class InverseSquareRoot(LifeModel):
        """Life proportional to 1/sqrt(Z) — a simple custom example."""
        def __init__(self):
            super().__init__(
                name="InverseSquareRoot",
                phi_param_map={"a": 0},
                phi_bounds=((0, None),),
            )

        def phi(self, Z, *params):
            a = params[0]
            return a / anp.sqrt(Z)

        def phi_init(self, life, Z):
            # life ~ a / sqrt(Z) => a ~ life * sqrt(Z)
            a_est = float(anp.mean(life * anp.sqrt(Z.flatten())))
            return [a_est]

    model_custom = AcceleratedLife(Weibull, InverseSquareRoot()).fit(
        x_al, Z=stress, c=c_al)
    model_custom

This life model is deliberately wrong for Arrhenius data — life cannot fall
steeply enough with temperature — and the fit shows it: to reconcile the
three stress levels it inflates the scatter within each (the Weibull shape
drops well below the true 2.5), and its AIC is far worse:

.. jupyter-execute::

    print('AIC, Arrhenius       : %.1f' % model_arr.aic())
    print('AIC, InverseSquareRoot: %.1f' % model_custom.aic())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model_custom.params[1] < 1.5
    assert model_custom.aic() - model_arr.aic() > 50


.. _tvc-parametric:

Time-varying covariates across families
---------------------------------------

The counting-process machinery shown for Cox is not unique to it. Wherever the
hazard at time :math:`t` depends only on :math:`t` and the covariate at
:math:`t`, the cumulative hazard is *additive over disjoint time intervals* and
a time-varying-covariate subject factorises exactly into one left-truncated
observation per constant-covariate interval — so the parametric proportional
hazards (``PH``), additive hazards (``AH``) and proportional odds (``PO``)
families fit start-stop data with the same ``fit_tvc`` / ``fit_tvc_timeline`` (and ``_from_df``) methods and
the same ``i`` / ``xl`` / ``xr`` / ``c`` convention as Cox. (Keyword arguments
such as ``fixed=`` and ``init=`` are passed through to the ordinary ``fit``.)
As for Cox, the ``_from_df`` methods take the covariates as ``Z_cols`` or as a
``formula=``, which codes categorical columns; the model keeps the formula's
encoding, so it predicts from a DataFrame with the same design.
Fitting the truncated likelihood takes a few seconds for these 2,000 subjects,
noticeably longer than Cox:

.. jupyter-execute::

    from surpyval import WeibullPH

    ph = WeibullPH.fit_tvc_from_df(
        df, i_col='id', xl_col='xl', xr_col='xr', c_col='c', Z_cols='stress',
    )
    ph.params

The data were simulated with an exponential baseline of rate 0.5 (a Weibull with
scale 2 and shape 1) and :math:`\beta = 1`, which the fit recovers.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(ph.params / [2, 1, 1] - 1) < 0.05), ph.params

**Accelerated failure time** also fits start-stop data through the same
``fit_tvc`` interface (and ``fit_tvc_timeline`` and the ``_from_df`` forms of
both). AFT rescales the *time axis* rather than the hazard, so a
subject's likelihood depends on its accumulated *accelerated age*
:math:`\psi = \sum e^{\beta'z}\,(b - a)` across intervals and cannot be
reshaped into independent left-truncated rows the way PH/AH/PO can; ``WeibullAFT``
fits it with a dedicated accumulated-age likelihood instead, but the call is
identical (it accepts ``fixed=`` but not ``init=``):

.. jupyter-execute::

    from surpyval import WeibullAFT

    aft = WeibullAFT.fit_tvc_from_df(
        df, i_col='id', xl_col='xl', xr_col='xr', c_col='c', Z_cols='stress',
    )
    aft.params

The true baseline is a Weibull of shape 1, for which accelerated failure time
and proportional hazards are the same model with
:math:`\beta_{PH} = \text{shape} \times \beta_{AFT}`, so the AFT coefficient
is about 1 as well.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(aft.params[2] - 1) < 0.05, aft.params

Because the accelerated age is integrated from time zero, the AFT fit needs each
subject's whole covariate history: every subject's first interval must start
at or before 0 (at ``-inf`` for one followed since then, on a baseline defined
below 0) and its intervals must be contiguous. Delayed entry or a gap would mean
ageing at an unknown rate over the unobserved stretch, so instead of guessing,
the fit refuses and points to Cox, which handles both exactly:

.. jupyter-execute::

    late_entry = df.copy()
    late_entry.loc[late_entry.index[0], 'xl'] = 0.1   # subject 0 enters at 0.1
    try:
        WeibullAFT.fit_tvc_from_df(late_entry, i_col='id', xl_col='xl',
                                   xr_col='xr', c_col='c', Z_cols='stress')
    except ValueError as err:
        print(err)

**Proportional odds** fits start-stop data exactly as PH and AH do: its hazard
:math:`h_0(t) / (F_0(t) + \phi S_0(t))`, with :math:`\phi = e^{\beta' z}`,
also depends only on the time and the current covariate, so a subject's path
likelihood is the product of its per-interval, delayed-entry PO likelihoods.
Here units follow a ``WeibullPO`` model (scale 10, shape 2, and
:math:`\beta = 1` on the survival odds) whose covariate switches from 0 to 1 at
a random time. Each failure time is drawn by inverting the path survival: the
unexposed curve up to the switch, then the exposed hazard from the survival
already reached.

.. jupyter-execute::

    from surpyval import WeibullPO

    rng = np.random.default_rng(1)
    n_po = 2000
    switch = rng.uniform(2, 12, n_po)
    u = rng.uniform(size=n_po)

    def po_sf(t, z):
        s0 = np.exp(-(t / 10) ** 2)
        return np.exp(z) * s0 / (1 - s0 + np.exp(z) * s0)

    def po_time(s, z):
        # invert po_sf: the baseline survival at which S(t | z) = s
        s0 = s / (s + np.exp(z) * (1 - s))
        return 10 * np.sqrt(-np.log(s0))

    T = po_time(u, 0.0)   # the failure time if never exposed ...
    late = T > switch     # ... unless the unit outlives its switch
    sw = switch[late]
    T[late] = po_time(u[late] * po_sf(sw, 1.0) / po_sf(sw, 0.0), 1.0)

    po_df = pd.DataFrame({
        'id': np.r_[np.arange(n_po), np.flatnonzero(late)],
        'xl': np.r_[np.zeros(n_po), switch[late]],
        'xr': np.r_[np.where(late, switch, T), T[late]],
        'c': np.r_[late.astype(int), np.zeros(late.sum(), dtype=int)],
        'z': np.r_[np.zeros(n_po), np.ones(late.sum())],
    })
    po_tvc = WeibullPO.fit_tvc_from_df(
        po_df, i_col='id', xl_col='xl', xr_col='xr', c_col='c', Z_cols='z',
    )
    po_tvc.params

The fit recovers the scale, shape and coefficient. Its log-likelihood is
exactly the sum, over units, of ``log sf_tvc`` at the exit time along the unit's
own path plus ``log hf`` at each failure, so the fitted model and the
path evaluation below are the same model.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(po_tvc.params / [10, 2, 1] - 1) < 0.05), po_tvc.params

**Evaluating a covariate path.** Every family that has a closed form along a
step path — Cox, parametric ``PH``, ``AH`` and ``PO``, and accelerated failure
time (``AFT``) — exposes the same ``sf_tvc(x, Z, xl=None, given=None)`` (plus
the matching ``Hf_tvc``). Pass either ``(xl, Z)`` arrays or a
:class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`, and
``given=`` for conditional survival :math:`S(x \mid \text{survived to } g)`.
A path must cover every time the answer depends on, and one that starts later
is refused: from 0 on a baseline that starts at 0, from :math:`-\infty` for PH
and PO on one defined below 0 (``Normal``, ``Gumbel``, ``Logistic``), and,
given an age, from that age for PH, PO, AH and Cox (see `How far back the
covariates must go`_). A ``CovariatePath`` is integrated below 0 as
far as needed, to :math:`-\infty` for PH and PO, where the baseline's hazard
dies away; a formula (``CovariatePath.from_callable``) has a value at every
time, while a path through points starts at its first point. Any time is a
valid query, 0 and below included.
Proportional hazards, additive hazards and proportional odds accumulate a
cumulative hazard over the segments: in each of them the hazard at time
:math:`t` depends only on :math:`t` and the covariate at :math:`t`, so
:math:`H(x) = \sum [H(b \mid z) - H(a \mid z)]` over the segments
:math:`(a, b]`. For proportional odds, with :math:`\phi = e^{\beta' z}`, the
constant-covariate cumulative hazard is
:math:`H(t \mid z) = H_0(t) - \ln\phi + \ln(F_0(t) + \phi S_0(t))`. AFT
instead accumulates an *accelerated age*
:math:`\psi(x) = \sum e^{\beta'z}\,(b - a)` and evaluates the baseline once at
:math:`\psi`. A single constant segment gives ``sf(x, Z)`` in every family,
including baselines defined below zero (``Normal``, ``Gumbel``, ``Logistic``).
In ``fit_tvc`` a subject's first interval enters at its ``xl``, as any other
does: on such a baseline, a first ``xl`` of 0 means the subject entered at 0
(the fit conditions on its surviving to 0), and ``-inf`` that it is followed
since then, its first covariate row holding since then. Split into intervals
from ``-inf``, a constant covariate reproduces the ordinary ``fit``.
An accelerated life model whose life parameter scales time (Weibull,
Exponential, Gamma, LogNormal) accumulates an age like AFT, at the rate
:math:`1 / L(V)` (see :ref:`tvc-bounds-mean`); one whose life parameter is a
location (Normal, Gumbel, Logistic) raises a ``ValueError``.

.. _tvc-coverage:

How far back the covariates must go
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``sf_tvc(x, Z)`` is the chance of surviving to ``x`` while the covariate
follows ``Z``. To work it out, a model adds up the risk over time, from where
its time starts to ``x``, and in every stretch it needs to know what the
covariate was. So the covariates must cover every time the answer depends on.
One that starts later is refused rather than guessed: nothing says what the
covariate was before it starts (before 0.25 its first value was taken to hold
back to the start, which gave a number with no warning). How far back that is
depends on the baseline and on the family, and this section goes through each
case. The examples use one data set, fitted by several families.

.. jupyter-execute::

    import warnings
    from surpyval import (CoxPH, NormalAFT, NormalAH, NormalPH, StepSchedule,
                          WeibullAFT, WeibullPH)

    rng = np.random.default_rng(1)
    cov_Z = rng.binomial(1, 0.5, (300, 1)).astype(float)
    cov_x = rng.normal(3, 2, 300) - 0.8 * cov_Z[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cov_wph = WeibullPH.fit(np.abs(cov_x) + 0.1, cov_Z)
        cov_waft = WeibullAFT.fit(np.abs(cov_x) + 0.1, cov_Z)
        cov_nph = NormalPH.fit(cov_x, cov_Z)
        cov_naft = NormalAFT.fit(cov_x, cov_Z)

**A baseline that starts at 0.** A Weibull's time starts at 0, so survival to
10 needs the covariate from 0 to 10. A schedule that starts at 3 leaves 0 to 3
unknown, and is refused:

.. jupyter-execute::

    print(cov_wph.sf_tvc(10, StepSchedule.from_changepoints([0, 5], [[0], [1]])))
    try:
        cov_wph.sf_tvc(10, StepSchedule.from_changepoints([3, 5], [[0], [1]]))
    except ValueError as err:
        print(str(err).split(': ')[0])

**A baseline defined below 0, proportional hazards and odds.** A Normal,
Gumbel or Logistic distribution has no starting point: its time runs from
:math:`-\infty`, and some units have failed by 0. Risk is added up from there,
so survival at any time depends on the covariate back to :math:`-\infty`. Two
schedules that agree from 0 on, and differ only before it, give different
answers:

.. jupyter-execute::

    for before in (0, 1):
        sched = StepSchedule.from_changepoints([-np.inf, 0, 2],
                                               [[before], [0], [1]])
        print(before, cov_nph.sf_tvc(4, sched))

So a schedule from 0 is refused, and one starts from :math:`-\infty` by
giving ``-np.inf`` as its first change-point: the first value then holds for
all time before the next one. ``StepSchedule.constant`` starts there, and
gives the ordinary ``sf``:

.. jupyter-execute::

    try:
        cov_nph.sf_tvc(4, StepSchedule.from_changepoints([0, 2], [[0], [1]]))
    except ValueError as err:
        print(str(err).split(': ')[0])
    print(cov_nph.sf_tvc(4, StepSchedule.from_changepoints([-np.inf, 2],
                                                           [[0], [1]])))
    print(cov_nph.sf_tvc(4, StepSchedule.constant([1])), cov_nph.sf(4, [1]))

**Accelerated failure time: a clock started at 0.** In an AFT model the
covariate sets how fast a unit ages, :math:`S(x \mid Z) = S_0(\phi(Z)\, x)`:
the baseline is read at the unit's age, and its age is time times speed.
Every unit's age is 0 at time 0, whatever its covariate, so ``sf`` at 0 is the
same for every covariate value (under PH it is not):

.. jupyter-execute::

    for t in (-1, 0, 4):
        print(t, cov_naft.sf(t, [0]), cov_naft.sf(t, [1]),
              '  PH:', cov_nph.sf(t, [0]), cov_nph.sf(t, [1]))

With a changing covariate the age at :math:`x` is
:math:`\psi(x) = \int_0^x \phi(Z(u))\,du`, the distance the clock has run
since 0.

- *A time after 0* depends on the covariate from 0 to it. Nothing before 0
  matters: the baseline at the age reached already covers the chance of
  failing before it. So a schedule from 0 is enough, on any baseline.
- *A time before 0*, such as :math:`-1`, is measured backwards from the 0
  mark: the clock runs back from 0 to :math:`-1` at the speed the covariate
  sets, so the age at :math:`-1` is :math:`-\int_{-1}^{0} \phi(Z(u))\,du`. It
  depends on the covariate from :math:`-1` to 0, and nothing earlier.

.. jupyter-execute::

    from_0 = StepSchedule.from_changepoints([0, 2], [[0], [1]])
    print(cov_naft.sf_tvc(4, from_0))
    for before in (0, 1):
        sched = StepSchedule.from_changepoints([-np.inf, -1, 2],
                                               [[before], [0], [1]])
        print(before, cov_naft.sf_tvc([-1, 4], sched))
    try:
        cov_naft.sf_tvc(-1, from_0)
    except ValueError as err:
        print(str(err).split(': ')[0])

The covariate before :math:`-1` changes nothing, and the schedule from 0 is
refused only for the time before 0. One consequence follows from the
arithmetic: before 0 a unit that ages faster runs its clock back further, to
an age where fewer have failed, so it shows the *higher* survival at
:math:`-1` (above, ``sf(-1)`` is larger for ``z = 1``) though it fails sooner
after 0. Additive hazards is anchored at 0 in the same way (the covariate's
added hazard is counted from 0), and needs the covariate over the same
stretch.

**Where 0 is.** Because AFT rescales time about 0, on a Normal, Gumbel or
Logistic baseline the fit depends on where 0 is, as a Weibull's does; PH and
PO do not. Fitting the same data with 0 moved by 30 (decibels referred to a
watt, dBW, and to a milliwatt, dBm, say) only moves PH's :math:`\mu` by 30,
but gives a different AFT fit:

.. jupyter-execute::

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name, family in [('NormalPH', NormalPH), ('NormalAFT', NormalAFT)]:
            a, b = family.fit(cov_x, cov_Z), family.fit(cov_x + 30, cov_Z)
            print(name, a.sf(4, [1]), b.sf(34, [1]))

So put 0 at a real origin, such as the start of service, for AFT or additive
hazards on these baselines. For a quantity whose 0 is only a reference point
(decibels, a temperature in °C, a log-scale measurement) use PH or PO, or a
model in which the covariate shifts the distribution's location,
``AcceleratedLife(Normal, life_models.Linear)`` (``GeneralLinear`` for
several covariates), which is an accelerated life model and not an AFT (see `Accelerated Failure Time (AFT)`_).

**Survival given an age.** ``sf_tvc(x, Z, given=g)`` is
:math:`S(x \mid g) = S(x) / S(g)`. The covariate before :math:`g` changes the
chance of reaching :math:`g`, but under proportional hazards and odds,
additive hazards and Cox it divides out: the hazard at each moment depends
only on the covariate then, so :math:`S(x \mid g) =
\exp\{-\int_g^x h(u \mid Z(u))\,du\}`, which needs the covariate from
:math:`g` on only. Under AFT it does not divide out: the age reached by
:math:`g` depends on how fast the clock ran before it. Two schedules that
differ only before 1:

.. jupyter-execute::

    from surpyval import CovariatePath, ItemLifetime

    for name, model in [('WeibullPH', cov_wph), ('NormalPH', cov_nph),
                        ('WeibullAFT', cov_waft), ('NormalAFT', cov_naft)]:
        lo = 0 if name.startswith('Weibull') else -np.inf
        print(name, [float(model.sf_tvc(4, StepSchedule.from_changepoints(
            [lo, 1, 2], [[before], [0], [1]]), given=1))
            for before in (0, 1)])

So under PH, PO, AH and Cox, given an age, the covariates need only start by
then, whatever the baseline, and one that starts after it is refused; under
AFT they are needed from 0 as before. This is the prediction counterpart of a
fit: ``fit_tvc``, and a record with ``left_truncation``, take a unit that
entered late with no covariates before its entry, and such a unit can be
asked about given its entry:

.. jupyter-execute::

    late = StepSchedule.from_changepoints([1, 2], [[0], [1]])
    print(cov_nph.sf_tvc(4, late, given=1))
    try:
        cov_nph.sf_tvc(4, late, given=0.5)
    except ValueError as err:
        print(str(err).split(': ')[0])
    unit = ItemLifetime('a', observed=10, left_truncation=6,
                        time_varying_covariates={5: [0.0], 8: [1.0]})
    print(cov_wph.sf_tvc([7, 9], unit, given=6))

**In short**, the covariates must start at or before:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Family
     - Baseline starting at 0
     - Baseline defined below 0
   * - PH, PO
     - 0
     - :math:`-\infty`
   * - AFT
     - 0
     - 0, or the earliest time asked about if before 0
   * - Accelerated life
     - 0
     - not available (the life parameter is a location)
   * - AH
     - 0
     - 0, or the earliest time asked about if before 0
   * - Cox
     - 0
     - before every baseline jump counted
   * - PH, PO, AH, Cox, given an age :math:`g`
     - :math:`g`
     - :math:`g`
   * - AFT and accelerated life, given an age :math:`g`
     - 0
     - 0, or :math:`g` if before 0 (AFT)

A ``CovariatePath`` follows the same rules: a formula
(``CovariatePath.from_callable``) has a value at every time, so it covers
any stretch, and a path through points starts at its first point.

Describing the covariate path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` is a
piecewise-constant covariate path. The covariate
*must* be a step function — that is precisely what keeps each family's
cumulative form exact — so a schedule can be built structurally (a constant,
change-points, explicit intervals, or a repeating duty cycle) or from a
step-valued expression in ``t``. Every schedule's covariate rows have one
column per covariate, so a multivariate path is just a wider ``Z``:

.. jupyter-execute::

    # structural
    StepSchedule.constant([1.0])                                    # never changes
    StepSchedule.from_changepoints([0.0, 500.0], [[0.0], [1.0]])   # a switch
    StepSchedule.from_intervals([0, 1, 2], [1, 2, 3], [[0.], [1.], [0.]])
    StepSchedule.cyclic([0, 8], [[1.0], [0.0]], period=24)         # 8-on/16-off

    # expression in t, materialised to a horizon
    duty = StepSchedule.from_expression("1.0 if t % 24 < 8 else 0.0",
                                        horizon=96)
    trend = StepSchedule.from_expression("0.3 * 2 ** floor(t / 1000)",
                                         horizon=5000)
    trend

An expression is proved piecewise-constant *statically*, from its syntax tree,
before it is ever evaluated: ``t`` may reach the value only through a quantizer
(``floor``, ``ceil``, ``round``, ``trunc``, ``//``) or a comparison. A genuinely continuous covariate
(``0.3 + 1e-4 * t``, ``sin(t)``) is rejected with ``StepValuedError`` rather
than silently returning a wrong answer — a covariate that varies continuously
would break the exactness of the segment sum; describe one with a
``CovariatePath`` instead (see :ref:`tvc-continuous`). (surpyval owns only this
step-valued guarantee; sandboxing an *untrusted* expression string is the
calling application's responsibility.) The expression is sampled on a grid of
spacing ``resolution`` (default 1) up to ``horizon``, so the resolution must be
no coarser than the narrowest step; beyond the horizon the last value is held.
For several covariates pass a list of expressions, one per covariate
(``StepSchedule.from_expression(["...", "..."], horizon=...)``), and ``t0``
starts the path somewhere other than 0 (a model still evaluates it from 0, as
above). The expressions may use ``t``, numbers, arithmetic, comparisons,
``and`` / ``or`` / ``not``, ``a if cond else b``, the constants ``pi``, ``e``,
``tau`` and ``inf``, and the functions ``floor``, ``ceil``, ``round``,
``trunc``, ``abs``, ``min`` and ``max``, with their keyword arguments
(``round(t / 10, ndigits=1)``); each means what it does in Python (``and`` and
``or`` return an operand, so ``(t > 50) and 2.0 or 1.0`` is 2 after
``t = 50``). Anything else is refused, and so is a keyword a function cannot
take.

.. jupyter-execute::

    try:
        StepSchedule.from_expression("0.3 + 1e-4 * t", horizon=100)
    except surv.StepValuedError as err:
        print(err)

Evaluating the fitted parametric model along a path is then identical to the
Cox case:

.. jupyter-execute::

    t = np.linspace(0.1, 3.0, 100)
    never = ph.sf_tvc(t, StepSchedule.constant([0.0]))
    late = ph.sf_tvc(t, StepSchedule.from_changepoints([0.0, 1.0],
                                                       [[0.0], [1.0]]))
    plt.plot(t, never, label='never stressed')
    plt.plot(t, late, label='stressed after t=1')
    plt.legend()
    plt.xlabel('Time')
    plt.ylabel('S(t)')
    plt.show()

The array form gives the segment start times as ``xl`` and one covariate row per
segment, and ``given=`` conditions on survival to an age along the same path:
:math:`S(x) / S(g)` after ``given``, and 1 at and before it (survival to
those times is certain). (A univariate model's ``cs(x, given)`` takes the
further time ``x`` instead: it is :math:`S(given + x)/S(given)`.)

.. jupyter-execute::

    at = np.array([0.5, 1.5, 2.5, 3.5])
    pulse = dict(Z=[[0.0], [1.0], [0.0]], xl=[0.0, 1.0, 2.0])   # on for 1 < t < 2
    print('S(t)             :', ph.sf_tvc(at, **pulse).round(3))
    print('S(t | T > 1)     :', ph.sf_tvc(at, **pulse, given=1.0).round(3))
    print('same as a ratio  :', (ph.sf_tvc(at[1:], **pulse)
                                 / ph.sf_tvc([1.0], **pulse)).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(ph.sf_tvc(at[1:], **pulse, given=1.0),
                       ph.sf_tvc(at[1:], **pulse) / ph.sf_tvc([1.0], **pulse))
    assert ph.sf_tvc(at, **pulse, given=1.0)[0] == 1.0


.. _tvc-continuous:

Continuously varying covariates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Many stress profiles are not steps. A ramp-stress test raises the load
steadily, a thermal cycle rises and falls every day, and a measured load is
sampled densely. Describe such a path with a
:class:`~surpyval.univariate.regression.tvc_path.CovariatePath` and pass it to
the same ``sf_tvc`` / ``Hf_tvc``:

- ``CovariatePath.from_points(times, values, period=None)`` draws straight
  lines between ``(time, value)`` points. A time given twice is a jump.
- ``CovariatePath.from_callable(func, p=1, breakpoints=None, period=None)``
  wraps a vectorised function of time. List its kinks and jumps in
  ``breakpoints`` so the integration lines up with them: a function needs
  them for an exact answer.

With ``period`` either one repeats. The type of ``Z`` picks the method: a
``StepSchedule`` is still summed exactly, and along a ``CovariatePath`` the
model's hazard is integrated,
:math:`H(t) = \int_0^t h\bigl(u \mid Z(u)\bigr)\, du`, by adaptive
Gauss-Kronrod quadrature to a relative error of about :math:`10^{-10}` on
:math:`H`. If that target is missed (a path that oscillates without limit,
say), one ``RuntimeWarning`` says at how many of the query times. The jumps
and kinks of a function that are not in ``breakpoints`` are looked for: a
jump is reached to about :math:`10^{-10}` and a kink to a few
:math:`10^{-9}`. A brief change, one that comes and goes between a few of the
times the quadrature samples (an hour's pulse in a year of steady load), can be
missed whole. A ``RuntimeWarning`` says so where the change is longer than
about 1/2,500 of the time asked (of the period, for one that repeats); a
briefer one can be missed with no warning, so list every one you know. A path
that would need more than a million quadrature panels, such as a fast cycle
over a long horizon, raises a ``ValueError``. Cox needs no quadrature: its
baseline hazard is a step function, so only the covariate just before each
baseline jump counts, and the result is exact.

Here the fitted ``ph`` model is evaluated along a ramp-stress profile: the
stress rises from 0 to 1 over the first time unit and then steps down to
0.5 and holds there.

.. jupyter-execute::

    from surpyval import CovariatePath

    ramp = CovariatePath.from_points([0.0, 1.0, 1.0], [0.0, 1.0, 0.5])
    t = np.array([0.5, 1.0, 2.0, 3.0])
    print('ramp, then hold at 0.5:', ph.sf_tvc(t, ramp).round(4))
    print('never stressed       :', ph.sf(t, [0.0]).round(4))
    print('stressed at 1 always :', ph.sf(t, [1.0]).round(4))

Before the step the survival is that of a stress that has been climbing:
between the two constant curves, and closer to the unstressed one early on.
Approximating the ramp by a ``StepSchedule`` works too, but only in the
limit. With each step at the ramp's midpoint value the error falls as the
square of the step width, while the path gives the limit directly:

.. jupyter-execute::

    def midpoint_steps(n_steps):
        e = np.linspace(0.0, 1.0, n_steps + 1)
        mid = ramp(0.5 * (e[:-1] + e[1:])).ravel()
        return StepSchedule.from_changepoints(np.r_[e[:-1], 1.0],
                                              np.r_[mid, 0.5])

    for n_steps in (10, 100, 1000):
        err = np.max(np.abs(ph.sf_tvc(t, midpoint_steps(n_steps))
                            - ph.sf_tvc(t, ramp)))
        print(f'{n_steps:5d} steps: largest error in S(t) {err:.1e}')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _S = ph.sf_tvc(t, ramp)
    _S0, _S1 = ph.sf(t, [0.0]), ph.sf(t, [1.0])
    assert np.all(_S1 < _S) and np.all(_S < _S0)
    assert _S0[0] - _S[0] < _S[0] - _S1[0]
    _err = [np.max(np.abs(ph.sf_tvc(t, midpoint_steps(n)) - _S))
            for n in (10, 100, 1000)]
    assert _err[0] > 50 * _err[1] > 2500 * _err[2], _err
    assert _err[2] < 1e-6, _err

``given=`` conditions on survival to an age along the same path, here the
end of the ramp. The hazard is integrated from ``given`` on, so nothing is
subtracted:

.. jupyter-execute::

    print('S(t | survived the ramp):', ph.sf_tvc(t[1:], ramp, given=1.0).round(4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(ph.sf_tvc(t[1:], ramp, given=1.0),
                       ph.sf_tvc(t[1:], ramp) / ph.sf_tvc(1.0, ramp),
                       rtol=1e-12)

A callable describes a smooth cycle. Over one time unit the stress rises
from 0 to 1 and falls back, and ``period=1`` repeats it. The survival is
lower than at a constant stress of 0.5, the cycle's average. This is
because the hazard multiplier :math:`e^{\beta z}` is convex, so the hours at
high stress cost more than the hours at low stress save:

.. jupyter-execute::

    cycle = CovariatePath.from_callable(
        lambda u: 0.5 - 0.5 * np.cos(2 * np.pi * u), period=1.0)
    print('daily cycle       :', ph.sf_tvc(t, cycle).round(4))
    print('constant 0.5      :', ph.sf(t, [0.5]).round(4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(ph.sf_tvc(t, cycle) < ph.sf(t, [0.5]))

**What the path means depends on the family**, just as for steps.
Proportional hazards, additive hazards and proportional odds take the
hazard at time :math:`t` to be that of the covariate at :math:`t`. For
proportional odds this is
:math:`h_0(t) / (F_0(t) + \phi(Z(t))\, S_0(t))`, the limit of the step sum
and the model ``fit_tvc`` fits. Accelerated failure time follows Nelson's
cumulative-exposure model: the path accumulates an accelerated age
:math:`\psi(t) = \int_0^t e^{\beta' Z(u)}\, du`, and
:math:`S(t) = S_0(\psi(t))`. A model fitted on fixed covariates and
evaluated along a path assumes its family's time-varying form is right, and
for the same ramp the two forms give different answers unless the baseline
is exponential. An accelerated life model follows cumulative exposure as
AFT does, when its life parameter scales time (below).

.. note::

   **A** ``CovariatePath`` **is a known, external path.** It is a path you
   supply: a planned load, a test profile, ambient conditions. For the
   survival along it to be a probability, and for a fit on it to mean
   what it says (`Fitting on a continuous path`_), the path must not
   depend on the unit's own failure process (an *external* covariate). A
   measured covariate is known only at its sample times, so fit it in
   start-stop form with ``fit_tvc``, as above. A covariate driven by the
   unit itself, such as a vibration or wear signal read from it, or a
   patient's biomarker, is not a path to fit on: its readings are noisy
   and stop when the unit fails, which pulls its effect towards zero. It
   needs a joint model of the readings and the lifetime
   (:doc:`Joint Models`).

.. _tvc-fit-continuous:

Fitting on a continuous path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a ramp-stress test the stress is raised steadily until each unit fails,
so no unit ever sat at one stress level: there is no single covariate value
to regress its life on. The same is true of units run through a thermal
cycle, of equipment on a planned mission profile, and of patients whose
dose is raised on a fixed schedule over the first weeks of treatment. What
each unit has is a *path*, and the question is the usual one: how much
does the hazard rise per unit of the covariate?

Give each item its path, as the ``time_varying_covariates`` of its
:class:`~surpyval.ItemLifetime`, and fit as usual. A model is fitted to
steps, so the fit cuts each path into steps for you, and makes sure the
answer does not depend on how:

1. each stretch of a path between two of its breakpoints is cut into 8
   steps of equal width, each holding the path's value at its midpoint
   (a stretch where the path is flat stays one step, so a path made of
   steps is fitted exactly as ``fit_tvc`` fits it);
2. the model is fitted to those steps by its ``fit_tvc``;
3. the steps are halved and the model fitted again, until no estimate
   moves by more than 1% of its standard error.

The fitted model says what that took in ``path_steps``: the steps in each
stretch at the end, the rows fitted, the largest move of an estimate at
the last halving (in standard errors), and whether the tolerance was met.
The error of the cumulative hazard along midpoint steps falls with the
square of their width, so each halving cuts it by about four, and what is
left after the last one is about a third of that last move. A fit that
still moves after eight halvings, or would need more than two million
rows, returns its last fit with one warning that says so.

Three groups of capacitors on a voltage ramp, the overstress rising by
0.02, 0.05 and 0.1 units an hour, tested for 60 hours. The hazard is
constant at a fixed stress and multiplied by :math:`e^{1.2}` for each unit
of overstress:

.. jupyter-execute::

    from surpyval import ExponentialPH, SurpyvalData

    ramp_rng = np.random.default_rng(11)
    capacitors, rates, ages, failed = [], [], [], []
    for k in range(300):
        rate = [0.02, 0.05, 0.1][k % 3]          # overstress per hour
        # H(t) = 0.02 (exp(1.2 rate t) - 1) / (1.2 rate), inverted exactly
        life = np.log1p(1.2 * rate * ramp_rng.exponential() / 0.02) / (1.2 * rate)
        outcome = "observed" if life <= 60 else "right_censored"
        rates.append(rate)
        ages.append(min(life, 60.0))
        failed.append(life <= 60)
        capacitors.append(
            ItemLifetime(
                k,
                **{outcome: min(life, 60.0)},
                time_varying_covariates=CovariatePath.from_points(
                    [0.0, 60.0], [0.0, 60.0 * rate]
                ),
            )
        )
    on_ramps = ExponentialPH.fit(SurpyvalData.from_items(capacitors))
    print(on_ramps.params.round(4))
    print(on_ramps.path_steps)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert on_ramps.path_steps["converged"]
    assert on_ramps.path_steps["change"] <= 0.01
    _se = on_ramps.standard_errors()
    assert abs(on_ramps.params[0] - 0.02) < 3 * _se[0]
    assert abs(on_ramps.params[1] - 1.2) < 3 * _se[1]

The fit recovers the rate of 0.02 an hour and the coefficient of 1.2 it was
simulated with. For this model the answer can be checked by hand: along a
ramp :math:`z(t) = r t` the cumulative hazard of an exponential baseline
has the closed form

.. math::

    H(t) = \lambda \int_0^t e^{\beta r u}\, du
         = \lambda\, \frac{e^{\beta r t} - 1}{\beta r},

and maximising the likelihood written with it gives the same estimates:

.. jupyter-execute::

    from scipy.optimize import minimize

    rate, life, failed = np.array(rates), np.array(ages), np.array(failed)


    def closed_form_neg_ll(v):
        lam, beta = np.exp(v[0]), v[1]
        H = lam * np.expm1(beta * rate * life) / (beta * rate)
        # each failure adds the log of its hazard, lam exp(beta r t)
        log_h = np.log(lam) + beta * rate[failed] * life[failed]
        return np.sum(H) - np.sum(log_h)


    by_hand = minimize(closed_form_neg_ll, [np.log(0.05), 0.5], method="BFGS")
    print(np.exp(by_hand.x[0]).round(4), by_hand.x[1].round(4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _exact = np.array([np.exp(by_hand.x[0]), by_hand.x[1]])
    assert np.all(np.abs(on_ramps.params - _exact) < 0.01 * _se)

The steps are yours to choose where you want them: ``path.to_steps(t_max,
steps)`` is the step schedule the fit uses (a
:class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`), and an
item given that schedule instead of the path is fitted on exactly those
steps, with no refinement.

Every regression that fits time-varying covariates from item records fits
paths the same way: proportional hazards, proportional odds and additive
hazards (the hazard at each moment is that of the covariate then), Cox,
and accelerated failure time, where the path accumulates an accelerated
age (the cumulative-exposure model of a step-stress or ramp-stress test).
The same conditions apply as for steps: observed and right censored
lifetimes only, and for accelerated failure time a path from age 0. On a
baseline defined below 0 (``Normal``, ``Gumbel``, ``Logistic``) an item
needs its ``left_truncation``, the age it came under observation, as a
path is cut into steps over a finite stretch only.


.. _tvc-bounds-mean:

Bounds, mean life and accelerated life along a path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``cb_tvc(x, Z, xl=None, given=None, on='sf', alpha_ci=0.05,
bound='two-sided', method='wald')`` puts confidence bounds on ``sf``,
``ff`` or ``Hf`` along a step schedule or a ``CovariatePath``. They are the
bounds of ``cb`` carried along the path: by default a Wald bound on the
baseline family's probability-plot scale (as for ``cb``), with its standard
error propagated from the fitted covariance by the delta method, so a
constant path gives ``cb``. Along a
``CovariatePath`` the quadrature mesh is adapted once, at the fitted
parameters, and then held fixed while the parameters are perturbed. The
function the delta method differentiates is then smooth in the parameters,
and the cost is :math:`2k + 1` passes along the path for :math:`k`
parameters. ``method='lr'`` gives the likelihood-ratio bound of ``cb``
instead (see `Confidence Bounds`_): the extreme of the function along the
path over the likelihood region of the parameters, about a second a time.

.. jupyter-execute::

    t2 = np.array([0.5, 1.0, 2.0])
    print('S(t) along the ramp:', ph.sf_tvc(t2, ramp).round(4))
    print('95% bounds:')
    print(ph.cb_tvc(t2, ramp).round(4))
    print('likelihood ratio:')
    print(ph.cb_tvc(t2, ramp, method='lr').round(4))
    print('given the ramp survived:', ph.cb_tvc([2.0], ramp, given=1.0).round(4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b, _s = ph.cb_tvc(t2, ramp), ph.sf_tvc(t2, ramp)
    assert np.all((_b[:, 0] < _s) & (_s < _b[:, 1]))
    assert np.allclose(ph.cb_tvc(t2, CovariatePath.from_points([0], [0.5])),
                       ph.cb(t2, [0.5]), rtol=1e-8)
    _lr = ph.cb_tvc(t2, ramp, method='lr')
    assert np.all((_lr[:, 0] < _s) & (_s < _lr[:, 1]))

In a simulation of 1,000 fits each of a ``WeibullPH`` and a ``WeibullAFT``
model (100 units, censored at a fixed time), the 95% bounds covered the true
survival in 94.6% to 96.2% of the fits. That held along a ramp, along a step
schedule, and conditional on survival to an age partway along the ramp.

``mean_tvc(Z, xl=None, given=None)`` is the mean life along a path, and,
with ``given``, the mean *residual* life of a unit that has survived to that
age along it. The integral to infinity is adaptive Gauss-Kronrod over panels
that grow geometrically, and its nodes are simply more query times of
``sf_tvc``. Each round of refinement is then one pass along the path, not an
integral for every node, and a mean takes a few milliseconds. A step schedule
is integrated as the matching piecewise-constant path.

.. jupyter-execute::

    print('mean life, along the ramp      :', round(ph.mean_tvc(ramp), 4))
    print('mean life, never stressed      :',
          round(ph.mean_tvc(StepSchedule.constant([0.0])), 4))
    print('mean remaining life, given 1.0 :', round(ph.mean_tvc(ramp, given=1.0), 4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    from scipy.integrate import quad as _quad
    _ref = sum(_quad(lambda u: ph.sf_tvc(u, ramp), a, b, epsrel=1e-12,
                     epsabs=0, limit=200)[0] for a, b in ((0, 1), (1, np.inf)))
    assert abs(ph.mean_tvc(ramp) / _ref - 1) < 1e-8
    assert ph.mean_tvc(ramp) < ph.mean_tvc(StepSchedule.constant([0.0]))

A path can stop units failing. If the hazard dies away, for example because
the stress falls to a level at which nothing fails, the survival levels off
above 0. A fraction of the units then never fails and the mean is infinite.
``mean_tvc`` then returns ``inf`` with a warning that gives the survival
where the integration stopped, as a fitted univariate model's ``mean()`` does
for a limited-failure population.

**Quantiles and draws along a path.** ``qf_tvc(p, Z, xl=None, start=None)``
answers the reverse question: by what age has a fraction ``p`` of the units
failed along this path? With ``start``, it asks this of the units still
working at that age. It is the age past ``start`` at which the cumulative
hazard from ``start`` reaches :math:`-\ln(1 - p)`. ``Hf_tvc(x, Z,
start=a)`` gives that cumulative hazard from an age, and is
:math:`-\ln` of ``sf_tvc(x, Z, given=a)``. Feeding uniform random numbers
into ``qf_tvc`` draws lives along the path (inverse-transform sampling),
any number in one call. The path is integrated once and each value is found
inside its own quadrature panel, so a single draw costs about two passes
along the path. Where the hazard dies away and survival levels off above
:math:`1 - p`, the answer is ``inf``.

.. jupyter-execute::

    print('median life along the ramp     :', ph.qf_tvc(0.5, ramp).round(4))
    print('median, still working at 1.0   :', ph.qf_tvc(0.5, ramp, start=1.0).round(4))
    draws = ph.qf_tvc(np.random.default_rng(1).uniform(size=5), ramp, start=1.0)
    print('five lives from age 1.0        :', draws.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _q = ph.qf_tvc([0.1, 0.5, 0.9], ramp, start=1.0)
    assert np.allclose(ph.sf_tvc(_q, ramp, given=1.0), [0.9, 0.5, 0.1], rtol=1e-8)
    assert np.allclose(ph.Hf_tvc(_q, ramp, start=1.0), -np.log([0.9, 0.5, 0.1]), rtol=1e-8)

**Accelerated life along a path.** An accelerated life model sets a
distribution's life parameter to :math:`L(V)`, a function of the stress.
Where that parameter scales time, :math:`S(t \mid V) = S_1(t / L(V))`, with
:math:`S_1` the distribution at unit life. This holds for the Weibull
:math:`\alpha`, the Exponential and Gamma rates :math:`1 / L` and the
LogNormal's :math:`e^{\mu}`. A changing stress then ages the unit by Nelson's
cumulative exposure,

.. math::
    S(t) = S_1\!\left(\int_0^t \frac{du}{L(V(u))}\right),

the AFT form with the rate :math:`1 / L(V)`. That is the classical model of a
step-stress or ramp-stress accelerated test. Here the Arrhenius model fitted
above is evaluated along a test in which the temperature is ramped from
85 °C to 125 °C over 4,000 hours:

.. jupyter-execute::

    ramp_T = CovariatePath.from_points([0.0, 4000.0], [358.0, 398.0])
    t_al = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    print('S(t), ramped        :', model_arr.sf_tvc(t_al, ramp_T).round(3))
    print('S(t), held at 85 °C :', model_arr.sf(t_al, [358.0]).round(3))
    print('S(t), held at 125 °C:', model_arr.sf(t_al, [398.0]).round(3))
    print('mean life, ramped   : %.0f h' % model_arr.mean_tvc(ramp_T))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _S = model_arr.sf_tvc(t_al, ramp_T)
    assert np.all(model_arr.sf(t_al, [398.0]) < _S)
    assert np.all(_S < model_arr.sf(t_al, [358.0]))
    _flat = model_arr.sf_tvc(t_al, StepSchedule.constant([378.0]))
    assert np.allclose(_flat, model_arr.sf(t_al, [378.0]), rtol=1e-12)

A step schedule gives a step-stress test the same way. For the location
families (Normal, Gumbel, Logistic) the life parameter :math:`\mu` shifts the
distribution rather than rescaling time. A change of stress then carries no
accumulated age from one level to the next, so those models raise a
``ValueError`` along a path.

A family that rescales time (AFT, and accelerated life) also accumulates the
same age over every period of a periodic path, so along one it integrates a
single period, :math:`\psi(t) = k\,\Psi_P + \psi(t - kP)` with
:math:`k = \lfloor t / P \rfloor`. Ten million cycles then cost no more than
one. A hazard family has no such shortcut, because its baseline ages from
one period to the next, so a fast cycle over a long horizon still needs a
panel per period and raises the ``ValueError`` above.


Worked example: forecasting equipment on a duty cycle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Putting the two halves together — fitting on a time-varying covariate and then
evaluating a *future* path — answers a question that comes up constantly in
reliability but that a semi-parametric time-varying Cox fit (as in lifelines)
cannot: *my equipment runs on a duty cycle; how long will it last, and how much
longer if I change that cycle?* The fit tells you how much the load matters; the
forecast turns that into a survival curve for any schedule you might run next,
including ones the fleet has never yet seen.

Consider a fleet of pumps that alternate week-long **high-load** and
**low-load** shifts. High load wears a pump faster. Pumps enter service in
different weeks, so their cycles are offset — and that phase spread is exactly
what lets the load effect be identified. We observe each pump in start-stop
format, one row per week, with the load on that week as the covariate:

.. note::

   **When a time-varying covariate earns its keep.** The load coefficient is
   estimated from *contrast within the risk set*: at each failure, does the
   pump that failed carry a heavier load than the others still running? If every
   pump ran the identical cycle locked to one calendar — all high-load in the
   same weeks — there is no such contrast, load is perfectly confounded with
   time, and the coefficient is not estimable (a Cox fit goes singular; a
   parametric fit returns a silently biased number). Operational spread across
   the fleet — staggered commissioning, different shift patterns, idle periods —
   is what makes the effect measurable. When your equipment really is all
   operated the same way there is nothing for a time-varying covariate to
   latch onto, and the right tool is an ordinary ``Weibull`` fit to the
   failure times: it characterises reliability under that one
   operating regime (it just cannot forecast a *different* cycle, because the
   data never varied the load).

.. jupyter-execute::

    import pandas as pd

    rng = np.random.default_rng(1)
    n_pumps, horizon = 40, 60
    alpha, shape, load_effect = 30.0, 2.0, 0.9   # ground truth for the demo

    rows = []
    for pump in range(n_pumps):
        phase = pump % 2                    # starts on a high or a low shift
        energy = rng.exponential(1.0)       # latent failure threshold
        H = 0.0
        for week in range(horizon):
            load = 1.0 if (week + phase) % 2 == 0 else 0.0
            dH = (((week + 1) / alpha) ** shape - (week / alpha) ** shape) \
                * np.exp(load_effect * load)
            failed = (H + dH) >= energy
            rows.append((pump, week, week + 1, 0 if failed else 1, load))
            if failed:
                break
            H += dH

    pumps = pd.DataFrame(rows, columns=['pump', 'xl', 'xr', 'c', 'load'])
    pumps.head()

Fitting is the ordinary ``fit_tvc_from_df`` call. A ``WeibullPH`` recovers both
the baseline wear-out (the Weibull ``alpha`` and ``beta``) and the load effect
as a coefficient; ``exp(beta_load)`` is the hazard ratio of a high-load week
against a low-load one:

.. jupyter-execute::

    from surpyval import WeibullPH

    model = WeibullPH.fit_tvc_from_df(
        pumps, i_col='pump', xl_col='xl', xr_col='xr', c_col='c', Z_cols='load',
    )
    print('parameters :', np.round(model.params, 3))
    print('load hazard ratio exp(beta) : %.2f' % np.exp(model.params[-1]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _alpha, _shape, _load = model.params
    assert abs(_load - 0.9) < 0.1 and abs(_shape - 2) < 0.2, model.params
    assert abs(_alpha / 30 - 1) < 0.2, model.params

Now the part that motivates the whole exercise. Because the fit is fully
parametric, ``sf_tvc`` will evaluate the survival curve along *any* step
schedule you hand it — not just paths the pumps actually ran. That makes it a
planning tool: pose each candidate duty cycle as a
:class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` and
read off the survival it implies. Here we compare the current 50/50 cycle
against an *eased* cycle (one high week in four) and a punishing always-high
regime:

.. jupyter-execute::

    from surpyval.univariate.regression import StepSchedule

    horizon_f = 60
    cycles = {
        'current: 1 week on / 1 week off': '1.0 if t % 2 < 1 else 0.0',
        'eased: 1 week on / 3 weeks off':  '1.0 if t % 4 < 1 else 0.0',
        'always high load':                '1.0',
    }

    t = np.linspace(0.5, horizon_f, 200)
    for label, expr in cycles.items():
        sched = StepSchedule.from_expression(expr, horizon=horizon_f)
        sf = model.sf_tvc(t, sched)
        median = t[np.argmax(sf < 0.5)] if np.any(sf < 0.5) else np.nan
        print('%-34s median life ~ %4.1f weeks' % (label, median))
        plt.plot(t, sf, label=label)

    plt.legend()
    plt.xlabel('Weeks in service')
    plt.ylabel('S(t)')
    plt.title('Forecast pump survival under alternative duty cycles')
    plt.show()

The eased cycle buys a few weeks of median life over the current one, and the
always-high regime costs several — a quantitative answer to "should we throttle
back?" that falls straight out of the fitted model. None of these three curves
required running a pump on that schedule; they are the model's forecast under a
covariate plan you supply. A semi-parametric time-varying Cox model has no
baseline hazard beyond the last observed event time, so it cannot produce a
survival curve into the future at all — which is why this scenario forecasting
needs the parametric ``fit_tvc`` / ``sf_tvc`` pair.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _median = {}
    for _label, _expr in cycles.items():
        _sf = model.sf_tvc(t, StepSchedule.from_expression(_expr,
                                                           horizon=horizon_f))
        _median[_label.split(':')[0]] = t[np.argmax(_sf < 0.5)]
    _gain = _median['eased'] - _median['current']
    _loss = _median['current'] - _median['always high load']
    assert 2 <= _gain <= 5 and 2 <= _loss <= 6, _median


Forecasting a fleet from its current ages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The question after a fit is usually about the units still in service: how many
will fail over the next year, and which? Each unit has survived to its current
age :math:`a_i`, so it fails within the next :math:`h` with probability
:math:`1 - S(a_i + h \mid Z_i) / S(a_i \mid Z_i)`, its ``1 - cs(h, a_i, Z_i)``.
:func:`surpyval.forecast` sums these over the fleet and gives the prediction
interval of the count, from the exact distribution of a sum of independent
Bernoulli variables (the Poisson-binomial). The same function forecasts from a
univariate model, without ``Z`` (see :doc:`Parametric SurPyval Modelling`).

Here gearboxes at two sites and different loads have been fitted with a
Weibull AFT model; 80 are in service, with ages up to four years:

.. jupyter-execute::

    import surpyval as surv
    from surpyval import WeibullAFT

    rng = np.random.default_rng(7)
    n_fit = 300
    Z_fit = np.column_stack([rng.binomial(1, 0.5, n_fit),
                             rng.normal(0.0, 0.3, n_fit)])
    life = 8 * rng.weibull(2.5, n_fit) * np.exp(-Z_fit @ [0.3, 1.5])
    gearbox = WeibullAFT.fit(np.minimum(life, 10.0), Z_fit,
                             c=(life > 10.0).astype(int))

    ages = rng.uniform(0.0, 4.0, 80)
    Z_now = np.column_stack([rng.binomial(1, 0.5, 80),
                             rng.normal(0.0, 0.3, 80)])
    removals = surv.forecast(gearbox, ages, horizon=[0.25, 0.5, 0.75, 1.0],
                             Z=Z_now)
    print(removals)

Each row is a horizon (in years from now): the expected removals by then, a
95% prediction interval, and the same for that quarter alone. The units most at
risk are the rows of ``unit_expected`` (a unit's probability for a single
unit, or ``n`` times it for a cohort) with the largest last column:

.. jupyter-execute::

    risk = removals.unit_expected[:, -1]
    for i in np.argsort(risk)[::-1][:3]:
        print(f'age {ages[i]:.1f} y, site {Z_now[i, 0]:.0f}, '
              f'log-load {Z_now[i, 1]:+.2f}: P(removal within a year) '
              f'{risk[i]:.2f}')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p = 1 - gearbox.sf(ages + 1.0, Z_now) / gearbox.sf(ages, Z_now)
    assert np.isclose(removals.expected[-1], _p.sum(), rtol=1e-9)
    assert removals.lower[-1] < removals.expected[-1] < removals.upper[-1]
    assert np.all(np.diff(removals.expected) > 0)

The interval is that of the count with the model taken as known: it does not
carry the uncertainty of the fitted parameters. Forecasts from several
plausible models (another distribution, a model without the covariates) show
how much the answer depends on that choice, which in-service failure counts
alone rarely settle.


Shared-frailty models
---------------------

When your data come in **groups** — lots from the same supplier, units at the
same site, repeated failures of one repairable machine — the members of a group
tend to fail more alike than units from different groups, because they share
something you did not measure. A **shared-frailty** model captures that with a
random hazard multiplier ``u`` shared within each group, on top of a
proportional-hazards baseline. Fit it with the ``Frailty(distribution)``
factory (or a pre-built instance: ``WeibullFrailty``, ``ExponentialFrailty``,
``LogNormalFrailty``, ``GammaFrailty``), passing a ``groups``
label per observation (see :doc:`regression/frailty`):

.. jupyter-execute::

    from surpyval import WeibullFrailty

    rng = np.random.default_rng(1)
    n_groups, per = 60, 6
    rows_x, rows_c, rows_z, rows_g = [], [], [], []
    for g in range(n_groups):
        u = rng.gamma(1 / 0.6, 0.6)              # group frailty, mean 1
        for _ in range(per):
            z = rng.normal()
            t = 20 * (-np.log(rng.uniform()) / (np.exp(0.8 * z) * u)) ** (1 / 1.8)
            rows_x.append(min(t, 40)); rows_c.append(0 if t <= 40 else 1)
            rows_z.append(z); rows_g.append(g)

    model = WeibullFrailty.fit(
        x=np.array(rows_x), c=np.array(rows_c),
        Z=np.array(rows_z).reshape(-1, 1), groups=np.array(rows_g),
    )
    print(model)
    print("theta 95% CI:", np.round(model.param_cb("theta"), 3))
    print("theta standard error: %.3f" % model.standard_errors()[-1])

The frailty variance ``theta`` (also ``model.frailty_variance``) quantifies
the between-group spread. Its interval is built on the log scale, so it can
never include zero and says how precisely :math:`\theta` is known rather than
whether it is positive; the evidence of real heterogeneity is an estimate
well clear of zero relative to its standard error — here about three standard
errors. (The data were simulated with
:math:`\theta = 0.6`. A variance of a random effect is hard to pin down — with
60 groups of six, this sample happens to land low, and the interval only just
misses the truth — while the coefficient, true value 0.8, is recovered well.)
The per-group posterior frailties — an empirical-Bayes estimate for each
observed group, shrunk toward 1 — are on ``model.frailties``, keyed by group
label (as a string), and ``model.standard_errors()`` gives the Wald standard
errors of every parameter, an array as on every model. Every estimate is
also in one vector, ``model.params``, in the order of ``model.parameter_names``:
the baseline's parameters, the coefficients, then ``theta`` -- the order of
``standard_errors()`` and ``covariance()`` too, so ``theta``'s standard error
is the last.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _theta, _se = model.theta, model.standard_errors()[-1]
    assert round(_theta / _se) == 3, (_theta, _se)        # "about three"
    _lo, _hi = model.param_cb("theta")
    assert 0.55 < _hi < 0.6                     # only just misses 0.6
    assert abs(model.beta[0] - 0.8) < 0.05, model.beta

Prediction comes in two flavours. The default is **marginal** (population
averaged), the right curve for a *new* unit from an *unknown* group; passing
``group=`` conditions on an observed group's posterior frailty, for another unit
from a group you have already seen, and ``frailty=`` conditions on any frailty
value you supply:

.. jupyter-execute::

    t = np.linspace(1, 40, 100)
    z = np.array([0.0])
    plt.plot(t, model.sf(t, z), 'k-', label='marginal (new group)')
    g0 = model.group_labels[0]
    plt.plot(t, model.sf(t, z, group=g0), 'b--',
             label=f'conditional on group {g0}')
    plt.plot(t, model.sf(t, z, frailty=2.0), 'r:', label='frailty = 2')
    plt.legend(); plt.xlabel('Time'); plt.ylabel('S(t)')
    plt.show()

The predictions have confidence bounds, which carry what is not known of the
baseline, the coefficients and ``theta`` together: ``cb(x, Z)`` on the curves
(``on='sf'`` by default), ``quantile_cb(p, Z)`` on the quantiles,
``cs_cb(x, given, Z)`` on the survival beyond an age, and ``kendall_tau_cb()``
on the dependence between two units of a group. Each is a Wald bound by
default, and takes ``method='lr'``, ``'bootstrap'`` (whole groups resampled)
and ``'bca'``. They are of the population, or of a unit whose ``frailty=`` you
give. There is none for a group already seen: its frailty is itself predicted
from a few units, and a bound that took it as known would be too narrow:

.. jupyter-execute::

    print('B10 life, a new group :', model.qf(0.1, z).round(2))
    print('95% bounds            :', model.quantile_cb(0.1, z).round(2))
    print('by likelihood ratio   :',
          model.quantile_cb(0.1, z, method='lr').round(2))
    print("Kendall's tau         :", round(model.kendall_tau, 3),
          model.kendall_tau_cb().round(3))

The coefficient is a *within-group* effect: inside any one group a unit of
:math:`z` multiplies the hazard by :math:`e^{\beta}`. Across the population the
frail groups fail first, so the marginal hazard ratio starts at
:math:`e^{\beta}` and shrinks over time:

.. jupyter-execute::

    times = np.array([1.0, 5.0, 10.0, 20.0, 40.0])
    print('exp(beta)             :', np.exp(model.beta).round(3))
    print('marginal hazard ratio :',
          (model.hf(times, [1.0]) / model.hf(times, [0.0])).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _hr = model.hf(times, [1.0]) / model.hf(times, [0.0])
    assert np.isclose(_hr[0], np.exp(model.beta[0]), rtol=0.01)
    assert np.all(np.diff(_hr) < 0), _hr

The frailty is Gamma-distributed by default. ``family="lognormal"`` takes a
log-normal frailty instead, :math:`u = e^{w}` with :math:`w` normal of mean 0
and variance ``theta``, as R's ``frailtypack`` and ``coxme`` define it (so
``theta`` is then the variance of :math:`\log u`). It has no closed form, and
each group's likelihood is integrated by adaptive Gauss-Hermite quadrature.
The two families put different weight in the tail of the frailty, so they can
disagree about how much of the spread is between groups; fitting both and
comparing their AIC is the usual check. ``frailty_variance`` (the variance of
the frailty scaled to mean 1) and ``kendall_tau`` (the dependence it induces
between two units of one group) are on one scale for both. On the kidney
catheter data (two infection times for each of 38 patients):

.. jupyter-execute::

    from surpyval import Frailty, Weibull
    from surpyval.datasets import load_kidney

    kidney = load_kidney()
    kidney['female'] = (kidney['sex'] == 2).astype(float)
    kidney['censored'] = 1 - kidney['status']
    fits = {
        family: Frailty(Weibull, family=family).fit_from_df(
            kidney, x_col='time', c_col='censored', group_col='id',
            Z_cols=['age', 'female'])
        for family in ('gamma', 'lognormal')
    }
    for family, fit in fits.items():
        print('%-9s theta %.3f  Var(u)/E(u)^2 %.3f  tau %.3f  AIC %.2f  '
              'female %.2f' % (family, fit.theta, fit.frailty_variance,
                               fit.kendall_tau, fit.aic(), fit.beta[1]))

The gamma frailty fits slightly better (its AIC is about 1.7 lower: weak
evidence), with the same within-patient dependence (Kendall's tau of about
0.2) but a larger effect of sex. Women's lower infection rate holds under
either family, so that conclusion does not depend on the choice; its size
does.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _aic = {f: m.aic() for f, m in fits.items()}
    assert 1.5 < _aic['lognormal'] - _aic['gamma'] < 1.9, _aic
    assert all(abs(m.kendall_tau - 0.2) < 0.01 for m in fits.values())
    assert fits['gamma'].beta[1] < fits['lognormal'].beta[1] < -1.5

``fit_from_df`` names the columns instead (``group_col`` for the groups, and
``Z_cols`` or a ``formula`` for the covariates), and the fitted model then
predicts from a DataFrame:

.. jupyter-execute::

    lots = pd.DataFrame({'x': rows_x, 'c': rows_c, 'z': rows_z,
                         'lot': [f'L{g:02d}' for g in rows_g]})
    by_lot = WeibullFrailty.fit_from_df(lots, x_col='x', group_col='lot',
                                        Z_cols='z', c_col='c')
    print(by_lot.feature_names, by_lot.group_labels[:3])
    print(by_lot.sf([10.0], pd.DataFrame({'z': [0.0]})),
          by_lot.sf([10.0], [0.0], group='L00'))

Omit ``Z`` entirely for a pure random-effects survival model (grouped data, no
covariates). ``Frailty(dist)`` takes any baseline distribution
(``WeibullFrailty``, ``ExponentialFrailty``, ``LogNormalFrailty`` and
``GammaFrailty`` are pre-built, each with a Gamma frailty -- the name is the
baseline's), and at least two groups are required. Units that you started to
watch late, and failures found at inspections, are taken too
(:ref:`see below <frailty-entry>`). When the data show
little between-group variation the estimate of ``theta`` is 0, the end of its
range. The fit says so in a warning, and coincides with the ordinary
``WeibullPH`` fit (the same baseline, coefficients and likelihood). The frailty model has the
same ``neg_ll()``, ``aic()`` and ``bic()`` as the parametric families, counting
``theta`` as one more parameter, so the two fits can be compared directly —
here on grouped data with no frailty at all:

.. jupyter-execute::
    :stderr:

    rng = np.random.default_rng(2)
    z_ff = rng.normal(size=300)
    x_ff = 20 * (-np.log(rng.uniform(size=300)) / np.exp(0.8 * z_ff)) ** (1 / 1.8)
    g_ff = np.repeat(np.arange(30), 10)          # 30 groups, but no frailty
    no_frailty = WeibullFrailty.fit(x=x_ff, Z=z_ff.reshape(-1, 1), groups=g_ff)
    ph_ff = WeibullPH.fit(x=x_ff, Z=z_ff.reshape(-1, 1))
    print('theta               : %.1g' % no_frailty.theta)
    print('neg log-likelihood  : frailty %.4f, PH %.4f'
          % (no_frailty.neg_ll(), ph_ff.neg_ll()))
    print('AIC                 : frailty %.2f, PH %.2f'
          % (no_frailty.aic(), ph_ff.aic()))

The likelihoods agree and the frailty model pays 2 AIC units for its unused
``theta``: report the proportional-hazards model, since a variance on its
boundary has no Wald interval (``param_cb('theta')`` is then ``nan``, with a
warning, and the other parameters' standard errors take ``theta`` as known).
The profile-likelihood interval, ``param_cb('theta',
method='lr')``, does have a finite upper end: the largest frailty variance
the data do not rule out. It inverts the likelihood-ratio test: a ``theta``
inside the space against :math:`\chi^2_1`, ``theta = 0`` against the even
mixture of a point mass at 0 and :math:`\chi^2_1` (Self and Liang, 1987);
the deviance being continuous at 0, the lower end is 0 where the deviance at
0 is at most :math:`\chi^2_1(1 - \alpha)`, and 0 itself is in the interval
where it is at most :math:`\chi^2_1(1 - 2\alpha)`. ``method='bootstrap'``
(or ``'bca'``) is the cluster bootstrap: the groups drawn with replacement,
each with all its rows (a group drawn twice is two groups), and the model
refitted to each. ``CoxFrailty``, ``CoxMixedEffects`` and
``ProportionalOdds`` have it too (the last the case bootstrap, of the
units); ``CoxFrailty``'s ``param_cb('theta', method='lr')`` is the profile
of its integrated likelihood in ``theta``.

.. jupyter-execute::

    print('theta, profile-likelihood 95% interval:',
          no_frailty.param_cb('theta', method='lr').round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    import warnings
    assert no_frailty.theta == 0
    assert np.isclose(no_frailty.neg_ll(), ph_ff.neg_ll())
    assert np.isclose(no_frailty.aic() - ph_ff.aic(), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.all(np.isnan(no_frailty.param_cb('theta')))
    _lo, _hi = no_frailty.param_cb('theta', method='lr')
    assert _lo == 0 and 0 < _hi < np.inf

.. _frailty-entry:

**Units watched from a later age, and failures found at inspections.** Give
the age at which you started to watch each unit as ``tl``. Units that reach
that age are the hardier ones, and what they say of the groups depends on how
they came to be in your data. Your data can't show that, so you have to say it:

- ``entry_selects="units"``: every site is in your data, however many of its
  units had already failed, and each row is one of the units still alive.
- ``entry_selects="groups"`` (the default): a group is in your data only
  because all of its units were still alive, as with pairs of twins who both had
  to be alive to enrol.

A fit under the wrong one is far off, and nothing warns you. Here every site is
in the data, and the true values are 20, 1.8, 0.8 and 0.6:

.. jupyter-execute::

    rng = np.random.default_rng(11)
    late_site = np.repeat(np.arange(150), 5)
    late_u = rng.gamma(1 / 0.6, 0.6, 150)[late_site]
    late_z = rng.normal(size=750)
    since = rng.uniform(0, 15, 750)              # age when you started to watch
    late_H = (since / 20) ** 1.8 + rng.exponential(size=750) / (
        late_u * np.exp(0.8 * late_z))
    age = 20 * late_H ** (1 / 1.8)               # so each was alive at `since`

    by_entry = {
        how: WeibullFrailty.fit(age, Z=late_z, groups=late_site, tl=since,
                                entry_selects=how)
        for how in ('units', 'groups')
    }
    for how, fit in by_entry.items():
        print('%-6s' % how, dict(zip(fit.parameter_names,
                                     fit.params.round(2).tolist())))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _truth = np.array([20, 1.8, 0.8, 0.6])
    _off = {k: np.abs(m.params - _truth) / m.standard_errors()
            for k, m in by_entry.items()}
    assert _off['units'].max() < 2 < 4 < _off['groups'].max(), _off
    assert by_entry['groups'].params[0] < 15 < by_entry['units'].params[0]

A failure found at an inspection is a row ``[last seen running, found failed]``,
as in every regression, or ``c=-1`` for one found failed at the first
inspection. Suppose the same units had been looked at every 5 hours:

.. jupyter-execute::

    seen = since + 5 * np.floor((age - since) / 5)
    inspected = WeibullFrailty.fit(
        np.column_stack([seen, seen + 5]), Z=late_z, groups=late_site,
        tl=since, entry_selects='units')
    print(inspected.params.round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _off = np.abs(inspected.params - _truth) / inspected.standard_errors()
    assert _off.max() < 2, _off

These rows need a gamma, log-normal or inverse Gaussian frailty. The positive
stable one takes late entry, but not failures found at inspections.

A covariate that separates the failures from the units still running is refused,
as in every regression, with one exception. Where the groups were selected
(``"groups"``), a larger coefficient also makes it less likely that a group with
such a late unit was in your data at all, so the likelihood can have a highest
point after all. Such a fit runs, and warns if its search runs off.

**A Cox baseline.** ``CoxFrailty`` is the same shared gamma frailty with the
baseline hazard left unspecified, as in ``CoxPH`` -- the semi-parametric
member of the family, as ``CoxPH`` is of ``WeibullPH``. For a given ``theta``
it is fitted by EM over the frailties: each group's posterior mean frailty
(closed form for the gamma), then a ``CoxPH`` fit with the log-frailties as
offsets and the frailty-weighted Breslow baseline. ``theta`` maximises the
profile of the integrated likelihood. This is the fit of R's
``coxph(Surv(time, status) ~ ... + frailty(id, dist = "gamma"))``, with
Efron's ties by default (``tie_method="breslow"`` for Breslow's); on the
kidney data it gives R's coefficients, standard errors, frailties and
I-likelihood. The standard errors are R's ``sparse = FALSE`` ones, from the
full information in the coefficients and every group's frailty, found
without forming it (a Schur complement, solved by conjugate gradients), so
they cost little more than the fit even with many thousands of groups:

.. jupyter-execute::

    from surpyval import CoxFrailty

    cox_frailty = CoxFrailty.fit_from_df(
        kidney, x_col='time', c_col='censored', group_col='id',
        Z_cols=['age', 'female'])
    print(cox_frailty)

The model predicts as the parametric one does: the marginal curve by
default, a patient's own with ``group=``. The baseline (``x``, ``h0``,
``H0``) is a step function, of a unit at ``Z = 0`` with frailty 1. Twice the
gain of the I-likelihood over the Cox partial likelihood
(``log_likelihood_no_frailty``, its value at ``theta = 0``) tests for a frailty;
``theta`` is on its boundary under the null, so the p-value is half the
chi-square one:

.. jupyter-execute::

    from scipy.stats import chi2

    lr = 2 * (cox_frailty.log_likelihood - cox_frailty.log_likelihood_no_frailty)
    print('LR statistic %.2f, p = %.3f' % (lr, chi2.sf(lr, 1) / 2))
    woman = pd.DataFrame({'age': [45.0], 'female': [1.0]})
    print(cox_frailty.sf([30, 100], woman).round(3),
          cox_frailty.sf([30, 100], woman, group=21).round(3))

``cb`` and ``quantile_cb`` bound the marginal curve and its quantiles by the
cluster bootstrap. A patient's own curve has no bound: the frailty in it is
itself predicted, from that patient's few times.

.. jupyter-execute::

    cox_frailty.cb([30, 100], woman, n_boot=50, random_state=1).round(3)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(cox_frailty.theta - 0.40777) < 1e-4
    assert 5.0 < lr < 6.0 and 0.005 < chi2.sf(lr, 1) / 2 < 0.02


Partial-effects plots
---------------------

A coefficient says how a covariate acts on the hazard (or the time scale,
or the odds); a *partial-effects plot* shows what that does to the
survival curve. ``model.plot_partial_effects(covariate, values)`` draws the
model's survival curve once for each of ``values`` of one covariate, with
the other covariates held at reference values, and returns the matplotlib
axes. It is there for the Cox model and every parametric family (PH, AFT,
PO, AH and accelerated life), and, as cumulative incidence, for the
competing-risks regressions.

Here pumps run at 50%, 75% or full load, at a measured temperature, on three
sites, and are followed for up to 1500 hours:

.. jupyter-execute::

    import pandas as pd

    rng = np.random.default_rng(876)
    n = 240
    pumps = pd.DataFrame({
        'load': rng.choice([0.5, 0.75, 1.0], n),
        'temp': rng.normal(40, 5, n).round(1),
        'site': rng.choice(['north', 'south', 'west'], n),
    })
    life = 2000 * np.exp(-1.2 * pumps['load'] - 0.02 * (pumps['temp'] - 40)
                         + 0.4 * (pumps['site'] == 'west'))
    pumps['hours'] = surv.Weibull.random(n, 1, 1.8, random_state=3) * life
    pumps['censored'] = (pumps['hours'] > 1500).astype(int)
    pumps.loc[pumps['censored'] == 1, 'hours'] = 1500.0

    pump_model = surv.WeibullPH.fit_from_df(
        pumps, x_col='hours', c_col='censored',
        formula='load + temp + C(site)', unit='hour',
    )
    hours = np.arange(0, 1501, 5)
    fig, ax = plt.subplots()
    pump_model.plot_partial_effects('load', [0.5, 0.75, 1.0], x=hours,
                                    plot_bounds=True, ax=ax)
    plt.show()

Each curve is the model's own ``sf`` at its row: here ``load`` at the value
in the legend, ``temp`` at its mean (40.0) and ``site`` at its reference
level, ``north``. The line data are on the axes:

.. jupyter-execute::

    at = np.isin(hours, [250, 500, 1000])
    for line in ax.get_lines():
        print(line.get_label(), line.get_ydata()[at].round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _x = ax.get_lines()[0].get_xdata()
    assert np.array_equal(_x, hours)
    for _line, _v in zip(ax.get_lines(), [0.5, 0.75, 1.0]):
        _row = pd.DataFrame({'load': [_v], 'temp': [pumps['temp'].mean()],
                             'site': ['north']})
        assert np.allclose(_line.get_ydata(), pump_model.sf(_x, _row),
                           rtol=1e-12, atol=0)
    _row = pd.DataFrame({'load': [0.75], 'temp': [pumps['temp'].mean()],
                         'site': ['north']})
    assert np.allclose(pump_model.sf(1000, _row), 0.19, atol=0.005)
    assert np.allclose(pump_model.cb(1000, _row), [0.12, 0.27], atol=0.005)
    assert abs(pumps['temp'].mean() - 40.0) < 0.05

At full load about 4% of pumps reach 1000 hours, against 19% at 75% load and
43% at half load. The bands (``plot_bounds=True``, default off) are the
model's ``cb``, from the fit's covariance, at ``alpha_ci`` (default 0.05):
0.12 to 0.27 at 1000 hours for 75% load. ``x=`` gives the times (by default
200 points from 0 to the last fitted time), ``on="ff"`` or ``on="Hf"`` draws
the failure probability or the cumulative hazard instead, and ``ax=`` draws
on axes of your own.

**The reference values.** A covariate not plotted is held at

- the mean of the fitted rows, weighted by their counts, for a numeric
  covariate (a 0/1 indicator included; for a fit with ``center=True`` this is
  the model's ``center``);
- its reference level for a categorical variable of a formula: the level
  coded as all zeros, the first, or the base of ``contr.treatment(...)``.

``reference=`` sets any of them by name. A formula's categorical variable is
plotted by its levels:

.. jupyter-execute::

    fig, ax = plt.subplots()
    pump_model.plot_partial_effects(
        'site', ['north', 'south', 'west'], reference={'load': 0.75}, ax=ax,
    )
    plt.show()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _x = ax.get_lines()[0].get_xdata()
    for _line, _s, _v in zip(ax.get_lines(), ['north', 'south', 'west'],
                             [0.19, 0.24, 0.50]):
        _row = pd.DataFrame({'load': [0.75], 'temp': [pumps['temp'].mean()],
                             'site': [_s]})
        assert np.allclose(_line.get_ydata(), pump_model.sf(_x, _row),
                           rtol=1e-12, atol=0)
        assert abs(float(pump_model.sf(1000, _row)) - _v) < 0.005

At 75% load the western pumps' chance of lasting 1000 hours is 0.50, against
0.19 in the north and 0.24 in the south. A level the model was not fitted
with is refused, as it is by ``sf``.

**Transformed terms and interactions** go through the formula. The
covariate is a *variable* of the formula, and each row is built from the
variables and expanded by the formula as a prediction is, so ``np.log(load)``,
a level's column and ``load:temp`` all follow from the ``load`` and ``temp``
given. A term (``'np.log(load)'``, ``'load:temp'``, ``'C(site)[T.west]'``)
is refused, naming its variables. What the model cannot supply is refused
too: it keeps the design matrix, not the variables, so a variable that
enters only transformed or in an interaction has no mean to hold it at:

.. jupyter-execute::
    :raises: ValueError

    log_model = surv.WeibullPH.fit_from_df(
        pumps, x_col='hours', c_col='censored',
        formula='np.log(load) + temp + load:temp',
    )
    log_model.plot_partial_effects('temp', [35, 45])

Given a reference for ``load``, it draws:

.. jupyter-execute::

    fig, ax = plt.subplots()
    log_model.plot_partial_effects('temp', [35, 45],
                                   reference={'load': 0.75}, ax=ax)
    plt.show()

The same goes for a categorical variable with no level coded as all zeros
(``C(site, contr.sum)``), for a model restored by ``from_dict`` (which holds
no data, and needs ``x=`` as well), and for a time-varying-covariate fit,
whose rows are intervals rather than units. A model fitted on arrays names
its covariates by position: ``model.plot_partial_effects(0, [0.5, 1.0])``,
labelled ``Z[:, 0] = 0.5`` and so on.

**The Cox model** draws its step curves at every fitted time. A stratified fit
is refused (draw each stratum with ``sf(x, Z, stratum=...)``):

.. jupyter-execute::

    from surpyval.datasets import load_rossi_static

    rossi = load_rossi_static()
    rossi['censored'] = 1 - rossi['arrest']
    cox = surv.CoxPH.fit_from_df(rossi, x_col='week', c_col='censored',
                                 Z_cols=['fin', 'age', 'prio'])
    fig, ax = plt.subplots()
    cox.plot_partial_effects('prio', [0, 3, 8], ax=ax)
    plt.show()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _ends = [round(float(_l.get_ydata()[-1]), 2) for _l in ax.get_lines()]
    assert _ends == [0.81, 0.76, 0.64], _ends

With financial aid and age at their means, 81% of those with no prior
convictions are not re-arrested within the year, against 64% of those with
eight.

**Competing risks.** ``CompetingRisksProportionalHazards`` and the Fine-Gray
model draw a cause's cumulative incidence, ``event=`` naming the cause (a
Fine-Gray model's own cause by default). They do not keep the covariates they
were fitted to, so every other covariate needs a ``reference`` (a formula's
categorical variable is held at its reference level). The bands are not drawn
(``cb`` gives them):

.. jupyter-execute::

    pumps['mode'] = rng.choice(['seal', 'bearing'], n)
    pumps.loc[pumps['censored'] == 1, 'mode'] = None
    cr = surv.CompetingRisksProportionalHazards.fit_from_df(
        pumps, x_col='hours', e_col='mode', c_col='censored',
        Z_cols=['load', 'temp'],
    )
    fig, ax = plt.subplots()
    cr.plot_partial_effects('load', [0.5, 1.0], event='seal',
                            reference={'temp': 40}, ax=ax)
    plt.show()


Forest plots
------------

A *forest plot* draws a model's coefficient table: each covariate's
estimate as a point with its confidence interval as a line, and a reference
line where the covariate has no effect. ``surv.plot_coefficients(models)``
draws one from each model's ``summary()``, so it works for every regression
model with a coefficient table (Cox, the parametric families, the additive
hazards, proportional odds, Buckley-James, frailty and Fine-Gray models).
It returns the figure and axes and the values it drew.

Where the link is log-linear, the plot is on the ratio scale ``exp(coef)``
by default -- the hazard ratio for Cox and proportional hazards, the
acceleration factor for AFT, the odds ratio for proportional odds -- on a
log axis with the reference line at 1. Here is the Cox model of the
recidivism data from the section above:

.. jupyter-execute::

    out = surv.plot_coefficients(cox, title='Re-arrest, Cox model')
    plt.show()
    out.values['CoxPH'].round(3)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _v = out.values['CoxPH'].round(3)
    assert _v.loc['prio'].tolist() == [1.102, 1.044, 1.162], _v
    assert _v.loc['fin', 'upper'] > 1 > _v.loc['age', 'upper'], _v
    assert _v.loc['age', 'estimate'] == 0.935, _v

Each prior conviction raises the hazard of re-arrest by about 10% (95%
interval 4% to 16%), and each year of age lowers it by about 6.5%. The
interval for financial aid just crosses 1: the data are consistent with no
effect at the 5% level.

Several models are drawn side by side at each covariate, given as a list or
as ``{label: model}``. A Weibull proportional hazards model agrees closely
with the Cox model here:

.. jupyter-execute::

    weibull_ph = surv.WeibullPH.fit_from_df(
        rossi, x_col='week', c_col='censored', Z_cols=['fin', 'age', 'prio']
    )
    out = surv.plot_coefficients({'Cox': cox, 'Weibull PH': weibull_ph})
    plt.show()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _d = (out.values['Cox'] - out.values['Weibull PH']).abs().to_numpy()
    assert _d.max() < 0.005, _d

``on='coef'`` draws the coefficients themselves, with the reference line at
0. An additive model (``AdditiveHazards``, the ``AH`` family) has only this
scale: its coefficients are differences in the hazard, not ratios, so
``on='exp'`` is refused for it. ``covariates=`` picks the rows to draw,
``sort='estimate'`` orders them by the first model's estimate, and
``alpha_ci`` sets the intervals' level.

The table itself is a pandas DataFrame, so for a report it can be written as
LaTeX or HTML with ``summary().to_latex()`` or ``summary().to_html()``
(``to_markdown()`` needs the optional ``tabulate`` package).


Penalised regression: ridge, lasso and elastic net
--------------------------------------------------

With many covariates, or correlated ones, the maximum likelihood
coefficients can be unstable or not exist at all. A penalty on their size
steadies them: ``fit(..., penalizer=...)`` on ``CoxPH`` and on the parametric
proportional hazards, AFT and proportional odds fitters minimises the
negative log-likelihood (the partial likelihood for Cox) divided by the
number of units, plus

.. math::

    \lambda \sum_j \left( \frac{1 - a}{2} \beta_j^2 + a |\beta_j| \right),

where ``penalizer`` is :math:`\lambda` (one value, or one per covariate;
0 leaves a coefficient alone) and ``l1_ratio`` is :math:`a`: 0 is the ridge
penalty, which shrinks every coefficient towards 0, and 1 the lasso, which
sets some exactly to 0 and so selects covariates; in between is the elastic
net. This is the objective of R's glmnet and of lifelines, and the Cox fit
agrees with glmnet to six digits. By default the covariates are divided by
their standard deviations before the penalty is applied, so it does not
depend on their units; the coefficients are reported in the covariates' own
units. A baseline distribution's parameters are never penalised.

**The standard deviation's divisor.** ``standardise=True`` divides each
covariate by its standard deviation with divisor :math:`N`, the number of
units (weighted by ``n``), as glmnet does, not :math:`N - 1`, as lifelines
does. The objective is glmnet's, the *mean* negative log-likelihood plus
the penalty, and glmnet's standardisation goes with it, so the Cox fits
agree with glmnet's to six digits. The two differ by a factor of
:math:`\sqrt{N / (N - 1)}` in each standard deviation: lifelines'
standardised coefficients are that much larger, so the same ``penalizer``
shrinks a little harder there (about 0.5% at :math:`N = 100`, 5% at
:math:`N = 10`; it does not matter for large data). To compare with
lifelines' ``CoxPHFitter(penalizer=...)``, standardise the covariates
yourself with ``ddof=1`` and turn the package's standardisation off:

.. code-block:: python

    sd = rossi[cols].std(ddof=1)  # pandas' default divisor is N - 1
    ridge_ll = CoxPH.fit(rossi['week'], rossi[cols] / sd,
                                   c=rossi['censored'], penalizer=0.05,
                                   standardise=False)
    ridge_ll.params / sd.values   # in the covariates' own units

(For ``l1_ratio > 0`` lifelines smooths the absolute value, so its lasso
is close to, but not exactly, the lasso.)

.. jupyter-execute::

    from surpyval import CoxPH
    from surpyval.datasets import load_rossi_static

    rossi = load_rossi_static()
    rossi['censored'] = 1 - rossi['arrest']
    cols = ['fin', 'age', 'race', 'wexp', 'mar', 'paro', 'prio']
    full = CoxPH.fit(rossi['week'], rossi[cols], c=rossi['censored'])
    ridge = CoxPH.fit(rossi['week'], rossi[cols],
                                c=rossi['censored'], penalizer=0.05)
    lasso = CoxPH.fit(rossi['week'], rossi[cols],
                                c=rossi['censored'], penalizer=0.05,
                                l1_ratio=1.0)
    pd.DataFrame({'unpenalised': full.params, 'ridge': ridge.params,
                  'lasso': lasso.params}, index=cols).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _kept = [c for c, b in zip(cols, lasso.params) if b != 0]
    assert _kept == ['age', 'wexp', 'prio'], _kept
    assert np.all(np.abs(ridge.params) <= np.abs(full.params) + 0.05)

The ridge fit shrinks every coefficient; at this penalty the lasso keeps
three covariates (age, work experience and prior convictions) and sets the
rest to 0.

A penalised model predicts like any other (``sf``, ``hf``, ``qf``, ...), but
it has **no standard errors, confidence bounds or p-values**: the estimates
are biased towards 0 on purpose, and intervals built from the curvature of
the penalised objective would not cover the truth as often as they claim
(after the lasso's selection no simple interval does). Those calls raise an
error that says so, and ``summary()`` shows them as ``nan``. To make
inferences, choose the covariates first and fit the unpenalised model.
For ``aic`` and ``bic`` a penalised fit counts its *effective* number of
parameters, ``model.penalty.effective_df`` (the number of non-zero
coefficients for the lasso, fewer than the coefficients for a ridge
penalty):

.. jupyter-execute::

    print(round(ridge.penalty.effective_df, 2), lasso.penalty.effective_df)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert lasso.penalty.effective_df == 3, lasso.penalty
    assert 5 < ridge.penalty.effective_df < 7, ridge.penalty

The same refusal covers the robust (sandwich) standard errors
(``robust_covariance``, ``robust_standard_errors``, ``summary(robust=True)``)
and the global ``likelihood_ratio_test``: a penalised estimate does not
maximise the likelihood, so neither its sandwich nor twice its gain in
log-likelihood has the distribution those calls rely on.

**Strata and truncation.** ``CoxPH.fit(..., penalizer=...)`` takes ``strata``, as
``CoxPH.fit`` does: a baseline hazard per stratum and one set of
coefficients (glmnet's ``stratifySurv``). The number of units ``N`` and the
standardisation are over all the rows, not within each stratum. It takes
delayed entry ``tl``, so start-stop rows ``(start, stop]`` can be fitted
with ``tl=start``; with no subject ids, ``N`` is then the number of *rows*
(weighted by ``n``), as in glmnet, so a subject split into ten rows counts
ten times in the penalty's scale, and the same ``penalizer`` shrinks less
the more rows the follow-up is split into. For start-stop data use
``CoxPH.fit_tvc(i, start, stop, c, Z)``, which counts subjects. With a penalty it refuses left- and
interval-censored rows and truncation on the right,
for which the partial likelihood has no term: the parametric penalised fits
take every kind of censoring and truncation (left, right or both).

.. jupyter-execute::

    strat_cols = ['fin', 'age', 'race', 'mar', 'paro', 'prio']
    stratified = CoxPH.fit(rossi['week'], rossi[strat_cols],
                                     c=rossi['censored'],
                                     strata=rossi['wexp'], penalizer=0.05,
                                     l1_ratio=0.5)
    stratified.params.round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert stratified.is_stratified
    assert np.sum(stratified.params == 0) == 2, stratified.params

**Weights.** ``CoxPH.fit(..., penalizer=...)``, ``CoxPH.fit_tvc(..., penalizer=...)`` and the
parametric families' ``fit(..., penalizer=...)`` take sampling weights ``w``, as
their ``fit`` does (see :doc:`Weighted Data`). In plain words: each row
counts ``w`` times as much in the likelihood, in the number of units the
penalty is measured against and in the covariates' standard deviations, so
only the weights' *proportions* matter. ``w`` and ``10 * w`` give the same
fit, and whole-number weights give the fit of repeated rows (for a Cox fit,
under Breslow's ties; Efron's treat a weight as one unit, as R does). The
objective is

.. math::
    -\frac{1}{N_w} \ell_w(\theta) + \sum_j \lambda_j \left(
    \frac{1 - a}{2} b_j^2 + a |b_j| \right), \qquad N_w = \sum_i n_i w_i,

with :math:`\ell_w` the weighted log-likelihood (the weighted partial
likelihood of ``CoxPH.fit(w=)`` for Cox) and the covariates standardised
by their :math:`n w`-weighted standard deviations with divisor
:math:`N_w`: glmnet's ``weights``, which the Cox fit matches to 1e-6
(ridge, lasso and elastic net, Breslow and Efron). For start-stop data
(``fit_tvc(..., penalizer=...)``) :math:`N_w` sums over the subjects, each weighted
by its rows' weights averaged over its follow-up. A weighted penalised fit
has no standard errors, robust ones included, and its ``aic`` and ``bic``
are refused, as for every weighted fit; a ``penalty_path`` of weighted fits
has the coefficients but cannot choose the penalty by them.

.. jupyter-execute::

    w = 0.5 + (np.arange(len(rossi)) % 5) / 2   # survey weights, say
    weighted = CoxPH.fit(rossi['week'], rossi[cols],
                                   c=rossi['censored'], w=w,
                                   penalizer=0.05, l1_ratio=0.5)
    weighted.params.round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    rescaled = CoxPH.fit(rossi['week'], rossi[cols],
                                   c=rossi['censored'], w=10 * w,
                                   penalizer=0.05, l1_ratio=0.5)
    assert np.allclose(rescaled.params, weighted.params, atol=1e-10)
    assert weighted.weighted and weighted.maximum == 'not proven'

**More models.** The same objective, standardisation and refusals apply to

- ``RoystonParmarPH.fit(..., penalizer=...)`` and ``RoystonParmarPO.fit(..., penalizer=...)``
  (and any ``RoystonParmarRegression``): the knots are placed as for
  ``fit``, then the PH or PO family on the spline baseline is fitted with
  the penalty; the spline coefficients are not penalised.
- ``CoxPH.fit_tvc(..., penalizer=...)`` and ``CoxPH.fit_tvc_timeline(..., penalizer=...)``: the
  start-stop or timeline data of ``fit_tvc`` and ``fit_tvc_timeline``, with
  ``N`` the number of *subjects* and the covariates standardised over the
  subjects, each subject's covariate averaged over its follow-up (each row
  weighted by its length). Splitting a subject's follow-up into more rows
  changes neither the partial likelihood nor these, so it does not change
  the fit.
- ``CompetingRisksProportionalHazards.fit(..., penalizer=...)``: the cause-specific
  Cox model, one penalised Cox fit per cause with the other causes
  censored, each with the same ``penalizer`` and ``l1_ratio`` (glmnet
  fitted cause by cause). Its ``penalty.effective_df`` is the sum over the
  causes, and ``models`` holds each cause's penalised Cox model.
- ``FineGray.fit(..., penalizer=...)``: the Fine-Gray model's weighted partial
  likelihood (the subdistribution risk sets with their censoring weights)
  over ``N``, the units, plus the penalty: the objective of R's
  ``fastcmprsk::fastCrrp``. The weighted partial likelihood is a Cox
  partial likelihood on rows that carry the weights, and the fit matches
  glmnet's Cox fit on those rows to 1e-6. ``strata`` are taken (one
  baseline, risk sets and censoring distribution per stratum, ``N`` and the
  standardisation over every row); ``cluster`` only changes a covariance,
  which a penalised model does not have, and weights are refused.
- ``AdditiveHazards.fit(..., penalizer=...)``: Lin and Ying's estimating equation
  ``A beta = b`` is the gradient of the quadratic loss
  :math:`\tfrac12 \beta' A \beta - b' \beta`, which takes the place of the
  negative log-likelihood (Gorst-Rasmussen and Scheike 2012; R's
  ``ahaz::ahazpen`` for the lasso). Its coefficients are rates, an excess
  hazard per unit of time. The loss and the lasso's penalty both scale
  with the unit of time, so a lasso fit in days is the fit in weeks with
  the coefficients divided by 7; the ridge part would not be, so it is
  put on the coefficients measured in the unit ``model.time_scale``, the
  mean follow-up, and then every ``l1_ratio`` gives the same fit in any
  unit. There is no likelihood, so no ``aic`` or ``bic``, and a
  ``penalty_path`` of it has the coefficients but no criterion to choose
  by.
- ``ProportionalOdds.fit(..., penalizer=...)``: the semi-parametric proportional odds
  model's profile likelihood (the baseline odds maximised out at each
  ``beta``), with its exact gradient and Hessian, so the solver and its
  check are those of the other fits; delayed entry ``tl`` is taken.
- ``WeibullFrailty.fit(..., penalizer=...)`` (any ``Frailty(dist)``, with a gamma
  or a log-normal frailty):
  the marginal likelihood of the shared-frailty model, the frailty
  variance ``theta`` and the baseline not penalised. ``theta = 0``, no
  shared frailty, is the edge of its space; where the objective is
  smallest there the fit is the penalised proportional hazards fit of the
  same baseline (``WeibullPH.fit(..., penalizer=...)``), with ``theta`` 0.
- ``fit_tvc(..., penalizer=...)`` and ``fit_tvc_timeline(..., penalizer=...)`` of the
  parametric PH and PO families and of the AFT family: the start-stop or
  timeline data of ``fit_tvc`` (for AFT, its accumulated-age likelihood),
  with ``N`` the subjects and the covariates standardised over the
  subjects, as ``CoxPH.fit_tvc(..., penalizer=...)``, so splitting a subject's rows
  does not change the fit. The parametric additive hazards models have no
  penalised fit (their coefficients are rates; see below) and refuse.
- ``ProportionalIntensityHPP.fit(..., penalizer=...)``: the recurrent-event model
  with a constant baseline rate, ``N`` the number of items and the
  covariates standardised over the items; for exact event times it is
  glmnet's Poisson regression of each item's events with the log of its
  follow-up as offset. The base rate is not penalised. The model has no
  covariance, bounds (``cif_cb``, ``iif_cb``, ``param_cb``) or
  ``cramer_von_mises`` bootstrap. The models with a non-homogeneous
  baseline (``ProportionalIntensityNHPP``) have no penalised fit yet.
- ``WeibullDistributional.fit(..., penalizer=...)`` and the other distributional
  regressions: covariates on every parameter, with ``penalizer`` one value,
  one per covariate column (that column on every parameter), or one per
  parameter, ``penalizer={"alpha": 0.02, "beta": 0.2}`` (a parameter not
  named is not penalised). The intercepts are not penalised. With
  covariates on a Weibull's scale alone it is ``WeibullAFT.fit(..., penalizer=...)``,
  coefficient for coefficient: the scale's coefficients take the AFT sign
  (``model.coefficient_signs``), a positive one a shorter life.

.. jupyter-execute::

    from surpyval import WeibullDistributional

    shape_too = WeibullDistributional.fit(
        rossi['week'], rossi[['fin', 'age', 'prio']], c=rossi['censored'],
        penalizer={'alpha': 0.01, 'beta': 0.1}, l1_ratio=1.0)
    pd.Series(shape_too.params, index=shape_too.parameter_names).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert shape_too.maximum == 'not proven', shape_too.maximum
    assert np.all(shape_too.params[5:] == 0), shape_too.params

**Choosing the penalty: the path and AIC or BIC.** ``penalty_path`` fits
any of these over a path of penalties and records each fit's coefficients,
effective degrees of freedom, log-likelihood, AIC and BIC. By default the
path is glmnet's: 20 penalties evenly spaced on the log scale from the
smallest penalty that sets every coefficient to 0 (to six digits) down to
0.001 times it. The criteria count each fit's effective degrees of freedom,
so they weigh the gain in fit against how far the penalty lets the
coefficients move; ``best("bic")`` (or ``"aic"``) is the fit with the
smallest. BIC charges more for each coefficient, so it keeps fewer.

.. jupyter-execute::

    from surpyval import penalty_path

    path = penalty_path(CoxPH.fit, rossi['week'], rossi[cols],
                        c=rossi['censored'], l1_ratio=1.0, n_penalties=10)
    path.table().round(4)

.. jupyter-execute::

    chosen = path.best('bic')
    print(round(path.best_penalizer('bic'), 4))
    pd.Series(chosen.params, index=cols).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert path.best_penalizer('bic') >= path.best_penalizer('aic')
    assert np.all(path.coefficients[0] == 0)

``path.plot()`` draws each coefficient against the penalty, with the
penalties AIC and BIC choose marked. The arguments after the fit are the
fit's own (the data, ``tie_method``, ``strata``, ...); ``penalizers=`` gives
the penalties instead of the default path, and ``penalty_factor=`` one
factor per column (0 leaves a column unpenalised), as glmnet's
``penalty.factor``. With no penalty on it, a covariate that separates the
failures from the units still running has no best coefficient, and the fit is
refused as it is without a penalty. The chosen model is a penalised model like any other:
no standard errors or bounds (choosing the penalty from the same data is
one more reason for that). Cross-validation is not offered.

**The adaptive lasso.** ``penalty_path(..., adaptive=True)`` multiplies each
column's penalty by one over the size of its unpenalised coefficient (Zou
2006; Zhang and Lu 2007 for the Cox model), so a strong effect is shrunk
less than a weak one and the lasso's bias on large coefficients falls.
``adaptive=`` also takes a penalised model (a ridge fit, for more
covariates than the unpenalised fit takes, or where a covariate separates the
data) or an array of initial coefficients, and ``adaptive_power=`` the power of the weights (1 by
default). With ``standardise=True`` the weights are of the standardised
coefficients, so the path does not depend on the covariates' units. It is
glmnet's ``penalty.factor = 1 / abs(b * sd(x))`` (glmnet rescales the
factors to sum to the number of columns, which changes its penalties'
labels, not the path).

.. jupyter-execute::

    adaptive = penalty_path(CoxPH.fit, rossi['week'], rossi[cols],
                            c=rossi['censored'], l1_ratio=1.0,
                            n_penalties=10, adaptive=True)
    pd.Series(adaptive.best('bic').params, index=cols).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(adaptive.coefficients[0] == 0)
    assert adaptive.best('bic').maximum == 'not proven'

**Groups of columns: a categorical covariate in or out as one.** A
categorical covariate of ``k`` levels is ``k - 1`` dummy columns, and the
lasso takes them one by one: it can keep one level of a site and drop the
others, and which it keeps depends on the level chosen as the reference.
``penalty_groups=`` names the columns that belong together, and a group's
coefficients are then all 0 or, in general, none of them is (the group
lasso, Yuan and Lin 2006). The penalty is

.. math::

    \sum_g \lambda_g \left( \frac{1 - a}{2} \lVert\gamma_g\rVert^2
    + a \sqrt{p_g} \, \lVert\gamma_g\rVert \right),

with :math:`p_g` the number of columns in the group and
:math:`\lVert\gamma_g\rVert` the length of its coefficients. Give one label
per column (``None`` for a column on its own), or a dict of each group's name
to its columns, by position or, with a DataFrame, by name; the columns left
out are on their own. A group of one column is penalised as without groups.
Without an ``l1_ratio`` it is the group lasso (``l1_ratio=1``, :math:`a` in the
formula); one between 0 and 1 adds the ridge part.

.. jupyter-execute::

    rng = np.random.default_rng(3)
    site = pd.Categorical(rng.choice(list('ABCD'), 400))
    shift = pd.Categorical(rng.choice(['day', 'late', 'night'], 400))
    load = rng.normal(size=400)
    effect = np.array([0.0, 0.9, -0.6, 0.4])[site.codes]
    t_site = rng.exponential(np.exp(-effect))

    sites = pd.DataFrame({'site': site, 'shift': shift, 'load': load})
    Z_site = pd.get_dummies(sites, drop_first=True, dtype=float)
    groups = {'site': ['site_B', 'site_C', 'site_D'],
              'shift': ['shift_late', 'shift_night']}
    grouped = CoxPH.fit(t_site, Z_site, penalizer=0.1, penalty_groups=groups)
    pd.Series(grouped.params, index=Z_site.columns).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b = pd.Series(grouped.params, index=Z_site.columns)
    assert (_b[groups['site']] != 0).all(), _b
    assert (_b[groups['shift']] == 0).all() and _b['load'] == 0, _b

With a formula each term can be a group, whose columns you then need not know:
``penalty_groups='terms'``. (A dict may name terms too, and the columns it
leaves out go with their term.) Every ``fit_from_df`` takes the penalty that
its ``fit`` takes.

.. jupyter-execute::

    by_term = CoxPH.fit_from_df(
        sites.assign(life=t_site), x_col='life',
        formula='site + shift + load', penalizer=0.1, penalty_groups='terms')
    pd.Series(by_term.params, index=by_term.feature_names).round(4)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    # (the formula puts load last, get_dummies first)
    _order = groups['site'] + groups['shift'] + ['load']
    assert np.allclose(by_term.params, _b[_order], atol=1e-6)

*What the length is.* There are two ways to standardise a group and they give
different answers. With ``standardise=True`` the length is the standard
deviation, over the units, of what the group adds to the linear predictor,
:math:`\operatorname{sd}(Z_g \beta_g)`: the group's columns are
orthonormalised, not only each divided by its own standard deviation (Simon
and Tibshirani 2012). The fit then does not depend on the reference level, or
on any other coding of the group, wherever the unpenalised fit does not (a
``WeibullPO`` fit does: its baseline cannot take up a constant factor on the
odds); for one column it is the usual standardisation. The columns of a group must be linearly independent (leave
out the reference level's dummy), and the fit refuses, naming the column,
where they are not. ``standardise=False`` takes the length of the
coefficients as they are; for the other kind, divide the columns by their
standard deviations first and use that. ``model.penalty.group_norms`` holds
the lengths, 0 for a group left out.

``penalty_groups`` works on ``CoxPH`` and the parametric proportional hazards,
AFT and proportional odds families (Royston-Parmar's included): ``fit``,
``fit_tvc`` and ``fit_tvc_timeline``, with weights and, for Cox, strata. Other
penalised models refuse it by name. ``penalty_path(CoxPH.fit, ...,
penalty_groups=groups)`` follows the groups down the path (its table counts the
``nonzero_groups``), and with ``adaptive=True`` divides each group's penalty by
the length of its unpenalised coefficients. In a group lasso a group kept
counts between 1 and :math:`p_g` effective degrees of freedom, because the
penalty also shrinks it.
As with any penalty there are no standard errors, and
``stability_selection``, whose bound counts single columns, does not take
groups.

**Many covariates: sure independence screening.** With more covariates
than units, ``sure_screening`` ranks each covariate by the maximised
partial likelihood of the Cox model with it alone and keeps the ``d``
strongest (Fan, Feng and Wu 2010), by default ``floor(n / (4 log n))`` as
R's ``SIS``; a penalised fit then chooses among them. ``utility=
"correlation"`` ranks by the absolute correlation of each covariate with
the time, censored or not, which is what R ``SIS`` 1.5 does for a Cox
model; the likelihood, the paper's choice, is the default.

One pass misses a covariate that matters only together with another, such as
two correlated ones with opposite effects. ``iterate=True`` (iterated
screening, ISIS; Fan, Samworth and Wu 2009) alternates screening with a
penalised fit: keep the strongest two thirds of ``d``, drop those a lasso
sets to 0, then rank every other covariate by what it adds to the ones left,
and so on until ``d`` are kept or the set repeats. The papers and R's ``SIS``
use the SCAD penalty, which SurPyval does not have; it uses the lasso,
elastic net or adaptive lasso (``adaptive=True``), chosen by BIC or AIC, so
the kept set can differ from ``SIS``'s. Each round fits every covariate
again. ``iterations`` shows what joined and left in each.

.. jupyter-execute::

    from surpyval import sure_screening

    rng = np.random.default_rng(1)
    wide = rng.normal(size=(100, 200))       # 200 covariates, 100 units
    t_wide = rng.exponential(np.exp(-(wide[:, 3] - wide[:, 7])))
    screen = sure_screening(CoxPH.fit, t_wide, wide)
    screen.table().head(6)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert screen.d == 5 and {3, 7} <= set(screen.kept_index.tolist())

**How stable is the selection?** ``stability_selection`` fits the lasso path
on many halves of the units and records how often each covariate is among
the first ``q`` to enter (Meinshausen and Bühlmann 2010). Those selected in
at least a fraction ``cutoff`` of the halves are the stable set, and the
expected number of noise covariates in it is at most ``pfer``: give two of
``q``, ``cutoff`` and ``pfer`` and the third follows. The halves are drawn
as complementary pairs, a half and the other half, with Shah and
Samworth's (2013) bound under unimodality by default (50 pairs, as R's
``stabs``). ``assumption="r-concave"`` gives their bound under a stronger
assumption on how a noise covariate's selection frequency is spread; it is
often several times tighter, so more covariates per half (``q``) or a lower
cutoff keep within the same ``pfer``. ``sampling="halves"`` and
``assumption="none"`` give Meinshausen and Bühlmann's original. ``random_state`` seeds the halves.

.. jupyter-execute::

    from surpyval import stability_selection

    stable = stability_selection(
        CoxPH.fit, rossi['week'], rossi[cols], c=rossi['censored'],
        q=3, cutoff=0.75, n_subsamples=20, n_penalties=30, random_state=1)
    print(stable)
    stable.table().round(2)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert stable.q == 3 and stable.n_subsamples == 20
    assert set(stable.selected) <= set(cols)

The frequencies are statistics of the data, not estimates with standard
errors, and the bound is on the expected count of false selections, not a
statement about any one covariate. As with the path, a model refitted on
the chosen covariates is a fit after a selection.

The coefficients of these models are log hazard, odds or time ratios, which
have no unit, so the penalty does not depend on the unit of time. Lin and
Ying's are rates, and their penalty is made not to depend on it (above);
the parametric additive hazards models have no penalised fit, as a penalty
on their rates would. The fits beyond ``CoxPH``, its time-varying form and
the parametric PH, AFT and PO families do not take sampling weights ``w``
yet: the penalty's scale and the standardisation would both have to be
weighted, and they refuse them rather than ignore them.

.. jupyter-execute::

    from surpyval import AdditiveHazards, ProportionalOdds

    lin_ying = AdditiveHazards.fit(
        rossi['week'], rossi[cols], c=rossi['censored'], penalizer=0.02,
        l1_ratio=1.0)
    odds = ProportionalOdds.fit(
        rossi['week'], rossi[cols], c=rossi['censored'], penalizer=0.02,
        l1_ratio=1.0)
    pd.DataFrame({'excess hazard per week': lin_ying.params,
                  'log survival odds ratio': odds.params},
                 index=cols).round(5)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert lin_ying.maximum == odds.maximum == 'not proven'
    assert np.any(lin_ying.params == 0) and np.any(odds.params == 0)


Firth's penalty: Cox regression when a covariate separates the events
---------------------------------------------------------------------

Sometimes every event happens in one group: all the deaths are among the
treated patients, or every failure is on the units from one supplier.
Then the partial likelihood keeps rising as that group's hazard ratio
grows, the ordinary Cox estimate is infinite, and ``CoxPH.fit`` refuses the
data (it names the covariates and suggests ``fit(..., firth=True)``).
This is called *monotone likelihood*, or separation, and it is common in
small studies with a rare event. :doc:`Proof Record` states the condition.

``CoxPH.fit(..., firth=True)`` fits the model with Firth's penalty (Heinze and
Schemper 2001). In words: it adds a small term that grows very negative
as the information about a coefficient vanishes, which is exactly what
happens as a coefficient runs off to infinity, so the estimate stays
finite. Where the data do pin the coefficients down, the term is tiny and
the estimates barely move (it also removes the small-sample bias of the
ordinary estimates). In symbols, the fit maximises

.. math::

    \ell^*(\beta) = \ell(\beta) + \tfrac{1}{2} \log |I(\beta)|,

the partial log-likelihood :math:`\ell` plus half the log determinant of
its information :math:`I` (Jeffreys' prior). Ties are Breslow's, as in
R's ``coxphf``, and the fit agrees with ``coxphf`` to six digits.

Unlike the ridge and lasso fits above, Firth's fit comes with inference.
The standard errors are from the inverse of the information at the
estimate. The intervals and p-values are by default from the *profile
penalised likelihood*: they follow the likelihood's real, lopsided shape,
which under separation is flat on one side, where a Wald interval
(estimate plus or minus 1.96 standard errors) would be far too narrow on
that side. ``model.firth`` holds them with the Wald ones beside them, and
``likelihood_ratio_test()`` is the penalised likelihood-ratio test of
every coefficient being 0. ``profile=False`` skips the profile searches
and reports the Wald intervals and p-values.

.. jupyter-execute::

    import numpy as np
    from surpyval import CoxPH

    # Every death is in the group z1 = 1
    x_sep = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    c_sep = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1])
    Z_sep = np.array([[1, 0.5], [1, -1.2], [0, 0.3], [1, 0.8], [0, -0.4],
                      [1, 1.1], [1, -0.6], [0, 0.9], [0, 0.2], [1, -0.1]])
    firth = CoxPH.fit(x_sep, Z_sep, c=c_sep, firth=True)
    firth

.. jupyter-execute::

    firth.likelihood_ratio_test()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert firth.maximum == 'not proven', firth.maximum
    assert np.all(np.isfinite(firth.firth.upper))

``fit(..., firth=True)`` takes delayed entry ``tl`` (so start-stop rows, as
``Surv(start, stop, event)``), counts ``n`` and ``strata``. It refuses a
covariate the partial likelihood cannot estimate at all (a constant
column, say), since the penalty has no value there, and it does not take
weights ``w``. ``neg_ll()`` is the ordinary partial likelihood at the
Firth estimate.

A Firth fit gives no AIC or BIC: ``aic()``, ``bic()`` and ``aic_c()``
raise an error that says why. The fit maximises the penalised
likelihood, which is not a likelihood to compare models by, and at the
penalised estimate the ordinary likelihood is not at its maximum, so a
criterion from either would mislead. To compare models by AIC or BIC,
refit them with ``CoxPH.fit``; to ask whether the covariates matter, use
the penalised ``likelihood_ratio_test()``, as R's ``coxphf`` does. Under
separation that is the likelihood-ratio test to use: the ordinary fit it
would need is refused, though the test of an infinite estimate is
meaningful. ``p_values`` has the same test of each covariate alone.


Model Selection
---------------

With several competing models it is useful to compare them on information
criteria. AIC penalises log-likelihood by the number of parameters (favouring
simpler models); BIC additionally penalises by sample size (favouring even
simpler models with larger datasets). Lower is better for both. In surpyval
the parameter count :math:`k` is the number of *estimated* parameters — held
(``fixed``) parameters and the accelerated-life placeholder are not counted —
and the sample size of the BIC (and of AIC\ :sub:`c`) is the number of observed
failures: exact, left- and interval-censored, the same rule as for every other
model (see :ref:`information-criteria`), so a regression and the univariate
fit of the same data use the same sample size.

For the tires data, we can compare the three statistical regression families
with a Weibull baseline, and try a second baseline for AFT and PO:

.. jupyter-execute::

    from surpyval import WeibullAFT, WeibullPH, LogNormalAFT, LogisticPO
    from surpyval import PO
    from surpyval import Weibull

    models = {
        'WeibullPH':    WeibullPH.fit(x=x, Z=Z, c=c),
        'WeibullAFT':   WeibullAFT.fit(x=x, Z=Z, c=c),
        'WeibullPO':    PO(Weibull).fit(x=x, Z=Z, c=c),
        'LogNormalAFT': LogNormalAFT.fit(x=x, Z=Z, c=c),
        'LogisticPO':   LogisticPO.fit(x=x, Z=Z, c=c),
    }

    for name, m in models.items():
        print(f'{name:12s}  AIC={m.aic():6.2f}  BIC={m.bic():6.2f}')

The PH and AFT rows are identical — for a Weibull baseline they are the same
model (see `Accelerated Failure Time (AFT)`_). Proportional odds comes within
one AIC unit of them with either baseline, and the log-normal AFT is about
three units behind, so the choice of baseline matters here as much as the
choice of family. Differences of a unit or two are not meaningful — with 11
failures the data cannot separate these descriptions — so compare each family
at its best baseline before ruling it out, and let the purpose and the
diagnostics decide between close contenders.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _aic = {k: m.aic() for k, m in models.items()}
    assert np.isclose(_aic['WeibullPH'], _aic['WeibullAFT'])
    assert np.isclose(models['WeibullPH'].bic(), models['WeibullAFT'].bic())
    assert 0 < _aic['WeibullPO'] - _aic['WeibullPH'] < 1, _aic
    assert 0 < _aic['LogisticPO'] - _aic['WeibullPH'] < 1, _aic
    assert round(_aic['LogNormalAFT'] - _aic['WeibullPH']) == 3, _aic

A note of caution: AIC and BIC compare how well a model fits the *observed
data*, not whether the model's assumptions are correct. A PH model with a lower
AIC than a PO model does not mean PH is the "true" model — it means PH uses its
parameters more efficiently on this dataset. If the proportional hazards
assumption is violated (e.g. survival curves cross), a lower-AIC PH model can
still give misleading predictions. Goodness-of-fit diagnostics like
Schoenfeld residuals (for PH) or log-log survival plots should accompany any
model comparison. Information criteria are also only comparable between models
fitted to the same data by full likelihood. The semi-parametric models report
theirs on the likelihood they maximise -- ``CoxPH`` (as R's ``AIC(coxph)``),
``CoxFrailty``, ``ProportionalOdds`` and ``FineGray`` on their partial,
integrated, profile and weighted partial likelihoods, with :math:`k` their
coefficients and the BIC's sample size their events -- which compares models
of the same kind on the same data, such as two sets of covariates in a Cox
model, but not a Cox model with a parametric one. The Lin-Ying estimator and
Buckley-James have no likelihood at all. Compare across kinds on held-out
predictions instead (next section).

.. jupyter-execute::

    from surpyval import CoxPH
    from surpyval.datasets import load_rossi_static

    rossi = load_rossi_static()
    rossi['censored'] = 1 - rossi['arrest']  # arrest is 1 for an arrest
    cox_three = CoxPH.fit_from_df(rossi, x_col='week', c_col='censored',
                                  Z_cols=['fin', 'age', 'prio'])
    cox_two = CoxPH.fit_from_df(rossi, x_col='week', c_col='censored',
                                Z_cols=['age', 'prio'])
    for name, m in [('fin + age + prio', cox_three), ('age + prio', cox_two)]:
        print(f'{name:17s} log-lik={m.log_likelihood:8.3f}  '
              f'AIC={m.aic():8.3f}  BIC={m.bic():8.3f}')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    # R: AIC(coxph(Surv(week, arrest) ~ fin + age + prio, rossi))
    assert abs(cox_three.aic() - 1327.714050768831) < 1e-6
    assert cox_three.aic() < cox_two.aic()

Validating a survival predictor
-------------------------------

Information criteria compare models on the data they were fit to. To judge how
well a model *predicts*, score it on held-out data. Two right-censored-standard
metrics live in :mod:`surpyval.metrics.validation` (importable from
``surpyval.metrics``). They take a matrix of predicted survival probabilities,
so they work for any model; ``survival_probability`` builds that matrix from
any regression model here and from the ``surpyval.ml`` tree and forest (see
:doc:`comparison_and_validation`). A DataFrame of covariates is passed to
the model's ``sf`` as it is, so a model fitted with ``fit_from_df`` (named
columns or a ``formula``, string levels included) is scored from one; a row
with a missing covariate scores ``nan`` (see :ref:`missing-values`).

Both handle censoring by inverse-probability-of-censoring weighting (IPCW), so
a subject censored before the horizon does not silently bias the score. The
censoring distribution is the reverse Kaplan-Meier with an event taken to come
before a censoring at the same time, and an event at :math:`x_i` is weighted by
:math:`1/\hat G(x_i-)`, as in R's ``pec``. Without ties between event and
censoring times the numbers equal scikit-survival's; with such ties they differ
slightly, because scikit-survival weights the event by :math:`1/\hat G(x_i)`. A
score that would need :math:`\hat G` where a separate training set's estimate
has fallen to zero (a horizon past its censoring support) is ``nan``.

- The **Brier score** ``BS(t)`` is the weighted mean squared error between the
  predicted survival ``S(t | Z)`` and the survival indicator; the **integrated
  Brier score** (IBS) averages it over a time grid. Lower is better; a useful
  model scores below the marginal Kaplan-Meier reference.
- The **time-dependent AUC** (Uno's cumulative/dynamic estimator) measures
  discrimination as a function of the horizon — the probability that a subject
  who has failed by ``t`` was assigned a higher risk than one still event-free.
  0.5 is chance, 1.0 is perfect.

The helper :func:`~surpyval.metrics.validation.survival_probability` builds the predicted
survival matrix ``S(times | Z_i)`` from a fitted model. We fit a Cox model on a
training set and score it on an independent test set:

.. jupyter-execute::

    from surpyval import CoxPH, KaplanMeier
    from surpyval.metrics import (
        survival_probability, brier_score, integrated_brier_score, auc_td,
    )

    def make(seed, n=600):
        r = np.random.default_rng(seed)
        Z = r.normal(0, 1, (n, 2))
        t = r.exponential(1.0 / np.exp(1.2 * Z[:, 0] - 0.8 * Z[:, 1]))
        cens = r.exponential(np.median(t) * 3)
        return np.minimum(t, cens), (cens < t).astype(int), Z

    x_tr, c_tr, Z_tr = make(1)
    x_te, c_te, Z_te = make(2)
    cox = CoxPH.fit(x=x_tr, Z=Z_tr, c=c_tr)

    times = np.quantile(x_te[c_te == 0], [0.25, 0.5, 0.75])
    S = survival_probability(cox, Z_te, times)

    _, bs = brier_score(x_te, c_te, S, times, x_train=x_tr, c_train=c_tr)
    ibs = integrated_brier_score(x_te, c_te, S, times, x_train=x_tr, c_train=c_tr)
    _, auc = auc_td(x_te, c_te, 1 - S, times)
    print('Brier score :', np.round(bs, 3))
    print('IBS         :', round(ibs, 3))
    print('AUC         :', np.round(auc, 3))

The AUC around 0.8 shows the two covariates discriminate well. To see that the
IBS is meaningful, compare it against the marginal Kaplan-Meier — a model that
ignores the covariates entirely. The Cox model should score lower:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all((auc > 0.75) & (auc < 0.85)), auc

.. jupyter-execute::

    km = KaplanMeier.fit(x_tr, c_tr)
    S_km = np.tile([km.sf([t])[0] for t in times], (len(x_te), 1))
    ibs_km = integrated_brier_score(
        x_te, c_te, S_km, times, x_train=x_tr, c_train=c_tr
    )
    print(f'IBS  Cox = {ibs:.3f}   marginal KM = {ibs_km:.3f}')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert ibs < ibs_km

How sure are the scores, and is one model really better?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Brier score or an AUC from a few hundred subjects is itself an estimate:
another test set would give a different number. Before saying that one model
predicts better than another, ask whether the gap is larger than that noise.
:func:`~surpyval.metrics.validation.score_predictions` answers both questions.
It gives each score with a standard error and a confidence interval, and, when
two or more models are scored on the same subjects, the difference between
each pair with its own interval and a p-value. Because both models are scored
on the same people, the comparison is *paired*: much of the noise is shared and
cancels, so a difference can be clear even when the two models' intervals
overlap.

.. jupyter-execute::

    from surpyval.metrics import score_predictions

    result = score_predictions(
        x_te, c_te, {"marginal KM": S_km, "Cox": S}, times
    )
    result.scores.round(4)

.. jupyter-execute::

    result.comparisons.round(4)

Each row of ``comparisons`` is "model minus reference": a negative Brier or
IBS difference and a positive AUC difference favour the model. Here the Cox
model's integrated Brier score is clearly lower than the Kaplan-Meier curve's,
and the AUC of the curve, which ranks nobody, is 0.5.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    ibs_row = result.comparisons.query("metric == 'ibs'").iloc[0]
    assert ibs_row.difference < 0 and ibs_row.p_value < 0.001

How the standard errors are worked out: each score is an average over the
subjects of an IPCW term, so it moves by a known amount when one subject is
added or removed, its *influence function* :math:`\mathrm{IF}_i`. The censoring
weights :math:`1/\hat G` are estimated too, and the influence function
includes how each subject moves :math:`\hat G` (the Kaplan-Meier of the
censoring times, through its Nelson-Aalen expansion). Then

.. math::
    \mathrm{se} = \frac{\mathrm{sd}(\mathrm{IF})}{\sqrt n}, \qquad
    \mathrm{se}(A - B) = \frac{\mathrm{sd}(\mathrm{IF}^A - \mathrm{IF}^B)}{\sqrt n},

the interval is :math:`\text{estimate} \pm z_{1-\alpha/2}\,\mathrm{se}`
(clipped to :math:`[0, 1]`), and the test of no difference is the Wald test
:math:`2\Phi(-|A - B| / \mathrm{se}(A - B))`. For the AUC this is Blanche,
Dartigues and Jacqmin-Gadda's (2013) influence function, as R's
``timeROC(iid = TRUE)``; for the Brier score, Gerds and Schumacher's, as
``riskRegression::Score(se.fit = TRUE)``; the IBS combines the Brier scores'
with the same trapezoid weights as its estimate. The numbers agree with
``Score`` to rounding (with and without tied times) and with ``timeROC`` on
data without tied event times. The censoring distribution is estimated from
the scored data, as ``Score`` does; there is no ``x_train`` here.

Is each predicted distribution right? The PIT and D-calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A model that gives every subject their own survival curve can be checked
with one simple idea. Read each subject's own predicted CDF at what
actually happened to them, :math:`u_i = F_i(x_i)`: the predicted chance of
failing by the time they did. If the predictions are right, these numbers
are spread evenly between 0 and 1, whatever the subjects' covariates: a
tenth below 0.1, a tenth between 0.1 and 0.2, and so on. Too many near 0
and 1 means the predicted curves are too narrow; a pile in the middle
means they are too wide; more on one side means they are shifted. This is
the *probability integral transform* (PIT) histogram. Note it is the CDF
*at* the outcome, not a quantile.

A subject censored at :math:`x_i` has not failed yet, so all that is known
is :math:`u_i > F_i(x_i)`. If the model is right their :math:`u` is equally
likely to be anywhere in :math:`(F_i(x_i), 1]`, so their weight is spread
evenly over that range. That is *D-calibration* (Haider, Hoehn, Davis and
Greiner, 2020). The test compares each of ``B`` equal bins with the
:math:`N/B` it should hold, by Pearson's chi-square on :math:`B - 1`
degrees of freedom.

:func:`~surpyval.metrics.d_calibration` takes a fitted model (with ``Z=``
for one with covariates: any model whose ``sf(x, Z)`` pairs times with
rows, including the forests and joint models) or, from any other source
such as a neural network, the predicted CDFs at the outcomes as ``F=``:

.. jupyter-execute::

    from surpyval.metrics import d_calibration

    dcal_cox = d_calibration(x_te, c_te, model=cox, Z=Z_te)
    print(dcal_cox)

    # A Cox model that leaves out the second covariate
    cox_1 = CoxPH.fit(x=x_tr, Z=Z_tr[:, :1], c=c_tr)
    dcal_1 = d_calibration(x_te, c_te, model=cox_1, Z=Z_te[:, :1])
    print(f"one covariate: p = {dcal_1.p_value:.3f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert dcal_cox.p_value > 0.01 and dcal_1.p_value > 0.01

Both pass, and that is the lesson. The model without the second covariate
spreads its predictions too widely for each subject, yet across subjects
its :math:`u` values are still close to even, because its curves are
right on average. **Calibration is not sharpness**: report it with a
score of how informative the predictions are (the Brier score, the AUC or
the concordance). A model that predicts the same curve for everyone can be
perfectly calibrated and useless.

.. jupyter-execute::

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    dcal_cox.plot(ax=ax);

Three things to know:

- **With censoring the default test is conservative.** Spreading a
  censored subject's weight gives each bin its expected share instead of
  one random count, so the bins vary less than the chi-square assumes. In
  400 simulated data sets under the true model the 5% test rejected 5.25%
  with no censoring, 1% with 30% censored and none with 82% censored: a
  model it rejects is badly off, but passing is weaker evidence than the
  p-value suggests. ``randomise=True`` draws each censored subject's
  :math:`u` at random from its range instead, and the test then holds its
  level (3.75% to 5.25% in the same simulation); set ``seed`` to repeat it.
- **Jumps in the predicted CDF.** For discrete outcomes, or a step-function
  model scored on the data it was fitted to, :math:`u` is not uniform even
  for a right model. ``randomise=True`` also draws each outcome's :math:`u`
  between the CDF just below and at the outcome (the randomised PIT).
- **Independent subjects.** Repeated forecasts of one unit (at several
  ages or horizons) are not independent, and the p-value is then too
  small. Pass each forecast's horizon as ``by=`` for a histogram and test
  per horizon, each of independent subjects.

Mapping predictions through the observed PIT distribution to correct them
(recalibration) is not offered.

"At least this long", with a guarantee: conformal lower bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A model's own 10% quantile for a unit says "90% of units like this one
last at least this long", but only if the model is right. A conformal
lower bound makes the same promise whether the model is right or not, by
checking the model on units it was not fitted to.

The idea in words. Split the data once: fit the model on one part, and
keep the other part, the *calibration* units, aside. For each calibration
unit, read the model's own predicted CDF at its time, :math:`u_i =
F_i(x_i)`. If the model were right, a tenth of these would fall below
0.1. Whatever the model, the calibration units show how many actually
do, so take the level :math:`\eta` that only a share :math:`\alpha` of
them fall below. Each new unit's bound is the time at which *its own*
predicted CDF reaches :math:`\eta`, :math:`L = Q(\eta \mid Z)`. A model
that is too optimistic gets a lower :math:`\eta`, and so lower bounds; a
good one gets :math:`\eta` close to :math:`\alpha`, and bounds close to
its own quantiles. With :math:`n` calibration units, :math:`\eta` is the
:math:`\lfloor \alpha (n + 1) \rfloor`-th smallest :math:`u_i`: plain
split conformal prediction (Vovk, Gammerman and Shafer, 2005; Lei et al.,
2018).

**What is guaranteed, and what is not.** *Marginal* coverage: over new
units drawn like the calibration units, at least :math:`1 - \alpha` of
them outlive their bounds, in finite samples and whatever the model. It
is not a promise for each kind of unit: one group may be covered more
often and another less, averaging to :math:`1 - \alpha`. It needs the new
units and the calibration units to come from the same population; it
breaks if the population drifts.

**Censoring.** A unit censored at :math:`x_i` lasted at least
:math:`x_i`, so :math:`F_i(x_i)` is at most what its :math:`u` would have
been at its failure. The default, ``method="observed"``, uses those values
as they are. That can only lower :math:`\eta`, so the guarantee still
holds exactly, but the bounds are lower than they need be when many units
are censored before their :math:`\alpha` quantile (the conservative bound
of Candès, Lei and Ren, 2023, with the observed times). Censoring after
that point makes no difference. ``method="ipcw"`` instead weights each
failure by the inverse of its chance of being seen, :math:`1 / G(x_i-)`
from the Kaplan-Meier of the censoring times: tighter bounds, but coverage
only close to :math:`1 - \alpha`, and only if censoring does not depend on
the covariates or the life.

Below, the true lives are Weibull with a shape of 0.7 (an early-failure
pattern) and one covariate. An Exponential proportional hazards model, the
wrong family, is too optimistic early in life: its own 10% quantiles are
outlived by far fewer than 90% of new units. Calibrated on 300 held-out
units, a quarter of them censored, the conformal bounds are outlived by
90%:

.. jupyter-execute::

    import numpy as np
    from surpyval import ExponentialPH, WeibullPH
    from surpyval.metrics import conformal_lower_bound

    def units(seed, n):
        r = np.random.default_rng(seed)
        Z = r.normal(0, 1, (n, 1))
        t = 1000 * r.weibull(0.7, n) * np.exp(-0.4 * Z[:, 0])
        return Z, t

    def censor(t, seed):
        cens = np.random.default_rng(seed).uniform(0, 4000, len(t))
        return np.minimum(t, cens), (cens < t).astype(int)

    Z_fit, t_fit = units(1, 300)    # fit on these
    Z_cal, t_cal = units(2, 300)    # calibrate on these
    x_fit, c_fit = censor(t_fit, 4)
    x_cal, c_cal = censor(t_cal, 3)
    Z_new, t_new = units(5, 10000)  # new units, lives known

    wrong = ExponentialPH.fit(x=x_fit, Z=Z_fit, c=c_fit)
    own = wrong.qf(np.full(len(t_new), 0.1), Z_new)
    bound = conformal_lower_bound(wrong, x_cal, c_cal, Z=Z_cal, alpha=0.1)
    print(bound)
    print(f"outlive the model's own 10% quantiles: {np.mean(t_new >= own):.3f}")
    print(f"outlive the conformal bounds:          "
          f"{np.mean(t_new >= bound.lower(Z_new)):.3f}")

    right = WeibullPH.fit(x=x_fit, Z=Z_fit, c=c_fit)
    print(f"right model's level: "
          f"{conformal_lower_bound(right, x_cal, c_cal, Z=Z_cal).level:.3f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.mean(t_new >= own) < 0.85
    assert 0.88 < np.mean(t_new >= bound.lower(Z_new)) < 0.93

The wrong model's level drops to about 0.035, so each unit's bound is
its own predicted 3.5% quantile, and the bounds become honest. The right
model needs almost no correction: its level is close to 0.1.

It takes any fitted model with a CDF: ``ff(x)`` for a model without
covariates, or ``sf(x, Z)`` paired with rows for one with them (the
regression families, ``CoxPH``, the survival trees and forests, joint
models). Bounds come from the model's ``qf`` where it has one and are
found from its CDF otherwise. Three things to know:

- **The calibration units must be new to the model.** Calibrating on the
  data the model was fitted to makes it look better than it is, and the
  guarantee is lost.
- **Enough units.** :math:`\alpha = 0.1` needs at least 9 calibration
  units (:math:`1/\alpha - 1`), or every bound is 0, with a warning.
- **Where the model's CDF never reaches the level**, for example a Cox
  model beyond its last failure, the bound is ``inf``: the model has
  nothing to say there. The guarantee counts such units as not covered,
  so it still holds, but those bounds are not usable.

Right censoring only: left and interval-censored calibration units are
refused, since a lower bound needs a time each unit is known to have
lasted.

Concordance
~~~~~~~~~~~

Harrell's concordance index is the fraction of comparable pairs of subjects
that a risk score ranks in the right order (the one that failed first has the
higher score), with 0.5 for chance and 1 for perfect; the pair and tie rules
are on the :doc:`regression analysis` page. Two deaths at the same time are
not a pair by default (Therneau's convention, as R's ``survival`` and
lifelines); ``ties="harrell"`` counts them, as Harrell's original definition
does. Every regression model but the quantile and mixed-effects ones, and a
``CoxPH`` fit of inspected or right-truncated units, has a
``concordance`` method: with no arguments it scores the data the model was
fitted to, and given ``x``, ``c`` and ``Z`` it scores those, such as a test
set. For any other score there is
:func:`surpyval.metrics.concordance_index(x, c, risk) <surpyval.metrics.concordance.concordance_index>`,
where the scores are *mortality-like* — higher means expected to fail
earlier. For a proportional hazards model the linear predictor
:math:`\beta'Z` is exactly such a score, and it is the one ``CoxPH`` uses:

.. jupyter-execute::

    from surpyval.metrics import concordance_index

    print('C, Cox on the training set: %.3f' % cox.concordance())
    print('C, Cox on the test set    : %.3f' % cox.concordance(x_te, c_te, Z_te))
    print('C, a random score         : %.3f' % concordance_index(
        x_te, c_te, np.random.default_rng(0).normal(size=len(x_te))))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert cox.concordance(x_te, c_te, Z_te) == concordance_index(
        x_te, c_te, Z_te @ cox.beta)

For proportional odds, where a higher linear predictor means a *longer* life,
negate it first; for any model, the predicted failure probability
:math:`1 - S(t \mid Z)` at a fixed time is also a valid risk score. The
``concordance`` method makes that choice for each family (the linear
predictor for Cox, Buckley-James, the rank fit, the frailty models and the Lin-Ying additive
model; the mean of the cumulative hazard over the ages of failure for Aalen's additive model
and Cox-Aalen; the cumulative hazard at the median time scored for the parametric families,
which ranks exactly as the linear predictor with its sign). The pairs are counted in
:math:`O(n \log n)`, so 50,000 subjects take a fraction of a second.
Concordance only measures ranking; pair it with the Brier score, which also
checks that the predicted probabilities are right.

A C from a test set of a few dozen subjects is itself uncertain.
``concordance`` gives it a standard error and a confidence interval
(R's ``survival::concordance`` variance), and ``weighting="uno"`` with a
horizon ``tau`` gives Uno's C, which weights each pair against the censoring
so that the answer does not depend on how long follow-up was. To ask whether
one model ranks better than another on the same subjects use
``compare_concordance``, which accounts for the two C's sharing their
subjects:

.. jupyter-execute::

    from surpyval.metrics import compare_concordance

    print(cox.concordance(x_te, c_te, Z_te).summary())
    print(cox.concordance(x_te, c_te, Z_te, weighting="uno",
                          tau=float(np.median(x_te))).summary())
    compare_concordance(x_te, c_te, Z_te @ cox.beta, Z_te[:, 0] * cox.beta[0])

Survival trees and random survival forests (beta)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When you do not know how the covariates act — thresholds, interactions, effects
that only appear in combination — a tree-based predictor can find the structure
itself. ``SurvivalTree`` recursively splits the data on one covariate at a time
and fits a survival model in each leaf; ``RandomSurvivalForest`` averages many
trees grown on bootstrap resamples. Both live in ``surpyval.ml`` (see
:doc:`surpyval.ml`). The theory is in the :doc:`regression analysis` page.

The simulated data below have a risk that depends on an *interaction*: units
fail faster only when :math:`z_0 > 0.5` **and** :math:`z_1 < 0.5`; the third
covariate is noise. A single shallow tree, allowed to consider every covariate
at each split (``n_features_split='all'``), finds the interaction on its own.
The tree ``kind`` couples the split rule with the leaf model:
``'non-parametric'`` uses the log-rank statistic and Nelson-Aalen leaves for
observed, right-censored and left-truncated data, and its score form under the
pooled Turnbull estimate, with Turnbull leaves, for left- and interval-censored
and right-truncated data (with any truncation); ``'weibull'`` (the default)
and ``'exponential'`` use a likelihood split and parametric leaves. Every kind
accepts every kind of censoring and truncation; the parametric ones need an
optimiser at each candidate split when there is left or interval censoring or
truncation, at a much higher computational cost:

.. jupyter-execute::

    from surpyval.ml import SurvivalTree, RandomSurvivalForest

    def make_tree_data(seed, n=300):
        r = np.random.default_rng(seed)
        Z = r.uniform(0, 1, (n, 3))
        risky = (Z[:, 0] > 0.5) & (Z[:, 1] < 0.5)     # an interaction
        t = 10 * r.weibull(1.5, n) * np.exp(-1.5 * risky / 1.5)
        cens = r.uniform(5, 25, n)
        return np.minimum(t, cens), (cens < t).astype(int), Z

    xt_tr, ct_tr, Zt_tr = make_tree_data(1)
    xt_te, ct_te, Zt_te = make_tree_data(2)

    np.random.seed(0)          # trees draw their candidate features at random
    tree = SurvivalTree.fit(x=xt_tr, Z=Zt_tr, c=ct_tr, max_depth=2,
                            kind='non-parametric', n_features_split='all')
    print(tree)
    print('S(5), risky unit   :', tree.sf([5.0], [0.9, 0.1, 0.5]).round(3))
    print('S(5), ordinary unit:', tree.sf([5.0], [0.1, 0.9, 0.5]).round(3))

The root splits on :math:`z_0` near 0.5, and the right-hand branch then splits
on :math:`z_1` near 0.5 — the interaction, recovered without being specified.
Printing a tree shows each split, the left branch (``<=``) and then the right
(``>``) with its subtree indented under it, and each leaf's model. Fitted from
arrays, the covariates are named by their column of ``Z`` (``Z0``, ``Z1``,
...); a tree or forest fitted from a DataFrame keeps the column names as
``feature_names`` and uses them instead (see below).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    root = tree._root
    assert root.split_feature_index == 0
    assert abs(root.split_feature_value - 0.5) < 0.15
    assert root.right_child.split_feature_index == 1
    assert abs(root.right_child.split_feature_value - 0.5) < 0.15

A forest averages many such trees, each grown on a bootstrap sample and
considering a random subset of ``n_features_split`` covariates at each split.
Its ``sf(x, Z)``, like a tree's, pairs row ``i`` of a covariate matrix with
the time ``x[i]``, exactly as the regression models do (one row is used at
every time, one time for every row, and any other count is refused);
``grid=True`` gives every time for every row instead — one row per covariate
row, one column per time, a survival curve per subject. (Before 0.24 the grid
was the default for a matrix; pass ``grid=True`` for that result.) Its
``score(x, Z, c)``
is the concordance of its mortality score (with the same ``ties`` option and
default as ``concordance_index``). Trees and forests follow the
package's :ref:`missing-value rule <missing-values>`: a row with a missing covariate is
dropped at fit time, with one warning giving the count, and predicts ``nan``
(it is not sent down either branch of a split). The trees are grown one after
another; ``n_jobs=-1`` grows them in parallel on every core, and given a
``random_state`` gives the same forest. On held-out data it is compared with a
Cox model on the same metrics:

.. jupyter-execute::

    np.random.seed(0)
    rsf = RandomSurvivalForest.fit(x=xt_tr, Z=Zt_tr, c=ct_tr, n_trees=10,
                                   max_depth=3, n_features_split=2,
                                   kind='non-parametric')
    print('forest sf paired    :', rsf.sf(xt_te[:4], Zt_te[:4]).shape)
    print('forest sf grid shape:',
          rsf.sf([3.0, 6.0], Zt_te[:4], grid=True).shape)

    cox_t = CoxPH.fit(x=xt_tr, Z=Zt_tr, c=ct_tr)
    grid = np.array([3.0, 6.0, 9.0])
    scores = {}
    for name, m in [('forest', rsf), ('Cox', cox_t)]:
        S_m = survival_probability(m, Zt_te, grid)
        ibs_m = integrated_brier_score(xt_te, ct_te, S_m, grid,
                                       x_train=xt_tr, c_train=ct_tr)
        C = rsf.score(xt_te, Zt_te, ct_te) if m is rsf else \
            m.concordance(xt_te, ct_te, Zt_te)
        scores[name] = ibs_m, C
        print(f'{name:6s}  IBS = {ibs_m:.3f}   C = {C:.3f}')

With ten shallow trees the forest already edges out a Cox model that cannot
represent the interaction; more and deeper trees usually widen the gap, at a
proportional cost in time. Setting ``kind='weibull'`` (the default) gives
parametric leaves and handles left and interval censoring and truncation. On
observed and right-censored data like these its split search costs the same
order as the log-rank's, because each candidate child's Weibull maximum
likelihood is found directly (the scale in closed form, the shape from the
one-dimensional profile likelihood, every child of a node in one pass); its
leaves are Weibull fits, all of a tree's found together as the tree is grown.
The log-rank split of a large node is scored from sorted counts, so a
non-parametric forest's cost grows as :math:`n \log n`, not :math:`n^2`.
With left or interval censoring or truncation every
candidate needs an optimiser, and it is much slower. Fitted trees and forests
serialise like every other model (next section).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert scores['forest'][0] < scores['Cox'][0], scores     # IBS
    assert scores['forest'][1] > scores['Cox'][1], scores     # C

A forest can also be validated without held-out data. Each tree is grown
without about a third of the rows, so every row can be scored by the trees
that never saw it. ``oob_log_likelihood()`` does this with the row's full
likelihood — the density for an observed failure, :math:`S(x)` for a
right-censored row, :math:`F(x)` for a left-censored one,
:math:`S(x_l) - S(x_r)` for an interval, each over the truncation
probability — and returns the mean per observation, so higher is better and
it works for every kind of censoring and truncation (the concordance needs
event times that can be ordered). A non-parametric leaf is a step function,
which puts no probability exactly at a time it did not see, so for this score
its survival curve is joined linearly between its drops and continued past
the last one with its average hazard. That makes its density a density per
unit of time, on the same scale as a parametric leaf's, so forests of different
``kind`` can be compared. ``feature_importances(random_state=...)`` shuffles
one covariate at a time among the out-of-bag rows and reports how much the
score drops, as a ``pandas.Series`` keyed by covariate name. With very few
trees a row can land only in leaves that give it zero probability, which makes
the score :math:`-\infty`; both methods then warn with the number of such rows,
and the importances are computed over the rows scored before and after each
shuffle. More trees, or ``kind="exponential"``, remove the problem. Here the forest
is fitted with ``fit_from_df``, so the names are the DataFrame's columns:

.. jupyter-execute::

    import pandas as pd

    df_tr = pd.DataFrame(Zt_tr, columns=['z0', 'z1', 'z2'])
    df_tr['time'], df_tr['censored'] = xt_tr, ct_tr

    oob = {}
    for depth in [0, 3]:                  # depth 0: every tree is one leaf
        np.random.seed(0)
        rsf_oob = RandomSurvivalForest.fit_from_df(
            df_tr, x_col='time', c_col='censored',
            Z_cols=['z0', 'z1', 'z2'], n_trees=30, max_depth=depth,
            n_features_split=2, kind='non-parametric')
        oob[depth] = rsf_oob.oob_log_likelihood()
        print(f'max_depth={depth}: OOB log-likelihood {oob[depth]:.3f}')
    importance = rsf_oob.feature_importances(random_state=1)
    print(importance.round(3))

The splits raise the out-of-bag log-likelihood above that of the pooled
estimate, and the two covariates of the interaction carry the importance
while the noise covariate :math:`z_2` has almost none. A row that happens to
be in every tree's sample has no out-of-bag score; it is left out, with a
warning giving the count. A restored forest keeps no training data, so these
methods need the fitted one.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert oob[3] > oob[0] + 0.05, oob
    assert importance['z0'] > 0.05 and importance['z1'] > 0.05, importance
    assert abs(importance['z2']) < min(importance['z0'],
                                       importance['z1']) / 3, importance

Because the score is a likelihood, it validates forests on data that
concordance cannot handle. Below, units are only inspected every two time
units, so every failure is interval censored (or left censored, before the
first inspection, or right censored, still running at the last); units with
:math:`z_0 > 0.5` wear out about twice as fast. A non-parametric forest splits
such data with the log-rank scores of the pooled Turnbull estimate:

.. jupyter-execute::

    r_ic = np.random.default_rng(5)
    Z_ic = r_ic.uniform(0, 1, (200, 3))
    T_ic = 10 * r_ic.weibull(1.5, 200) * np.where(Z_ic[:, 0] > 0.5, 0.5, 1.0)
    inspections = np.arange(0.0, 22.0, 2.0)
    k_ic = np.minimum(np.searchsorted(inspections, T_ic),
                      inspections.size - 1)
    c_ic = np.where(k_ic == 1, -1, np.where(T_ic > 20, 1, 2))
    x_ic = [inspections[j] if cj == -1 else 20.0 if cj == 1
            else [inspections[j - 1], inspections[j]]
            for j, cj in zip(k_ic, c_ic)]

    oob_ic = {}
    for depth in [0, 2]:
        np.random.seed(0)
        rsf_ic = RandomSurvivalForest.fit(
            x=x_ic, Z=Z_ic, c=c_ic, n_trees=30, max_depth=depth,
            n_features_split=2, kind='non-parametric')
        oob_ic[depth] = rsf_ic.oob_log_likelihood()
        print(f'max_depth={depth}: OOB log-likelihood {oob_ic[depth]:.3f}')
    importance_ic = rsf_ic.feature_importances(random_state=1)
    print(importance_ic.round(3))

Again the splits beat the pooled Turnbull estimate out of bag, and the
importance falls on :math:`z_0` alone (``Z0``: this forest was fitted from
arrays).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert set(c_ic) == {-1, 1, 2}
    assert oob_ic[2] > oob_ic[0] + 0.02, oob_ic
    assert importance_ic['Z0'] > 0.02, importance_ic
    assert importance_ic['Z0'] > 3 * np.abs(importance_ic.iloc[1:]).max(), \
        importance_ic

Both the tree and the forest take ``random_state``: ``None`` (the default)
draws the bootstrap samples and the candidate covariates from NumPy's global
generator, so ``np.random.seed`` reproduces them as above, while a seed gives
the fit a stream of its own that leaves the global one alone.

Conditional-inference trees
~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default a node takes the best cut over every covariate it considers
(``selection='greedy'``). A continuous covariate offers a cut between every
pair of its values where a two-valued one offers one, so by chance alone its
best cut tends to look better: greedy search prefers covariates with many
values whether or not they matter, and it always finds a split to make.
``selection='ctree'`` chooses the covariate first, by a p-value that allows
for the number of cuts each covariate had to choose from, and splits only if
the smallest p-value, multiplied by the number of covariates tested
(Bonferroni), is below ``alpha_split`` (0.05 by default); the cut on that
covariate is then chosen as usual. The theory is in
:doc:`regression analysis`. It works with every ``kind`` and every kind of
censoring.

Below, a two-valued covariate :math:`z_0` shortens life by 30% and three
continuous covariates are noise. Over 40 simulated data sets, each tree
makes one split (``max_depth=1``); then the same again with no effect at
all:

.. jupyter-execute::

    def make_mixed_data(seed, effect, n=150):
        r = np.random.default_rng(seed)
        Z = np.column_stack([r.integers(0, 2, n), r.uniform(0, 1, (n, 3))])
        t = 10 * r.weibull(1.5, n) * np.where(Z[:, 0] == 1, effect, 1.0)
        cens = r.uniform(3, 25, n)
        return np.minimum(t, cens), (cens < t).astype(int), Z

    tallies = {}
    for effect in [0.7, 1.0]:
        tally = {'greedy': [0, 0, 0], 'ctree': [0, 0, 0]}
        for seed in range(40):
            xm, cm, Zm = make_mixed_data(seed, effect)
            for selection in tally:
                tm = SurvivalTree.fit(x=xm, Z=Zm, c=cm, max_depth=1,
                                      kind='non-parametric',
                                      n_features_split='all',
                                      selection=selection)
                j = getattr(tm._root, 'split_feature_index', None)
                tally[selection][2 if j is None else int(j > 0)] += 1
        tallies[effect] = tally
        print(f'effect {effect}:')
        for selection, (on_z0, on_noise, none) in tally.items():
            print(f'  {selection:6s}  split on z0: {on_z0:2d}   on noise: '
                  f'{on_noise:2d}   no split: {none:2d}')

With the effect, greedy search splits on a noise covariate in 18 of the 40
data sets, ctree in 3; ctree declines to split in 15, where the evidence
does not reach the 5% level. Without an effect, greedy search always splits
(39 times on noise), while ctree leaves 38 of the 40 trees as a single leaf,
close to the 95% its level promises.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert tallies[0.7]['greedy'] == [22, 18, 0], tallies
    assert tallies[0.7]['ctree'] == [22, 3, 15], tallies
    assert tallies[1.0]['greedy'][2] == 0 and tallies[1.0]['greedy'][1] == 39
    assert tallies[1.0]['ctree'][2] == 38, tallies

A conditional-inference tree also needs no depth limit: it stops where the
data show no further effect. On the interaction data from above it grows
exactly the two splits of the interaction, and each split keeps the
adjusted p-value that chose it (``p_value``). In a forest, stopping early
keeps the trees from fitting noise:

.. jupyter-execute::

    ctree = SurvivalTree.fit_from_df(df_tr, x_col='time', c_col='censored',
                                     Z_cols=['z0', 'z1', 'z2'],
                                     kind='non-parametric',
                                     n_features_split='all',
                                     selection='ctree')
    print(ctree)

    oob_sel = {}
    for selection in ['greedy', 'ctree']:
        rsf_sel = RandomSurvivalForest.fit(
            x=xt_tr, Z=Zt_tr, c=ct_tr, n_trees=30, n_features_split=2,
            kind='non-parametric', selection=selection, random_state=0)
        oob_sel[selection] = rsf_sel.oob_log_likelihood()
        print(f'{selection:6s} forest: OOB log-likelihood '
              f'{oob_sel[selection]:.3f}')

The unrestricted greedy trees grow until their leaves are too small to
split, and the forest built from them scores a little lower out of bag than
the one built from conditional-inference trees.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    root = ctree._root
    assert root.split_feature_index == 0 and root.p_value < 0.05
    assert root.right_child.split_feature_index == 1
    assert not hasattr(root.left_child, 'split_feature_index')
    assert not hasattr(root.right_child.left_child, 'split_feature_index')
    assert not hasattr(root.right_child.right_child, 'split_feature_index')
    assert oob_sel['ctree'] > oob_sel['greedy'], oob_sel

Truncated data are split the same way. Below, a failure is recorded only if
it happened before the unit's truncation time (retrospective sampling, so long
lives are under-represented), and that time comes later for units with
:math:`z_1 > 0.5`, which therefore show longer recorded lives although
:math:`z_1` has no effect on survival; :math:`z_0 > 0.5` halves the life. A
truncated unit's score is that of its likelihood given its window, so the tree
splits on :math:`z_0` and not on :math:`z_1`, and its Turnbull leaves
estimate the untruncated survival (at :math:`t = 3`, 0.848 and 0.628 for the
true distributions):

.. jupyter-execute::

    r_rt = np.random.default_rng(0)
    Z_rt = r_rt.uniform(0, 1, (400, 3))
    T_rt = 10 * r_rt.weibull(1.5, 400) * np.where(Z_rt[:, 0] > 0.5, 0.5, 1.0)
    tr_rt = r_rt.uniform(2, 20, 400) + 10 * (Z_rt[:, 1] > 0.5)
    seen = T_rt <= tr_rt                  # the units we get to see
    tree_rt = SurvivalTree.fit(x=T_rt[seen], Z=Z_rt[seen], tr=tr_rt[seen],
                               kind='non-parametric', n_features_split='all',
                               selection='ctree')
    print(tree_rt)
    s_rt = tree_rt.sf(3.0, [[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]])
    print('S(3), z0 = 0.2 and 0.8:', s_rt.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert tree_rt._root.split_feature_index == 0
    assert not hasattr(tree_rt._root.left_child, 'split_feature_index')
    assert not hasattr(tree_rt._root.right_child, 'split_feature_index')
    assert abs(s_rt[0] - 0.848) < 0.05 and abs(s_rt[1] - 0.628) < 0.05, s_rt

The likelihood kinds (``'weibull'`` and ``'exponential'``) can also stop on
the size of the gain itself. Their split is chosen by the rise in the working
model's maximised log-likelihood, and noise always gives some rise, so by
default a tree keeps splitting until ``min_leaf_samples`` or
``min_leaf_failures`` stops it: what a forest of deep trees wants, but not a
tree used on its own. ``min_split_gain`` sets the least gain (in
log-likelihood units) a split must make: a number, ``'aic'`` (the kind's
degrees of freedom :math:`k`, 1 for the exponential and 2 for the Weibull: the
split must lower Akaike's criterion) or ``'bic'`` (:math:`k \log(d) / 2`, with
:math:`d` the node's failures). ``'aic'`` is the recommended setting for a
single tree. Neither is a test -- each split is the best of many cuts, so
noise clears the AIC penalty more often than once in a while -- and
``selection='ctree'`` remains the stop with a stated error rate. On the
no-effect data from above:

.. jupyter-execute::

    def n_leaves(node):
        if hasattr(node, 'left_child'):
            return n_leaves(node.left_child) + n_leaves(node.right_child)
        return 1

    leaves = {}
    for gain in [0.0, 'aic', 'bic']:
        leaves[gain] = [
            n_leaves(SurvivalTree.fit(
                x=xm, Z=Zm, c=cm, kind='exponential', n_features_split='all',
                min_split_gain=gain)._root)
            for xm, cm, Zm in (make_mixed_data(seed, 1.0) for seed in range(10))
        ]
        print(f'min_split_gain={gain!r:5}: leaves {leaves[gain]}')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert min(leaves[0.0]) > 10, leaves
    assert sum(leaves['aic']) < sum(leaves[0.0]) / 3, leaves
    assert sum(leaves['bic']) <= sum(leaves['aic']), leaves

Saving and loading a fitted model
---------------------------------

A fitted parametric regression model can be serialised to a plain dictionary
or a JSON file and rebuilt later — so you can fit once and reuse the model
without the training data on hand. This works for the fixed-form parametric
families — Accelerated Failure Time, Proportional Hazards, Proportional Odds
and (parametric) Additive Hazards — and for Accelerated Life models built on a
built-in life model.

.. jupyter-execute::

    import tempfile, os
    from surpyval import WeibullAFT
    from surpyval.univariate.regression import ParametricRegressionModel

    model = WeibullAFT.fit(x=x, Z=Z, c=c)

    # to a dictionary (JSON-serialisable) ...
    blob = model.to_dict()

    # ... and back
    restored = ParametricRegressionModel.from_dict(blob)

    # the restored model predicts identically
    import numpy as np
    t = np.array([1.0, 5.0, 20.0])
    Z_use = np.asarray(Z)[0]
    print("match:", np.allclose(model.sf(t, Z_use), restored.sf(t, Z_use)))

Use ``to_json`` / ``from_json`` for a file directly:

.. jupyter-execute::

    path = os.path.join(tempfile.mkdtemp(), "aft.json")
    model.to_json(path)
    reloaded = ParametricRegressionModel.from_json(path)
    print(reloaded)

If you don't know (or don't want to hard-code) which class wrote a file, the
package-level readers ``surpyval.from_json`` / ``surpyval.from_dict`` dispatch
on the serialised content itself and work for every serialisable SurPyval
model (see :doc:`surpyval.serialisation`):

.. jupyter-execute::

    import surpyval

    print(surpyval.from_json(path))

Storing models in MongoDB
~~~~~~~~~~~~~~~~~~~~~~~~~

``to_dict`` emits documents of native Python types only — string keys, lists,
floats, ints — so its output is BSON-safe and every serialisable model can be
stored in MongoDB directly. On the way back, ``surpyval.from_dict`` ignores
the ``_id`` field MongoDB adds and restores the right class from the document
itself:

.. code:: python

    collection.insert_one(model.to_dict())

    doc = collection.find_one({"distribution": "Weibull"})
    model = surpyval.from_dict(doc)

Every document also carries a ``"schema"`` version stamped by ``to_dict``.
It changes only when a document's shape changes incompatibly, so models
stored today stay recognisable to future SurPyval versions; a document
written by a *newer* schema than the installed SurPyval understands is
refused with a clear error rather than misread.

If the fitted model carried a computable parameter covariance, it is stored in
the dictionary, so the reloaded model can also produce confidence bounds
(``cb``, ``param_cb``, ``standard_errors``) without the original data, and it
survives repeated save/load cycles. Only the
prediction/inference state is serialised — the empirical overlay in ``plot``
needs the fitted data, so re-fit if you need that. An Accelerated Life model is
rebuilt from its distribution and life-model names, so the built-in life models
round-trip but a custom ``LifeModel`` subclass (like ``InverseSquareRoot``
above) cannot be rebuilt from a name and raises a ``ValueError`` when
serialised (keep such a model with ``pickle``):

.. jupyter-execute::

    al_restored = surpyval.from_dict(model_arr.to_dict())
    print('Arrhenius model restored:',
          np.allclose(al_restored.sf([1e4], [use]), model_arr.sf([1e4], [use])))
    try:
        model_custom.to_dict()
    except ValueError as err:
        print('custom life model:', err)

A model fitted from a DataFrame keeps its covariate names, and a formula model
keeps everything its formula learned from the data -- the levels of each
categorical, in order (so the reference level is unchanged), and the fitted
statistics of transforms such as ``scale()``, ``poly()`` and ``bs()`` -- so the
restored model still predicts from a DataFrame of raw covariates, exactly as
the original does.

The **semi-parametric** regression models save and load the same way, each on
its own result class: Cox proportional hazards
(``SemiParametricRegressionModel``), the Lin-Ying additive-hazards model
(``AdditiveHazardsModel``), the semi-parametric proportional odds model
(``ProportionalOddsModel``), and the Buckley-James AFT (``BuckleyJamesModel``).
Because their baseline is nonparametric, what is stored is the fitted
coefficients plus the baseline step arrays (or, for Buckley-James, the residual
survival), so the reloaded model predicts identically:

.. jupyter-execute::

    from surpyval import CoxPH
    from surpyval.univariate.regression import SemiParametricRegressionModel

    cox = CoxPH.fit(x=x, Z=Z, c=c)
    cox_reloaded = SemiParametricRegressionModel.from_dict(cox.to_dict())
    print("match:", np.allclose(cox.sf(t, Z_use), cox_reloaded.sf(t, Z_use)))

Cox's time-varying-covariate prediction (``predict_tvc``), the additive model's
covariance, and Buckley-James's ``param_cb`` (which keeps a copy of the fit
data) all survive the round-trip. The residual diagnostics, ``diagnose()`` and
the robust variance need the training data and are not available on a restored
Cox model (a stratified one included). Be aware that
a serialised Buckley-James model contains its training data.

The frailty model, survival trees and random survival forests serialise too —
a tree as its node structure with each leaf's fitted model, a forest as its
trees — and all of them restore through ``surpyval.from_dict``:

.. jupyter-execute::

    frailty_back = surpyval.from_dict(by_lot.to_dict())
    forest_back = surpyval.from_dict(rsf.to_dict())
    print(type(frailty_back).__name__, np.allclose(
        frailty_back.sf([10.0], [0.0]), by_lot.sf([10.0], [0.0])))
    print(type(forest_back).__name__, np.allclose(
        forest_back.sf([5.0], Zt_te[0]), rsf.sf([5.0], Zt_te[0])))

A restored tree or forest is a predictor only: it keeps no training data and
cannot be re-fitted.

Proportional hazards, accelerated failure time and accelerated life models also
run in the browser in `Reliafy <https://reliafy.com/reference/regression>`__.

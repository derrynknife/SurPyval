Distributional Regression
=========================

.. jupyter-execute::
    :hide-code:

    import numpy as np
    import pandas as pd
    import surpyval as surv

What it does
------------

A regression model in SurPyval usually lets the covariates change one
thing about the life distribution. In an accelerated failure time (AFT)
model a heavier load makes every unit wear out sooner by the same
factor; in a proportional hazards (PH) model it multiplies the hazard by
the same factor at every age. Either way the *shape* of the distribution
is the same for every unit: if failures are wear-out at light load, they
are wear-out, in the same way, at heavy load.

A **distributional regression** lets the covariates change every
parameter of the distribution, each through its own link. For a Weibull
that is the scale ``alpha`` (how long units typically last) *and* the
shape ``beta`` (whether failures come early, at random or from wear-out).
It answers a question the AFT and PH models assume away: **does the way
units fail change with the conditions they run in?** It is the model of
R's ``gamlss`` ("generalised additive models for location, scale and
shape") and of ``flexsurvreg``'s ``anc`` argument, on SurPyval's survival
data: right, left and interval censoring, truncation and counts work as
in every other fit.

When to use it:

- the shape may depend on a stress (a shape near 1 at light load,
  random failures, and well above 1 at heavy load, wear-out), which
  changes the maintenance strategy, not only the interval;
- the spread of lives differs between groups (sites, suppliers,
  treatment arms) while the typical life may or may not;
- a plot of the data by group shows lines that are not parallel on a
  Weibull (or log-normal) probability plot: the AFT and PH models make
  them parallel.

A worked example: does the shape depend on load?
-------------------------------------------------

Bearings were run at four loads (1 to 4 kN) until they failed or the
test stopped at 2000 hours. (The data are simulated, with a shape that
grows with load, so we can see whether the fits find it.)

.. jupyter-execute::

    rng = np.random.default_rng(2026)
    load = rng.choice([1.0, 2.0, 3.0, 4.0], size=240)
    life = 3000 * np.exp(-0.4 * load) * rng.weibull(np.exp(0.25 * load))
    bearings = pd.DataFrame({
        "hours": np.minimum(life, 2000.0),
        "censored": (life > 2000.0).astype(int),
        "load": load,
    })

First the usual model, a Weibull AFT: load shortens life, one shape for
all. Then the distributional model, with load on both parameters (with
no parameter named, every covariate goes on every parameter):

.. jupyter-execute::

    aft = surv.WeibullAFT.fit_from_df(
        bearings, x_col="hours", c_col="censored", Z_cols=["load"]
    )
    model = surv.WeibullDistributional.fit_from_df(
        bearings, x_col="hours", c_col="censored", Z_cols=["load"]
    )
    model

Read the coefficients through their links, with SurPyval's sign (that of
its AFT models: a positive coefficient means a shorter life).
``alpha_load = 0.40``: each kN divides the scale by :math:`e^{0.40} =
1.49`, the same coefficient the AFT model reports. ``beta_load = 0.27``:
each kN multiplies the shape by :math:`e^{0.27} = 1.31` (a shape has no
direction of its own, so its coefficient keeps the link's sign), and its
interval is well clear of 0. So the shape does change with load. The
shape at each load is one call away:

.. jupyter-execute::

    loads = pd.DataFrame({"load": [1.0, 2.0, 3.0, 4.0]})
    model.parameters_at(loads).round(2)

At 1 kN the shape is 1.25, close to random failures; at 4 kN it is 2.8,
clear wear-out. ``param_cb(name, Z=...)`` bounds a parameter at each row, and
``plot_parameter`` draws it against one covariate with its band:

.. jupyter-execute::

    print(model.param_cb("beta", Z=loads).round(2))
    ax = model.plot_parameter("beta", "load")

The likelihood-ratio test of "the shape does not depend on load"
compares the two fits (the AFT is the distributional model with
``beta_load = 0``), and the AIC agrees:

.. jupyter-execute::

    from scipy.stats import chi2

    lr = 2 * (aft.neg_ll() - model.neg_ll())
    print(f"LR statistic {lr:.1f}, p = {chi2.sf(lr, 1):.1e}")
    print(f"AIC: AFT {aft.aic():.1f}, distributional {model.aic():.1f}")

It matters for what the models predict. The B10 life (the age by which
10% have failed) at each load, from each model:

.. jupyter-execute::

    print("distributional:", model.qf(0.1, loads).round(0))
    print("AFT:           ", aft.qf(0.1, loads).round(0))
    print(model.quantile_cb(0.1, loads).round(0))

The AFT model, forced to one shape for all loads, puts the B10 at 4 kN
at 189 hours; the distributional model, which lets the heavy-load
failures bunch up as wear-out does, at 287 hours (95% bounds 237 to 347).
At 1 kN it is the other way round: 649 hours from the AFT, 350 from the
distributional model, because random-looking failures at light load
start early.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p = model.params
    assert np.allclose(_p[2:], [0.3978, 0.2695], atol=5e-5)
    assert np.allclose(model.parameters_at(loads).iloc[:, 1],
                       [1.254, 1.642, 2.151, 2.816], atol=5e-4)
    assert abs(lr - 22.34) < 0.01 and chi2.sf(lr, 1) < 1e-5
    assert np.allclose(model.qf(0.1, loads), [350.0, 359.3, 333.6, 287.0],
                       atol=0.05)
    assert np.allclose(aft.qf(0.1, loads), [648.7, 429.9, 284.9, 188.8],
                       atol=0.05)
    assert np.allclose(model.quantile_cb(0.1, loads)[3], [237.1, 347.3],
                       atol=0.05)
    _b = model.param_cb("beta", Z=loads)
    assert np.all(_b[:, 0] < model.parameters_at(loads).iloc[:, 1])

Choosing each parameter's covariates
------------------------------------

Each parameter takes its own covariates. With columns, ``covariates``
names them per parameter; a parameter not named has none (its intercept
only):

.. jupyter-execute::

    shape_only = surv.WeibullDistributional.fit_from_df(
        bearings, x_col="hours", c_col="censored", Z_cols=["load"],
        covariates={"beta": ["load"]},
    )
    shape_only.parameter_names

With a formula per parameter, ``formulas`` does the same, with
everything a formula can say (categorical columns, interactions,
transforms such as ``np.log(load)``):

.. jupyter-execute::

    by_formula = surv.WeibullDistributional.fit_from_df(
        bearings, x_col="hours", c_col="censored",
        formulas={"alpha": "load", "beta": "np.log(load)"},
    )
    by_formula.parameter_names

With arrays, ``fit(x, Z, c=..., covariates={"beta": [0]})`` picks columns
of ``Z`` by number. A fitted model predicts from a DataFrame with the
same columns, or from an array of every column it was fitted to, one row
per unit, as every regression does.

The model, in formulas
----------------------

For a distribution with parameters :math:`\theta_1, \dots, \theta_K`,
each parameter has a linear predictor and a link :math:`g_k`:

.. math::

    g_k\bigl(\theta_k(z)\bigr) = g_k(\theta_k) + s_k\, x_k(z)' b_k,
    \qquad k = 1, \dots, K,

where :math:`\theta_k` is the parameter at :math:`z = 0`,
:math:`x_k(z)` the parameter's columns and :math:`s_k = \pm 1` its sign
(below). A unit with covariates :math:`z`
has the distribution's own functions at its parameters, so for a Weibull

.. math::

    S(t \mid z) = \exp\left[-\left(\frac{t}{\alpha(z)}\right)^{\beta(z)}\right],
    \qquad
    \alpha(z) = \alpha\, e^{-x_\alpha(z)' b_\alpha},
    \quad
    \beta(z) = \beta\, e^{x_\beta(z)' b_\beta}.

The likelihood is that of every SurPyval regression, each row at its own
parameters: :math:`\log f` for an observed time, :math:`\log S` for a
right censored one, :math:`\log F` for a left censored one,
:math:`\log(F(r) - F(l))` for an interval, less the log of each row's
probability of falling inside its truncation window, all weighted by the
counts. It is maximised directly, with the exact gradient and Hessian.

**Links.** The default link keeps each parameter in its range: log for a
positive parameter (a scale, a shape, a rate), identity for one on the
whole line (a location). ``links={"mu": "log"}`` puts a log link on a
location; an identity link on a positive parameter is refused, because
it could take the parameter below 0, where the likelihood is not
defined.

**Parameters.** ``params`` are the distribution's parameters at
:math:`z = 0` (at the covariate means with ``center=True``), then each
parameter's coefficients on its link's scale, named
``<parameter>_<column>``.

**The sign.** The coefficients follow SurPyval's sign convention, that of
its AFT and PH models: **a positive coefficient means a shorter life**.
Each parameter's sign :math:`s_k` (``model.coefficient_signs``) says how
its coefficients enter, one rule for each kind of parameter:

- A **scale** (a Weibull's, log-logistic's or ExpoWeibull's ``alpha``, a
  Rayleigh's ``sigma``, a BirnbaumSaunders's ``beta``, its median):
  :math:`s = -1`, so :math:`\alpha(z) = \alpha e^{-b'z}` and a positive
  coefficient shrinks the scale, exactly as the AFT model's coefficient
  does.
- A **rate** (an Exponential's ``failure_rate``, a Gamma's ``beta``, a
  Gompertz's ``rate`` and its ``shape``, the hazard's growth rate):
  :math:`s = +1`, so :math:`\lambda(z) = \lambda e^{b'z}` and a positive
  coefficient raises the rate, again the AFT model's coefficient.
- A **location** (``mu`` of a LogNormal, GeneralizedGamma, Normal,
  Gumbel, GumbelLEV or Logistic, and an InverseGaussian's mean ``mu``): :math:`s = -1`, so :math:`\mu(z) = \mu - b'z` (or
  :math:`\mu e^{-b'z}` with a log link) and a positive coefficient moves
  failures earlier; for the LogNormal it is the AFT model's coefficient.
- A **shape that orders lives**, one whose increase makes every quantile
  later (a Gamma's shape ``alpha``, an ExpoWeibull's ``mu``, a Beta's
  ``alpha``): :math:`s = -1`, so a positive coefficient lowers it and
  shortens lives; a Beta's ``beta`` and a GeneralizedGamma's ``Q``, whose
  increase makes values earlier, have :math:`s = +1`.
- A **shape or spread with no direction** (a Weibull's or log-logistic's
  shape ``beta``, every ``sigma`` of a location-scale distribution): it
  makes some quantiles earlier and others later, so "shorter life" does
  not say which way it should go. It keeps the link's sign, :math:`s =
  +1`: a positive coefficient raises the shape or the spread.

Beside the other regressions:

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

R's ``gamlss`` and ``flexsurvreg`` (and lifelines and ``survreg``) give
every coefficient the link's sign, :math:`s = +1`, so their coefficients
on a scale or a location are SurPyval's with the sign changed, and their
coefficients on a shape or spread are SurPyval's as they are. SurPyval
0.26 did the same; see the changelog for 0.27. A model saved by 0.26
(``to_dict`` or ``pickle``) is converted on loading and predicts as it
did.

**The AFT model is a special case.** Covariates on the scale alone give
an AFT model (SurPyval's AFT writes :math:`H_0(e^{b'z} x)`, where a
positive coefficient shortens life), with the same coefficients:

.. list-table::
   :header-rows: 1

   * - AFT model
     - The same distributional model
     - Coefficients
   * - ``WeibullAFT``
     - ``Weibull``, covariates on ``alpha``
     - ``alpha_z = b_z``
   * - ``ExponentialAFT``
     - ``Exponential``, on ``failure_rate``
     - ``failure_rate_z = b_z``
   * - ``LogNormalAFT``
     - ``LogNormal``, on ``mu``
     - ``mu_z = b_z``
   * - ``AFT(LogLogistic)``
     - ``LogLogistic``, on ``alpha``
     - ``alpha_z = b_z``
   * - ``GammaAFT``
     - ``Gamma``, on its rate ``beta``
     - ``beta_z = b_z``

A Weibull PH model with covariates is also one, covariates on ``alpha``
with ``b_PH = beta * alpha_z``; and the accelerated life models with a
log-linear life (``Power``: ``alpha`` on ``np.log(V)``) are too. The
tests check each of these gives the same fit.

**Inference.** Wald bounds come from the exact observed information;
``method="lr"`` gives likelihood-ratio bounds and ``method="bootstrap"`` and
``method="bca"`` the case bootstrap's percentile and BCa bounds (the units
resampled with replacement), for the parameters (``param_cb``), the
functions (``cb``), the quantiles (``quantile_cb``) and each row's
parameters (``param_cb`` with ``Z``, computed on the link's scale, so a shape's
bound stays above 0). A calibration study (in the test suite) checks
their coverage. ``parameters_at(Z)`` gives each row's parameters and
``distribution_at(row)`` the univariate distribution of one unit, with
every univariate function.

**Tests of the covariates.** ``likelihood_ratio_test()`` asks whether the
covariates, on all the parameters together, explain anything: the null
model is the distribution fitted alone to the same data, and twice the
gain in log-likelihood is compared with a chi-squared distribution with
one degree of freedom per estimated coefficient. With a parameter named,
it tests that parameter's covariates alone: ``parameter="beta"`` asks
whether the shape depends on the covariates, against the fit with the
shape's coefficients at 0 and the scale's kept (refitted), on one degree
of freedom per coefficient of the shape. Aliased coefficients and those
held at 0 are not counted; a coefficient held at another value refuses
the test, since the null model is then not inside the fitted one.

.. code-block:: python

    model.likelihood_ratio_test()                  # every coefficient
    model.likelihood_ratio_test(parameter="beta")  # the shape's alone

The result is a dictionary, ``{"statistic", "df", "p_value",
"log_likelihood", "log_likelihood_null"}``, as for the other regressions.

**Checks of the fit.** Each parameter's columns are checked on their
own: a column that is constant, or a combination of that parameter's
other columns, is aliased (reported as ``nan``, with one warning). A
search that does not reach a verified maximum says so, and data with no
finite maximum (for example a group whose failures all fall at one time,
whose shape then grows without bound) give a "No finite maximum"
warning.

With a covariate on the scale or the shape, the likelihood often has no
highest point at all: it can rise without limit as the spread of the lives
falls to 0 at one end of the covariate, where the line of the locations
passes through one or two of the failures. That is no sensible model, and the
fit reports the usual estimates, at the peak away from it. For the
``Weibull``, ``LogNormal``, ``LogLogistic``, ``Normal``, ``Logistic``,
``Gumbel`` and ``GumbelLEV``, SurPyval says when this is so: ``model.maximum``
is then ``"local maximum"``, and the printout says why (or ``"no finite
maximum"``, with a warning, where the search itself ran off that way). With one
covariate that is known for failures at known ages and units still running.
With more it is asked of failures at known ages alone, and most such cases are
found.

There can be a highest point, and a peak below it. With one covariate on both
parameters and a small sample, SurPyval looks over every spread. It then says
``"verified"``, or where it meets with something higher ``"local maximum"``, and
warns which of two things it is:

- *The spread all but vanishes at some failures.* Most are of this kind, on
  samples of ten units or so. A few failures are then explained to the digit,
  and the others by a very wide spread. Keep the estimates, or give the spread
  fewer covariates.
- *Another ordinary peak.* The warning gives the ``init`` that reaches it: fit
  again with that, and compare the two.

Either way the estimates, their bounds and a bootstrap's refits are of the peak
that the search reached, and ``model.maximum_check()`` gives the higher
parameters, and says if they are the best there are. Other fits say
``"not proven"``.

Smooth terms
------------

A spline basis of fixed size in the formula, ``bs(load, df=3)`` or
``cr(load, df=3, constraints="center")``, lets a parameter follow a
smooth curve in a covariate rather than a straight line. The basis is
fixed before the fit, so the fit and its bounds are ordinary maximum
likelihood; compare a few sizes by AIC:

.. jupyter-execute::

    curved = surv.WeibullDistributional.fit_from_df(
        bearings, x_col="hours", c_col="censored",
        formulas={"alpha": "load", "beta": "bs(load, df=3)"},
    )
    print(f"AIC: straight line {model.aic():.1f}, spline {curved.aic():.1f}")

Here the straight line on the log scale is enough (the simulation used
one), and the AIC says so. ``cr()`` without ``constraints="center"``
includes the intercept's direction, so one of its columns is aliased (the
fit says so); ``bs()`` does not. A fitted spline predicts, saves and
loads through its formula. Penalised splines, whose flexibility is
chosen from the data, are not available yet.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert curved.aic() > model.aic()

Limits
------

- The distributions are the continuous ones whose support does not
  depend on their parameters: Exponential, Rayleigh, Weibull, Gamma,
  LogNormal, LogLogistic, Normal, Gumbel, GumbelLEV, Logistic, Beta,
  ExpoWeibull, GeneralizedGamma, GeneralizedF, Gompertz,
  InverseGaussian and BirnbaumSaunders. Prebuilt fitters are ``WeibullDistributional``,
  ``ExponentialDistributional``, ``GammaDistributional``,
  ``LogNormalDistributional``, ``LogLogisticDistributional``,
  ``NormalDistributional``, ``GumbelDistributional`` and
  ``LogisticDistributional``; ``Distributional(dist)`` builds the others.
- A covariate that changes over a unit's life is not supported:
  ``sf_tvc`` and the other path functions refuse, because with the
  shape moving there is no accumulated age to carry from one value to
  the next. Use an AFT or PH model for a covariate path.
- More parameters need more data: covariates on the shape typically
  need several failures at each covariate level.

The fits are checked against R's ``flexsurvreg(anc = ...)`` (with left
truncation) and ``gamlss`` with ``gamlss.cens`` (observed, right, left
and interval censored data together) for the Weibull, Gamma, LogNormal,
Normal, Logistic and largest-extreme Gumbel.

References: Rigby and Stasinopoulos (2005), *Generalized additive models
for location, scale and shape*, Applied Statistics 54(3); Jackson
(2016), *flexsurv: a platform for parametric survival modeling in R*,
Journal of Statistical Software 70(8); Meeker and Escobar (1998),
*Statistical Methods for Reliability Data*, on accelerated tests whose
shape depends on stress.

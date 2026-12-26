Parametric Regression Models
=============================

A fitted parametric baseline distribution combined with a covariate
function. SurPyval provides four families in which the covariates act on
the baseline in a fixed way -- proportional hazards (PH), accelerated
failure time (AFT), proportional odds (PO) and parametric additive hazards
(AH) -- plus the Accelerated Life (AL) family for physics-motivated
stress relationships. The theory is in :doc:`../regression analysis` and
worked examples are in :doc:`../Regression Modelling with SurPyval`.

Each of the four covariate families is available as:

1. **Pre-built instances** -- ready to use with any number of covariates
   (``WeibullPH``, ``LogNormalAFT``, ...);
2. **Factory functions** -- compose any surpyval distribution on the fly
   (``PH(dist)``, ``AFT(dist)``, ``PO(dist)``, ``AH(dist)``);
3. **Low-level fitter classes** -- documented below, and the class of the
   instances.

PH, AFT and PO use the log-linear covariate function
:math:`\phi(Z) = e^{\beta'Z}`; AH adds :math:`\beta'Z` to the hazard;
Accelerated Life models use a stress function chosen from the life
models below. Every ``fit`` (and ``fit_from_df``, which takes a DataFrame
and column names or a formula) returns a
:class:`~surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel`
(documented at the end of this page),
whose ``params`` are the distribution parameters followed by the
covariate coefficients.

**A continuous baseline.** AFT, AH and the accelerated life models take a
continuous distribution, and refuse a discrete one (``Geometric``,
``DiscreteWeibull``, ``Poisson``); PH and PO take either
(``PH(DiscreteWeibull)``). For lives counted in whole periods you can also use
:doc:`../Discrete-Time Hazard Regression`, or give each failure at count :math:`k` as the interval from :math:`k - 1` to
:math:`k` (``c = 2``) with a continuous baseline.

**Signs.** In PH, AFT and AH a positive coefficient shortens life; in PO
a positive coefficient *lengthens* it (it multiplies the survival odds).

**Time-varying covariates.** Where the cumulative hazard is additive
over disjoint intervals, the proportional-hazards, additive-hazards and
proportional-odds families (``WeibullPH`` / ``PH(dist)``, ``WeibullAH`` /
``AH(dist)`` and ``WeibullPO`` / ``PO(dist)``) also *fit* start-stop
time-varying-covariate data with ``fit_tvc`` / ``fit_tvc_timeline``,
reusing the ordinary maximum-likelihood fit; the AFT family fits it with
its own accumulated-age likelihood. A fitted PH, AH, AFT or PO model, and
an accelerated life model whose life parameter scales time (by cumulative
exposure), can then be *evaluated* along a covariate path with ``sf_tvc`` /
``Hf_tvc``, bounded with ``cb_tvc``, integrated to a mean (residual)
life with ``mean_tvc`` and inverted to a quantile (or a draw of a life
from a given age) with ``qf_tvc``: a piecewise-constant path described as a
:class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` is summed
exactly, and a continuously varying one described as a
:class:`~surpyval.univariate.regression.tvc_path.CovariatePath` (a ramp, a
cycle) is integrated by quadrature. See :ref:`tvc-parametric`,
:ref:`tvc-continuous` and :ref:`tvc-bounds-mean` in the how-to guide.


Proportional Hazards (PH)
--------------------------

.. math::

    h(x \mid Z) = h_0(x) \cdot \phi(Z)

Pre-built instances: ``ExponentialPH``, ``NormalPH``, ``WeibullPH``,
``GumbelPH``, ``LogisticPH``, ``LogNormalPH``, ``GammaPH``.

.. autofunction:: surpyval.univariate.regression.proportional_hazards.PH

.. autoclass:: surpyval.univariate.regression.proportional_hazards.proportional_hazards_fitter.ProportionalHazardsFitter
    :members: fit, fit_from_df, fit_tvc, fit_tvc_from_df, fit_tvc_timeline, fit_tvc_timeline_from_df, Hf, hf, sf, ff, df


Accelerated Failure Time (AFT)
--------------------------------

.. math::

    H(x \mid Z) = H_0\!\left(e^{\beta'Z} \cdot x\right)

Pre-built instances: ``ExponentialAFT``, ``NormalAFT``, ``WeibullAFT``,
``GumbelAFT``, ``LogisticAFT``, ``LogNormalAFT``, ``GammaAFT``.

.. autofunction:: surpyval.univariate.regression.accelerated_failure_time.aft_fitter.AFT

.. autoclass:: surpyval.univariate.regression.accelerated_failure_time.aft_fitter.AFTFitter
    :members: fit, fit_from_df, fit_tvc, fit_tvc_from_df, fit_tvc_timeline, fit_tvc_timeline_from_df, Hf, hf, sf, ff, df


Proportional Odds (PO)
-----------------------

.. math::

    \frac{S(x \mid Z)}{F(x \mid Z)} = \frac{S_0(x)}{F_0(x)} \cdot e^{\beta'Z}

Pre-built instances: ``ExponentialPO``, ``NormalPO``, ``WeibullPO``,
``GumbelPO``, ``LogisticPO``, ``LogNormalPO``, ``GammaPO``.

.. autofunction:: surpyval.univariate.regression.proportional_odds.proportional_odds_fitter.PO

.. autoclass:: surpyval.univariate.regression.proportional_odds.proportional_odds_fitter.ProportionalOddsFitter
    :members: fit, fit_from_df, fit_tvc, fit_tvc_from_df, fit_tvc_timeline, fit_tvc_timeline_from_df, Hf, hf, sf, ff, df


Additive Hazards (AH)
---------------------

.. math::

    h(x \mid Z) = h_0(x) + \beta'Z, \qquad H(x \mid Z) = H_0(x) + x\,\beta'Z

The fully parametric counterpart of the semi-parametric Lin-Ying model
(:doc:`additive_hazards`). Nothing keeps the hazard positive, so the fit
only accepts parameters that keep it positive at every observed failure.
When the data would prefer a negative hazard (a strongly protective
covariate) it returns the best model on that boundary and warns. Where the
search cannot show that no better one is near, the warning says that it may
have stopped short. The fit raises only if the optimiser cannot end at a
positive-hazard point.

The model is a distribution only where the hazard and the cumulative hazard
are both non-negative: at a covariate row its support starts where
:math:`H(x \mid Z)` reaches 0. That is below 0 for a row with
:math:`\beta'Z > 0` on a baseline over the whole real line (Normal, Gumbel,
Logistic), so such data, negative times and all, are fitted from there; and
it is after 0 for a protective row on a baseline whose hazard starts at 0. The
fit keeps every observed point inside the support; a fit that ends against
that limit (:math:`H = 0` at an observation) warns, as one held at a
threshold would, and its standard errors are approximate. ``model.held_at`` is
the time of the observation that holds it there (``None`` for a fit inside its
support), and the printout says so; a competing-risks or multi-state model has
them by cause or transition. Predictions outside
the support are ``nan``, with a warning.

A life is observed at its failure, at its last sighting and at an inspection.
The end of its window is not such a time: where it entered (``tl``), or 0, and
where it would have left (``tr``) only the cumulative hazard is kept from below
0. So "failed before :math:`x`" gives one fit, whether it is written as a
left-censored life, as one with ``tl=0``, or as the interval :math:`(0, x]`.

**A fit that prints "Maximum: local".** Many additive hazards models print
this::

    Maximum             : local. The likelihood has no highest point for this data,
                          which is common for additive hazards. These are the
                          sensible estimates, and nothing is wrong with your data.

Usually there is nothing to do about it. The estimates are at a peak of the
likelihood, and the standard errors and the Wald bounds describe that peak.
The line says only that the likelihood is higher somewhere else, at
parameters that describe nothing real. ``model.maximum`` is then
``"local maximum"``. (A fit held on the boundary of its support can print the
line too: it is then the highest point near it that the data allow.)

With few units (30 or fewer, say), look at the baseline all the same. Now and
then the peak itself puts almost all of the baseline's failures at the last
few times: a Weibull ``beta`` far above what the subject allows, with a wide
interval. Then hold that parameter, as shown below, or use a simpler baseline.

The line is common where the covariates are positive. In simulated samples of
50 units with one covariate and a Weibull baseline, it came up in 198 of 200
fits to complete data and in 172 of 200 with about 20% of the units censored.
It never came up with a covariate centred on 0, or one that marks two groups
(0 or 1): a failure with no covariate effect needs the baseline.

*Why.* Where the largest observation is a failure, a baseline that can
concentrate at one time can be squeezed into it: a Weibull's ``alpha`` at
that time and ``beta`` growing, a Normal's ``sigma`` falling to 0. Such a
baseline says that nothing fails but by the covariates until one instant,
when everything does. If the covariate term alone can account for every
earlier failure (some coefficients give a positive :math:`\beta'Z` at each),
the log-likelihood then rises without limit, as the log of the baseline's
hazard at the last failure. Units alive after the last failure usually rule
this out, as such a baseline would have them dead. They do not where they are a
group with a covariate of its own, all last seen at one age: its coefficient
can cancel the baseline there. The same is known of a three-parameter Weibull
whose threshold nears the first failure (Smith, 1985). It happens on every
baseline SurPyval has of two parameters or more. An Exponential's hazard is
constant and a Rayleigh's a line, and cannot be squeezed so. A distribution of
your own (``CustomDistribution``) and a ``Beta4`` are not checked for it. A
multi-state model whose transitions are fitted together (moves known to lie
between two times, right-truncated units, visits) is checked on its joint
likelihood, and is said to be a local maximum where that is seen to rise
without limit. Two kinds of data are not looked at: visits on the reset clock,
and visits to a model with a state on the way to another, such as illness on
the way to death. There ``"verified"`` does not rule out higher values
elsewhere.

How remote the higher values are depends on the size of the sample: in
simulations of complete data on a Weibull baseline of shape 2, the shape had
to pass about 600 with 20 units, 4e5 with 60 and 1e37 with 500 (medians) for
the likelihood to be above the fit's.

To be rid of it, hold the parameter that runs off (``fixed={'beta': value}``
on a Weibull, ``{'sigma': value}`` on a LogNormal, Normal, Gumbel or
Logistic, ``{'alpha': value}`` on a Gamma, ``{'shape': value}`` on a
Gompertz, ``{'beta': value}`` on a LogLogistic), or fit a proportional hazards model, whose covariates cannot
account for a failure where the baseline's hazard is 0.

A baseline on the whole line (a Normal, Gumbel, GumbelLEV or Logistic) can
also run off below the data where every unit has an entry time: only the
hazard from there on is in the likelihood, and it comes as near as one likes
to a constant. A fit no higher than that of ``ExponentialAH``, whose baseline
is a constant hazard, is on its way there. It says so in a warning, and its
``maximum`` is ``"no finite maximum"``: use ``ExponentialAH``.

Likelihood-ratio bounds are offered on an Exponential baseline
(``ExponentialAH``), a Rayleigh (``AH(Rayleigh)``), a Weibull (``WeibullAH``)
and a Gompertz (``AH(Gompertz)``), where they were checked against an
independent search of the likelihood-ratio region. On the first two the hazard
is linear in the coefficients and the rate, or :math:`1 / \sigma^2`, so the
region has no second piece and each of its extremes can be found exactly, on a
fit at the edge of its support too. On the other two that is so at each value
of the baseline's shape, and the region can be in pieces. The bounds are then
those of the piece that holds the estimate: the range of shapes about it that
the data allow without a break, and the extremes of the function over them. A
fit whose ``maximum`` is ``"local maximum"`` says so in a warning. Where that
range has no end (at a high level, or on a few units, a shape that runs off can
stay inside the region) the bound is the function's limit as the shape runs
off, which can be 0 or infinite, or ``nan`` with a warning where that limit is
not known (as where a group that never failed outlived every other at one age,
and its coefficient runs off with the shape). So a bound at a very high
confidence level can be 0 or infinite although the region comes near to it only
at absurd shapes. A bound on the density, the mean or the restricted mean takes
some seconds.

They need every unit to be one that could have been seen however late it
failed: where some could only be seen if they failed before some time
(``tr``), the Exponential's bounds are searched for from the estimate, and the
others' are refused. So are those of a competing-risks or multi-state model
with a cause or transition on one of the other three. On every other baseline,
one of your own included, they are a known gap: the search can stop short of
the region's extreme with no warning. A 95% bound was found 21% short on
``NormalAH``, 7.3% on ``LogisticAH``, 23% on ``GammaAH`` and 16 to 20% on
``LogNormalAH`` and ``AH`` of a BirnbaumSaunders, InverseGaussian, GumbelLEV or
LogLogistic; a 99% bound 4.5% off on ``GumbelAH``. So
``method='lr'`` on any of their bounds raises a ``ValueError`` (and on a
competing-risks or multi-state model with such a cause or transition). Use
``method='bootstrap'`` or ``method='bca'``.

**An effect near 0 on a baseline whose hazard starts from 0.** Likelihood-ratio
bounds and the p-value of ``likelihood_ratio_test()`` are read against a
chi-squared distribution. On a Weibull baseline of shape 2 or more, or a
Rayleigh, that is the wrong one for an effect close to 0: a protective effect
is stopped at the edge of the support by the earliest failures, whose own
hazard is close to 0, and more units help little. The bounds are then too
narrow and the p-value too small. With no difference between two groups, a 95%
interval for the coefficient held 0 in this share of simulated samples:

.. list-table::
   :header-rows: 1

   * - Baseline
     - 40 units
     - 200 units
     - 1000 units
   * - Weibull, shape 1.5
     - 92%
     - 94%
     - 95%
   * - Weibull, shape 2
     - 90%
     - 92%
     - 93%
   * - Weibull, shape 3
     - 88%
     - 89%
     - 89%
   * - Rayleigh
     - 90%
     - 91%
     - 92%
   * - Gompertz (its hazard starts above 0)
     - 94%
     - 95%
     - 95%

So ``likelihood_ratio_test()`` finds an effect that is not there in 8 to 12% of
samples of 40 units on the first four, and not in 5%. The bound on the
survival of the group with the coefficient is as short (89 to 92% at 40 units);
the bounds of the group without it are not (93 to 94%). The bootstrap is no way
out: at 40 units the interval for the coefficient held 0 in 89% of samples at
shape 2 and in 77% at shape 3 (``method='bca'``: 89% and 83%). Wald bounds are
long enough, and too wide: they held 0 in 96 to 100% of samples, and so have
little power to find a small effect.

Where the effect clearly adds hazard the chi-squared distribution serves. With
a coefficient of 0.05, on baselines whose own hazard is 0.13 to 0.23 at the
median life, the interval held the truth in 94% of samples of 40 units and in
95% of 200, on each of them. With 0.02, at shape 2, it held it in 92% and 94%.
Most of the misses are of fits on the boundary of their support, so the bounds
and the test warn there. A multi-state model whose transitions are fitted
together (moves known to lie between two times, right-truncated units, visits)
cannot tell that one of them is on that boundary, and gives no such warning.

A competing-risks or multi-state model takes its bounds from every cause or
transition at once. With an ``ExponentialAH`` one on the boundary of its
support, as where nobody in a group failed of that cause, they are found
exactly if every cause of a competing-risks model is an ``ExponentialAH``, and
are ``nan`` with a warning otherwise: the search cannot leave the boundary, and
stopped at bounds that were far too narrow.

At small sample sizes every bound method of an additive hazards model can
fall short of its nominal level on some targets. In a study of 74
simulated ``WeibullAH`` fits of 32 units (95% two-sided bounds; standard
error about 0.03 to 0.04), the lowest coverage seen for each method was:
the bootstrap 0.865 (a coefficient), BCa 0.811 (the baseline's shape,
``beta``) and Wald 0.784 (``beta``). The Wald bound, the default, is
approximate in small samples. On such fits the bootstrap often warns that
some of its refits did not reach a verified maximum.

Pre-built instances: ``ExponentialAH``, ``NormalAH``, ``WeibullAH``,
``GumbelAH``, ``LogisticAH``, ``LogNormalAH``, ``GammaAH``.

.. autofunction:: surpyval.univariate.regression.additive_hazards.AH

.. autoclass:: surpyval.univariate.regression.additive_hazards.additive_hazards_fitter.AdditiveHazardsFitter
    :members: fit, fit_from_df, fit_tvc, fit_tvc_from_df, fit_tvc_timeline, fit_tvc_timeline_from_df, Hf, hf, sf, ff, df


Spline baseline (Royston-Parmar)
--------------------------------

The PH and PO families on a restricted cubic spline baseline in log time,
in place of a named distribution: :math:`\log H(t \mid Z) = s(\log t;
\gamma) + \beta' Z` on the hazard scale. ``df=1`` on the hazard scale is
the Weibull PH model. Worked examples are in
:doc:`../Regression Modelling with SurPyval`.

Pre-built instances, each with three degrees of freedom: ``RoystonParmarPH``
(proportional hazards) and ``RoystonParmarPO`` (proportional odds).

.. autoclass:: surpyval.univariate.regression.royston_parmar_regression.RoystonParmarRegression
    :members: fit, fit_from_df


Accelerated Life (AL)
----------------------

AL models substitute the life parameter of a distribution with a
physics-motivated stress function :math:`L(Z)`. They are designed for a
few discrete, controlled stress levels (e.g. temperature, voltage).
Supported distributions, and the parameter the life replaces:
``Weibull`` (:math:`\alpha = L`), ``Normal``, ``Gumbel`` and ``Logistic``
(:math:`\mu = L`), ``LogNormal`` (:math:`\mu = \ln L`), ``Exponential``
and ``Gamma`` (the rate is :math:`1/L`).

Factory::

    from surpyval import AcceleratedLife, Weibull, life_models
    model = AcceleratedLife(Weibull, life_models.Power).fit(x, Z=stress, c=c)

.. autofunction:: surpyval.univariate.regression.accelerated_life.accelerated_life.AcceleratedLife

The available life models, in ``surpyval.life_models`` (until v0.22
importable from ``surpyval``, the exponential one as
``ExponentialLifeModel``), with :math:`Z`
the stress (:math:`Z_1, Z_2` for the two-stress models) and the
parameter names as the fitted model reports them:

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Life model
     - :math:`L(Z)`
     - Parameters
   * - ``Power``
     - :math:`a Z^{n}`
     - ``a`` (> 0), ``n``
   * - ``InversePower``
     - :math:`1 / (a Z^{n})`
     - ``a`` (> 0), ``n``
   * - ``Exponential``
     - :math:`b\, e^{a / Z}`
     - ``a``, ``b`` (> 0)
   * - ``InverseExponential``
     - :math:`1 / (b\, e^{a / Z})`
     - ``a``, ``b`` (> 0)
   * - ``Eyring``
     - :math:`\frac{1}{Z} e^{-(b - a / Z)}`
     - ``a``, ``b``
   * - ``InverseEyring``
     - :math:`Z\, e^{c - a / Z}`
     - ``a``, ``c``
   * - ``Linear``
     - :math:`a + b Z`
     - ``a``, ``b``
   * - ``DualExponential``
     - :math:`c\, e^{a / Z_1} e^{b / Z_2}`
     - ``a``, ``b``, ``c`` (> 0)
   * - ``DualPower``
     - :math:`c\, Z_1^{m} Z_2^{n}`
     - ``c`` (> 0), ``m``, ``n``
   * - ``PowerExponential``
     - :math:`c\, e^{a / Z_1} Z_2^{n}`
     - ``c`` (> 0), ``a``, ``n``
   * - ``GeneralLogLinear``
     - :math:`c\, e^{\beta_0 Z_0 + \beta_1 Z_1 + \cdots}`, any number of
       columns
     - ``c`` (> 0), then one coefficient per column (named by the
       column, or ``coef_0``, ``coef_1``, ...)
   * - ``GeneralLinear``
     - :math:`a + \beta_0 Z_0 + \beta_1 Z_1 + \cdots`, any number of
       columns
     - ``a``, then one coefficient per column (named by the column, or
       ``coef_0``, ``coef_1``, ...)

Custom life models can be created by subclassing ``LifeModel``::

    from surpyval import AcceleratedLife
    from surpyval.life_models import LifeModel
    import autograd.numpy as anp

    class MyStressModel(LifeModel):
        def __init__(self):
            super().__init__(
                name="MyStressModel",
                phi_param_map={"a": 0, "b": 1},
                phi_bounds=((None, None), (None, None)),
            )

        def phi(self, Z, *params):
            a, b = params
            return anp.exp(a + b * Z)

        def phi_init(self, life, Z):
            b, a = anp.polyfit(Z.flatten(), anp.log(life), 1)
            return [float(a), float(b)]

    model = AcceleratedLife(Weibull, MyStressModel()).fit(x, Z=stress, c=c)

The fit calls a custom model's ``phi`` once for each distinct stress row.
If ``phi`` also takes a 2-D array of stress rows and gives one life per
row, as the built-in models do (``MyStressModel`` does: it is elementwise
in ``Z``), set the class attribute ``phi_takes_rows = True``. The fit then
finds every row's life in one call, which matters when the stress is
continuous and every row has its own.

.. autoclass:: surpyval.univariate.regression.accelerated_life.parameter_substitution.ParameterSubstitutionFitter
    :members: fit, fit_from_df, sf, ff, df

.. autoclass:: surpyval.univariate.regression.accelerated_life.lifemodel.LifeModel
    :members:


Time-varying covariate schedules
--------------------------------

A ``StepSchedule`` describes a piecewise-constant covariate path ``Z(t)`` for
``sf_tvc`` / ``Hf_tvc`` evaluation. Build one structurally
(``from_changepoints`` / ``from_intervals`` / ``cyclic`` / ``constant``) or from
a step-valued expression string in ``t`` (``from_expression``); see
:ref:`tvc-parametric` for worked examples. ``StepValuedError`` is raised
when an expression is not provably step-valued.

.. autoclass:: surpyval.univariate.regression.tvc_schedule.StepSchedule
    :members:

.. autoclass:: surpyval.univariate.regression.tvc_schedule.StepValuedError
    :exclude-members: add_note, with_traceback

A ``CovariatePath`` describes a continuously varying covariate path: straight
lines between points (``from_points``, a repeated time being a jump) or a
vectorised function of time (``from_callable``), either optionally periodic.
``sf_tvc`` / ``Hf_tvc`` integrate the model's hazard along it to a relative
error of about ``1e-10`` (``cb_tvc`` and ``mean_tvc`` build on them), and Cox
sums its baseline jumps along it exactly. A function of time with kinks or
jumps needs them listed in ``breakpoints`` for an exact answer. Any not
listed are looked for: a jump is reached to about ``1e-10`` and a kink to a
few ``1e-9``. A brief change, one that comes and goes between a few of the
times sampled, can be missed whole; the call warns, unless the change is
briefer than about 1/2,500 of the time asked.
It is a known, external path. A fitted model is evaluated along it, and
item records whose ``time_varying_covariates`` are paths are fitted on
them, each path cut into steps (``to_steps``) that are halved until the
fit stops moving. See :ref:`tvc-continuous` and
:ref:`tvc-fit-continuous`.

.. autoclass:: surpyval.univariate.regression.tvc_path.CovariatePath
    :members: from_points, from_callable, breakpoints, p
    :special-members: __call__


The fitted model
----------------

Every parametric regression ``fit`` returns a
``ParametricRegressionModel`` carrying the fitted distribution and
covariate parameters together with prediction, plotting and
serialisation methods.

.. autoclass:: surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel
    :members:

``model.at(Z)`` binds one row of covariates and gives that unit's life as a plain
life model:

.. autoclass:: surpyval.LifeAtCovariates
    :members: sf, ff, df, hf, qf, random, mean, rmst, cb, quantile_cb

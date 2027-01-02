Parametric SurPyval Modelling
=============================

The parametric API is essentially the exact same as the non-parametric API. All models are fit by a
call to the ``fit()`` method. However, the parametric models have more options that are only applicable to parametric modelling. The inputs of ``x`` for the random variable, ``c`` for the censoring flag, ``n``
for count of each ``x``, ``xl`` and ``xr`` for intervally censored data (can't be used with ``x``) ``t``
for the truncation matrix, ``tl`` for the left truncation scalar or array, and ``tr`` for the right truncation scalar or array all remain.

These ingredients compose freely — any mix of censoring, counts and truncation
in a single ``fit`` call — and the same convention is used by every model in
the package (non-parametric, regression, recurrent, competing-risks and
copula). See :doc:`Data Wrangler Examples` for worked examples that combine
them and convert between input formats.

On top of the data, ``fit`` takes the options that describe the *model* and
how to estimate it. Each is demonstrated below:

- ``how``: the estimation method, one of ``'MLE'`` (the default), ``'MPS'``,
  ``'MSE'``, ``'MPP'`` or ``'MOM'``;
- ``offset=True``: add a threshold (shift) parameter ``gamma``;
- ``lfp=True``: a limited failure population, where only a proportion
  ``lfp_p`` can ever fail;
- ``zi=True``: zero inflation, where a proportion ``f0`` fails at time zero;
- ``fixed``: a dictionary of parameters to hold at known values;
- ``init``: a starting point for the optimiser;
- ``heuristic``, ``rr``, ``on_d_is_0`` and ``turnbull_estimator``: options for
  probability plotting.

What each estimation method optimises, and why each accepts the data it does,
is explained in :doc:`Parametric Estimation`. The API reference for every
distribution is listed in :doc:`surpyval.parametric`, and the fitted model
object is documented in :doc:`Parametric model API <univariate/parametric_class>`.

Available distributions
-----------------------

Every distribution is an object in the ``surpyval`` namespace
(``surv.Weibull``, ``surv.Gamma``, ...) with the same ``fit``,
``from_params`` and distribution functions. The continuous ones are:

.. list-table::
   :header-rows: 1
   :widths: 18 22 14 16 10 20

   * - Distribution
     - Parameters (``parameter_names``)
     - Support
     - ``offset`` / ``zi``
     - ``how='MPP'``
     - Solved in closed form
   * - ``Exponential``
     - ``failure_rate``
     - :math:`(0, \infty)`
     - yes / yes
     - yes
     - MLE (exact and right-censored data, left truncation)
   * - ``Weibull``
     - ``alpha``, ``beta``
     - :math:`(0, \infty)`
     - yes / yes
     - yes
     -
   * - ``ExpoWeibull``
     - ``alpha``, ``beta``, ``mu``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     -
   * - ``Gamma``
     - ``alpha``, ``beta``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     - MOM
   * - ``LogNormal`` (also ``Galton``)
     - ``mu``, ``sigma``
     - :math:`(0, \infty)`
     - yes / yes
     - yes
     - MLE (complete data); MOM
   * - ``LogLogistic``
     - ``alpha``, ``beta``
     - :math:`(0, \infty)`
     - yes / yes
     - yes
     -
   * - ``Rayleigh``
     - ``sigma``
     - :math:`(0, \infty)`
     - yes / yes
     - yes
     -
   * - ``Normal`` (also ``Gauss``)
     - ``mu``, ``sigma``
     - :math:`(-\infty, \infty)`
     - no / no
     - yes
     - MLE (complete data)
   * - ``Gumbel`` (smallest extreme value)
     - ``mu``, ``sigma``
     - :math:`(-\infty, \infty)`
     - no / no
     - yes
     -
   * - ``GumbelLEV`` (largest extreme value)
     - ``mu``, ``sigma``
     - :math:`(-\infty, \infty)`
     - no / no
     - yes
     -
   * - ``Logistic``
     - ``mu``, ``sigma``
     - :math:`(-\infty, \infty)`
     - no / no
     - yes
     -
   * - ``Uniform``
     - ``a``, ``b``
     - :math:`[a, b]`
     - no / no
     - yes
     - MLE; MOM
   * - ``Beta``
     - ``alpha``, ``beta``
     - :math:`[0, 1]`
     - no / yes
     - no
     - MOM
   * - ``Beta4``
     - ``alpha``, ``beta``, ``a``, ``b``
     - :math:`[a, b]`
     - no / no
     - no
     -
   * - ``BirnbaumSaunders``
     - ``alpha``, ``beta``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     -
   * - ``GeneralizedF``
     - ``mu``, ``sigma``, ``Q``, ``P``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     -
   * - ``GeneralizedGamma``
     - ``mu``, ``sigma``, ``Q``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     -
   * - ``Gompertz``
     - ``shape``, ``rate``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     -
   * - ``InverseGaussian``
     - ``mu``, ``lam``
     - :math:`(0, \infty)`
     - yes / yes
     - no
     - MLE (complete data)
   * - ``Hypoexponential``
     - ``lambda_1``, ..., ``lambda_m`` (``stages=m``)
     - :math:`(0, \infty)`
     - yes / yes
     - no
     -
   * - ``CustomDistribution``
     - your own
     - your own
     - if the support is :math:`(0, \infty)`
     - no
     -

``Gauss`` is another name for ``Normal``, and ``Galton`` another name for
``LogNormal``. A model fitted with one saves and loads as that name (its
``repr`` and ``to_dict`` show it) and is otherwise identical: the same fit to
the last digit, the same checks and refusals, and wherever SurPyval asks
which distribution a model has (``fit_best``, ``AcceleratedLife``, the
diagnostics), it is taken as the ``Normal`` or ``LogNormal``.
``dist.canonical_name`` gives that name (``sp.Gauss.canonical_name`` is
``"Normal"``). Every distribution in the table also accepts ``lfp=True``. The discrete lifetimes
(``Geometric``, ``DiscreteWeibull``, ``NegativeBinomial``, ``BetaGeometric``,
``Discretize`` and ``Poisson``) and the per-demand and degenerate models
(``Bernoulli``, ``FixedEventProbability``, ``Binomial``, ``ExactEventTime``,
``InstantlyOccurs`` and ``NeverOccurs``) have their own sections below, and the
flexible Royston-Parmar model and mixtures of any of these have theirs.

Complete Data
-------------

The easiest and simplest case is that when you have a dataset of exactly observed data. that is,
you have one array of data with the values at which they failed. Fitting a parametric distribution
to the data can be done with a simple call to the ``fit()`` method:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(10)
    x = surv.Weibull.random(50, 30., 9.)
    model = surv.Weibull.fit(x)
    model

To visualise the outcome of this fit we can inspect the results on a probability plot:

.. jupyter-execute::

    model.plot()

The points, the fitted line and its confidence bounds are drawn in one colour,
the next of the axes' colour cycle, so several models can share one plot;
``label=`` names the fitted line in a legend, ``color=`` sets the colour, and
other keyword arguments (``linestyle``, ``linewidth``, ...) go to the fitted
line. To compare two populations:

.. jupyter-execute::

    from matplotlib import pyplot as plt

    other = surv.Weibull.fit(surv.Weibull.random(50, 40., 5.))
    fig, ax = plt.subplots()
    model.plot(ax=ax, label="first")
    other.plot(ax=ax, label="second")
    ax.legend();

The :code:`model` object from the above example can be used to calculate the density of the distribution with the parameters found with the best fit from above. This is very easy to do:

.. jupyter-execute::

    from matplotlib import pyplot as plt

    x_plot = np.linspace(10, 50, 1000)
    f = model.df(x_plot)
    plt.plot(x_plot, f)

The CDF :code:`ff()`, Survival (or Reliability) :code:`sf()`, hazard
rate :code:`hf()`, or cumulative hazard rate :code:`Hf()` can be computed as
well. This functionality makes it very easy to work with surpyval models to
determine risks or to pass the function to other libraries to find optimal
trade-offs.

Working with a fitted model
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The fitted parameters are in ``model.params``, in the order given by
``model.parameter_names`` (the distribution's ``parameter_names``), and each
is also available by name:

.. jupyter-execute::

    print(model.parameter_names, model.params)
    print("alpha =", model.alpha, " beta =", model.beta)

Every function of the distribution is a method of the model. As well as the
five functions above there is the quantile function ``qf`` (the inverse of
the CDF, so ``model.qf(0.1)`` is the "B10 life" by which 10% have failed), the
conditional survival ``cs(x, given)`` (the probability of surviving a
further ``x`` given survival to ``given``, the ratio
:math:`R(given + x)/R(given)` of the model's own survival function, so it
counts any never-failing or zero-inflated proportion and any offset), and
the summary statistics:

.. jupyter-execute::

    t = np.array([20., 30., 40.])
    print("R(t)   :", model.sf(t))
    print("F(t)   :", model.ff(t))
    print("h(t)   :", model.hf(t))
    print("H(t)   :", model.Hf(t))
    print("B10    :", model.qf(0.1))
    print("median :", model.qf(0.5))
    print("P(survive 5 more | survived 25):", model.cs(5, given=25))
    print("mean, variance :", model.mean(), model.var())
    print("E[X^2], entropy:", model.moment(2), model.entropy())

The chance of failing in the next window, given the age now, is
``1 - cs(x, given)``. ``cs_cb(x, given, on="ff")`` puts bounds on it (and
``on="sf"``, the default, on the conditional survival). In words: the item
has come through the risk it met up to ``given``, so what is left is the
cumulative hazard between ``given`` and ``given + x``; the bound is a bound on
that hazard, :math:`\Delta H = H(given + x) - H(given)`, carried to
:math:`1 - e^{-\Delta H}`. ``method="wald"`` (the delta method on
:math:`\log \Delta H`) and ``method="lr"`` (its extreme over the likelihood
region) are given; at ``given = 0`` they are ``cb``'s:

.. jupyter-execute::

    print("P(fail in next 5 | survived 25):", 1 - model.cs(5, given=25))
    print("95% bounds                     :", model.cs_cb(5, 25, on="ff"))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _c = model.cs_cb(5, 25, on="ff")
    assert _c[0] < 1 - model.cs(5, given=25) < _c[1]

The model also records how it was made: the estimation method, the optimiser
that converged (see :doc:`Parametric Estimation`), whether a maximum
likelihood fit reached the maximum of its likelihood (``maximum``:
``'verified'`` where that is proven, ``'not proven'`` where the fit passes every
check and SurPyval has no proof that no other parameter values fit better, or
``'local maximum'``, ``'unverified'`` or ``'no finite maximum'``, the last two
with a warning; see
:class:`~surpyval.univariate.parametric.parametric.Parametric`), the support,
and, for a maximum likelihood fit, the parameter covariance ``covariance()``
whose diagonal holds the squared standard errors (``standard_errors()``).
``hess_inv`` is the inverse Hessian of the negative log-likelihood; without
weights it is the same matrix, but with weights ``w`` the covariance is the
robust one and ``hess_inv`` is not a variance (see :doc:`Weighted Data`), so
use ``covariance()`` for a variance:

.. jupyter-execute::

    print("fitted by :", model.method, "using", model.optimizer)
    print("maximum   :", model.maximum)
    print("support   :", model.support)
    print("std errors:", model.standard_errors())

Which parameter is each row of the covariance?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``covariance_names`` names the rows (and columns) of ``covariance()`` and
the entries of ``standard_errors()``, in order. A plain fit has one row per
distribution parameter, the same as ``parameter_names``. A fit with a
limited failure population (``lfp=True``) adds a row for the proportion
that can fail, ``lfp_p``, and one with zero inflation (``zi=True``) adds a
row for the fraction failed at time 0, ``f0``, in that order:

.. jupyter-execute::

    import numpy as np
    rng = np.random.default_rng(0)
    x = np.r_[rng.weibull(2, 200) * 100, np.zeros(20)]
    zi_model = surv.Weibull.fit(x, zi=True)
    print(zi_model.covariance_names)
    se = zi_model.standard_errors()
    print({n: round(float(v), 4) for n, v in zip(zi_model.covariance_names, se)})

Two cases keep a parameter out of the variances:

- A parameter **fixed** at fit time (``fixed={"beta": 2}``) is known, so
  its row and column are zeros; it keeps its name and place.
- The **offset** ``gamma`` of an ``offset=True`` fit has no row. It is a
  threshold, the earliest time a failure can happen, and the usual
  standard error is unreliable for it: the fit often sits on or near the
  first failure, where the likelihood is not smooth. In a simulation of
  200-unit Weibull samples, a 95% interval from that standard error caught
  the true offset only 89% of the time for a shape of 3.5 and 76% for a
  shape of 1.5, and below a shape of 1 there was no standard error at all.
  So the covariance holds ``gamma`` at its estimate, and the other rows are
  the variances given ``gamma``. Bound the offset itself with
  ``param_cb("gamma", method="lr")`` or ``method="bootstrap"``.

To simulate parameter uncertainty, draw from a multivariate normal with
these names: the estimates are ``params`` then ``lfp_p`` and ``f0`` (where
the model has them), in the order of ``covariance_names``.

.. jupyter-execute::

    est = {**dict(zip(zi_model.parameter_names, zi_model.params)),
           "f0": zi_model.f0}
    centre = [est[name] for name in zi_model.covariance_names]
    draws = rng.multivariate_normal(centre, zi_model.covariance(), 5)
    print({n: round(float(v), 3) for n, v in zip(zi_model.covariance_names, draws[0])})

``parameter_names`` stays the distribution's parameters (the entries of
``params``), and ``hess_inv`` stays the distribution's block of the inverse
Hessian, so neither changes with ``lfp`` or ``zi``.

The distributions can also be used directly, without a model, by passing
the parameters after ``x``. This is handy for a quick calculation:

.. jupyter-execute::

    surv.Weibull.sf(t, 30., 9.)

Models from known parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Not every model comes from data. A supplier's datasheet, a handbook value or
an earlier analysis may give you the parameters, and ``from_params`` builds a
full model from them, with all of the methods above. It also takes the
structural options as values: ``gamma`` for an offset, ``lfp_p`` for a
limited failure population and ``f0`` for zero inflation (each explained
below).

.. jupyter-execute::

    known = surv.Weibull.from_params([30., 9.])
    print("R(25) =", known.sf(25.))

    shifted = surv.Weibull.from_params([10., 2.], gamma=5.)
    print(shifted)
    print("R at 4, 5 and 10:", shifted.sf([4., 5., 10.]))

Nothing can fail before the offset, so the survival of the shifted model is
exactly one up to ``gamma = 5``.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(shifted.sf([4., 5.]) == 1)

The ``Hypoexponential`` is often built this way. It is the lifetime of
something that must pass through several independent, memoryless stages in
turn: a load-sharing group whose failure rate changes as members fail, or a
warm-standby system. Each stage lasts an exponential time with its own rate,
and the lifetime is their sum. Because the number of stages is up to you, it
takes any number of rates (see :doc:`univariate/hypoexponential`).

.. jupyter-execute::

    from surpyval import Hypoexponential

    # Three stages with rates 0.5, 1.5 and 3.0 per unit time
    standby = Hypoexponential.from_params([0.5, 1.5, 3.0])
    print(standby)
    print("mean:", standby.mean())
    print("R at 1, 2 and 5:", standby.sf([1., 2., 5.]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(standby.mean(), 1 / 0.5 + 1 / 1.5 + 1 / 3)
    assert np.isclose(standby.mean(), 3)

The mean is the sum of the stage means, :math:`1/0.5 + 1/1.5 + 1/3 = 3`, as
it should be. Rates may repeat. When every stage has the same rate the sum is
an Erlang distribution, which is a ``Gamma`` with an integer shape:

.. jupyter-execute::

    erlang = surv.Gamma.from_params([3, 1.0])   # three stages, each with rate 1
    print("R at 1, 2 and 5:", erlang.sf([1., 2., 5.]))
    same = Hypoexponential.from_params([1.0, 1.0, 1.0])
    print("R at 1, 2 and 5:", same.sf([1., 2., 5.]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(same.sf([1., 2., 5.]), erlang.sf([1., 2., 5.]))

When the rates are not known they can be estimated from data. The number of
stages is your choice, given as ``stages``; the rates are then fitted like
any other distribution's parameters, with any censoring or truncation.
Compare fits with different numbers of stages by their AIC. Here 300 units of
a two-stage chain are followed until time 12:

.. jupyter-execute::

    lives = Hypoexponential.random(300, 0.2, 1.0, random_state=7)
    observed = np.minimum(lives, 12)
    censored = (lives > 12).astype(int)
    two = Hypoexponential.fit(observed, censored, stages=2)
    print(two)
    print("AIC, one stage:", surv.Exponential.fit(observed, censored).aic())
    print("AIC, two stages:", two.aic())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert two.maximum == "verified"
    assert two.aic() < surv.Exponential.fit(observed, censored).aic()
    assert np.all(np.diff(two.params) >= 0)

The rates are reported slowest stage first: the order of the stages does not
change their sum. A fit with more stages than the data support has a rate
that runs to infinity -- a stage that takes no time -- and warns, saying to
fit fewer.

Random samples
^^^^^^^^^^^^^^

Random samples are drawn with ``random``, either from a distribution with
given parameters or from a model. They are useful for simulation studies,
for testing an analysis on data where you know the answer (as the examples
on this page do), and for Monte Carlo propagation of risk. Seed numpy's
generator to make them repeatable. A model can also be sampled *truncated*,
between ``a`` and ``b``:

.. jupyter-execute::

    np.random.seed(1)
    print(surv.Weibull.random(5, 30., 9.))   # from the distribution
    print(model.random(5))                   # from a fitted model
    print(model.random(5, a=25, b=30))       # only values between 25 and 30

A unit of a limited failure population that never fails is drawn as ``inf``,
and one dead on arrival (zero inflation) as exactly 0; ``random_data`` returns
the sample as ``(x, c, n, t)`` arrays to fit, with the never-failing units right
censored. A truncated draw from an offset, limited-failure or zero-inflated
model is the model's own distribution given the window ``(a, b]``: the units
dead on arrival are in it where it holds 0, the ones that never fail where it
has no upper end, and nothing lies below the offset.

.. jupyter-execute::

    lfp_zi = surv.Weibull.from_params([10, 3], lfp_p=0.8, f0=0.1)
    print(lfp_zi.random(6, a=-1, b=12, random_state=2))   # can hold 0, never inf
    print(lfp_zi.random(6, a=5, random_state=2))          # can hold inf, never 0

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _x = lfp_zi.random(200, a=-1, b=12, random_state=2)
    assert np.all((_x > -1) & (_x <= 12)) and np.any(_x == 0)
    _x = lfp_zi.random(200, a=5, random_state=2)
    assert np.all(_x > 5) and np.any(np.isinf(_x))

Saving and loading a model
^^^^^^^^^^^^^^^^^^^^^^^^^^

A fitted model can be stored and restored with ``to_dict`` and
``surpyval.from_dict``, or written to a JSON file with ``to_json`` and read
back with ``surpyval.from_json``. The package-level readers work out which
kind of model wrote the file, so the same call restores a Weibull, a mixture,
a Royston-Parmar model or any other SurPyval model (see
:doc:`surpyval.serialisation`).

.. jupyter-execute::

    import os
    import tempfile

    restored = surv.from_dict(model.to_dict())
    print(restored.sf(25.), model.sf(25.))

    path = os.path.join(tempfile.mkdtemp(), "weibull.json")
    model.to_json(path)
    print(surv.from_json(path).params)

The dictionary holds the parameters, their covariance, the fitted
negative log-likelihood and the sample size of the information criteria but,
by default, not the data. So a restored model can still give Wald confidence
bounds and every information criterion (``neg_ll()``, ``aic()``, ``aic_c()``,
``bic()``), but not likelihood-ratio bounds, which it refuses, and its
``plot()`` draws the line without the data's points. Pass ``with_data=True`` to ``to_dict`` (or ``to_json``) to keep the
data, which restores the points and the likelihood-ratio bounds. A model of a ``Discretize``
distribution is saved and restored the same way; one of a
``CustomDistribution`` is restored once the same distribution has been
constructed again (see :doc:`CustomDistribution <univariate/custom>`).

Using censored data
-------------------

Right Censored
^^^^^^^^^^^^^^

A common complication in survival analysis is that all the data is not
observed up to the point of failure (or death). In this case the data is
right censored, see the :doc:`Types of Data` section for a more detailed discussion,
surpyval offers a very clean and easy way to model this. First, let's create
a simulated data set:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(10)
    x = surv.Weibull.random(50, 30, 2.)
    observation_limit = 40
    # Censoring flag
    c = (x >= observation_limit).astype(int)
    x[x >= observation_limit] = observation_limit

In this example, we created 50 random Weibull distributed values with
alpha = 30 and beta = 2. For this example the observation window has been
set to 40. This value is where we stopped observing the events. For all the
randomly generated values that are above this limit we create the censoring
flag array c. This array has zeros where the event time was observed, and a 1
where the value is above the recorded value. For all the values in the data
that are above 40 we set them to 40. This is a common occurrence in survival
analysis and surpyval is designed to accept this input with a simple call:

.. jupyter-execute::

    model = surv.Weibull.fit(x, c)
    model

The plot for this can be seen to be:

.. jupyter-execute::

    model.plot(show_censored=True)

The points are the failures only. A suspension (a right-censored unit)
moves the plotting positions of the failures after it, but has no position
of its own, so it is not drawn as a point (the convention of Abernethy's
*New Weibull Handbook* and of Weibull++); ``show_censored=True`` marks the
suspension times with ticks along the time axis, here the censored units at
40. The time axis still spans every time.

For a plot of your own, ``get_plot_data()`` returns every row of the
plotting positions as ``x_`` and ``F``, suspensions included, with a boolean
mask ``failed`` selecting the failures (the points drawn above,
``d["x_"][d["failed"]]`` and ``d["F"][d["failed"]]``) and the suspension
times as ``x_censored``:

.. jupyter-execute::

    d = model.get_plot_data()
    print(len(d["x_"]), "rows,", d["failed"].sum(), "failures")
    print("suspension times:", d["x_censored"])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert d["failed"].sum() == (c == 0).sum() and list(d["x_censored"]) == [40]
    assert len(d["x_"]) == len(np.unique(x))

The results from this model are very close to the data we input, and with only 50 samples.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(model.params / [30, 2] - 1) < 0.15), model.params
    _right_censored = model.params          # compared after left censoring

Left Censored
^^^^^^^^^^^^^

The above example can be extended to another kind of censoring; left censored data. This is the case where the values are known to fall below a particular value. We can change our example data set to have a start observation time for which we will left censor all the data below that:

.. jupyter-execute::

    observation_start = 10
    # Censoring flag
    c[x <= observation_start] = -1
    x[x <= observation_start] = observation_start

That is, we set the start of the observations at 10 and flag that all the values at or below this are left censored. We can then use the updated values of x and c:

.. jupyter-execute::

    model = surv.Weibull.fit(x, c)
    model

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

The values did not substantially change, although the plot does look different as there are no values below 10. Note the ``heuristic="Turnbull"``: left-censored units have no rank, so the plotting positions have to come from the Turnbull estimator.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model.params, _right_censored, rtol=0.05), model.params


Intervally Censored
^^^^^^^^^^^^^^^^^^^

The next type of censoring that is naturally handled by surpyval is interval censoring. Creating another example data set:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(30)
    x = surv.Weibull.random(100, 30, 10.)
    n, xx = np.histogram(x, bins=[20, 23, 26, 29, 32, 35, 38])
    x = np.vstack([xx[0:-1], xx[1:]]).T

In this example we have created the variable x with a matrix of the intervals within which each of the observations have failed. That is each exact observation has been binned into a window and the x array has an entry [left, right] within which the event failed. We also have the n array that has the count of the failures within the window. With these two values we can make the simple surpyval call:

.. jupyter-execute::

    model = surv.Weibull.fit(x, n=n)
    model

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

Again, we have a result that is very close to the original parameters.
SurPyval can take as input an arbitrary combination of censored data. This
plot also looks to be a great fit! The data at the tails are a little bit
off, but the data are binned into only six intervals and the core of the model matches the data
quite well.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(model.params / [30, 10] - 1) < 0.1), model.params

The same intervals can be given as two separate arrays, ``xl`` for the left
ends and ``xr`` for the right ends, which is often how inspection data arrive.
It is the same data, so it is the same fit:

.. jupyter-execute::

    surv.Weibull.fit(xl=xx[:-1], xr=xx[1:], n=n).params

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(surv.Weibull.fit(xl=xx[:-1], xr=xx[1:], n=n).params,
                       model.params)

A row with ``xl == xr`` is treated as an exact observation, a row with
``xr = np.inf`` as right censored and a row with ``xl = -np.inf`` as left
censored, so these two arrays can describe any mix of censoring.

Mixed Censoring
^^^^^^^^^^^^^^^

Mixed censoring, or arbitrary censoring is easily handled by SurPyval. So no matter the combination
of the data that you have, SurPyval will be able to fit a distribution to it.

.. jupyter-execute::

    import surpyval as surv

    x  = [0, 1, 2, [3, 4], [6, 10], [4, 8], 5, 19, 10, 13, 15]
    c  = [0, 0, 1, 2, 2, 2, 0, -1, 0, 1, 0]
    surv.Gumbel.fit(x, c=c)

Using truncated data
--------------------

Left truncated
^^^^^^^^^^^^^^

Surpyval has the capacity to handle arbitrary truncated data. A common occurrence of this is in the insurance industry data. When customers make a claim on their policies they have to pay an 'excess' which is a charge to submit a claim for processing. If say, the excess on a set of policies in an area is $250, then it would not be logical for a customer to submit a claim for a loss of less than that number. Therefore there will be no claims under $250. This can also happen in engineering where a part may be tested up to some limit prior to be sold, therefore, as a customer you need to make sure you take into account the fact that some parts would have been rejected at the end of the line which you may not have seen. So a washing machine may run through 25 cycles prior to shipping. This is similar to, but distinct from censoring. When something is left censored, we know there was a failure or event below the threshold.  Whereas with truncation, we do not see any variables below the threshold. A simulated example may explain this better:

.. jupyter-execute::

    import numpy as np
    import surpyval as surv

    np.random.seed(10)
    x = surv.Weibull.random(100, 100, 0.6)
    # Keep only those values greater than 25
    threshold = 25
    x = x[x > threshold]

We have therefore simulated a scenario where we have taken 100 random samples from a fat tailed Weibull distribution. We then filter to keep only those records that are above the threshold. In this case we assume we haven't seen the data for the washing machines with less than 25 cycles. To understand what could go wrong if we ignore this, what do we get if we assume all the data are failures and there is no truncation?

.. jupyter-execute::

    model = surv.Weibull.fit(x=x)
    print(model.params)

With a plot that looks like:

.. jupyter-execute::

    model.plot()

Looking at the parameters of the distribution, you can see that the beta value is greater than 1. Although only slightly, this implies that this distribution has an increasing hazard rate. If you were the operator of the washing machines (e.g. a hotel or a laundromat) and any downtime had a cost, you would conclude from this that replacing the machines after a fixed time would be a good policy.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert 1 < model.params[1] < 1.1, model.params     # "only slightly"

But if you take the truncation into account:

.. jupyter-execute::

    model = surv.Weibull.fit(x=x, tl=threshold)
    print(model.params)

With the plot:

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

You can see now that the model fits the data much better, but also that the beta parameter is actually below 1. This shows that ignoring the left-truncated data in parametric estimation can lead to errors in prediction.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.params[1] < 1, model.params

Right truncated
^^^^^^^^^^^^^^^

The example from above can be continued for right-truncated data as well. Here the data come from a Normal distribution with a mean of 100 and a standard deviation of 10, but only values between 85 and 115 could be recorded:

.. jupyter-execute::

    import numpy as np
    import surpyval as surv

    np.random.seed(10)
    x = surv.Normal.random(100, 100, 10)
    tl = 85
    tr = 115
    # Truncate the data
    x = x[(x > tl) & (x < tr)]
    print(len(x), "values were recorded")

    naive = surv.Normal.fit(x)
    model = surv.Normal.fit(x=x, tl=tl, tr=tr)
    print("ignoring the truncation :", naive.params)
    print("with the truncation     :", model.params)

When plotted we get:

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

From the output above, the number of data points we have has been reduced from the simulated 100, down to 87. Both fits find the centre, but the naive fit badly underestimates the spread: the truncation removed the tails, so the recorded values look less variable than the population really is. Accounting for the truncation moves the estimate of :math:`\sigma` back towards the true value of 10. It cannot recover it completely -- the tails that carry most of the information about the spread were never recorded -- which is a useful reminder that truncation costs information even when it is modelled correctly.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert len(x) == 87
    assert abs(naive.params[0] - 100) < 1 and abs(model.params[0] - 100) < 1
    assert naive.params[1] < model.params[1] < 10, (naive.params, model.params)

In the cases above we used a scalar value for the truncation values. But some data has individual values for left truncation. This is seen in trials where someone may join the trial as a late entry. Therefore each data point as an entry time. For example:

.. jupyter-execute::

    import surpyval as surv

    x  = [3, 4, 6, 7, 9, 10]
    tl = [0, 0, 0, 0, 5, 2]

    model = surv.Weibull.fit(x, tl=tl)
    print(model.params)


Intervally and Arbitrarily truncated
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Surpyval can even work with arbitrary left and right truncation:

.. jupyter-execute::

    import surpyval as surv

    x  = [3, 4, 6, 7, 9, 10]
    tl = [0, 0, 0, 0, 5, 2]
    tr = [10, 9, 8, 10, 15, 15]

    model = surv.Weibull.fit(x, tl=tl, tr=tr)
    print(model.params)

In the above example we used both the tl and tr. However, surpyval has a flexible API where it can take the truncation data as a two dimensional array:

.. jupyter-execute::

    import surpyval as surv

    x  = [3, 4, 6, 7, 9, 10]
    t =  [[0, 10], [0, 9], [0, 8], [0, 10], [5, 15], [2, 15]]

    model = surv.Weibull.fit(x, t=t)
    print(model.params)

Which, obviously, gives the same result. This shows the flexibility of the surpyval API, you can use scalar, array, or matrix values for the truncations using the t, tl, and tr keywords with the fit method and surpyval does the rest.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _tl_tr = surv.Weibull.fit(x, tl=[0, 0, 0, 0, 5, 2],
                              tr=[10, 9, 8, 10, 15, 15])
    assert np.allclose(model.params, _tl_tr.params)

Truncation needs a method that models it. Maximum likelihood handles any
truncation, and so do MPS, MSE and MOM; probability plotting handles it only through the
non-parametric estimate, with the limitation shown at the end of the section
on alternate estimation methods below.

Offsets
-------

Another common feature in survival analysis is a requirement to fit a distribution with an offset. These distributions are sometimes referred to as the two-parameter (e.g. two parameter exponential) three parameter, (e.g., the three parameter Weibull), or four parameter (e.g four parameter Exponentiated Weibull distribution). SurPyval however just uses an ``offset`` to increase the numbers of parameters and allow the distribution to be shifted.

Using data from Weibull's original paper for the strength of Bofors steel shows when this might be necessary. Weibull tested 389 specimens and counted how many had yielded by each strength. So each specimen is known to have yielded in a range: above one strength in the table, and by the next. Those ranges are what to fit (see `Intervally Censored`_), with ``-np.inf`` as the start of the first one:

.. jupyter-execute::

    import numpy as np
    import surpyval as surv
    from surpyval.datasets import load_bofors_steel

    df = load_bofors_steel()
    xr = df['x']
    xl = df['x'].shift(fill_value=-np.inf)
    n = df['n']

    model = surv.Weibull.fit(xl=xl, xr=xr, n=n)
    print(model.params)

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

The above plot does not look to be a good fit. However, if we use an offset we can use the three parameter Weibull distribution to attempt to get a better fit. Using offset values with surpyval is very easy:

.. jupyter-execute::

    model = surv.Weibull.fit(xl=xl, xr=xr, n=n, offset=True, solve=True)
    print(model)

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose([model.gamma, *model.params], [38.640, 7.645, 2.923], atol=1e-3)
    assert model.maximum == "verified"

This is evidently a much better fit! It is also close to Weibull's own: an offset of 38.57, a scale of 7.74 and a shape of 2.934. With ``solve=True`` SurPyval counts the peaks of the likelihood as well, and here proves that no other Weibull with an offset fits these data better (``model.maximum`` is ``"verified"``).

If each specimen is taken to have yielded at exactly the strength in the table, the answer is another one, and so is what can be proven of it:

.. jupyter-execute::

    exact = surv.Weibull.fit(x=df['x'], n=n, offset=True, solve=True)
    print(round(exact.gamma, 2), exact.params.round(2))
    print(exact.maximum_check().status, 'for', exact.maximum_check().region)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose([exact.gamma, *exact.params], [39.766, 7.142, 2.620], atol=1e-3)
    assert exact.maximum == "local maximum"
    assert exact.maximum_check().region.endswith("(beta) of 1 or more")

With a failure at an exactly known value there is always a second way for the likelihood to grow. Move the offset up against the lowest value and let the shape be below 1: the density at that value goes to infinity, and the likelihood with it, however badly the rest of the data are described. That is no use as a fit. Here the offset would have to be within 10\ :sup:`-30` of 40.8 before it did better than the peak, closer than a computer's numbers can be. So the fit is the peak, and what is proven is that it is the best with a shape of 1 or more. Data given as ranges do not have this trouble, as a range has no density to go to infinity.

The offset value for an offset distribution is saved as :code:`gamma` in the model object, and every method of the model -- ``sf``, ``qf``, ``mean`` and the rest -- includes the shift. Offsets can be used for any continuous distribution whose support is the half real line :math:`(0, \infty)`: those marked in the table at the top of this page, and a custom distribution declared on that support. For example:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(10)
    x = surv.LogLogistic.random(100, 10, 3) + 10
    model = surv.LogLogistic.fit(x, offset=True, how='MLE')
    print(model)

.. jupyter-execute::

    model.plot()

A four parameter exponentiated Weibull can also be found:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(10)
    x = surv.ExpoWeibull.random(100, 10, 1.2, 4) + 10
    model = surv.ExpoWeibull.fit(x, offset=True)
    print(model)

.. jupyter-execute::

    model.plot()

Offsets only make sense for distributions supported on the half real line ``[0, inf)`` - the offset ``gamma`` simply slides the lower bound of the support. A distribution on the whole real line, such as the Normal, can already sit anywhere, so ``surv.Normal.fit(x, offset=True)`` raises a ``ValueError``. A distribution with a finite upper bound, such as the Beta distribution on ``[0, 1]``, cannot be offset either, and ``surv.Beta.fit(x, offset=True)`` will also raise a ``ValueError``. Sliding the lower bound while pinning the upper bound at 1 does not produce another member of the Beta family. If your data are bounded on both sides and you need to estimate where those bounds are, use the four parameter Beta distribution (``Beta4``) instead, which estimates the lower bound ``a`` and upper bound ``b`` along with the two shape parameters:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(10)
    x = surv.Beta4.random(10000, 3., 4., 10., 20.)
    model = surv.Beta4.fit(x)
    print(model)

With both shapes above 1, as here, maximum likelihood is fine: the fit is at
an ordinary peak of the likelihood. The print calls it a local one because
the likelihood has no highest point, here and on nearly any data with a
failure at a known age, once the ends are estimated. Where a shape is below 1
the density is infinite at that end of the support, and with the end moved
onto the smallest or largest observation the likelihood has no limit. On some
data a fit does run there, and stops wherever its search gave up. Such a fit
warns "No finite maximum", and records it in ``model.maximum``; every bound of
it is refused, Wald, likelihood-ratio and bootstrap alike, as the fit is where
the search stopped and no interval about it has a meaning (#1862). Fit with
``how="MPS"`` instead: maximum product of spacings has no such limit, and its estimates
are the same whatever the units of the data.

It can also have no maximum because the data have no use for an end: as
the support grows on one side the Beta4 tends to a gamma distribution from
its other end, and as it grows on both to a Normal, and on data that one of
those describes the likelihood rises all the way there. That fit warns "No
finite maximum" too, names the distribution to fit instead, and stands next
to the limit. Its curve is that of the limit; its parameters say only that
the support is wide.

The first likelihood-ratio bound on a function of a ``Beta4`` fitted to
interval-censored data can take a few minutes; later ones on the same model
take about 15 seconds.

A caution: offset parameters can be unidentifiable
--------------------------------------------------

The offset ``gamma`` is a *threshold* parameter, and threshold parameters are statistically awkward. ``gamma`` trades off against the shape and scale parameters, so two very different parameter tuples can describe almost the same distribution. A high-shape Gamma sitting near the origin is, by the central limit theorem, nearly the same bell-shaped curve as a moderate Gamma shifted out to 10. The likelihood surface is correspondingly flat along that trade-off, which makes a threshold fit far more sensitive to its starting point than an ordinary two-parameter fit.

In practice that sensitivity is the estimator's problem to solve, not yours. Shifted Gamma data is recovered by every fit method that the Gamma supports:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(0)
    x = surv.Gamma.random(10_000, 3.0, 2.0) + 10.0

    print('Truth : gamma=10.000, alpha=3.000, beta=2.000')
    offset_fits = {}
    for how in ['MOM', 'MSE', 'MPS', 'MLE']:
        m = offset_fits[how] = surv.Gamma.fit(x, offset=True, how=how)
        print('{:6s}: gamma={:.3f}, alpha={:.3f}, beta={:.3f}'.format(
            how, m.gamma, *m.params))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    for _how, _m in offset_fits.items():
        _est = np.r_[_m.gamma, _m.params]
        assert np.all(np.abs(_est / [10, 3, 2] - 1) < 0.1), (_how, _est)

``MPP`` is absent from that list because the Gamma does not offer it. A
probability plot needs a straight-line y-axis that can be drawn *before*
the parameters are known; the Gamma's CDF is the regularised incomplete
gamma function, with the shape inside the special function rather than
outside as an exponent, so the only such axis is the inverse incomplete
gamma — which needs the shape. To draw the axis you need the answer.
``Gamma.fit(x, how="MPP")`` raises rather than guessing a shape to draw
the axis with; ``Gamma.plot()`` is unaffected, since by then the fitted
parameters are in hand.

What makes this work is the starting point. Every optimised offset fit (all but MPP, which needs no start) begins with ``gamma`` just below the data, by the data's mean spacing (their range over :math:`n - 1`), and the initialisers read the remaining parameters off ``x - gamma``. Moments taken from the *unshifted* data would be dominated by the offset, and a shape read from them explodes (the method-of-moments shape, the squared mean over the variance, is about 176 on the sample above, for a true shape of 3); from such a start the optimiser can stop on an absurd tuple that is nonetheless an acceptable *distribution*, precisely because of the flat trade-off described above.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _shape = np.mean(x) ** 2 / np.var(x)      # from the unshifted data
    assert round(_shape) == 176, _shape

The underlying caution still stands, though, and it is worth keeping in mind for your own data:

- **Judge an offset fit by what it predicts, not only by the printed parameters.** Plot it against the non-parametric estimate, or compare the survival function, quantiles, mean and variance. Two parameter tuples that look very different can imply nearly the same distribution.
- **If you need ``gamma`` itself to be meaningful** - you are interpreting it as a guaranteed minimum life, say - prefer ``MLE``, which remains the most accurate on the parameters, and treat a single point estimate of a threshold with care regardless of method. ``param_cb('gamma', method='lr')`` gives an interval for it.
- **If the MLE struggles** - a small sample, or a shape that puts an infinite density at the threshold - try ``how='MPS'``, which was designed for exactly this case (see the section on alternate estimation methods below). The likelihood of an offset fit has no finite maximum when ``gamma`` can run onto the first failure: with a Weibull, Gamma or LogLogistic shape below 1 the density there is infinite (for the LogNormal, the scale grows without bound on the way). What a fit reports is the peak on the way there, where there is one. Data proven to leave no peak at any offset are refused, with ``how='MPS'`` recommended, whose spacings have no such limit; where that is not proven, a fit whose ``gamma`` ran onto the smallest observation warns "No finite maximum". The seven failures ``[55, 60, 70, 80, 95, 120, 140]`` leave the three-parameter Weibull no peak, and are refused, while its MPS fit puts ``gamma`` at 49.8, with a shape of 0.95. The two-parameter Exponential is the exception: its density is finite at the threshold, so its maximum at ``gamma`` equal to the first failure is a genuine one.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    import warnings
    _x = [55, 60, 70, 80, 95, 120, 140]
    try:
        surv.Weibull.fit(_x, offset=True)
        _said = ""
    except ValueError as _error:
        _said = str(_error)
    assert "proven to have no peak" in _said and "how='MPS'" in _said, _said
    _m = surv.Weibull.fit(_x, offset=True, how="MPS")
    assert round(_m.gamma, 1) == 49.8 and round(_m.params[1], 2) == 0.95

- **An offset can also run the other way**, down towards :math:`-\infty`, when the data are skewed more to the left than any member of the family can be: the shifted family then approaches its limit -- the Normal for the LogNormal and the Gamma, the smallest extreme value distribution (``Gumbel``) for the Weibull, the ``Logistic`` for the LogLogistic, the law of the log of a GeneralizedGamma for the GeneralizedGamma itself -- and the likelihood rises towards the limit's without reaching it. Data proven to leave no peak at any offset are refused, and the limit itself is recommended (for the LogNormal, Gamma, Weibull and LogLogistic). Where that is not proven the fit warns "No finite maximum" and recommends the limit. The fit returned then is where the search stopped, not a maximum, so its standard errors mean nothing and its Wald bounds are ``nan``, with a warning; its likelihood-ratio bounds are measured from the limit's fit, the best the family can approach, which is what a likelihood-ratio region asks for. On data that are close to Normal this happens even without an outlier: there the data simply do not support an offset, and the limit is the model to fit. With one failure at -1 well below the rest (9 to 22), no offset gives a LogNormal a peak, and its fit is refused: the Normal (log-likelihood -42.27) is the one to fit. Maximum product of spacings is no way out here: its product of spacings rises towards the Normal's in the same way, and an ``how="MPS"`` fit warns "No finite maximum" too.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _x = [-1.0, 8.84, 9.956, 10.953, 11.903, 12.846, 13.816, 14.85, 15.997,
          17.347, 19.096, 21.954]
    _c = [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    _n = [1, 1, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1]
    try:
        surv.LogNormal.fit(_x, _c, _n, offset=True)
        _said = ""
    except ValueError as _error:
        _said = str(_error)
    assert "Fit a Normal" in _said, _said
    _normal = surv.Normal.fit(_x, _c, _n).neg_ll()
    assert round(-_normal, 2) == -42.27
    with warnings.catch_warnings(record=True) as _caught:
        warnings.simplefilter("always")
        _m = surv.LogNormal.fit(_x, _c, _n, offset=True, how="MPS")
    assert [str(w.message)[:18] for w in _caught] == ["No finite maximum:"]
    assert "surpyval.Normal" in str(_caught[0].message)

``test_offset_divergence.py`` in the test suite pins this down for offset Gamma and Rayleigh fits with measured KL and Wasserstein distances alongside parameter tolerances: ``MLE`` is held to 5% on every parameter, and ``MOM`` (on the Rayleigh) to 10%, with the implied distributions essentially identical either way.

Fixing parameters
-----------------

Another useful feature of surpyval is the ability to easily fix parameters. For example:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(30)
    x = surv.Normal.random(50, 10., 2)
    model = surv.Normal.fit(x, fixed={'mu' : 10})
    print(model)

.. jupyter-execute::

    model.plot()

You can see that the mu parameter has been fixed at 10. This can work for distributions with many more parameters, including the offset.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.params[0] == 10

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(30)
    x = surv.ExpoWeibull.random(50, 10., 2, 4) + 10
    model = surv.ExpoWeibull.fit(x, offset=True, fixed={'mu' : 4, 'gamma' : 10, 'alpha' : 10})
    print(model)

.. jupyter-execute::

    model.plot()

We have fit only one of the four parameters of an offset exponentiated-Weibull distribution, holding the other three at known values!

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.gamma == 10 and model.params[0] == 10
    assert model.params[2] == 4

Parameters are fixed by name, using the names in the distribution's
``parameter_names`` plus ``gamma`` for the offset. Fixing works with ``MLE``,
``MPS``, ``MSE`` and ``MOM``, but not with probability plotting, which fits
all of the parameters of its line at once. With ``MOM`` a fixed parameter
needs no equation of its own, so the method matches one moment per *free*
parameter (see :doc:`Parametric Estimation`). A fixed parameter is known rather
than estimated, so it has no standard error, the confidence bounds of the other
parameters are conditional on it, and it does not count in the parameter number
:math:`k` of ``aic()``, ``aic_c()`` and ``bic()``.

Fixing a parameter also reduces how much data a fit needs. A Weibull cannot be
fitted to a single value: a distribution ever more concentrated on it explains
it ever better, so there is no best answer and SurPyval refuses. (:doc:`Proof Record` has what the data need, model by model.) With the shape
fixed -- a common practice in reliability, where a "Weibayes" analysis assumes
a shape from experience -- one value is enough:

.. jupyter-execute::

    surv.Weibull.fit([10.], fixed={'beta': 2.}).params

With *no* failure at all there is still no fit, shape fixed or not: every
unit suspended leaves the likelihood rising without bound as the scale grows
past the suspensions, so ``fit`` raises. The standard answer to "ten units
ran 500 hours with no failure; assuming a shape of 2, how long is the
characteristic life at least?" is not a maximum-likelihood estimate but a
confidence bound, the Weibayes bound (Nelson, 1985; Abernethy's *New Weibull
Handbook*, chapter 6), and ``surpyval.weibayes`` computes it:

.. jupyter-execute::

    bound = surv.weibayes([500] * 10, c=[1] * 10, beta=2, alpha_ci=0.05)
    print("alpha is at least", bound.params[0].round(1))
    print("R(500) is at least", bound.sf(500).round(3))

It returns the Weibull at the bound, so its ``sf`` is the lower bound on
the reliability (0.741 at 500 hours, the same as ``success_run(10)``) and
its ``qf`` the lower bound on a B-life. It takes failures too (the bound
then uses :math:`2r + 2` degrees of freedom), and ``beta=1`` gives the
exponential zero-failure bound on the mean life.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(bound.params[0], 1) == 913.5
    assert round(bound.sf(500), 3) == round(surv.success_run(10), 3) == 0.741

Finally, the optimiser can be given a starting point with ``init``: the
values in the order of ``parameter_names``, with ``gamma`` first if there is an
offset and ``lfp_p`` then ``f0`` last for a limited failure population or zero
inflation. With ``fixed``, ``init`` may list just the free parameters. You
rarely need it, but if a fit fails, a starting point near the answer -- a
shape of 1 and a scale near the mean of the data, say -- is the first thing
to try. A poor ``init`` does no harm: the fit is also started from SurPyval's
own starting points, and the best answer is kept.

.. jupyter-execute::

    np.random.seed(30)
    x = surv.Weibull.random(50, 30., 2.)
    surv.Weibull.fit(x, init=[30., 1.]).params

Modelling with arbitrary input
------------------------------

The surpyval API is extremely flexible. All the unique examples provided above can all be used at once. That is, data can be censored, truncated, and directly observed with offsets and fixing parameters. The API is completely flexible. This makes surpyval an extremely useful tool for analysts where the data is gathered in a manner where its cleanliness is not guaranteed.

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    x  = [0, 1, 2, [3, 4], [6, 10], [4, 8], 5, 19, 10, 13, 15]
    c  = [0, 0, 1, 2, 2, 2, 0, -1, 0, 1, 0]
    tl = [-1, 0, 0, 0, 0, 0, 2, 2, -np.inf, 0, 0]
    tr = 25
    model = surv.Normal.fit(x, c=c, tl=tl, tr=tr, fixed={'mu' : 1.})
    print(model)

Data often live in a table. ``fit_from_df`` takes a pandas ``DataFrame`` and
the names of its columns (``x_col``, ``c_col``, ``n_col``, ``xl_col`` /
``xr_col``, ``tl_col`` / ``tr_col``); ``tl_col`` and ``tr_col`` may be a
column name or a single value, and any other ``fit`` option is passed
straight through:

.. jupyter-execute::

    import pandas as pd

    df = pd.DataFrame({
        'hours':    [3, 4, 6, 7, 9, 10, 12],
        'censored': [0, 0, 1, 0, 0, 1, 0],
        'entry':    [0, 0, 0, 1, 2, 2, 0],
    })
    model = surv.Weibull.fit_from_df(
        df, x_col='hours', c_col='censored', tl_col='entry'
    )
    print(model.params)

Sometimes there are no unit-level data at all, only a curve: a failure
curve read off a supplier's report, say. ``fit_from_ecdf(x, F)`` fits the
distribution to the points of such a curve by probability plotting -- the
same straight line ``how='MPP'`` draws, but through the CDF values you
give (each ``F`` must lie in [0, 1], one per ``x``, or it raises a
``ValueError``). ``fit_from_non_parametric`` does the same with a fitted
non-parametric model, through its failure times only, so it matches
``how='MPP'`` with that estimator as the heuristic, on censored data too:

.. jupyter-execute::

    t = np.array([2., 5., 8., 12., 16.])
    F = np.array([0.04, 0.22, 0.47, 0.76, 0.92])   # read off a published curve
    from_curve = surv.Weibull.fit_from_ecdf(t, F)
    print(from_curve.params, "R(10) =", from_curve.sf(10.))

    np.random.seed(1)
    x = surv.Weibull.random(60, 10., 2.)
    c = (x > 15).astype(int)   # right censor at 15
    x = np.minimum(x, 15.)
    km = surv.KaplanMeier.fit(x, c)
    print(surv.Weibull.fit_from_non_parametric(km).params)
    print(surv.Weibull.fit(x, c, how='MPP', heuristic='Kaplan-Meier').params)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(
        surv.Weibull.fit_from_non_parametric(km).params,
        surv.Weibull.fit(x, c, how='MPP', heuristic='Kaplan-Meier').params)

A model made this way has all the distribution functions, but it holds no
data, so it has no likelihood, information criteria or confidence bounds.
Only distributions with a probability plot (``how='MPP'``) can be fitted
from a curve.

Using alternate estimation methods
----------------------------------

Surpyval's API is very flexible because you can change which method is used to estimate parameters. This is useful when a more appropriate method is needed or the method you are using fails. The five methods, what they optimise and what data each accepts are explained in :doc:`Parametric Estimation`; here we see them at work.

When MLE is not the best estimator
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The default parametric method for surpyval is the maximum likelihood estimation (MLE), this is because it can take any arbitrary input. However, the MLE is not always the best estimator. Consider an example with the uniform distribution:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(5)
    x = surv.Uniform.random(20, 5, 10)
    print(x.min(), x.max())

    mle_model = surv.Uniform.fit(x)
    print(*mle_model.params)

You can see that the results are the same. This is because the maximum likelihood estimate of the parameters of a uniform distribution are just the smallest and largest values in the sample. If however we use the 'Maximum Product Spacing' method we get:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(mle_model.params, [x.min(), x.max()])

.. jupyter-execute::

    mps_model = surv.Uniform.fit(x, how='MPS')
    print(*mps_model.params)

You can see that using the MPS method we have parameters that are closer to the real values. This is because the MPS method can 'look outside' the existing values to estimate where the real value lies. See the details of this method in the :doc:`Parametric Estimation` section. But the MPS method is useful when you need to estimate the point at which a distribution's support starts or for any distribution that has unknown support. Concretely, this includes any offset distribution or a distribution with a finite upper and lower support (such as the Uniform).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(mps_model.params - [5, 10])
                  < np.abs(mle_model.params - [5, 10])), mps_model.params

When an estimation method fails
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The other important use case is when, for some reason, an alternate estimation method just does not work. For example, fitting an offset LogLogistic to only ten points:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(30)
    x = surv.LogLogistic.random(10, 4., 2) + 10

    try:
        surv.LogLogistic.fit(x, how='MLE', offset=True)
    except ValueError as error:
        refusal = str(error)
        print(refusal)

This shows that Maximum Likelihood Estimation has no answer for this data, and why: with a shape below one the LogLogistic density is infinite at its origin, so the likelihood grows without bound as the offset approaches the first failure, and it is proven to have no peak on the way. There is nothing to find, and SurPyval refuses the fit rather than presenting the point where a search stopped as an estimate. The error is caught and printed above. However, because we have access to other methods, we can use an alternate estimation method:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert "proven to have no peak" in refusal

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(30)
    x = surv.LogLogistic.random(10, 4., 2) + 10
    model = surv.LogLogistic.fit(x, how='MPS', offset=True)
    print(model)

.. jupyter-execute::

    model.plot()

Our estimation has worked! The fit converged and follows the ten points. Do not expect it to return the parameters the data were simulated with (an offset of 10, ``alpha = 4``, ``beta = 2``): ten points say little about a three-parameter distribution, and, as the caution on offsets above explains, quite different parameter sets describe nearly the same curve. Even though we used the MPS estimate for the parameters, we can still call all the same functions with the created variable to find the density :code:`df()`, hazard :code:`hf()`, CDF :code:`ff()`, SF :code:`sf()` etc. So regardless of the estimation method, we can still use the model.

This shows the power of the flexible API that surpyval offers, because if your modelling fails using one estimation method, you can use another. In this case, the MPS method is quite good at handling offset distributions. It is therefore a good approach to use when using offset distributions.

Every method on the same data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each method has its own options and its own limits. Probability plotting
takes the plotting-position ``heuristic`` (any of those listed in
:doc:`Parametric Estimation`, or ``'Fleming-Harrington'``, the default,
``'Kaplan-Meier'``, ``'Nelson-Aalen'``, ``'Turnbull'`` and ``'Filliben'``) and the
regression direction ``rr``. MSE, MPP and MLE accept censored data (MPP
needs ``heuristic='Turnbull'`` for left- or interval-censored data), and so
does MPS; MOM needs exact observations. Here the four that accept censoring fit the same
right-censored sample (the data were simulated with ``alpha = 10`` and
``beta = 2``), and MOM declines:

.. jupyter-execute::

    np.random.seed(2)
    x = surv.Weibull.random(100, 10., 2.)
    c = (x > 15).astype(int)
    x = np.minimum(x, 15.)

    for how in ["MLE", "MPS", "MSE", "MPP"]:
        print(f"{how:<4}", surv.Weibull.fit(x, c, how=how).params)
    print("MPP with Blom and rr='x'",
          surv.Weibull.fit(x, c, how="MPP", heuristic="Blom", rr="x").params)

    try:
        surv.Weibull.fit(x, c, how="MOM")
    except ValueError as e:
        print("MOM :", e)

Asking a method for something it cannot do raises a ``ValueError`` that says
why, rather than returning a quietly wrong answer.

Likelihoods and information criteria for any method
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

That extends to the information criteria. A log-likelihood is a property of the
parameters and the data, not of the search that found them, so ``neg_ll()``,
``aic()``, ``bic()`` and ``aic_c()`` are available after *any* fit — not only
after MLE:

.. jupyter-execute::

    np.random.seed(1)
    x = surv.Weibull.random(500, 10., 2.)

    print(f"{'how':<6}{'neg_ll':>12}{'AIC':>12}{'BIC':>12}")
    for how in ["MLE", "MPS", "MSE", "MOM", "MPP"]:
        m = surv.Weibull.fit(x, how=how)
        print(f"{how:<6}{m.neg_ll():12.3f}{m.aic():12.3f}{m.bic():12.3f}")

Two things are worth noticing. The first is that you can compare distributions
by AIC or BIC regardless of how you fitted them, which is the usual way of
choosing between candidate models. The second is a sanity check on the
estimators themselves: MLE attains the lowest negative log-likelihood, because
that is precisely the quantity it minimises. The others land close behind, each
optimising something else — MPS the spacings, MSE the distance to the
non-parametric estimate, MPP the straightness of the probability plot, MOM the
moments.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _nll = {h: surv.Weibull.fit(x, how=h).neg_ll()
            for h in ["MLE", "MPS", "MSE", "MOM", "MPP"]}
    assert min(_nll, key=_nll.get) == "MLE", _nll
    assert max(_nll.values()) < 1.01 * _nll["MLE"], _nll   # close behind

Comparing distributions
^^^^^^^^^^^^^^^^^^^^^^^

To choose a distribution, fit the candidates to the same data and compare an
information criterion; lower is better. ``fit_best(x, c, n, t)`` (which also
takes ``tl``, ``tr``, ``xl`` and ``xr``, as ``fit`` does) does this by
maximum likelihood for sixteen continuous distributions -- ``Beta``,
``BirnbaumSaunders``, ``Exponential``, ``ExpoWeibull``, ``Gamma``,
``GeneralizedF``, ``GeneralizedGamma``, ``Gompertz``, ``Gumbel``,
``InverseGaussian``, ``Logistic``, ``LogLogistic``, ``LogNormal``,
``Normal``, ``Rayleigh`` and ``Weibull`` (not ``GumbelLEV``, the discrete
distributions or offset models; ``Beta4`` and ``Uniform`` only when named in
``include``) -- and returns the
winner (see :doc:`comparison_and_validation`). ``metric`` may be ``'aic'``
(the default), ``'aic_c'``, ``'bic'`` or ``'neg_ll'``, and ``include`` or
``exclude`` (lists of names, not both) narrow the candidates. The data are
checked once, as ``fit`` checks them, so a mistake in them raises the error
``fit`` would give. A candidate whose support does not hold the data -- the
Beta when the data leave :math:`(0, 1)` -- is passed over quietly; one that
cannot be fitted to them is skipped, named with its reason in one warning,
and ``None`` is returned if none can (an error every candidate gives alike
is about the data, and is raised).

The information criteria assume a *regular* maximum of the likelihood, so two
kinds of candidate are set aside, and ranked only when no regular candidate
fitted, with a warning that names them: the ``Uniform`` and ``Beta4``, whose
support ends are parameters fitted on the extreme observations (they are tried
only when named in ``include``), and any fit that did not pass the checks of a
maximum -- one whose ``maximum`` is ``'no finite maximum'``, ``'local maximum'`` or
``'unverified'`` (it warns "No finite maximum", "A local maximum", or that its
search did not reach a verified maximum; ``fit_best`` holds that warning back
and gives its own). A fit that is ``'local maximum'`` only because its
likelihood has no highest point, as a mixture's, is ranked as usual. Without
that rule a Uniform "won" on 50 draws from a Weibull, and a
Beta4 with no maximum at all on the seven values 1 to 7.

.. jupyter-execute::

    np.random.seed(1)
    x = surv.Weibull.random(100, 10., 2.)

    for dist in [surv.Weibull, surv.Gamma, surv.LogNormal, surv.Rayleigh]:
        print(f"{dist.name:<10} AIC = {dist.fit(x).aic():8.2f}")

    best = surv.fit_best(x, include=["Weibull", "Gamma", "LogNormal", "Rayleigh"])
    print("best:", best.dist.name, best.params)

The data are Weibull with a shape of 2, yet the Rayleigh wins. That is not a
mistake: the Rayleigh *is* a Weibull with the shape fixed at 2, so it fits
just as well with one parameter fewer, and the criterion rewards the simpler
model. Information criteria choose the most economical adequate model, not the
"true" one; always look at the fit as well.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert best.dist.name == "Rayleigh"
    _gap = surv.Weibull.fit(x).aic() - surv.Rayleigh.fit(x).aic()
    assert 0 < _gap < 2, _gap         # as good a fit, one parameter fewer

Whether the data are one population or two is decided the same way: a mixture
is a candidate when named in ``include`` as a model of its components,
``MixtureModel(Weibull, 2)``. It is fitted to the same data (the model given
is left as it was) and ranked on the same criterion, its parameters counting
each component's and the free weights. The default candidates stay single
families.

.. jupyter-execute::

    np.random.seed(2)
    x = np.concatenate([surv.Weibull.random(60, 5, 6), surv.Weibull.random(60, 30, 6)])
    best = surv.fit_best(
        x, metric="bic", include=["Weibull", surv.MixtureModel(surv.Weibull, 2)]
    )
    print(type(best).__name__, best.m, "components; BIC", round(best.bic(), 1),
          "against", round(surv.Weibull.fit(x).bic(), 1), "for one Weibull")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert isinstance(best, surv.MixtureModel)
    assert best.bic() < surv.Weibull.fit(x).bic() - 10

A warning about truncated data and probability plotting
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As the :doc:`Non-Parametric Estimation` notes explain, when every value is
truncated by the same window the Turnbull estimator cannot tell how much
probability lies outside it, so its estimate runs from about 0 to about 1
inside the window. A probability plot fitted to it inherits the problem. We
will now show what happens. First, some example data:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(1)
    x = surv.Normal.random(1000, 100, 10)
    tl = 90
    tr = 110
    x = x[x > tl]
    x = x[x < tr]

    mpp_model = surv.Normal.fit(x, tl=tl, tr=tr, heuristic="Turnbull", how='MPP')
    mpp_model

.. jupyter-execute::

    mpp_model.plot(heuristic="Turnbull")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert mpp_model.ff(90) < 0.05 and mpp_model.ff(110) > 0.95

You can see that there is a strange match between the Turnbull estimate of the CDF and the parametric
model. Also, you can see that the CDF at 90 is near 0% and the CDF at 110 is near 100%. This shows
that it has not taken into account the truncation. Instead, if we use MLE we get:

.. jupyter-execute::

    model = surv.Normal.fit(x, tl=tl, tr=tr, how='MLE')
    model

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

We can see that the MLE method is a much better fit to this data, further, the MLE estimate of the
:math:`\sigma` parameter is much closer. The plotting points for the MLE plot
have been adjusted in accordance with the truncation that the MLE model has estimated at the first entry.
This is because it is known to be truncated and needs to be adjusted. This is not possible with the MPP
method because the Turnbull estimator cannot adjust the truncation at the first and last value as it
can make no assumptions about the truncation at those points.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(model.params[1] - 10) < abs(mpp_model.params[1] - 10) / 2

This is just a word of warning for when using Truncation and the MPP method, make sure not all values
are truncated by the same value, otherwise it will give a poor fit.

Mixture Models
--------------

On occasion, it can appear as though there are one, or two different distributions in the data you are using. On these occasions it can be useful to use a different type of distribution; or really, distributions. A mixture model is a distribution made from the partial combination of several distributions. Intuitively, it can be understood as a distribution where there is a proportion that fail for each kind of distribution. So 60% may come from a Weibull(3, 4) distribution but then another 40% come from a Weibull(19, 2) distribution. With weights :math:`w_{j}` that sum to one, the mixture of :math:`m` distributions is

.. math::

    F(x) = \sum_{j=1}^{m} w_{j} F_{j}(x), \qquad f(x) = \sum_{j=1}^{m} w_{j} f_{j}(x).

SurPyval uses the Expectation-Maximisation (EM) algorithm to fit a mixture. We do not know which component each unit came from, and EM alternates between two easy problems: given the current fit, compute each unit's probability of belonging to each component (the E step), then refit every component, and the weights, with the units weighted by those probabilities (the M step). Each round cannot decrease the likelihood, but near the maximum EM moves slowly, and on a censored mixture it can crawl along a flat direction of the likelihood for hundreds of rounds. So after a few rounds SurPyval finishes by maximising the likelihood directly (a gradient search on the weights, through a softmax, and the parameters together) and accepts the answer when it is a verified maximum: a zero gradient and the likelihood curving down in every direction. Only if it is not do the rounds go on, and the fit warns if they too end without one. Those further rounds, up to a thousand of them, can be accelerated with ``fit(..., em="squarem")`` (SQUAREM: it extrapolates along the path two rounds take, and keeps the result only where the likelihood is no lower than after those two rounds); a fit verified after the first few rounds is the same either way, so the default stays plain EM. The model records what it reached in ``maximum``, as a parametric model does (``'local maximum'`` or ``'not proven'`` for a verified answer, as said below, ``'unverified'``, or ``'no finite maximum'`` where a component has collapsed onto a point mass). A mixture is fitted with ``MixtureModel.fit(x, dist=..., m=...)`` -- the distribution to use for every component, and the number of components -- which returns the fitted model like any other ``fit``. (You can also build the model first, ``MixtureModel(dist, m)``, and call its ``fit``, which fits it in place and returns it.)

.. jupyter-execute::

    import surpyval as surv
    import numpy as np
    from matplotlib import pyplot as plt

    x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17 ,17, 18, 19]
    x_ = np.linspace(np.min(x), np.max(x))

    model = surv.Weibull.fit(x)
    wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)

    model.plot(plot_bounds=False)
    plt.plot(x_, wmm.ff(x_), color='red')

You can see that the mixture model, in red, tracks the data more closely than does the single model. The fitted weights and component parameters are shown by printing the mixture:

.. jupyter-execute::

    wmm

SurPyval has incredible flexibility. The number of distributions can be changed by simply changing the value of ``m``, and, the distribution passed to ``dist`` in the mixture can also be changed. Consider:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np
    from matplotlib import pyplot as plt

    np.random.seed(3)
    x1 = surv.Normal.random(40, -10, 3)
    x2 = surv.Normal.random(60, 10, 4)
    x3 = surv.Normal.random(80, 30, 5)
    x = np.concatenate([x1, x2, x3])
    np.random.shuffle(x)
    x_ = np.linspace(np.min(x), np.max(x))

    normal = surv.Normal.fit(x)
    gmm = surv.MixtureModel.fit(x, dist=surv.Normal, m=3)

    normal.plot(plot_bounds=False)
    plt.plot(x_, gmm.ff(x_), color='red')

It was that simple to create a gaussian mixture model using ``m=3`` and the ``dist=surv.Normal`` parameters. There is no default distribution, so ``dist`` must always be given; ``m`` defaults to 2. Any of the fittable distributions can be used as the component distribution. The components are found in the order the EM settles on, so compare them by their parameters rather than their position:

.. jupyter-execute::

    print("weights :", gmm.w.round(3))
    print("(mu, sigma) of each component:")
    print(gmm.params.round(2))

The weights recover the 40/60/80 split of the simulated data (2/9, 3/9 and 4/9), and the component means sit close to -10, 10 and 30.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _order = np.argsort(gmm.params[:, 0])
    assert np.allclose(gmm.w[_order], [2 / 9, 3 / 9, 4 / 9], atol=0.02)
    assert np.allclose(gmm.params[_order, 0], [-10, 10, 30], atol=0.5)

Mixture models take counts, censoring flags and truncation as input (``x``, ``c``, ``n``, ``t``, ``tl``, ``tr``, ``xl``, ``xr``, as for any ``fit``). Truncation needs care: the truncation window is a property of the whole mixture, not of any one component, so a truncated mixture cannot be split up the way EM needs. For truncated data SurPyval instead maximises the truncation-corrected likelihood directly, starting from the same initial fit, and polishes and checks the answer as it does EM's. Where two components would end unverified, or barely determined by the data, it also climbs from the best pairs of a grid of components laid over the lives, and keeps a higher maximum if one is there.

A fitted mixture is a smaller object than a fitted distribution. It has ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``, ``cs``, ``mean``, ``var``, ``moment``, ``mrl``, ``rmst``, ``random`` and ``plot``, the weights ``w`` and component parameters ``params`` (one row per component), and, for comparing fits, the same ``log_likelihood``, ``neg_ll()``, ``aic()``, ``aic_c()`` and ``bic()`` as a fitted distribution. A mixture of :math:`m` components with :math:`k` parameters each has :math:`mk + m - 1` free parameters (the weights sum to one), which is the :math:`k` of its criteria. (Before v0.23 a mixture had none of these, and its ``loglike`` was, despite its name, the *negative* log-likelihood; it was removed in v0.24.) Its bounds, ``cb``, ``param_cb``, ``quantile_cb``, ``mean_cb``, ``mrl_cb``, ``rmst_cb`` and ``cs_cb`` (on ``cs``, the survival beyond an age reached), are Wald by default (the delta method), the profile likelihood ratio with ``method="lr"``, and the percentile or BCa interval of the case bootstrap with ``method="bootstrap"`` or ``"bca"``; before a refit's parameters or weights are read, its components are put in the fit's order (the permutation closest to the fit's, as the components' labels are arbitrary: McLachlan and Peel, 2000, §2.16). Its ``Hf`` and ``hf`` stay precise far into the upper tail, where the mixture's survival is too small to hold in a double (below about 1e-308): they are worked out from each component's own cumulative hazard and hazard rate, so that the hazard is the components' hazards averaged over the items still running, :math:`h(x) = \sum_i \pi_i(x) h_i(x)` with :math:`\pi_i(x) = w_i R_i(x) / R(x)`, and :math:`H(x) = -\ln \sum_i w_i e^{-H_i(x)}` is summed in logs. Here a two-Weibull mixture is compared with a single Weibull on right-censored data, and then saved and restored with ``to_dict`` / ``surpyval.from_dict`` like any other model:

.. jupyter-execute::

    np.random.seed(1)
    x = np.concatenate([surv.Weibull.random(60, 5, 3), surv.Weibull.random(40, 20, 4)])
    c = (x > 22).astype(int)          # right censor anything still running at 22
    x = np.minimum(x, 22)

    wmm = surv.MixtureModel.fit(x, c=c, dist=surv.Weibull, m=2)
    print("weights:", wmm.w.round(3))

    print("AIC single Weibull :", surv.Weibull.fit(x, c).aic())
    print("AIC 2-Weibull mix  :", wmm.aic())

    restored = surv.from_dict(wmm.to_dict())
    print(restored.sf([5, 10]), wmm.sf([5, 10]))

The mixture's AIC is lower by about 42, decisive evidence for two populations, and its weights are close to the 60/40 split that was simulated.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _gap = surv.Weibull.fit(x, c).aic() - wmm.aic()
    assert wmm.aic() == 2 * (2 * 2 + 1) - 2 * wmm.log_likelihood
    assert round(_gap) == 42, _gap
    assert np.allclose(np.sort(wmm.w), [0.4, 0.6], atol=0.02), wmm.w
    assert np.allclose(restored.sf([5, 10]), wmm.sf([5, 10]))

This makes SurPyval a truly powerful package for your survival analysis. Two cautions. A mixture has many parameters, so it needs a good amount of data: SurPyval refuses a fit with fewer than :math:`m(k + 1)` units. And a fit finds *a* maximum, which depends on where it starts: its answer is the best of the peaks its search found, not one proven to be the highest. SurPyval starts twice and keeps the better answer (a verified maximum before one that is not). The first start sorts the data, cuts its distinct values into :math:`m` consecutive blocks and fits one component to each, with equal weights. The second cuts only the failures, by count, into :math:`m` blocks, gives every survivor to the last component and weights each component by its share of the units: the usual reliability shape of a few early (infant-mortality) failures plus wear-out, which on field data with many survivors the first start can miss. A higher peak, where there is one, is not always nearer the truth, because a component can settle on a cluster that is there by chance: on 360 truncated samples of 80 to 300 lives from known mixtures of two, more starts found a higher peak on 41, and on 33 of those the fit there was further from the mixture that the lives came from. On 560 samples that were not truncated they found one better by more than 1 in log-likelihood on 44 (30 of 300 with 16 to 39 lives, 11 of 200 with 60 to 119 and 3 of 60 with 200 to 299), and on 29 of those the fit there was no nearer. With poorly separated components, still check that the answer makes sense. ``MixtureModel.fit(..., solve=True)`` looks for every peak, and ``model.solution.compare()`` lists those that it found side by side, with the number of failures that the smallest component of each rests on: see :doc:`univariate/mixture`.

The bounds of a mixture belong to the peak that the fit is at. Where another one fits the lives much better, they say nothing of it, and nothing warns: on 95 lives from Weibulls of shapes 3 and 4, the fit stopped at shapes 1.2 and 5.4, and its likelihood-ratio bounds on the mean, 11.4 to 21.5, are more than twice as wide as those about the better peak, 14.4 to 18.4. Such a fit shows in a plot (``model.plot()``): where the line runs past a whole bend or step of the points, do not use its bounds.

With any failure recorded at an exact age, a mixture's likelihood has no highest point: one component can shrink onto a single failure, where its density grows without end. The fit is the peak away from those spikes, which is the usual estimate, and ``model.maximum`` is ``'local maximum'``. The printout says so, nothing warns, and nothing is wrong with your data. (A mixture of Exponentials or Rayleighs cannot do this, and on grouped or inspection data no mixture can: those say ``'not proven'``.)

On inspection data a component can be narrower than the gaps between inspections. However narrow it is, the same interval then holds all its failures, so the data cannot say what its spread is. SurPyval warns, naming the component and the parameter, and ``model.maximum`` is ``'unverified'``. The share of units in it, and where it lies to within that interval, can still be read; its spread, and its standard error, cannot. More frequent inspections there, or fewer components, would settle it.


Limited Failure Population
--------------------------

Another kind of model that is useful in survival analysis is when a population has a limited number of items in the population that are susceptible to the failure. This is also known as a 'Defective Subpopulation' model. As such, no matter how long a test continues, it will not be possible for all items to fail (with the particular death/failure).

As an example, we can created a Defective Subpopulation Weibull, also known as a Limited Failure Population Model using a Weibull distribution:

.. jupyter-execute::

    import surpyval as surv
    import numpy as np
    from matplotlib import pyplot as plt

    lfp_weibull = surv.Weibull.from_params([10, 2], lfp_p=0.6)
    np.random.seed(10)
    # random_data() gives survival data to fit, x, c, n and t, with the
    # units that never fail right-censored
    x, c, n, _ = lfp_weibull.random_data(100)

    # Fit regular Weibull
    model = surv.Weibull.fit(x=x, c=c, n=n)

    # Set LFP to be `True`
    lfp_model = surv.Weibull.fit(x=x, c=c, n=n, lfp=True)
    print(lfp_model)

.. jupyter-execute::

    model.plot(plot_bounds=False)
    xx = np.linspace(np.min(x), np.max(x)*2)
    plt.plot(xx, lfp_model.ff(xx), color='red')

This API works with any distribution so simply changing ``Weibull`` to ``Exponential`` would create a Defective Subpopulation Exponential / Limited Failure Population Exponential model. Further, if it was changed to ``Gamma`` it would create a Defective Subpopulation Gamma model / Limited Failure Population Gamma.

The estimated proportion ``lfp_p`` (``p`` before v0.23) is a parameter like
any other, so it has a confidence interval, and it changes what the model
predicts far into the future. The survival function levels off at
``1 - lfp_p`` instead of falling to zero, and a quantile beyond ``lfp_p`` is
infinite, because that proportion of the population never fails:

.. jupyter-execute::

    print("p =", lfp_model.lfp_p, " 95% CI:", lfp_model.param_cb("lfp_p"))
    print("R(1000) =", lfp_model.sf(1000.))
    print("time by which 70% have failed:", lfp_model.qf(0.7))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(lfp_model.sf(1000.), 1 - lfp_model.lfp_p)
    assert lfp_model.lfp_p < 0.7 and np.isinf(lfp_model.qf(0.7))

For the same reason the mean lifetime of an LFP model, ``mean()``, is
infinite, and so are ``var()`` and ``moment(n)``. The mean life of the units
that do fail is the base mean, ``surv.Weibull.mean(*lfp_model.params)``.
``mean(defective=True)`` is the *defective* mean, ``lfp_p`` times the base mean,
in which a unit that never fails contributes nothing; ``var()`` and
``moment()`` take the same keyword, scoring the units that never fail as 0,
so ``var(defective=True)`` is ``moment(2, defective=True) -
mean(defective=True)**2``.

.. jupyter-execute::

    print("mean lifetime        :", lfp_model.mean())
    print("mean of the failures :", surv.Weibull.mean(*lfp_model.params))
    print("defective mean       :", lfp_model.mean(defective=True))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _base = surv.Weibull.mean(*lfp_model.params)
    assert np.isinf(lfp_model.mean()) and np.isinf(lfp_model.var())
    assert np.isclose(lfp_model.mean(defective=True), lfp_model.lfp_p * _base)
    assert np.isclose(lfp_model.var(defective=True),
                      lfp_model.moment(2, defective=True)
                      - lfp_model.mean(defective=True) ** 2)

To simulate lifetimes rather than a data set, as a system simulator does,
use ``random()``: it draws ``qf(u)`` for one uniform ``u`` per unit, so a unit
that never fails comes out as ``inf`` (and, with zero inflation below, one
dead on arrival as 0). ``random_data()`` draws the same units, so after the
same seed its failures are the finite lifetimes:

.. jupyter-execute::

    np.random.seed(3)
    print(lfp_weibull.random(8))
    np.random.seed(3)
    print(lfp_weibull.random_data(8)[:3])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    np.random.seed(3)
    _life = lfp_weibull.random(8)
    np.random.seed(3)
    _x, _c, _n, _ = lfp_weibull.random_data(8)
    assert np.allclose(np.sort(_life[np.isfinite(_life)]), _x[_c == 0])
    assert _n[_c == 1].sum() == np.isinf(_life).sum() > 0

LFP models can only be fitted with ``MLE``; the other methods raise. And
``lfp_p`` is only well determined when the data follow the units long enough to see the
failure curve level off (see :doc:`Parametric Estimation`). Real data are
rarely that kind. Meeker's integrated-circuit test put 4156 units on test for
1370 hours and saw 28 failures, most of them early:

.. jupyter-execute::

    from surpyval.datasets import load_meeker_lfp

    df = load_meeker_lfp()
    print("units:", df['n'].sum(), " failures:", df['n'][df['c'] == 0].sum())

    ic_lfp = surv.Weibull.fit(df['x'], df['c'], df['n'], lfp=True)
    ic_plain = surv.Weibull.fit(df['x'], df['c'], df['n'])
    print(ic_lfp)
    print("p 95% CI :", ic_lfp.param_cb("lfp_p"))
    print("AIC LFP  :", ic_lfp.aic(), "  plain Weibull:", ic_plain.aic())

About 0.7% of the population is susceptible to this failure mode, and the
susceptible units fail early (a shape below one, and a characteristic life of
about 28 hours). The plain Weibull, forced to explain the flattening with a
single population, needs a shape of 0.2 and a characteristic life of about
:math:`10^{14}` hours, and its AIC is 18 worse. Its fitted curve never levels
off, which is exactly the flat ridge described in
:doc:`Parametric Estimation`: along it only the combination
``p * alpha**(-beta)`` matters. A search started far out on that ridge
barely moves off it, which is why an explicit ``init`` is not trusted alone:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert df['n'].sum() == 4156 and df['n'][df['c'] == 0].sum() == 28
    assert df['x'].max() == 1370
    assert round(100 * ic_lfp.lfp_p, 1) == 0.7 and ic_lfp.beta < 1
    assert round(ic_lfp.alpha) == 28, ic_lfp.alpha
    assert round(ic_plain.beta, 1) == 0.2, ic_plain.params
    assert round(np.log10(ic_plain.alpha)) == 14, ic_plain.params
    assert round(ic_plain.aic() - ic_lfp.aic()) == 18

.. jupyter-execute::

    stuck = surv.Weibull.fit(df['x'], df['c'], df['n'], lfp=True,
                             init=[1e6, 0.3, 0.1])
    print("from init  : p =", stuck.lfp_p, " alpha =", stuck.alpha,
          " neg_ll =", stuck.neg_ll())
    print("by default : p =", ic_lfp.lfp_p, " alpha =", ic_lfp.alpha,
          " neg_ll =", ic_lfp.neg_ll())

From ``alpha = 1e6`` the search stops on the ridge, almost ten
log-likelihood units below the maximum, and that used to be the model
returned. Now a fit given ``init`` is also started from the default start
(and, where that is not verifiably a maximum, from its alternatives -- for an
LFP fit, the failures alone: a Weibull fitted to the 28 failures, with
``lfp_p`` at 28/4156), and the start with the best likelihood wins, so the two fits
above are the same model.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(stuck.neg_ll() - ic_lfp.neg_ll()) < 1e-6  # the same model
    assert abs(stuck.alpha / ic_lfp.alpha - 1) < 1e-4

The proportion is ``lfp_p`` everywhere: the attribute, ``fixed``,
``param_cb``, ``from_params``, ``extras`` and the printed model. It was ``p``
before v0.23 (#608), a name removed in v0.24 except on the distributions that
call one of their own parameters ``p`` (``Bernoulli``, ``Binomial``,
``FixedEventProbability``, ``Geometric``, ``NegativeBinomial``), where
``model.p`` is that parameter, as ``model.alpha`` is a Weibull's scale; see
the section on discrete
distributions below. (A saved model's dictionary keeps the key ``"p"``, so
that every version reads it.)

Zero-Inflated Modelling
-----------------------

In survival analysis you might have the scenario where many failure times are 0, known as being dead on arrival. In this case we need a model that can account for the fact that many will be failed at 0, this is a situation that cannot be handled by regular distributions, since most have a 0% chance of failing at 0. Therefore what we need is something that is symmetrical to the LFP/DS case, where a proportion of the failures occur at 0 instead of there being a proportion that will never fail.

.. jupyter-execute::

    import surpyval as surv
    from autograd import numpy as np

    dist = surv.ExpoWeibull
    model = dist.from_params([10.2, 2., 1.3], f0=0.15)
    np.random.seed(10)
    x = model.random(100)
    model

Random values from a zero-inflated model come back as a plain array of lifetimes, in which the dead-on-arrival units are exact zeros. Using this random data, we can make a fitted model (with the added convenience not offered in the real world of knowing exactly what parameters we are aiming toward).

.. jupyter-execute::

    fitted_model = dist.fit(x, zi=True)
    print(fitted_model)

.. jupyter-execute::

    fitted_model.plot()

We can see that we have made a good fit. The fitted ``f0`` of 0.14 is simply
the fraction of zeros in the sample -- 14 of the 100 draws happened to be
dead on arrival, against the 15% expected -- because a zero can only have come
from the zero-inflation mass. The three ExpoWeibull parameters are close to the
truth here, but they need not be: its two shape parameters trade off against
each other, so different triples draw nearly the same curve (the offset caution
above applies here too). Comparing the survival functions, rather than the
parameters, is the better check:

.. jupyter-execute::

    t = np.array([5., 10., 15.])
    print("true   R(t):", model.sf(t))
    print("fitted R(t):", fitted_model.sf(t))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.sum(x == 0) == 14 and np.isclose(fitted_model.f0, 0.14)
    assert np.allclose(fitted_model.params, [10.2, 2., 1.3], rtol=0.07)
    assert np.all(np.abs(fitted_model.sf(t) - model.sf(t)) < 0.03)

To showcase the SurPyval API again, and to demonstrate the flexibility, it is trivial to have Defective Subpopulation Zero Inflated (DSZI) model / Limited Failure Population and Zero Inflated model.

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    dist = surv.LogNormal
    model = dist.from_params([2.2, .2], f0=0.05, lfp_p=0.6)
    np.random.seed(10)
    # Survival data to fit, with the units that never fail censored
    x, c, n, _ = model.random_data(100)

    fitted_model = dist.fit(x, c, n, zi=True, lfp=True)
    print(fitted_model)

.. jupyter-execute::

    fitted_model.plot(plot_bounds=False)

Using a ``LogNormal`` distribution we were able to easily capture the DS/LFP and ZI behaviour of the data. With both options, ``lfp_p`` is the total proportion that ever fails, *including* the ``f0`` that fail at time zero, so here about 7% fail at once and about 57% more fail over time (against 5% and 55% in the model the data were drawn from). Zero inflation needs a distribution whose support starts at zero (it is not available for the Normal, say), and like LFP it can only be fitted by ``MLE``.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(fitted_model.f0, 2) == 0.07, fitted_model.f0
    assert round(fitted_model.lfp_p - fitted_model.f0, 2) == 0.57

Flexible parametric (Royston-Parmar)
------------------------------------

Sometimes no standard distribution fits: the hazard turns over, has a bathtub,
or is multi-modal. A **Royston-Parmar** model handles this by replacing the
straight line a Weibull draws for its log-cumulative-hazard against log-time
with a **restricted cubic spline** — a smooth, fully parametric baseline of
arbitrary shape. It is as flexible as a Cox baseline but, being parametric,
gives a smooth hazard and **extrapolates**, which a Cox fit cannot.

``RoystonParmar.fit`` takes a ``df`` (degrees of freedom = spline terms; ``df=1``
is exactly a Weibull) and a ``scale``: ``"hazard"`` (proportional hazards),
``"odds"`` (proportional odds), or ``"normal"`` (probit; ``df=1`` is a
log-normal). Knots default to quantiles of the event times. Here we fit data
whose hazard a single Weibull cannot capture, and pick ``df`` by AIC:

.. jupyter-execute::

    from surpyval import RoystonParmar, Weibull

    np.random.seed(2)
    x = np.concatenate([Weibull.random(400, 3, 5), Weibull.random(400, 30, 1.2)])

    rp_aic = {}
    for df in (1, 2, 3, 4):
        rp_aic[df] = RoystonParmar.fit(x, df=df).aic()
        print(f"df={df}  AIC={rp_aic[df]:8.1f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert rp_aic[2] < rp_aic[1] and rp_aic[3] < rp_aic[2]   # improving
    assert rp_aic[4] > rp_aic[3]                             # then stops

The AIC keeps improving past ``df=1`` (the Weibull), then stops — the usual way
to choose the number of knots. Take the best and look at the fitted survival
with its confidence band:

.. jupyter-execute::

    model = RoystonParmar.fit(x, df=3)

    t = np.linspace(0.5, 50, 200)
    plt.plot(t, model.sf(t), 'k-', label='Royston-Parmar (df=3)')
    band = model.cb(t, on='sf')
    plt.plot(t, band, 'r--')
    plt.plot(t, Weibull.fit(x).sf(t), 'b:', label='Weibull')
    plt.legend(); plt.xlabel('Time'); plt.ylabel('S(t)')

``cb`` bounds the survival through the linear predictor: Wald by default
(the delta method), the profile likelihood ratio with ``method="lr"``, and
the case bootstrap's percentile or BCa interval with ``method="bootstrap"``
or ``"bca"`` (refitted on the fit's knots and scale).

The spline follows the two-component shape the single Weibull misses. Because
the spline is linear beyond its boundary knots, the model extrapolates with a
Weibull-like tail rather than a wild cubic — which is what makes it safe to read
off a restricted-mean survival time or a far quantile. The full arbitrary
censoring/truncation surface is supported — observed, right-, left- and
interval-censored data (``c``, or ``xl`` / ``xr``), with left- and/or
right-truncation and weights (``tl`` / ``tr`` / ``t``, ``n``) — and a fitted
model serialises with ``to_dict`` / ``from_dict`` like any other.

The ``df=1`` claim is easy to check: on the hazard scale the one-knot-free
spline is :math:`\ln H(t) = \gamma_{0} + \gamma_{1}\ln t`, which is a Weibull
with :math:`\beta = \gamma_{1}` and :math:`\alpha = e^{-\gamma_{0}/\gamma_{1}}`.
The two fits reach the same likelihood. The scale is a modelling choice too,
and the same AIC comparison picks it; here the data are right censored at 40:

.. jupyter-execute::

    m1 = RoystonParmar.fit(x, df=1)
    print("RP df=1 :", m1.neg_ll(), " Weibull:", Weibull.fit(x).neg_ll())
    print("beta =", m1.params[1], " alpha =", np.exp(-m1.params[0] / m1.params[1]))

    c = (x > 40).astype(int)
    xc = np.minimum(x, 40)
    for scale in ("hazard", "odds", "normal"):
        m = RoystonParmar.fit(xc, c=c, df=3, scale=scale)
        print(f"{scale:<7} AIC={m.aic():8.1f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _w = Weibull.fit(x)
    assert np.isclose(m1.neg_ll(), _w.neg_ll())
    assert np.allclose([np.exp(-m1.params[0] / m1.params[1]), m1.params[1]],
                       _w.params, rtol=1e-4)

The fitted model has ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``,
``mean`` and ``random``, ``neg_ll()``, ``aic()`` and ``bic()``, and a
``summary()`` of the knots and coefficients; its confidence bands (``cb``) are formed on the
spline's linear predictor and are available on ``'sf'``, ``'ff'`` and
``'Hf'``. Explicit knots, on the log-time scale and including the two
boundary knots, can be given with ``knots``. See
:doc:`univariate/royston_parmar` for the full API.

``with_params`` gives the same spline (its knots, scale and unit) at other
coefficients, in the order of ``covariance_names``. A draw from the fit's
``covariance()`` becomes a model this way, so the uncertainty in the
coefficients can be carried into anything computed from the curve. The
model it returns has no data or covariance of its own. A draw whose spline
falls somewhere (so the cumulative hazard would decrease) is not a survival
distribution and is refused: leave it out and count it. If many are, the
spline has more knots than the data support, and a smaller ``df`` is the
remedy. Here the 2.5% and 97.5% points of the survival at 40 over 2000
draws land on the Wald band of ``cb``:

.. jupyter-execute::

    model = RoystonParmar.fit(x, df=3)
    print(model.covariance_names)
    rng = np.random.default_rng(1)
    draws = rng.multivariate_normal(model.params, model.covariance(), 2000)
    sf_40, left_out = [], 0
    for gamma in draws:
        try:
            sf_40.append(model.with_params(gamma).sf(40.0))
        except ValueError:
            left_out += 1
    print("left out:", left_out)
    print("draws:", np.quantile(sf_40, [0.025, 0.975]).round(3))
    print("cb   :", model.cb(40.0).round(3))

Discrete Distributions
----------------------

Every distribution used so far is *continuous* -- a failure time can be any positive real number. But many reliability problems are naturally *discrete*: an item does not fail after "3.7 cycles", it fails **on** the 4th cycle. A switch is toggled until it breaks, a component absorbs shocks until it fractures, a system is inspected once per period until a defect appears. When the lifetime is a count -- a positive integer -- a discrete distribution is the honest model, and reaching for a continuous one can bias the answer.

*SurPyval* provides these discrete lifetime distributions, supported on the positive integers :math:`\{1, 2, 3, \dots\}`:

.. list-table::
   :header-rows: 1

   * - Distribution
     - Continuous analogue
     - Discrete hazard
   * - ``Geometric``
     - Exponential
     - constant (memoryless)
   * - ``DiscreteWeibull``
     - Weibull
     - increasing, constant, or decreasing
   * - ``NegativeBinomial``
     - Gamma
     - cycles until the ``r``-th shock
   * - ``BetaGeometric``
     - a frailty (mixture) model
     - decreasing: the frailest units fail first
   * - ``Discretize(dist)``
     - any continuous ``dist`` on :math:`[0, \infty)`
     - that of ``dist``, grouped into whole cycles

along with the ``Poisson``, a count on :math:`\{0, 1, 2, \dots\}`. They are used exactly like the continuous distributions -- the same ``fit()`` call, the same ``sf``, ``ff``, ``hf``, ``Hf`` and ``df`` methods, and the same support for censoring, truncation, and counts. Two meanings shift slightly, and are explained in :doc:`Parametric Estimation`: ``df`` is the probability *mass* :math:`P(T = k)` and ``sf`` is :math:`P(T > k)`. The data (and any truncation bounds) must be whole numbers; ``fit`` refuses anything else rather than guess how to round it.

The functions can be asked at any age, and between two whole counts they hold steady, as nothing fails there. A switch that has survived its 2nd cycle works until its 3rd, so ``sf(2.5)``, ``ff(2.5)`` and ``Hf(2.5)`` are those of 2, and ``df(2.5)`` and ``hf(2.5)`` are 0:

.. jupyter-execute::

    import surpyval as surv

    switch = surv.Geometric.from_params([0.3])
    print("survival at 2, 2.5 and 3:   ", switch.sf([2, 2.5, 3]))
    print("probability at 2, 2.5 and 3:", switch.df([2, 2.5, 3]))

This matters where a count competes with a time. Say the switch above can also corrode, at any moment, with a Weibull life of 5 cycles: every switch that finished its last cycle is still there to corrode until the next cycle ends (:doc:`Competing Risks SurPyval Modelling` explains the model):

.. jupyter-execute::

    both = surv.ParametricCompetingRisks.from_fitted(
        {"cycle": switch, "corrosion": surv.Weibull.from_params([5, 2])}
    )
    for cause in both.causes:
        print(cause, "in the end:", round(float(both.cif(np.inf, cause)), 3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert switch.sf(2.5) == switch.sf(2) and switch.df(2.5) == 0
    assert np.isclose(both.cif(np.inf, "corrosion"), 0.32968, atol=1e-5)
    assert np.isclose(sum(both.cif(np.inf, c) for c in both.causes), 1)

The ``Geometric`` distribution is the discrete analogue of the ``Exponential``: each cycle fails independently with a constant probability ``p``, so it is *memoryless*. It models the number of cycles until the first failure.

.. jupyter-execute::

    import surpyval as surv
    import numpy as np

    np.random.seed(1)
    # 200 items; each cycle fails with probability 0.15
    x = surv.Geometric.random(200, 0.15)
    surv.Geometric.fit(x)

As for every distribution, the fitted parameter is also an attribute of the
model: ``geom.p`` is the per-cycle probability, as ``params[0]`` is. The
proportion of a limited failure population is ``lfp_p`` on every model (it
was ``p`` before v0.23, which made ``geom.p`` read 1, the proportion, rather
than the fitted probability):

.. jupyter-execute::

    geom = surv.Geometric.fit(x)
    print("per-cycle probability:", geom.params[0], geom.p)
    print("geom.lfp_p           :", geom.lfp_p, "(the limited-failure proportion)")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert geom.p == geom.params[0] and geom.lfp_p == 1

Parameter *names* mean the distribution's own parameter too:
``param_cb('p')`` bounds the per-cycle probability, ``fixed={'p': ...}``
fixes it, and a limited failure population calls its proportion ``lfp_p``:

.. jupyter-execute::

    print("per-cycle probability 95% CI:", geom.param_cb('p'))
    lfp_geom = surv.Geometric.fit(np.minimum(x, 10), c=(x > 10).astype(int),
                                  lfp=True)
    print("susceptible proportion 95% CI:", lfp_geom.param_cb('lfp_p'))

The ``DiscreteWeibull`` distribution (the Nakagawa-Osaki Type I) is the discrete analogue of the ``Weibull``, and like it has a flexible hazard: ``beta`` controls the shape, with ``beta < 1`` a decreasing (infant-mortality) hazard, ``beta = 1`` the constant-hazard Geometric, and ``beta > 1`` an increasing (wear-out) hazard. Its other parameter, ``q``, is the probability of surviving the first cycle.

.. jupyter-execute::

    np.random.seed(2)
    # beta = 2 -> a wearing-out item
    x = surv.DiscreteWeibull.random(200, 0.95, 2.0)
    model = surv.DiscreteWeibull.fit(x)
    model

Because ``beta > 1`` here, the discrete hazard rises with each cycle -- the chance of failing on the next cycle grows as the item wears:

.. jupyter-execute::

    model.hf([1, 5, 10, 15])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.diff(model.hf([1, 5, 10, 15])) > 0)

The ``NegativeBinomial`` distribution models the number of cycles until an item accumulates enough shocks to fail: with ``T = 1 + Y`` where ``Y`` is the number of failures before the ``r``-th success. It is overdispersed relative to a Poisson count and reduces to the ``Geometric`` when ``r = 1``.

.. jupyter-execute::

    np.random.seed(3)
    x = surv.NegativeBinomial.random(1000, 3.0, 0.4)
    surv.NegativeBinomial.fit(x)

Since ``r`` and ``p`` trade off against each other, the negative binomial usually needs more data than the single-parameter Geometric to pin both down.

The ``BetaGeometric`` is a Geometric in which every unit has its *own*
per-cycle failure probability, varying across the population as a Beta
distribution with parameters ``a`` and ``b``. The weak units fail early and
leave the strong ones behind, so the hazard of the population *falls* with
time even though each unit's hazard is constant -- a pattern no single
Geometric can produce, and a common one in customer-retention and
early-life-failure data:

.. jupyter-execute::

    np.random.seed(4)
    x = surv.BetaGeometric.random(500, 3.0, 5.0)
    model = surv.BetaGeometric.fit(x)
    print(model.params)
    print("hazard at cycles 1, 2, 5 and 10:", model.hf([1, 2, 5, 10]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.diff(model.hf([1, 2, 5, 10])) < 0)

``Discretize`` turns any continuous distribution on :math:`[0, \infty)` into a
discrete one by counting the cycle in which the continuous failure happens,
:math:`K = \lceil T \rceil`. Its mass on cycle :math:`k` is the continuous
probability of failing in :math:`(k - 1, k]`, and it keeps the parameters of
the continuous distribution, so a discretised Weibull fitted to cycle counts
reports an ordinary Weibull ``alpha`` and ``beta``:

.. jupyter-execute::

    DiscretizedWeibull = surv.Discretize(surv.Weibull)

    np.random.seed(5)
    cycles = np.ceil(surv.Weibull.random(300, 10, 2))
    model = DiscretizedWeibull.fit(cycles)
    print(model.dist.name, model.params)

The ``Poisson`` distribution is the count of events in a fixed period when
events occur at a constant rate ``mu``. Unlike the lifetimes above it
includes zero:

.. jupyter-execute::

    np.random.seed(3)
    counts = surv.Poisson.random(200, 4.0)
    print(surv.Poisson.fit(counts).params, counts.mean())

The maximum likelihood estimate of ``mu`` is the sample mean, as the output
shows.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(surv.Poisson.fit(counts).params[0], counts.mean())

The full ``fit()`` API carries over. Censored and truncated discrete data are handled exactly as for the continuous distributions -- here every item still running after 10 cycles is right censored:

.. jupyter-execute::

    np.random.seed(4)
    x = surv.DiscreteWeibull.random(200, 0.95, 2.0)
    c = np.zeros_like(x)
    c[x > 10] = 1
    x[x > 10] = 10
    surv.DiscreteWeibull.fit(x, c=c)

A right-censored value of 10 means "still working after cycle 10", that is :math:`T > 10`.

Because the support is :math:`\{1, 2, 3, \dots\}`, the value ``0`` is left free to carry a **zero-inflation** mass -- the "dead on arrival" units from the previous section. Fitting with ``zi=True`` recovers both the lifetime parameters and the structural-zero fraction:

.. jupyter-execute::

    np.random.seed(5)
    x = surv.Geometric.random(200, 0.2)
    x = np.concatenate([x, np.zeros(40)])  # 40 dead-on-arrival units
    surv.Geometric.fit(x, zi=True)

The fraction of zeros is 40 of 240, or 0.167, exactly the fitted ``f0``. (The ``Poisson`` already has mass at zero, so it cannot be zero inflated.)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(surv.Geometric.fit(x, zi=True).f0, 40 / 240)

A note on estimation: probability plotting (MPP) is not defined for these discrete lifetimes, since their step-shaped CDFs cannot be drawn as a straight line, and neither is MPS, since tied integer values make the spacings degenerate; both raise a ``ValueError``. Maximum likelihood (the default), MSE and MOM all work (MOM for the ``BetaGeometric`` needs a sample more dispersed than a Geometric's, see :doc:`Parametric Estimation`). Calling ``plot()`` on a discrete model raises for the same reason as MPP, and ``offset=True`` raises a ``ValueError``: shifting a distribution on the integers by a continuous offset is not a member of the family. All the other model methods -- ``sf``, ``ff``, ``hf``, ``Hf``, ``df``, ``qf``, ``mean``, ``moment``, ``random`` and the confidence bounds ``cb`` -- work as usual (there is no ``entropy`` for these distributions).

.. jupyter-execute::

    np.random.seed(2)
    x = surv.DiscreteWeibull.random(200, 0.95, 2.0)
    for how in ["MLE", "MSE", "MOM"]:
        print(how, surv.DiscreteWeibull.fit(x, how=how).params)

    model = surv.DiscreteWeibull.fit(x)
    print("R(5) with 95% bounds:", model.sf(5), model.cb(5, on='sf'))

Per-demand and degenerate models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A handful of models describe events with little or no time dimension. They
estimate their parameters in closed form, so their ``fit`` takes only the
data it needs (no ``how``, ``offset``, ``lfp``, ``zi`` or ``fixed``):

- ``Bernoulli``: one pass/fail outcome, ``x`` is 0 or 1 and :math:`P(X = 1) = p`.
  Read as a one-shot device, ``p`` is the probability it works on demand. Its
  survival follows the package's discrete convention :math:`R(x) = P(X > x)`,
  as ``Binomial`` and scipy do, so ``R(0) = p`` (it survives the demand) and
  ``R(1) = 0``. Fitted from 0/1 outcomes (and optional counts ``n``).
- ``FixedEventProbability``: a proportion ``p`` of units experience the event
  and the rest never do, with nothing said about *when*: ``F(x) = p`` at
  every ``x``.
- ``Binomial``: the number of events in ``n`` independent trials; fitted for
  a known number of trials, ``n_trials``, which is reported back as the first
  of its two parameters ``(n, p)``. ``n_trials`` may also be one number per
  row, for batches of different sizes (lots of 20, 50 and 80 units): ``p`` is
  then estimated from the events in all the trials, and the model has no
  single ``n`` (it is ``nan``, and the functions of the count of events say
  so; ``model.with_params([n, p])`` is the model of ``n`` trials).
- ``ExactEventTime``: an event known to occur at one fixed time ``T``,
  estimated from "not yet" (right-censored) and "already" (left-censored)
  checks, as the midpoint between the latest "not yet" and the earliest
  "already".
- ``InstantlyOccurs`` and ``NeverOccurs``: no parameters at all; everything
  has already failed, or nothing ever will. They arise as the limits of the
  models above and as components of larger models.

.. jupyter-execute::

    # 17 of 20 demands succeeded
    print("Bernoulli p :", surv.Bernoulli.fit([0, 1], n=[3, 17]).params)
    switch = surv.Bernoulli.from_params(0.85)
    print("R(0), R(1)  :", switch.sf([0, 1]))  # survives the demand: R(0)

    # 3 of 5 units had the event at some point
    print("Fixed p     :", surv.FixedEventProbability.fit([0, 1, 1, 0, 1]).params)

    print("Binomial    :", surv.Binomial.fit([2, 3, 1, 4], n_trials=5).params)

    # checked at 2 and 3: not yet; checked at 4, 5 and 6: already happened
    event = surv.ExactEventTime.fit([2, 3, 4, 5, 6], c=[1, 1, -1, -1, -1])
    print("event time  :", event.params)

    from surpyval import NeverOccurs
    print("NeverOccurs R:", NeverOccurs.sf(np.array([1., 100.])))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(surv.Bernoulli.fit([0, 1], n=[3, 17]).params[0], 0.85)
    assert np.allclose(switch.sf([0, 1]), [0.85, 0])
    assert np.isclose(
        surv.FixedEventProbability.fit([0, 1, 1, 0, 1]).params[0], 0.6)
    assert np.isclose(event.params[0], (3 + 4) / 2)

The probability ``p`` of a ``Bernoulli``, ``FixedEventProbability`` or
``Binomial`` fit has confidence bounds from its counts of events and trials,
``param_cb("p")``. The default is the exact (Clopper-Pearson) interval, the
usual one for demand-failure probabilities and reliability demonstration (as
R's ``binom.test`` and scipy's ``binomtest``): it holds its level at any
sample size, and with no failures it still gives the upper bound, which is
then the whole answer. ``method="wald"`` (on the logit scale; undefined at
:math:`\hat p = 0` or 1), ``method="lr"`` (likelihood ratio) and
``method="bootstrap"`` are options.
These models have no other bounds: ``cb``, ``quantile_cb`` and ``mean_cb``
raise, pointing to ``param_cb``. A ``Binomial`` fitted to batches of different
sizes is bounded from its total events in its total trials, which are
binomial whatever the batches' sizes, so the exact interval holds there too.

.. jupyter-execute::

    # inverter start-ups: 3 failures (coded 1) in 1200 demands
    starts = surv.Bernoulli.fit([1, 0], n=[3, 1197])
    print("p, 90% exact :", starts.param_cb("p", alpha_ci=0.1).round(5))
    print("p, 90% Wald  :", starts.param_cb("p", alpha_ci=0.1,
                                            method="wald").round(5))

    # no failures in 1200: the 90% upper bound is 1 - 0.1 ** (1 / 1200)
    clean = surv.Bernoulli.fit([0], n=[1200])
    print("upper, none  :", clean.param_cb("p", alpha_ci=0.1,
                                           bound="upper").round(6))

    # lot acceptance: 1, 0 and 3 defectives in lots of 20, 50 and 80
    lots = surv.Binomial.fit([1, 0, 3], n_trials=[20, 50, 80])
    print("lots p       :", lots.params[1].round(5),
          lots.param_cb("p").round(5))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(starts.param_cb("p", alpha_ci=0.1), [0.00068, 0.00645],
                       atol=5e-6)
    assert np.isclose(clean.param_cb("p", alpha_ci=0.1, bound="upper")[0],
                      1 - 0.1 ** (1 / 1200))
    from scipy.stats import binomtest
    _ci = binomtest(4, 150).proportion_ci()
    assert np.allclose(lots.param_cb("p"), [_ci.low, _ci.high])

See :doc:`univariate/bernoulli`, :doc:`univariate/fixed_event_probability`,
:doc:`univariate/binomial`, :doc:`univariate/exact_event_time` and
:doc:`univariate/degenerate` for their full APIs.

Confidence Intervals
--------------------

*SurPyval* can be used to compute the confidence interval for any of the functions of a distribution. That is, *SurPyval* can
compute the confidence interval for ``ff()``, ``sf()``, ``hf()``, ``Hf()``, and ``df()``.

Once you have a model, this can easily be computed with the ``cb()`` method.

.. jupyter-execute::

    from surpyval import Weibull
    import numpy as np
    from matplotlib import pyplot as plt

    np.random.seed(10)
    x = Weibull.random(100, 10, 3)

    model = Weibull.fit(x)

    x_plot = np.linspace(0, 20, 100)
    plt.plot(x_plot, model.Hf(x_plot), color='black')
    plt.plot(x_plot, model.cb(x_plot, on='Hf', alpha_ci=0.1), color='red', linestyle='--')

This shows that we can change the confidence level with ``alpha_ci`` and that we can change the function for which
we want the confidence interval. That is, the ``on`` keyword can be any of ``sf``, ``ff``, ``df``, ``hf``, or ``Hf``.
Here ``alpha_ci=0.1`` gives a 90% interval; the default is 0.05, a 95% interval. A two-sided bound returns two
columns, lower and upper; ``bound='lower'`` or ``bound='upper'`` returns a single one-sided bound. A one-sided lower
bound on reliability is the usual form of a reliability demonstration:

.. jupyter-execute::

    print("R(5)              :", model.sf(5.))
    print("two-sided 95%     :", model.cb(5., on='sf'))
    print("95% lower bound   :", model.cb(5., on='sf', bound='lower'))

This will work with models that you create as well, so even a user defined Distribution will be able to have the
confidence intervals computed. Creating these models is discussed in the section below.

These bounds come from the curvature of the likelihood, so they are
available for models fitted by maximum likelihood (the default), including
limited-failure-population and zero-inflated models, whose extra parameters
widen the bounds. A model fitted with ``how='MPS'``, ``'MSE'``, ``'MPP'`` or
``'MOM'`` refuses them, and has the case bootstrap instead
(``method='bootstrap'`` or ``'bca'``), which refits by the same method. A
Uniform, whose MLE sits on the edge of its support, refuses them too: use
``method='lr'`` or, on complete data, ``method='exact'``. (With censored rows a
Uniform has its estimates alone, and no bound of any kind.) A probability-plotting
(``how='MPP'``) fit also has bounds of its own, ``method='pivotal'`` (see
`Bounds for a probability-plotting fit`_ below).

The band above is a *Wald* band: it propagates the parameter covariance through
the function by the delta method. ``cb`` also offers a **likelihood-ratio**
band via ``method='lr'``. At each time the bound is the most extreme value of
the function - here the reliability - over the parameter confidence region, so
it is transformation-invariant and does not rely on a quadratic approximation.
On small or heavily censored samples the two can differ noticeably, with the
likelihood-ratio band usually the better calibrated:

.. jupyter-execute::

    np.random.seed(10)
    x = Weibull.random(20, 10, 3)     # a small sample
    model = Weibull.fit(x)

    x_plot = np.linspace(2, 18, 60)
    plt.plot(x_plot, model.sf(x_plot), color='black', label='estimate')
    wald = model.cb(x_plot, on='sf', method='wald')
    lr = model.cb(x_plot, on='sf', method='lr')
    plt.plot(x_plot, wald, color='red', linestyle='--', label='Wald')
    plt.plot(x_plot, lr, color='blue', linestyle=':', label='likelihood ratio')
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[:3], ['estimate', 'Wald', 'likelihood ratio'])
    plt.xlabel('Time')
    plt.ylabel('R(t)')

The likelihood-ratio band is computed pointwise, so it is slower than the Wald
band (the likelihood region is found once per confidence level and shared by
every band, quantile and mean bound at that level, and each time's bound
depends only on that time, not on the others asked for), and needs the original
data (a model restored from ``from_dict`` raises). For an offset,
limited-failure-population or zero-inflated model the region is over every
fitted parameter, ``gamma``, ``lfp_p`` and ``f0`` among them (see below).

A likelihood-ratio bound found far out, a parameter at it more than 1e8 times
its estimate's scale (or below the smallest normal double), is checked at 50
digits before it is reported, because there double precision may have lost the
profile; it is kept only where the deviance at 50 digits is the critical
value. The check needs mpmath, which is optional:

.. code-block:: bash

    $ pip install surpyval[precision]

Without it, or for a model with no likelihood at 50 digits, such a bound is not
reported: that side is open (the edge of the parameter's space), with a warning
that names the point and says to install mpmath or to use ``method='wald'`` or
``method='bootstrap'``. Bounds nearer the estimate never need it.

Every likelihood-ratio bound is checked after its search, and no number
changes for it. The search returns the most extreme point of the likelihood
region it found; the check then steps out from that point along the region's
edges. Where it reaches a point of the region where the function is beyond
the bound by more than the searches' own tolerance (1e-6 of the function,
beyond 1), or where it cannot be run at all, the bound is returned as it was,
with a ``RuntimeWarning`` that it is not confirmed as the region's extreme.
The warning names the level and the side you asked for, and what to use
instead on this fit. A bound on a parameter (``param_cb``) is checked the
same way.
:doc:`Trusting a Bound` has the main warnings, what they mean and what the
check cannot see.

That check is part of the search it checks. To confirm a bound without relying
on it, call ``bound_check``: it holds a parameter, or a function
(``bound_check(10, on='sf')``), at the bound, refits the rest, and says whether
the likelihood falls by as much as it should there:

.. jupyter-execute::

    check = model.bound_check('beta')
    print(check)

A bound that warned, or one you want to look past, can be checked at values of
your own with ``values=``. See :doc:`Coverage`, "Checking one bound yourself".

Bounds on the *parameters* themselves come from ``param_cb``. By default it
returns a Wald interval built from the parameter's standard error. For small or
heavily censored samples the Wald interval - being symmetric on a transformed
scale - can have poor coverage, and the reliability-engineering convention is to
use a **likelihood-ratio** (profile) interval instead, via ``method='lr'``:

.. jupyter-execute::

    np.random.seed(3)
    x = Weibull.random(15, 10, 2)     # a small sample
    model = Weibull.fit(x)

    print("beta :", model.params[1])
    wald_cb = model.param_cb('beta', method='wald')
    lr_cb = model.param_cb('beta', method='lr')
    print("Wald :", wald_cb)
    print("LR   :", lr_cb)

The likelihood-ratio interval is the set of shape values whose profile deviance
stays within the :math:`\chi^2_1` critical value, with the scale re-optimised at
each candidate. The Wald interval for a positive parameter like ``beta`` is
symmetric on the log scale, so it is always stretched upwards by the same
factor it is stretched downwards; the likelihood-ratio interval instead follows
the actual shape of the likelihood. Both need not be symmetric about the estimate -
here the upper bound sits further from the fitted value than the lower one, as
you would expect for a shape parameter from a small sample - and the
likelihood-ratio interval is invariant to how the model is parameterised.
Because it is computed from the likelihood directly it needs the original data,
so it is only available on a model fit in-process (not one restored from
``from_dict``, unless saved ``with_data=True``). ``param_cb`` also takes
``alpha_ci`` and ``bound``, like ``cb``. How both kinds of bound are computed is
explained in :doc:`Parametric Estimation`.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b = model.params[1]
    for _lo, _hi in [wald_cb, lr_cb]:
        assert _hi - _b > _b - _lo, (_lo, _hi)

.. _textbook-shortfalls:

Where a textbook bound falls short
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each method is the textbook one, and some textbook methods do not hold their
level in places. These are properties of the methods, not faults to be
corrected, and the coverage studies record them
(``surpyval/tests/calibration/test_coverage_plain_families.py``, nominal 95%):

- *A tail the data barely reach.* The Wald bound is the first-order delta
  method, symmetric on its scale. Where the data say little about a tail
  (left-truncated or heavily censored), the estimate there is an extrapolation
  from a skewed shape estimate, and the bound is short on one side. A Gamma
  (shape 3) on left-truncated, 30% right-censored data, n = 100: the Wald
  ``quantile_cb(0.1)`` covered 0.905 and ``cb`` on ``df`` there 0.916; in a
  separate run of 300 the Wald bounds covered 0.903 and 0.923 and the
  likelihood-ratio bounds 0.953 and 0.980. The Wald bound reaches its level by
  n = 400. Use ``method='lr'`` for a tail.
- *A function stationary in the parameters.* Where the gradient of the function
  is 0 the delta method's standard error is 0 (Casella and Berger, 2002,
  Thm 5.5.26). An Exponential's density at its mean is one such point. Near it,
  at the median, its Wald ``cb`` on ``df`` covered 0.91 (the Rayleigh's and
  Geometric's 0.89 to 0.92), and the likelihood-ratio bound held. Use
  ``method='lr'``.
- *A mean with a pole.* A BetaGeometric's mean is infinite at ``a = 1``; its
  Wald ``mean_cb`` covered 0.893, every miss with the mean above the bound; in
  a separate run of 300 the Wald bound covered 0.927 and ``method='lr'`` 0.970.
  Use ``method='lr'``.
- *An end of the support.* Wilks' :math:`\chi^2_1` limit needs a regular
  parameter, and an end of the support is regular only where its shape is above
  2 (Smith, 1985). A Uniform's end has a deviance of ``n / (n - 1)`` times a
  :math:`\chi^2_2`, so its likelihood-ratio bounds on ``a`` and ``b`` cover 85%
  at a nominal 95% (74% at 90%, 96% at 99%). Its bootstrap (percentile or
  BCa) never holds an end, and undercovers even at the median, at any
  sample size (Bickel and Freedman, 1981), and warns so: use
  ``method='lr'``, at the level above; on complete data ``method='exact'``
  (the order-statistic interval) holds its level.
- *A Beta4's parameters.* Its ends are regular only for shapes above 2, and the
  Wald bounds on its four parameters covered 0.68 to 0.83 at shapes 2 and 3,
  n = 200, while those on its functions held (0.90 to 0.96). Use those. On a
  fit that ran an end onto its extreme observation (``model.maximum`` is
  ``"no finite maximum"``) every bound is refused, whatever its
  ``method=``: the fit is where the search stopped, not an estimate. Refit
  with ``how='MPS'`` and use its bootstrap, or fix the ends where they are
  known.

Bounds for a probability-plotting fit
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A probability-plotting fit (``how='MPP'``, also called rank or median-rank
regression) draws a straight line through the plotted points. It has no
likelihood, so no Wald or likelihood-ratio bound. It has a better one:
**pivotal** bounds, ``method='pivotal'`` on ``cb``, ``quantile_cb`` and
``param_cb``.

In plain words: for the Weibull, LogNormal, LogLogistic, Normal, Logistic,
Gumbel, GumbelLEV and Exponential, how far the fitted line is from the true
line, measured in units of the fitted line's own slope, has the same
distribution whatever the true parameters are. So SurPyval works that
distribution out by simulation, once: it draws many samples of the same size
from the standard member of the family, with failures and suspensions in the
same rank positions as the data, fits each one by exactly the same regression
(the same plotting positions, the same direction of regression), and reads the
bounds off the spread of those fits. For a complete sample, and for a sample
censored after its ``r``-th failure (type II censoring), the bounds then hold
their level exactly, however small the sample; the only error is the Monte
Carlo error of the simulation. These are the "Monte Carlo pivotal" bounds of
Abernethy's *New Weibull Handbook*, computed as the exact pivotal intervals of
Lawless (2003, section 5.1).

.. jupyter-execute::

    x = [43, 61, 79, 92, 107, 120, 141, 163]     # eight failures
    mpp = Weibull.fit(x, how='MPP')
    mle = Weibull.fit(x)

    rows = [
        ('MLE, Wald', mle, dict(method='wald')),
        ('MLE, likelihood ratio', mle, dict(method='lr')),
        ('MLE, bootstrap', mle, dict(method='bootstrap', random_state=1)),
        ('MPP, pivotal', mpp, dict(method='pivotal', random_state=1)),
    ]
    for label, m, kw in rows:
        beta = m.param_cb('beta', alpha_ci=0.1, **kw)
        b10 = m.quantile_cb(0.1, alpha_ci=0.1, **kw)
        print(f"{label:22s} beta {beta.round(2)}   B10 {b10.round(1)}")

With eight failures the 90% pivotal interval on the shape is the widest of
the four, and it is the one that holds its level: over 1000 samples of 5, 10
and 20 Weibull lifetimes, complete or type II censored, the 90% pivotal bounds
on the shape, the scale, the B10 life and the reliability covered between
88.9% and 91.9% of the time, where the Wald bounds of the maximum-likelihood
fit to the same samples covered 64% to 89%
(``calibration/test_coverage_pivotal.py``).

What to know before using them:

- **The number of simulations**, ``n_sim``, defaults to 9999. A bound is the
  ``(n_sim + 1) a``-th smallest simulated value (``a`` the tail probability,
  ``alpha_ci / 2`` for a two-sided bound), so with 9999 the coverage is exact
  over the simulation too at any level that is a multiple of 0.0001. A
  different ``n_sim`` or seed moves a bound a little, not its coverage: two
  seeds give 95% bounds on the shape of eight failures within about 1% of
  each other. ``random_state`` seeds the simulation as everywhere in SurPyval;
  with an integer seed the simulated fits are kept on the model and reused by
  every later bound with the same ``n_sim`` and seed, so the bounds on ``sf``,
  on the quantiles and on the parameters come from one simulation and agree
  with each other (the band on ``ff`` at a quantile's bound is ``p``).
- **Other right censoring.** The bounds are exact for complete samples and for
  samples that end at a set number of failures (with ``on_d_is_0=True``: if
  the suspensions carry the age of the last failure). For a test that ends at a set
  age they are approximate, as the number of failures then depends on the
  truth. With suspensions among the failures the simulation keeps them in the
  same rank positions, as the handbook and R's ``WeibullR`` do; the bounds are
  then approximate too (the rank pattern itself would vary in another sample),
  and can hold less than their level where many units are taken away between
  failures. Tied failures are simulated as untied. With ``on_d_is_0=True`` the
  suspensions are on the plot, and the simulation plots those that share an age
  at one age.
- **What is refused**, each with what to use instead: a fit by any other
  method (an MLE fit has the Wald, likelihood-ratio and bootstrap bounds), any
  other family (the pivotal argument needs a location and a scale), an offset
  (3-parameter) fit, left- or interval-censored data, truncated data, fixed
  parameters, a model without its data (save it with
  ``to_dict(with_data=True)``, which also keeps the plotting options), and
  ``on='hf'`` or ``'df'`` (the hazard and density are not a monotone function
  of the line's error).

The fits agree with R's ``WeibullR`` exactly (``heuristic='Benard',
rr='x'`` is its default). ``WeibullR``'s ``pivotal-rr`` bounds are
constructed differently (from percentiles of the simulated lines, rotated
about the fitted line) from the exact pivotal intervals of Lawless used here,
so the two are not expected to coincide.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _piv = mpp.param_cb('beta', alpha_ci=0.1, method='pivotal', random_state=1)
    _lr = mle.param_cb('beta', alpha_ci=0.1, method='lr')
    _wald = mle.param_cb('beta', alpha_ci=0.1, method='wald')
    _boot = mle.param_cb('beta', alpha_ci=0.1, method='bootstrap', random_state=1)
    _w = lambda b: b[1] - b[0]
    assert _w(_piv) > max(_w(_lr), _w(_wald), _w(_boot))
    _a = mpp.param_cb('beta', method='pivotal', random_state=1)
    _b = mpp.param_cb('beta', method='pivotal', random_state=2)
    assert np.allclose(_a, _b, rtol=0.015), (_a, _b)

.. _guaranteed-bounds:

Bounds that hold at least their level
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A 95% likelihood-ratio bound holds the true value in *about* 95% of the tests that
could have been run, and with few units in fewer: with five failures in about 89%.
For a Weibull ``method="guaranteed"`` gives a bound that holds it in **at
least** 95% of them, with any number of units. It is on ``cb`` (``sf``, ``ff`` and
``Hf``), ``quantile_cb`` and ``param_cb``:

.. jupyter-execute::

    x = [43, 61, 79, 92, 107, 120, 120, 120]
    c = [0, 0, 0, 0, 0, 1, 1, 1]                 # three still running at 120
    model = Weibull.fit(x, c=c)

    for how in (dict(method='lr'), dict(method='guaranteed', random_state=1)):
        beta = model.param_cb('beta', **how)
        sf = model.cb(60, on='sf', **how)
        print(f"{how['method']:11s} beta {beta.round(2)}   sf(60) {sf.round(2)}")

In plain words: the units are dealt at random into five parts. Each part guesses the
Weibull from its own units, and the other four judge the guess. The judges
were not seen by the guess, so it can't be made to fit them. A Weibull that is beaten
by enough by guesses of that kind is left out, and the chance that the true one is
beaten by so much is 5% at most. The proof is on :doc:`/proofs/guaranteed_bounds`.

What to know before using them:

- **They are wide**: from 20 units on about twice as wide as the likelihood-ratio bounds, and
  with five units more than four times for the log of a quantile. In simulated tests they held the truth more than
  99% of the time where 95% was asked for. That is the price of a promise that needs no
  large sample.
- **The bounds hold all together**: the bounds at all ages are a band for the
  whole curve, and the parameters and the quantiles are within theirs in the same tests (if you
  ask for them of the same model with the same whole number as ``random_state``, or for all without one). A
  one-sided bound is the one end of the two-sided bound.
- **What they ask of the data**: the life is that of a Weibull, the units are independent,
  and until when a unit is watched has nothing to do with when it, or any other, fails.
  A test stopped at an age that was set beforehand, units that leave for other reasons, and
  inspections by the calendar are all of that kind. **A test that is stopped at a failure
  is not**: use ``method="exact"`` there. SurPyval warns where the data look like one.
- **The deals are random**, so another ``random_state`` moves the bound a little. Choose it
  before you see the bound. The same number for every data set is fine: SurPyval mixes it with the
  data, so that each is dealt in its own way. (Where only few data sets are possible, such as
  a few units looked at twice, the promise is one on average over the numbers.)
- **What is refused**, each with what to use instead: other distributions, truncated data,
  an offset, a fixed parameter, weights, and the hazard rate, the density and the mean.

Reduced bias adjustment
^^^^^^^^^^^^^^^^^^^^^^^

With few failures the maximum-likelihood Weibull shape is too large more often
than it is too small, and a LogNormal or Normal ``sigma`` too small.
``model.rba()`` gives the fit with Abernethy's **reduced bias adjustment**: the
shape (or ``sigma``) multiplied by a factor that depends only on the number of
failures ``r`` and tends to 1 as ``r`` grows; the scale (or ``mu``) is kept.
For the Weibull the default, ``basis='median'``, makes the shape of a complete
sample about as often above the truth as below it (a median-unbiased estimate);
``basis='mean'`` makes it about right on average instead. It is opt-in, never
the default: it moves the point estimate of a small sample, and does nothing
about its spread, so it is not a substitute for a bound.

.. jupyter-execute::

    adjusted = mle.rba()
    print("MLE shape         :", mle.params[1].round(3))
    print("RBA shape (median):", adjusted.params[1].round(3))
    print("RBA shape (mean)  :", mle.rba('mean').params[1].round(3))
    print(adjusted.bias_adjustment)

The factors are derived for complete samples: every unit failed, at a known age.

- **Units still running.** Where there are many, the adjustment removes most of
  the bias, not all.
- **Units found failed** (``c=-1``) **or failed in an interval** (``c=2``). Their
  ages are not known, and ``rba()`` refuses data that have any. Use the fit as it
  is, and its bounds for the uncertainty.
- **Lives.** It adjusts the shape. An early life read from the adjusted model,
  such as the B10, is not nearer the truth. Read lives, and their bounds, from
  the fit itself.

The table shows the bias that is left, and the error of the B10, for 20,000 simulated tests a row from a Weibull with a
shape of 1, each stopped at its last failure. The first two columns of results
are the median of the estimated shape over the true one, where 1 is no bias. The
last two are the typical (root mean square) error of the log of the B10 life.

.. list-table::
   :header-rows: 1

   * - Units
     - Failed
     - Shape, MLE
     - Shape, ``rba()``
     - B10, MLE
     - B10, ``rba()``
   * - 10
     - 10
     - 1.11
     - 1.00
     - 0.74
     - 0.78
   * - 20
     - 10
     - 1.13
     - 1.03
     - 0.58
     - 0.64
   * - 100
     - 10
     - 1.15
     - 1.04
     - 0.33
     - 0.42
   * - 100
     - 5
     - 1.37
     - 1.10
     - 0.62
     - 0.84

.. jupyter-execute::
    :hide-code:
    :hide-output:

    from surpyval.univariate.parametric._rba import rba_factor as _rba_factor

    def _rba_row(units, failed, reps=20_000):
        # The Weibull MLE of each sample: the root in the shape, by bisection
        _rng = np.random.default_rng([20270101, units, failed])
        _t = np.sort(_rng.weibull(1, (reps, units)), axis=1)[:, :failed]
        _n = np.ones(failed)
        _n[-1] += units - failed
        _d = np.log(_t / _t[:, -1:])
        _lo, _hi = np.full(reps, 1e-3), np.full(reps, 1e4)
        for _ in range(60):
            _k = np.sqrt(_lo * _hi)
            _e = _n * np.exp(_k[:, None] * _d)
            _low = (_e * _d).sum(1) / _e.sum(1) - 1 / _k < _d.mean(1)
            _lo, _hi = np.where(_low, _k, _lo), np.where(_low, _hi, _k)
        _log_a = np.log(_t[:, -1]) + np.log(_e.sum(1) / failed) / _k
        _q = np.log(-np.log(0.9))
        _shapes = [_k, _k * _rba_factor(failed, "Weibull")]
        return [round(float(np.median(_s)), 2) for _s in _shapes] + [
            round(float(np.sqrt(np.mean((_log_a + _q / _s - _q) ** 2))), 2)
            for _s in _shapes
        ]

    _row = _rba_row(10, 10)
    assert _row == [1.11, 1.0, 0.74, 0.78], _row
    _row = _rba_row(20, 10)
    assert _row == [1.13, 1.03, 0.58, 0.64], _row
    _row = _rba_row(100, 10)
    assert _row == [1.15, 1.04, 0.33, 0.42], _row
    _row = _rba_row(100, 5)
    assert _row == [1.37, 1.1, 0.62, 0.84], _row

With :math:`C_4(r) = \sqrt{2 / (r - 1)}\,\Gamma(r / 2) / \Gamma((r - 1) / 2)`,
the Weibull shape is multiplied by :math:`C_4^{3.5}` (median) or
:math:`C_4^{6}` (mean), and a (log)normal ``sigma`` by
:math:`\sqrt{r / (r - 1)} / C_4`, which turns a complete sample's MLE into
the mean-unbiased :math:`s / C_4`. These are ``WeibullR``'s factors (it
applies them to maximum-likelihood fits only, as SurPyval does) and agree with
them to 1e-12. The adjusted model is built from its parameters, like
``with_params``: bound the fit itself, or use pivotal bounds on an MPP fit.

Joint likelihood contours
^^^^^^^^^^^^^^^^^^^^^^^^^

``param_cb`` bounds one parameter at a time. The two parameters of a fit are
usually estimated together and trade off against each other: for a Weibull, a
larger scale fits the same data with a larger shape too. The **joint
confidence region** shows them together. It is the set of pairs of values that
a likelihood-ratio test does not reject, drawn as a closed curve (a contour)
around the estimate; at the 95% level it covers the true pair in 95% of
samples. Two fits whose regions do not overlap, say the old and the new design
of a part, are evidence that the two really differ, which two separate
intervals per parameter do not show as clearly.

``model.likelihood_contour(alpha_ci, n_points)`` finds the contour, and
``surpyval.plot_likelihood_contour`` draws one or more of them, at one or
several levels, with each estimate marked:

.. jupyter-execute::

    from matplotlib import pyplot as plt

    old = surv.Weibull.fit([52, 66, 81, 95, 104, 118, 131, 150, 160],
                           c=[0, 0, 0, 0, 0, 0, 0, 0, 1])
    new = surv.Weibull.fit([88, 102, 115, 127, 139, 156, 170, 191, 200],
                           c=[0, 0, 0, 0, 0, 0, 0, 0, 1])
    contour = old.likelihood_contour(alpha_ci=0.1)
    print(contour)

    out = surv.plot_likelihood_contour({"Old design": old, "New design": new},
                                       alpha_ci=[0.1, 0.05])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    plt.close(out.fig)
    _ll = np.array([-old._lr_searches()._lr_neg_ll(p) for p in contour.points])
    assert np.allclose(_ll, contour.log_likelihood_cut, atol=1e-6)

The contour is where the log-likelihood has fallen from its maximum by half the
chi-squared critical value with two degrees of freedom:

.. math::

    \log L(\theta_1, \theta_2) = \log L(\hat\theta_1, \hat\theta_2) - \tfrac12 \chi^2_{2, 1-\alpha},
    \qquad \chi^2_{2, 1-\alpha} = -2 \log \alpha.

SurPyval finds it as it finds the likelihood-ratio interval: by root finding
along ``n_points`` rays from the estimate (in the log of a positive parameter,
the logit of a bounded one), spaced evenly in the Wald metric, where the
region is close to a circle. The four points where the contour touches its
bounding box are each parameter's profile-likelihood bound at the same
critical value, so ``contour.bounds`` holds the smallest and largest value of
each parameter over the region exactly. Note the critical value: a
one-parameter interval uses one degree of freedom, so the joint region's
extremes are wider than the ``param_cb`` intervals at the same level. Some
software (WeibullR's ``MLEcontour`` by default, and Weibull++'s contours) uses
one degree of freedom for contours too; ``likelihood_contour(alpha_ci=a)`` at
``a = chi2.sf(chi2.ppf(1 - a1, 1), 2)`` reproduces that contour for a level
``a1``. The contours match WeibullR's ``MLEcontour(..., dof = 2)``, and the
extremes the profile likelihood solved in base R, in SurPyval's reference
tests.

The contour is of exactly two fitted parameters. A one-parameter model's
region is its interval (``param_cb(name, method='lr')``); a model with three
or more (or an offset, limited-failure or zero-inflated part) is refused, and
fixing all but two at fit time (``fixed={...}``) gives the contour of those
two. A fit with sampling weights is refused, as its likelihood-ratio bounds
are. ``LikelihoodContour.to_dict()`` gives the result as strict JSON.

Likelihood-ratio bounds with an offset, a limited failure population or zero inflation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The likelihood-ratio bounds of an offset, limited-failure-population or
zero-inflated model profile the extra parameters with the others: the region is
over ``gamma``, ``lfp_p`` and ``f0`` as well as the distribution's parameters,
so every bound includes their uncertainty, and ``param_cb`` bounds them too
(the offset ``gamma`` has a Wald bound only where its likelihood is regular,
Smith 1985: a Weibull, Gamma or LogLogistic with shape above 2, and a
LogNormal; elsewhere ``param_cb("gamma")`` refuses it and names these bounds).

.. jupyter-execute::

    rng = np.random.default_rng(1)
    t = 10 * rng.weibull(2.0, 150)
    t = np.where(rng.uniform(size=150) > 0.6, np.inf, t)   # 40% never fail
    stop = rng.uniform(0, 30, 150)
    x, c = np.minimum(t, stop), (stop < t).astype(int)
    lfp_model = Weibull.fit(x, c=c, lfp=True)

    print("lfp_p:", lfp_model.lfp_p)
    print("lfp_p, LR  :", lfp_model.param_cb('lfp_p', method='lr'))
    print("lfp_p, Wald:", lfp_model.param_cb('lfp_p'))
    print("R(8), LR   :", lfp_model.cb(8, method='lr'))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lo, _hi = lfp_model.param_cb('lfp_p', method='lr')
    assert _lo < lfp_model.lfp_p < _hi < 1
    _r = lfp_model.cb(8, method='lr')
    assert _r[0] < lfp_model.sf(8) < _r[1]

``lfp_p`` and ``f0`` have a closed edge, ``lfp_p = 1`` (every unit can fail)
and ``f0 = 0`` (none is dead on arrival), where the model is the plain one. A
side of the interval towards the edge is the edge itself whenever the profile
deviance there is within the critical value, so an interval ``[L, 1.0]`` says that the
data cannot exclude a population in which every unit fails. When that is the
truth the estimate is on the edge (asymptotically half of the time), and the
deviance there is 0: a two-sided interval at level :math:`1 - \alpha` then
covers the edge with probability :math:`1 - \alpha/2` (it is conservative
there), and the one-sided bound towards the edge (the upper bound on
``lfp_p``, the lower on ``f0``) at level :math:`1 - \alpha` with probability
:math:`1 - \alpha` (Self and Liang, 1987). In small samples the estimate is
on the edge more often than half the time, and both cover more: with 100
units, 98.5% and 97.2% at the 95% level (2,000 simulated samples, the estimate
on the edge in 82% of them). The calibration studies
(``calibration/test_coverage_extra_parameters.py``) check both. The mean and the
mean residual life of a limited failure population are infinite (a fraction
never fails), so their bounds are too.

The bootstrap bounds are the case (unit) bootstrap (Efron, 1981; Efron and
Tibshirani, 1993, ch. 13; Davison and Hinkley, 1997, section 3.5): the units
are drawn with replacement, each with its own time or interval, censoring,
truncation window and weight (a row of count ``n`` is ``n`` units), and the
model is refitted to each resample with its own options (offset, ``lfp``,
``zi``, fixed parameters and the estimation method). Nothing is simulated from
the model, so left- and interval-censored, truncated, weighted and discrete
data are resampled as they are. ``method="bootstrap"`` is the percentile
interval of the refits (Davison and Hinkley, 1997, section 5.2.2);
``method="bca"`` is the BCa interval of the same refits (Efron, 1987; Efron and
Tibshirani, 1993, ch. 14; Davison and Hinkley, 1997, section 5.3), its
acceleration from the jackknife (the model refitted without each unit in
turn). Neither is chosen over the other by its coverage; both are offered. A
refit with no finite maximum is kept, one that raises is left out, and one
warning counts them. In ``param_cb``, a refit whose fit found a parameter
running off has no value of any (no source defines the limit of a run-off
along a distribution's parameters): it is left out of each parameter's
bound and counted, and past half the refits the bound is refused, saying
to use ``method="lr"`` (#1684).

Both bound a limited-failure or zero-inflated model too, ``lfp_p`` and ``f0``
included: each refit is of the same model, and a refit whose ``lfp_p``
(``f0``) costs less than 1e-3 in deviance to move onto its edge counts at 1
(0). Where the estimate is on the edge the refits mostly are too, so the
interval on ``lfp_p`` closes up to 1.

.. note::

   **How close the bootstrap intervals come to their level.** The coverage of
   the case bootstrap's intervals, on plain fits and on limited-failure and
   zero-inflated ones, is measured by the calibration studies
   (``calibration/test_coverage_bootstrap.py`` and
   ``calibration/test_coverage_extra_parameters.py``), with
   ``n_boot=200`` (10 December 2026, #1630; each figure the average of a
   design's ``param_cb``, ``cb`` and ``quantile_cb`` cells, 200 data sets,
   at 90% and 95%):

   - Weibull: 0.861 / 0.906 with 30 units, 0.870 / 0.939 with 100 and
     0.887 / 0.951 with 300. At 30 units four cells are outside the
     calibration rule (the ``sf`` and the quantile at the 90% quantile,
     0.825 at 90% and 0.870 at 95%).
   - LogNormal: 0.832 / 0.906 with 30 units (outside the rule), 0.886 /
     0.943 with 100 and 0.885 / 0.935 with 300.
   - Limited-failure Weibull (100 units): 0.894 / 0.954; zero-inflated:
     0.873 / 0.929. With ``lfp_p`` on its edge (a truth of 1), ``beta``
     covered 0.810 / 0.890, outside the rule, ``lfp_p`` 1.000 (its target
     there is ``1 - alpha_ci / 2``) and the other cells 0.855 to 0.955. A limited-failure LogNormal's ``sigma`` covered 0.830 / 0.885
     (0.885 outside), and its ``cb`` and ``quantile_cb`` at the 10%
     quantile 0.825 at 90% (outside).
   - The plain families at 100 units
     (``calibration/test_coverage_plain_families.py``, 300 data sets,
     every bound):
     Exponential 0.907 / 0.943 complete and 0.897 / 0.943 right censored,
     Rayleigh 0.893 / 0.940, Normal right censored 0.884 / 0.924, Weibull
     0.868 / 0.927 (``beta`` at 90%, 0.837, just outside the rule). The
     ``calibration/test_coverage_gamma_lognormal.py`` studies of the
     Gamma's and LogNormal's other bounds: 0.884 to 0.909 at 90% and 0.931
     to 0.960 at 95%.

   The percentile interval runs a point or more under its level at these
   sizes, and more at 30 units. Those outside the rule are recorded as
   such in the studies, not corrected. A
   ``Uniform``'s bootstrap is inconsistent at any size (above).

   ``method="bca"`` on the same designs (``test_bca_coverage``,
   ``n_boot=1000``, 200 data sets, at 90% and 95%), every cell inside the
   calibration rule:

   - Weibull: 0.879 / 0.929 with 30 units, 0.888 / 0.940 with 100 and
     0.883 / 0.940 with 300.
   - LogNormal: 0.868 / 0.931 with 30 units, 0.889 / 0.946 with 100 and
     0.886 / 0.937 with 300.
   - Limited-failure Weibull with ``lfp_p`` on its edge: 0.861 / 0.928
     (``beta`` inside the rule); limited-failure LogNormal: 0.900 / 0.953.
   - The plain families' Weibull at 100 units (300 data sets, every
     bound): 0.883 / 0.944, ``beta`` 0.870 / 0.913.

   With 30 units, where the percentile interval falls outside the rule,
   ``method="bca"`` is the bootstrap to use, on these measurements: it
   still runs two to three points under its level there, and its
   acceleration costs ``n`` more refits. For a one-sided bound the theory
   agrees: the error in coverage of each end shrinks as ``1 / sqrt(n)``
   for the percentile interval and as ``1 / n`` for BCa (Hall, 1992, ch.
   3; Efron and Tibshirani, 1993, section 14.3). For the two-sided
   intervals measured here both shrink as ``1 / n``, the ends' first
   terms cancelling (Hall, 1992, section 3.5), so the order alone does
   not explain the gap at 30 units.

   The likelihood-ratio bounds (``method="lr"``) cost no refits and are the
   first choice where they are available. The bootstrap is the choice
   where the likelihood-ratio bound is not available or not regular (an
   offset with a shape below 2, above).

An offset model's region can reach the offset at the first failure, where its
likelihood is unbounded (a shape below 1 puts infinite density there; see the
caution on offsets above). The interval on ``gamma`` then runs up to the first
failure, and the bounds on functions of the model at that level are ``nan``,
with a warning: the data cannot exclude that degenerate fit, and the extreme of
a function over the region is not defined. A higher ``alpha_ci``, more
failures, or ``method='bootstrap'`` gives a bound. A time before the estimated
offset has survival 1 at the estimate but not over the region, and its band
reaches below 1 wherever the region holds an offset below that time. The
:math:`\chi^2_1` critical value needs a regular likelihood, which an offset's
is for a Weibull shape above 2 (Smith, 1985): with 100 units and a shape of 3,
the 95% intervals on the scale, the shape and the offset each covered 95% of
1,000 simulated samples, and the band on ``sf`` 94% to 95%. With a shape of
1.5 the region reached the corner in 23% of 500 samples (the band was ``nan``
there; it covered 94% to 97% of the others), and the interval on the offset covered
91%: there the bootstrap is the alternative.

B-lives and the mean have their own bounds, ``quantile_cb(p)`` and
``mean_cb()`` -- the names the non-parametric models use -- with the same
``alpha_ci``, ``bound`` and ``method``. "What is the B10 life, and its 95%
lower bound?":

.. jupyter-execute::

    print("B10               :", model.qf(0.1))
    print("B10 95% lower, Wald:", model.quantile_cb(0.1, bound='lower'))
    print("B10 95% lower, LR  :", model.quantile_cb(0.1, bound='lower', method='lr'))
    print("mean with 95% bounds:", model.mean(), model.mean_cb())

The Wald bound on a quantile :math:`t_p` is the delta method on
:math:`\log t_p` (for the Weibull,
:math:`\log t_p = \log\alpha + \log(-\log(1 - p))/\beta`), the "Fisher
matrix" bound; it agrees with R's ``survreg`` (``predict(type="uquantile",
se.fit=TRUE)``) to seven digits. In small, heavily censored samples its lower
bound on a low quantile is too high too often, so it covers less than its
nominal level; the likelihood-ratio bound, the extreme of :math:`t_p` over the
parameters' likelihood region, stays much closer to it, and is the one to use
there. The Wald bounds on the B10 and the mean are checked for coverage at
100 units in the calibration studies
(``calibration/test_coverage_parametric.py``). Do not find a B-life bound by
reading the band from ``cb(t, on='ff')`` across: a pointwise band on
:math:`F` does not invert to the interval on :math:`t_p`.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lo_w = model.quantile_cb(0.1, bound='lower')
    _lo_lr = model.quantile_cb(0.1, bound='lower', method='lr')
    assert _lo_w < model.qf(0.1) and _lo_lr < model.qf(0.1)
    _m = model.mean_cb()
    assert _m[0] < model.mean() < _m[1]

The expected remaining life of a unit that has survived to an age, the mean
residual life :math:`E[T - t \mid T > t]`, is ``mrl(t)``; ``mrl(0)`` is the
mean. "How much longer will a 5,000-hour pump last?" ``mrl_cb(t)`` bounds it,
with the same ``alpha_ci``, ``bound`` and ``method`` (``"wald"``, ``"lr"``,
``"bootstrap"`` or ``"bca"``):

.. jupyter-execute::

    print("MRL at 0, 5 and 10:", model.mrl([0, 5, 10]))
    print("MRL at 5, 95% bounds:", model.mrl_cb(5))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(model.mrl(0) - model.mean()) < 1e-8 * model.mean()
    _r = model.mrl_cb(5)
    assert _r[0] < model.mrl(5) < _r[1]

The restricted mean survival time (RMST) answers "on average, how much of the
first ``tau`` hours does a unit run?" It is the area under the survival curve
from 0 to ``tau``, the expected value of :math:`\min(T, \tau)`, and is the
usual summary in clinical trials, where the follow-up ends before most units
have failed and the mean would rest on the tail the model extrapolates.
``rmst(tau)`` returns it with its standard error and a 95% interval, in the
same form as the non-parametric models' ``rmst``; ``rmst_cb(tau)`` bounds it
at one horizon or several with the same ``alpha_ci``, ``bound`` and ``method``
(``"wald"``, ``"lr"``, ``"bootstrap"`` or ``"bca"``), and ``mean(tau=tau)`` is the point
alone. A ``tau`` left out is the largest observed time.

.. math::

    \mu(\tau) = \int_0^\tau S(t)\, dt = E[\min(T, \tau)]

It is exact for the Exponential, :math:`(1 - e^{-\lambda\tau})/\lambda`, the
Weibull, :math:`\alpha\,\Gamma(1 + 1/\beta)\,P(1/\beta, (\tau/\alpha)^\beta)`
with :math:`P` the regularised lower incomplete gamma function, the Gamma and
the LogNormal, and an adaptive quadrature of ``sf`` for the others. An offset
adds the time before it, a limited failure population adds
:math:`(1 - p)\tau` for the units that never fail (so its RMST is finite while
its mean is not), and zero inflation removes the units failed at 0. The Wald
standard error is the delta method's, :math:`\sqrt{g^\top \Sigma g}`, with
:math:`g` the gradient of :math:`\mu(\tau)` in the parameters and
:math:`\Sigma` their covariance; the interval is taken on the logit of
:math:`\mu(\tau)/\tau`, so it stays between 0 and ``tau``. The values agree
with R (``survreg`` or ``optim`` fits, ``integrate`` and the delta method) to
better than one part in a million, and with flexsurv's
``summary(fit, type="rmst")`` at its own estimate to 1e-7.

.. jupyter-execute::

    print("RMST to 8:", model.rmst(8))
    print("RMST to 4 and 8, 95% LR bounds:", model.rmst_cb([4, 8], method="lr"))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _res = model.rmst(8)
    assert _res["lower"] < _res["rmst"] < _res["upper"] <= 8
    assert _res["rmst"] == model.mean(tau=8)

A ``MixtureModel`` and a ``RoystonParmar`` fit have ``mrl``, ``rmst``,
``mrl_cb``, ``rmst_cb`` and ``mean(tau=tau)`` too, by the same scales and with
the same kinds of bound. A mixture's are its components' own, weighted by the
units still running; a spline's are integrals of its ``sf``.

Two groups fitted separately are compared with :func:`surpyval.rmst_diff`,
which takes parametric fits as well as non-parametric ones (or one of each):
the difference of the two RMSTs, its standard error (the groups are
independent, so the variances add), its interval and the z-test's p-value.


Carrying a fit's uncertainty forward
------------------------------------

A fitted model is an estimate: other samples from the same population would
have given other parameters. When the model feeds something else -- a
simulation, a system model, a cost calculation -- that uncertainty can be
carried along by running the calculation on many plausible versions of the
model and looking at the spread of the answers. SurPyval gives two ways to
get those versions.

**Draws from the covariance.** ``model.covariance()`` describes how much the
parameters could vary, and how together; ``model.covariance_names`` names its
rows (the distribution's parameters, then ``lfp_p`` and ``f0`` where the
model has them). Draw parameter vectors from a normal distribution with that
covariance and turn each back into a model with ``model.with_params(draw)``.
This is quick, and matches the Wald bounds of ``cb``. A draw can land outside
a parameter's range when the estimate is near an edge (an ``lfp_p`` above 1,
say); ``with_params`` refuses it and says so, and such draws are left out or
the parameter is drawn on the logit scale.

**Bootstrap refits.** ``model.bootstrap(n_boot, random_state)`` refits the
model to ``n_boot`` case-bootstrap resamples of its units and returns the
refitted models (``boot.models``) and their parameters (``boot.params``, in
the order of ``covariance_names``). It is slower but makes no normal
approximation, so it is the one to use with small samples and for an offset
fit, whose ``gamma`` is not in the covariance (each refit's offset is in
``boot.gamma``). The refits are the ones behind the ``method="bootstrap"``
and ``method="bca"`` bounds: the same ``n_boot`` and seed give the same
refits.

.. jupyter-execute::

    rng = np.random.default_rng(3)
    life = surv.Weibull.fit(10 * rng.weibull(2.0, 40))

    # Draws from the covariance, each rebuilt as a model
    draws = rng.multivariate_normal(life.params, life.covariance(), 2000)
    sf_draws = np.array([life.with_params(d).sf(5.0) for d in draws])

    # Bootstrap refits
    boot = life.bootstrap(200, random_state=1)
    sf_boot = np.array([m.sf(5.0) for m in boot.models])

    print("sf(5):", life.sf(5.0))
    print("95% of the draws:", np.quantile(sf_draws, [0.025, 0.975]))
    print("95% of the refits:", np.quantile(sf_boot, [0.025, 0.975]))
    print("Wald bounds from cb:", life.cb(5.0, on="sf"))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(np.quantile(sf_draws, [0.025, 0.975]),
                       life.cb(5.0, on="sf"), atol=0.03)
    assert boot.params.shape == (len(boot.models), 2)

A model with a limited failure population or zero inflation takes the whole
vector, so ``lfp_p`` and ``f0`` vary with the rest: ``with_params([alpha,
beta, lfp_p])``. The shorter vector of the distribution's parameters alone
keeps the fitted ``lfp_p`` and ``f0``, and the offset is kept unless given as
``with_params(params, gamma=...)``. A model rebuilt this way has no data, so
it has no bounds of its own; a model fitted with weights gives just the
distribution at the new parameters.


Forecasting failures in service
-------------------------------

A fitted model describes a unit from new; the units in service have already
survived to their ages. A unit at age :math:`a` fails within the next :math:`h`
with probability :math:`(F(a + h) - F(a)) / (1 - F(a))`, one minus the
conditional survival ``cs(h, a)``, and :func:`surpyval.forecast` sums that over
a fleet or a set of cohorts, with a prediction interval for the count from its
exact (Poisson-binomial) distribution. It takes the units' ``age``, the
``horizon`` (one time ahead, or the end of each period), the number of units at
each age ``n``, and optionally a ``limit``: an age past which failures are not
counted, such as the end of a warranty.

Here 24 monthly shipments of 1,000 units are under a 24-month warranty. A
Weibull is fitted to the returns so far (each unit returned at its failure age,
or still in service at its cohort's age), and the next six months' returns are
forecast for the survivors of each cohort:

.. jupyter-execute::

    import surpyval as surv

    rng = np.random.default_rng(11)
    cohort_age = np.arange(1, 25)                 # months since shipment
    T = 200 * rng.weibull(1.4, (24, 1000))         # true failure ages
    failed = T <= cohort_age[:, None]
    x_w = np.where(failed, T, cohort_age[:, None]).ravel()
    warranty = surv.Weibull.fit(x_w, c=(~failed).ravel().astype(int))
    print('fitted alpha, beta :', warranty.params.round(3))

    returns = surv.forecast(
        warranty, age=cohort_age, n=1000 - failed.sum(axis=1),
        horizon=[1, 2, 3, 4, 5, 6], limit=24,
    )
    print(returns)

The rows give, for each month ahead, the expected returns by then with a 95%
prediction interval, and the returns in that month alone. The oldest cohort
is at the end of its warranty and adds nothing; the next leaves it after one
month, so it adds to the first month only.
``returns.probability`` holds each cohort's chance of a return and
``returns.unit_expected`` its expected count.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _a = cohort_age.astype(float)
    _n = 1000 - failed.sum(axis=1)
    _end = np.minimum(_a + 6, 24.0)
    _p = (warranty.ff(_end) - warranty.ff(_a)) / warranty.sf(_a)
    assert np.isclose(returns.expected[-1], np.sum(_n * _p), rtol=1e-10)
    assert np.all(returns.probability[-1] == 0)
    assert np.all(returns.probability[-2] == returns.probability[-2, 0])
    assert returns.probability[-2, 0] > 0
    assert returns.lower[-1] < returns.expected[-1] < returns.upper[-1]

The interval is that of the count with the model taken as known; it does not
include the uncertainty of the fit. In-warranty counts often barely separate
candidate models (a Weibull, a mixture, a limited-failure population) while
their extrapolations differ, so forecast from each plausible model and compare.
The same function forecasts from a regression model, with each unit's
covariates (see :doc:`Regression Modelling with SurPyval`), and from the
recurrent-event models, where a repaired unit can fail again and every
failure is counted (see :doc:`Recurrent Event Modelling with SurPyval`).


Warranty returns from a Nevada table
------------------------------------

Warranty returns are often kept as a triangle: one row per shipment (or
sales, or build) period with the number of units shipped, and one column per
later period with how many of that shipment came back in it. The newest
shipment has been in service for the least time, so its row is the shortest
and the table is a staircase, the "Nevada chart". It is lifetime data in
disguise: a unit that came back in its third month in service failed at about
three months, and the units of a shipment that have not come back are still
working at their shipment's age today (right censored).

:class:`~surpyval.utils.nevada.NevadaTable` does that reading. Here are three
monthly shipments and their returns in the months that followed (the Nevada
chart of ReliaSoft's warranty documentation):

.. jupyter-execute::

    import surpyval as surv

    table = surv.NevadaTable(
        shipped=[100, 140, 150],
        returns=[[3, 3, 5],             # Jul, Aug, Sep returns of June's units
                 [None, 2, 4],          # July's units, from August
                 [None, None, 4]],      # August's units, in September
        labels=["Jun", "Jul", "Aug"],
    )
    print(table)

Each row starts one column to the right of the one before (the ``"calendar"``
layout, as the chart is drawn). If your table has the columns as periods in
service instead, every row starting in the first column, pass
``layout="age"``; if the cells are returns to date rather than in the period,
pass ``cumulative=True``. ``period=30.44`` puts the ages in days.

When a return is known only by its period, the honest reading is that it
failed somewhere in that period: :meth:`~surpyval.utils.nevada.NevadaTable.to_data`
gives each one as interval censored, between :math:`k - 1` and :math:`k`
periods. The warranty tools often take a return as failed at the end of its
period instead (``ages="end"``), which adds up to a period to every age.
On a table this small the two readings give quite different fits, so it is
worth fitting both:

.. jupyter-execute::

    by_period = surv.Weibull.fit(table.to_data())
    at_end = surv.Weibull.fit(table.to_data(ages="end"))
    print('interval ages  :', by_period.params.round(4))
    print('ages at the end:', at_end.params.round(4))

The fit with ages at the ends of the periods matches the documented one
(:math:`\eta = 6.6951`, :math:`\beta = 2.4928`). The table's
:meth:`~surpyval.utils.nevada.NevadaTable.forecast` then gives the returns
still to come from the units in service, each shipment at its own age (it is
:func:`surpyval.forecast` with the table's ages and survivors):

.. jupyter-execute::

    ahead = table.forecast(at_end, horizon=[1, 2, 3], limit=12)
    print(ahead)
    print('next month, by shipment:', ahead.unit_expected[:, 0].round(2))

The documentation forecasts 11.75, 11.04 and 5.80 returns from the three
shipments next month, 29 in all; the small differences come from its
probabilities rounded to three figures.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    import numpy as _np
    assert _np.allclose(at_end.params, [6.6951, 2.4928], atol=5e-4)
    assert _np.allclose(ahead.unit_expected[:, 0], [11.748, 11.035, 5.796],
                        atol=0.06)
    assert round(float(ahead.expected[0])) == 29

To go the other way, from a returns database to the table,
:meth:`~surpyval.utils.nevada.NevadaTable.from_returns` takes each return's
shipment period (the row, from 0) and the period of service it came back in
(from 1), with an optional count each:

.. jupyter-execute::

    rebuilt = surv.NevadaTable.from_returns(
        shipped=[100, 140, 150],
        shipment=[0, 0, 0, 1, 1, 2],
        age=[1, 2, 3, 1, 2, 1],
        n=[3, 3, 5, 2, 4, 4],
    )
    print(rebuilt.to_array())

``to_returns()`` gives that list back from a table, and ``to_array()`` the
triangle, in either layout.

Two more things a warranty table may need. By default every unit of a
shipment is taken as in service from the start of its shipment period, as the
warranty tools do. If units go out evenly through the month, a unit shipped
late in it is younger than its shipment's age, so every age reads a little
old; ``shipping="spread"`` takes each unit as shipped mid-period, which
makes every age (returns, survivors and the forecast's starting age) half a
period younger. And when a shipment's returns are known only as a total to
date, with no breakdown by month, give them as ``totals`` (one per
shipment, ``None`` for the shipments whose rows hold their returns): those
returns are failures at some age up to the shipment's age, left censored.

.. jupyter-execute::

    spread = surv.NevadaTable(
        shipped=[100, 140, 150],
        returns=[[3, 3, 5], [None, 0, 0], [None, None, 4]],
        totals=[None, 6, None],     # July's units: 6 back, months unknown
        shipping="spread",
    )
    print(spread)
    print(surv.Weibull.fit(spread.to_data()).params.round(3))


Creating a custom Distribution
------------------------------

Given the implementation in SurPyval, it is possible to create a new distribution and use all the
previously listed techniques. As an example, here is the Gompertz distribution built as a custom
distribution (it is also built in, as ``surv.Gompertz``, in R's ``flexsurv`` parameterisation; see
:doc:`univariate/gompertz`). Its cumulative hazard is
:math:`H(x) = \nu\left(e^{b x} - 1\right)` for :math:`x \geq 0`: a hazard
:math:`h(x) = \nu b\, e^{b x}` that grows exponentially with age, which is why
it is a classic model of human mortality. First, we set up a random number
generator. Because :math:`H(X)` of a random lifetime is a unit exponential,
:math:`X = \ln(1 - \ln(U)/\nu)/b` for a uniform :math:`U`.
Because SurPyval works based on the autograd numpy implementation, it is essential that you
use the autograd numpy import to make this work.

.. jupyter-execute::

    import surpyval as surv
    # IMPORTANT - Will not work with regular numpy
    from autograd import numpy as np

    def qf(u, nu, b):
        return np.log(1 - np.log(u) / nu) / b

    # Generate random values from a Gompertz distribution
    np.random.seed(1)
    x = qf(np.random.uniform(0, 1, 100), 0.2, 1.5)

Now that we have our random data set, we can fit a Gompertz distribution to it. To do so, we need
to create a Gompertz distribution class, and to do this we need the cumulative hazard function,
the names of the parameters, the bounds of the parameters, and the distribution support.

.. jupyter-execute::

    name = 'Gompertz'

    def Hf(x, *params):
        return params[0] * (np.exp(params[1] * x) - 1)

    parameter_names = ['nu', 'b']
    bounds = ((0, None), (0, None))
    support = (0, np.inf)
    Gompertz = surv.CustomDistribution(name, Hf, parameter_names, bounds, support)

The cumulative hazard function takes the time and then the parameters, either
as a star-argument, ``(x, *params)`` (of any name), or one named argument per
parameter, ``(x, nu, b)``. The names ``gamma`` and ``f0`` are reserved for the
offset and zero-inflation parameters, and a fitted model exposes each parameter
as an attribute (``model.nu``), so a name that is already an attribute of a
model -- ``k``, ``dist``, ``data``, ``method``, ``sf`` and so on -- is refused
with a ``ValueError`` that lists them all (a parameter may be called ``p``,
which ``model.p`` then gives, as for the Geometric; ``lfp_p``, the
limited-failure proportion, is reserved). The name of the distribution is how a saved model finds it again
(see below), so constructing a second one under a name already used in the
session warns that it replaces the first. Everything else is derived:
the hazard and the density are obtained by automatically differentiating the
cumulative hazard, and the survival function is :math:`e^{-H(x)}` (see
:doc:`CustomDistribution API <univariate/custom>`).

With this now created, it is fitted like any built-in distribution. SurPyval
knows nothing about the scale of :math:`\nu` and :math:`b`, so rather than
start the optimiser at an arbitrary point it evaluates the likelihood on a
coarse grid of magnitudes for each parameter and starts from the best
combination, and it also tries the plain default (1 for a positive parameter)
as a second start (see :doc:`Parametric Estimation`).

.. jupyter-execute::

    Gompertz.fit(x)

The fit is close to the :math:`\nu = 0.2` and :math:`b = 1.5` used to simulate the data; with only 100 values the two parameters trade off against each other a little.

The ``bounds`` are enforced during the fit, including a finite interval on
both sides. If we insisted, say, that :math:`b` cannot exceed 1.2, the fit
would respect it and settle on the edge, compensating with a larger
:math:`\nu`:

.. jupyter-execute::

    GompertzCapped = surv.CustomDistribution(
        'GompertzCapped', Hf, parameter_names, ((0, None), (0, 1.2)), support)
    print(GompertzCapped.fit(x).params)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _free = Gompertz.fit(x).params
    assert np.all(np.abs(_free / [0.2, 1.5] - 1) < 0.25), _free
    _capped = GompertzCapped.fit(x).params
    assert np.isclose(_capped[1], 1.2) and _capped[0] > _free[0], _capped

If we transform the data slightly, we can show that this can be used with censored and truncated data
as well.

.. jupyter-execute::

    c = np.zeros_like(x)
    # Right censor all values above 1.5
    c[x > 1.5] = 1
    x = np.where(x > 1.5, 1.5, x)
    # Left truncate: only units that survived to 0.2 were observed
    tl = 0.2
    c = c[x > tl]
    x = x[x > tl]

    model = Gompertz.fit(x=x, c=c, tl=tl)
    model

This is extraordinary! We have created a new distribution using only the cumulative hazard function, but
are able to handle arbitrary censoring and truncation. It shows the power of the SurPyval API and
functionality.

What a cumulative hazard gives you, and what it does not:

- **Available:** fitting by ``'MLE'`` (the default), ``'MPS'``, ``'MSE'`` and
  ``'MOM'``, with ``fixed``, ``init``, ``lfp``, ``offset`` (when the support
  is :math:`(0, \infty)`) and ``zi`` (when it starts at 0); the functions
  ``sf``, ``ff``, ``df``, ``hf``, ``Hf`` and ``cs``; ``mean``, ``moment`` and
  ``var``, integrated numerically from the survival function
  (:math:`E[X^m] = \int m x^{m-1} R(x)\,dx` on a positive support); confidence
  bounds (``cb`` and ``param_cb``, Wald or likelihood ratio); ``neg_ll``,
  ``aic`` and ``bic``; ``plot``, on linear axes; and ``qf``, by numerically
  inverting :math:`H(x)`, so ``random`` works too.
- **Not available:** ``entropy``, which has no general form from
  :math:`H(x)`. ``how='MPP'`` needs a linearising transform that a custom
  distribution does not have, so it is refused with a ``ValueError``.

Credit for this idea must be given to the creators of the *lifelines* package. *lifelines* is capable
of receiving a cumulative hazard function that can then be used as a distribution to fit parameters.
However, at the time of writing it could not handle arbitrarily censored or truncated data.

Even with a user defined ``Hf()`` we can still use the confidence bounds as well. The results of this
can be seen by simply calling the plot function:

.. jupyter-execute::

    model.plot(heuristic="Turnbull")

You can see that the distribution is not linearised. This is because the Hf is not readily convertible
into the transformation function needed to do the linearisation of the CDF. The defaults are a simple
linear scale for both the x and y axis and it shows that the confidence bounds have worked nicely.

Towards the right of the plot the band becomes wide compared with the
estimate itself. That is where the data run out: almost a quarter of the
units were censored at 1.5, so there is little direct information about the
survival there, and beyond 1.5 the model is extrapolating. The numbers show
it:

.. jupyter-execute::

    for t in [0.5, 1.0, 1.5, 2.0]:
        lower, upper = model.cb(t, on='sf')
        print(f"R({t}) = {model.sf(t):.3f}   95% CI [{lower:.3f}, {upper:.3f}]")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert 0.2 < c.mean() < 0.25, c.mean()        # "almost a quarter"
    _t = np.array([0.5, 1.0, 1.5, 2.0])
    _cb = model.cb(_t, on='sf')
    _rel_width = (_cb[:, 1] - _cb[:, 0]) / model.sf(_t)
    assert np.all(np.diff(_rel_width) > 0), _rel_width

This shows the importance of inference when working with truncated and censored data, the uncertainty can be quite wide!

.. warning::
    The confidence bounds differentiate your cumulative hazard automatically,
    and for a function that grows as fast as the Gompertz's exponential,
    parameter values far from the fit can overflow and produce implausible
    bounds. Take care when using ``cb`` with a custom distribution, and check
    the bounds against the estimate as above.

The same analysis runs in the browser in
`Reliafy <https://reliafy.com/guides/fit-your-first-model>`__.

Recipes: more distributions from their cumulative hazard
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Several distributions that are popular in survival analysis are a few
lines as a ``CustomDistribution``: the generalised gamma, the Gompertz
(above), the generalised F and the inverse Gaussian. The Gompertz is built
in as ``surv.Gompertz`` (:doc:`univariate/gompertz`), the inverse Gaussian as
``surv.InverseGaussian`` (:doc:`univariate/inverse_gaussian`), the
generalised F as ``surv.GeneralizedF`` (:doc:`univariate/generalized_f`), and
the generalised gamma is built in as ``surv.GeneralizedGamma`` (:doc:`univariate/generalized_gamma`),
with care near the lognormal that the recipe does not take; the recipe
stays as an example of building one from the incomplete gamma function. Each recipe below is checked against ``scipy.stats`` when the
documentation is built. Write the cumulative hazard with autograd's numpy
(and autograd's ``scipy``), so that the hazard, the density and the
confidence bounds can be differentiated from it.

The incomplete gamma and beta functions that the generalised gamma and the
generalised F need cannot be differentiated in their shape parameters by
autograd itself. SurPyval's own versions can, and they return the logarithm
of the upper tail, which is the cumulative hazard up to its sign:
``gammainccln(a, x)`` is :math:`\ln Q(a, x)`, the log of the regularised
upper incomplete gamma function, and ``betainccln(a, b, x)`` is
:math:`\ln\{1 - I_x(a, b)\}`, the log of the upper tail of the regularised
incomplete beta function. Both are in ``surpyval.utils.autograd_gamma_compat``.

**The generalised gamma.** In Stacy's parameterisation a lifetime :math:`T`
with scale :math:`\alpha` and shapes :math:`\beta` and :math:`\kappa` has
:math:`(T/\alpha)^\beta` gamma distributed with shape :math:`\kappa`, so

.. math::

    R(t) = Q\left(\kappa, (t/\alpha)^\beta\right), \qquad
    H(t) = -\ln Q\left(\kappa, (t/\alpha)^\beta\right).

It contains the Weibull (:math:`\kappa = 1`), the gamma (:math:`\beta = 1`)
and the exponential (both), and the lognormal is its limit as
:math:`\kappa \to \infty`. That makes it a natural way to choose among them.

.. jupyter-execute::

    from scipy import stats
    from surpyval.utils.autograd_gamma_compat import gammainccln

    def gg_Hf(x, alpha, beta, kappa):
        return -gammainccln(kappa, (x / alpha) ** beta)

    GenGamma = surv.CustomDistribution(
        'GenGamma', gg_Hf, ['alpha', 'beta', 'kappa'],
        ((0, None), (0, None), (0, None)), (0, np.inf))

    # scipy's gengamma(a, c, scale) is Stacy's (kappa, beta, alpha)
    t = np.array([0.5, 2.0, 5.0, 12.0])
    print(GenGamma.sf(t, 3.0, 1.5, 2.0))
    print(stats.gengamma(2.0, 1.5, scale=3.0).sf(t))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _ref = stats.gengamma(2.0, 1.5, scale=3.0)
    assert np.allclose(GenGamma.sf(t, 3.0, 1.5, 2.0), _ref.sf(t), rtol=1e-12)
    assert np.allclose(GenGamma.df(t, 3.0, 1.5, 2.0), _ref.pdf(t), rtol=1e-10)

Here are 300 units drawn from a Weibull with :math:`\alpha = 10` and
:math:`\beta = 2`, with the test stopped at 15. Fixing :math:`\kappa = 1`
gives exactly the Weibull fit, and fixing :math:`\beta = 1` gives the gamma
fit:

.. jupyter-execute::

    rng = np.random.default_rng(7)
    t_gg = stats.weibull_min(2.0, scale=10.0).rvs(300, random_state=rng)
    c_gg = (t_gg > 15).astype(int)
    t_gg = np.minimum(t_gg, 15.0)

    gg = GenGamma.fit(t_gg, c=c_gg)
    weibull = surv.Weibull.fit(t_gg, c=c_gg)
    gamma = surv.Gamma.fit(t_gg, c=c_gg)
    lognormal = surv.LogNormal.fit(t_gg, c=c_gg)

    print(GenGamma.fit(t_gg, c=c_gg, fixed={'kappa': 1}).params, weibull.params)
    print(GenGamma.fit(t_gg, c=c_gg, fixed={'beta': 1}).neg_ll(), gamma.neg_ll())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _w = GenGamma.fit(t_gg, c=c_gg, fixed={'kappa': 1})
    assert np.allclose(_w.params[:2], weibull.params, rtol=1e-5), _w.params
    assert np.isclose(_w.neg_ll(), weibull.neg_ll(), rtol=1e-9)
    _g = GenGamma.fit(t_gg, c=c_gg, fixed={'beta': 1})
    assert np.isclose(_g.neg_ll(), gamma.neg_ll(), rtol=1e-9)

The Weibull and the gamma are each the generalised gamma with one parameter
fixed, so twice the difference in log-likelihood is a likelihood-ratio
statistic, with one degree of freedom, for that restriction:

.. jupyter-execute::

    for name, nested in [('Weibull', weibull), ('Gamma', gamma)]:
        lr = 2 * (nested.neg_ll() - gg.neg_ll())
        print(f"{name}: LR = {lr:.2f}, p = {stats.chi2(1).sf(lr):.3f}")
    print({m.dist.name: round(m.aic(), 1)
           for m in (gg, weibull, gamma, lognormal)})

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p = {n: stats.chi2(1).sf(2 * (m.neg_ll() - gg.neg_ll()))
          for n, m in [('Weibull', weibull), ('Gamma', gamma)]}
    assert _p['Weibull'] > 0.05 and _p['Gamma'] < 0.01, _p
    _aic = {m.dist.name: m.aic() for m in (gg, weibull, gamma, lognormal)}
    assert min(_aic, key=_aic.get) == 'Weibull', _aic

The data do not reject the Weibull (p above 0.05), but they reject the gamma
(p below 0.01), and the Weibull has the lowest AIC of the four. The
lognormal is not nested at a finite :math:`\kappa`, so it is compared by AIC
only.

The generalised gamma takes covariates as any distribution does, for
example as an accelerated failure time model, :math:`R(t \mid Z) =
R_0(e^{\beta' Z} t)`. Here a binary covariate multiplies the scale by
:math:`e^{0.5}`:

.. jupyter-execute::

    Z = rng.binomial(1, 0.5, 200).astype(float)
    t_aft = stats.gengamma(2.0, 1.5, scale=3.0 * np.exp(0.5 * Z)).rvs(
        random_state=rng)
    gg_aft = surv.AFT(GenGamma).fit(t_aft, Z)
    gg_aft.summary()[['coef', 'se(coef)', 'p']]

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _coef = gg_aft.params[-1]
    assert abs(_coef + 0.5) < 2 * gg_aft.standard_errors()[-1], _coef

The covariate multiplies the scale by :math:`e^{0.5}` in the simulation, so
the AFT coefficient, which accelerates time, is close to :math:`-0.5`: within
two standard errors of it. ``surv.PH(GenGamma)``, ``surv.PO(GenGamma)`` and
``surv.AH(GenGamma)`` fit in the same way (see
:doc:`Regression Modelling with SurPyval`). Covariates on the shape
parameters are not available through these families.

**The Gompertz.** The Gompertz distribution is the example at the start of
this section. Its hazard :math:`\nu b\, e^{b x}` takes covariates
proportionally:

.. jupyter-execute::

    u = rng.uniform(size=300)
    Z_g = rng.binomial(1, 0.5, 300).astype(float)
    # H(t | Z) = nu e^{0.7 Z} (e^{b t} - 1) with nu = 0.2, b = 1.5
    t_ph = np.log(1 - np.log(u) / (0.2 * np.exp(0.7 * Z_g))) / 1.5
    gompertz_ph = surv.PH(Gompertz).fit(t_ph, Z_g)
    print(gompertz_ph.params)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _se = gompertz_ph.standard_errors()
    assert np.all(np.abs(gompertz_ph.params - [0.2, 1.5, 0.7]) < 2 * _se), (
        gompertz_ph.params, _se)

The baseline :math:`\nu` and :math:`b` and the log hazard ratio are each
within two standard errors of the 0.2, 1.5 and 0.7 used to simulate the
data.

**The generalised F.** Kalbfleisch and Prentice's original form takes
:math:`(T/\alpha)^\beta` to have an F distribution with :math:`2 m_1` and
:math:`2 m_2` degrees of freedom. Since an F variable :math:`W` has
:math:`m_1 W / (m_1 W + m_2)` beta distributed with shapes :math:`m_1` and
:math:`m_2`,

.. math::

    R(t) = 1 - I_{u}(m_1, m_2), \qquad
    u = \frac{m_1 w}{m_1 w + m_2}, \quad w = (t/\alpha)^\beta.

It contains the log-logistic (:math:`m_1 = m_2 = 1`), and the generalised
gamma as the limit :math:`m_2 \to \infty` (with the scale
:math:`\alpha m_1^{-1/\beta}`).

.. jupyter-execute::

    from surpyval.utils.autograd_gamma_compat import betainccln

    def gf_Hf(x, alpha, beta, m1, m2):
        w = (x / alpha) ** beta
        return -betainccln(m1, m2, m1 * w / (m1 * w + m2))

    GenF = surv.CustomDistribution(
        'GenF', gf_Hf, ['alpha', 'beta', 'm1', 'm2'],
        ((0, None),) * 4, (0, np.inf))

    print(GenF.sf(t, 3.0, 1.5, 2.0, 3.0))
    print(stats.f(4.0, 6.0).sf((t / 3.0) ** 1.5))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _w = (t / 3.0) ** 1.5
    assert np.allclose(GenF.sf(t, 3.0, 1.5, 2.0, 3.0),
                       stats.f(4.0, 6.0).sf(_w), rtol=1e-12)
    _dw = 1.5 / 3.0 * (t / 3.0) ** 0.5
    assert np.allclose(GenF.df(t, 3.0, 1.5, 2.0, 3.0),
                       stats.f(4.0, 6.0).pdf(_w) * _dw, rtol=1e-10)
    assert np.allclose(GenF.sf(t, 3.0, 1.5, 1.0, 1.0),
                       surv.LogLogistic.sf(t, 3.0, 1.5), rtol=1e-12)
    assert np.allclose(GenF.sf(t, 3.0, 1.5, 2.0, 1e7),
                       GenGamma.sf(t, 3.0 * 2.0 ** (-1 / 1.5), 1.5, 2.0),
                       rtol=1e-4, atol=0)

It fits like the others, but four parameters ask a lot of the data: here 300
uncensored lifetimes drawn with :math:`m_1 = 2` and :math:`m_2 = 3` leave
the two degrees of freedom uncertain, and the standard errors say so.

.. jupyter-execute::

    t_gf = 3.0 * stats.f(4.0, 6.0).rvs(300, random_state=rng) ** (1 / 1.5)
    gf = GenF.fit(t_gf)
    print(gf.params)
    print(gf.standard_errors())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _se = gf.standard_errors()
    assert np.all(np.abs(gf.params - [3.0, 1.5, 2.0, 3.0]) < 2.5 * _se), (
        gf.params, _se)
    assert np.all(_se[2:] / gf.params[2:] > 0.25), _se

Each estimate is within two and a half standard errors of the values
simulated, and the standard errors of :math:`m_1` and :math:`m_2` are more
than a quarter of their estimates. On another sample of the same size the
search can run off towards a limit of the family, :math:`m_1` or
:math:`m_2` growing without bound, and SurPyval then warns that the
likelihood has no finite maximum (see :doc:`Parametric Estimation`). Compare
the generalised F with its special cases by likelihood ratio, as for the
generalised gamma, before relying on it, or fix the degrees of freedom with
``fixed``.

**The inverse Gaussian** with mean :math:`\mu` and shape :math:`\lambda`
has the survival function

.. math::

    R(t) = \Phi(-a) - e^{2\lambda/\mu}\, \Phi(-b), \qquad
    a = \sqrt{\lambda/t}\,(t/\mu - 1), \quad
    b = \sqrt{\lambda/t}\,(t/\mu + 1).

Written as it stands, :math:`e^{2\lambda/\mu}` overflows and the difference
loses its digits in the upper tail, so the recipe works in logs:
:math:`\ln R = \ln\Phi(-a) + \ln\left(1 - e^{2\lambda/\mu + \ln\Phi(-b) -
\ln\Phi(-a)}\right)`, with ``norm.logcdf`` from autograd's ``scipy``.

.. jupyter-execute::

    from autograd.scipy.stats import norm

    def ig_Hf(x, mu, lam):
        r = np.sqrt(lam / x)
        log_a = norm.logcdf(-r * (x / mu - 1))
        log_b = 2 * lam / mu + norm.logcdf(-r * (x / mu + 1))
        return -(log_a + np.log1p(-np.exp(log_b - log_a)))

    InvGauss = surv.CustomDistribution(
        'InvGauss', ig_Hf, ['mu', 'lam'], ((0, None), (0, None)),
        (0, np.inf))

    # scipy's invgauss(mu / lam, scale=lam)
    t_ig = np.array([0.05, 0.5, 2.0, 10.0, 60.0])
    print(InvGauss.sf(t_ig, 2.0, 3.0))
    print(stats.invgauss(2.0 / 3.0, scale=3.0).sf(t_ig))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _ref = stats.invgauss(2.0 / 3.0, scale=3.0)
    assert np.allclose(InvGauss.sf(t_ig, 2.0, 3.0), _ref.sf(t_ig), rtol=1e-12)
    assert np.allclose(InvGauss.hf(t_ig, 2.0, 3.0),
                       _ref.pdf(t_ig) / _ref.sf(t_ig), rtol=1e-10)
    # A long tail (mu / lam = 20), far out
    assert np.allclose(InvGauss.sf(np.array([1e3]), 10.0, 0.5),
                       stats.invgauss(20.0, scale=0.5).sf(1e3), rtol=1e-9)
    # 2 lam / mu = 1000, where exp(2 lam / mu) alone overflows
    _t = np.array([0.9, 1.0, 1.1])
    assert np.allclose(InvGauss.sf(_t, 1.0, 500.0),
                       stats.invgauss(1 / 500, scale=500.0).sf(_t),
                       rtol=1e-9)

The survival agrees with scipy's to twelve digits, out to a survival of
about :math:`10^{-12}` at :math:`t = 60`. It fits with any censoring:

.. jupyter-execute::

    t_ig = stats.invgauss(2.0 / 3.0, scale=3.0).rvs(200, random_state=rng)
    c_ig = (t_ig > 5).astype(int)
    ig = InvGauss.fit(np.minimum(t_ig, 5.0), c=c_ig)
    print(ig.params, ig.standard_errors())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(ig.params - [2.0, 3.0]) < 2 * ig.standard_errors())
    assert _ref.sf(60.0) < 1e-11, _ref.sf(60.0)

The estimates are within two standard errors of the :math:`\mu = 2` and
:math:`\lambda = 3` simulated.

Recipes in flexsurv's parameterisations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The generalised gamma and generalised F above are written in their
original forms. Prentice's forms, which R's ``flexsurv`` uses as
``dist="gengamma"`` and ``dist="genf"``, describe the same families
differently, and are often the more useful: they put the lognormal *inside*
the family, at a finite parameter value, so a single fit can be tested
against the Weibull, the lognormal and the gamma at once. Both recipes below
reproduce ``flexsurv``'s survival functions, maximised log-likelihoods,
estimates and standard errors (checked in SurPyval's tests against stored
``flexsurv`` 2.3.2 results on ``survival``'s ``lung`` data).

**The generalised gamma, (mu, sigma, Q).** Reach for it when you cannot
decide between a Weibull and a lognormal, or when the hazard might rise
and then fall. In plain words: :math:`\mu` and :math:`\sigma` are the
location and spread of :math:`\ln T`, as for the lognormal, and :math:`Q`
bends the shape. :math:`Q = 1` is the Weibull (shape :math:`1/\sigma`,
scale :math:`e^\mu`), :math:`Q = 0` the lognormal, :math:`Q = \sigma` the
gamma, and a negative :math:`Q` gives shapes none of them has. With
:math:`w = (\ln t - \mu)/\sigma`, :math:`\gamma = Q^{-2}` and
:math:`u = \gamma e^{Q w}`,

.. math::

    R(t) = \begin{cases}
        Q(\gamma, u) & Q > 0, \\
        1 - \Phi(w) & Q = 0, \\
        P(\gamma, u) & Q < 0,
    \end{cases}

with :math:`P` and :math:`Q(\cdot, \cdot)` the regularised lower and upper
incomplete gamma functions. :math:`Q = 0` is a limit (the lognormal is what
the other two branches tend to), so the recipe takes that branch only at
exactly zero; it is there so that ``fixed={'Q': 0}`` gives the lognormal.

.. jupyter-execute::

    import surpyval as surv
    from autograd import numpy as np
    from autograd.scipy.stats import norm
    from surpyval.utils.autograd_gamma_compat import gammainccln, gammaincln

    def ggp_Hf(x, mu, sigma, Q):
        w = (np.log(x) - mu) / sigma
        if Q == 0:
            # the lognormal limit
            return -norm.logcdf(-w)
        g = Q ** -2
        u = g * np.exp(Q * w)
        if Q > 0:
            return -gammainccln(g, u)
        return -gammaincln(g, u)

    GenGammaPrentice = surv.CustomDistribution(
        'GenGammaPrentice', ggp_Hf, ['mu', 'sigma', 'Q'],
        ((None, None), (0, None), (None, None)), (0, np.inf))

The branches are plain Python ``if`` statements on the value of
:math:`Q`, which autograd follows. The survival function agrees with
``scipy.stats.gengamma``, which uses Stacy's form, for either sign of
:math:`Q`, and tends to the lognormal as :math:`Q` shrinks:

.. jupyter-execute::

    def stacy(mu, sigma, Q):
        # scipy's gengamma(a, c, scale) for Prentice's (mu, sigma, Q)
        a, c = Q ** -2, Q / sigma
        return stats.gengamma(a, c, scale=np.exp(mu) * a ** (-1 / c))

    t = np.array([0.5, 2.0, 5.0, 12.0])
    for Q in (0.5, -0.8):
        print(GenGammaPrentice.sf(t, 1.0, 0.7, Q), stacy(1.0, 0.7, Q).sf(t))
    print(GenGammaPrentice.sf(t, 1.0, 0.7, 1e-4),
          stats.lognorm(0.7, scale=np.e).sf(t))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    for _Q in (0.5, -0.8, 2.0):
        _ref = stacy(1.0, 0.7, _Q)
        assert np.allclose(GenGammaPrentice.sf(t, 1.0, 0.7, _Q), _ref.sf(t),
                           rtol=1e-12)
        assert np.allclose(GenGammaPrentice.df(t, 1.0, 0.7, _Q), _ref.pdf(t),
                           rtol=1e-6)
    _ln = stats.lognorm(0.7, scale=np.e)
    assert np.allclose(GenGammaPrentice.sf(t, 1.0, 0.7, 1e-4), _ln.sf(t),
                       rtol=1e-3)
    assert np.allclose(GenGammaPrentice.sf(t, 1.0, 0.7, 0.0), _ln.sf(t),
                       rtol=1e-12)

On ``lung`` (survival in days of 228 patients with advanced lung cancer,
63 of them censored), the generalised gamma fits as any distribution does,
with standard errors, an AIC and every bound:

.. jupyter-execute::

    from surpyval.datasets import load_lung

    lung = load_lung()
    x_l = lung['time'].to_numpy(float)
    c_l = 1 - lung['status'].to_numpy()  # status 1 is a death

    ggp = GenGammaPrentice.fit(x_l, c=c_l)
    print(ggp.params, ggp.standard_errors())
    print(-ggp.neg_ll(), ggp.aic())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(ggp.params, [6.0765, 0.7271, 1.1265], atol=5e-4)
    assert round(-ggp.neg_ll(), 2) == -1153.69, ggp.neg_ll()

``flexsurvreg(Surv(time, status) ~ 1, data = lung, dist = "gengamma")``
gives the same: :math:`\mu = 6.077`, :math:`\sigma = 0.727`,
:math:`Q = 1.127` and a log-likelihood of :math:`-1153.69`.

Fixing :math:`Q = 1` gives exactly the Weibull fit and :math:`Q = 0`
exactly the lognormal fit:

.. jupyter-execute::

    weibull_l = surv.Weibull.fit(x_l, c=c_l)
    lognormal_l = surv.LogNormal.fit(x_l, c=c_l)
    gamma_l = surv.Gamma.fit(x_l, c=c_l)

    q1 = GenGammaPrentice.fit(x_l, c=c_l, fixed={'Q': 1})
    q0 = GenGammaPrentice.fit(x_l, c=c_l, fixed={'Q': 0})
    print(np.exp(q1.mu), 1 / q1.sigma, weibull_l.params)
    print(q0.params[:2], lognormal_l.params)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose([np.exp(q1.mu), 1 / q1.sigma], weibull_l.params,
                       rtol=1e-5)
    assert np.isclose(q1.neg_ll(), weibull_l.neg_ll(), rtol=1e-9)
    assert np.allclose(q0.params[:2], lognormal_l.params, rtol=1e-5)
    assert np.isclose(q0.neg_ll(), lognormal_l.neg_ll(), rtol=1e-9)

Each of the three is the generalised gamma with one restriction
(:math:`Q = 1`, :math:`Q = 0`, :math:`Q = \sigma`), each inside the range
of :math:`Q`, so twice the difference in log-likelihood is a
likelihood-ratio statistic with one degree of freedom:

.. jupyter-execute::

    lr_l = {}
    for name, nested in [('Weibull', weibull_l), ('LogNormal', lognormal_l),
                         ('Gamma', gamma_l)]:
        lr_l[name] = 2 * (nested.neg_ll() - ggp.neg_ll())
        print(f"{name}: LR = {lr_l[name]:.2f}, "
              f"p = {stats.chi2(1).sf(lr_l[name]):.3g}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p = {k: stats.chi2(1).sf(v) for k, v in lr_l.items()}
    assert _p['Weibull'] > 0.5 and 0.1 < _p['Gamma'] < 0.2, _p
    assert _p['LogNormal'] < 1e-6, _p

The ``lung`` data reject the lognormal firmly (p below one in a million).
They reject neither the Weibull (p above 0.5) nor the gamma (p about 0.15),
but the Weibull sits much closer to the best generalised gamma: one fit has
narrowed three candidates to the Weibull.

The recipe handles every kind of censoring and truncation. Here half of 400
units are inspected (first at 3, then every 2), so a failure among them is
known only to have happened before the first inspection (left censored) or
between two (interval censored); the other half are watched continuously;
the study stops at 15; and only units that survived to 1 were enrolled:

.. jupyter-execute::

    rng_gg = np.random.default_rng(3)
    t_true = stacy(2.0, 0.5, 0.5).rvs(400, random_state=rng_gg)
    inspected = rng_gg.uniform(size=400) < 0.5
    enrolled = t_true > 1
    t_true, inspected = t_true[enrolled], inspected[enrolled]

    x_ic = np.c_[t_true, t_true]          # failures seen when they happen
    c_ic = np.zeros(t_true.size, dtype=int)
    early = inspected & (t_true < 3)      # failed before the first look
    x_ic[early], c_ic[early] = 3.0, -1
    later = inspected & (t_true >= 3)     # failed between two looks
    lo = 3 + 2 * np.floor((t_true[later] - 3) / 2)
    x_ic[later], c_ic[later] = np.c_[lo, np.minimum(lo + 2, 15)], 2
    stopped = t_true > 15                 # still running at the end
    x_ic[stopped], c_ic[stopped] = 15.0, 1
    print({int(k): int(n) for k, n in zip(*np.unique(c_ic, return_counts=True))})

    gg_ic = GenGammaPrentice.fit(x_ic, c=c_ic, tl=1.0)
    print(gg_ic.params, gg_ic.standard_errors())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert set(np.unique(c_ic)) == {-1, 0, 1, 2}, np.unique(c_ic)
    assert np.all(np.abs(gg_ic.params - [2.0, 0.5, 0.5])
                  < 2 * gg_ic.standard_errors()), gg_ic.params

The estimates are within two standard errors of the :math:`\mu = 2`,
:math:`\sigma = 0.5` and :math:`Q = 0.5` simulated.

**The generalised F, (mu, sigma, Q, P).** The generalised F adds a fourth
parameter, :math:`P`, that thickens the tail: :math:`P = 0` is the
generalised gamma (a limit), and :math:`Q = 0`, :math:`P = 1` the
log-logistic. Reach for it only with plenty of data, to check whether the
generalised gamma's tail is too thin. With
:math:`\delta = \sqrt{Q^2 + 2P}`,
:math:`s_1 = 2/(Q^2 + 2P + Q\delta)` and
:math:`s_2 = 2/(Q^2 + 2P - Q\delta)`,

.. math::

    R(t) = 1 - I_{u}(s_1, s_2), \qquad
    u = \frac{1}{1 + (s_2/s_1)\, e^{-\delta w}},
    \quad w = \frac{\ln t - \mu}{\sigma},

where :math:`I` is the regularised incomplete beta function. SurPyval's
``betainccln`` differentiates it in all three arguments, so the recipe
is complete: fitting, standard errors and bounds all work. Its second
derivatives are not all exact, so the curvature behind the standard errors
is taken by finite differences and the model says so; here they are right to
five digits.

.. jupyter-execute::
    :stderr:

    import surpyval as surv
    from autograd import numpy as np
    from surpyval.utils.autograd_gamma_compat import betainccln

    def gfp_Hf(x, mu, sigma, Q, P):
        d = np.sqrt(Q ** 2 + 2 * P)
        s1 = 2 / (Q ** 2 + 2 * P + Q * d)
        s2 = 2 / (Q ** 2 + 2 * P - Q * d)
        w = (np.log(x) - mu) / sigma
        return -betainccln(s1, s2, 1 / (1 + s2 / s1 * np.exp(-d * w)))

    GenFPrentice = surv.CustomDistribution(
        'GenFPrentice', gfp_Hf, ['mu', 'sigma', 'Q', 'P'],
        ((None, None), (0, None), (None, None), (0, None)), (0, np.inf))

    gfp = GenFPrentice.fit(x_l, c=c_l)
    se_gfp = gfp.standard_errors()
    print(gfp.params, se_gfp)
    lr_gf = 2 * (ggp.neg_ll() - gfp.neg_ll())
    print(f"LR against the generalised gamma = {lr_gf:.2f}, "
          f"p = {0.5 * stats.chi2(1).sf(lr_gf):.2f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(-gfp.neg_ll(), 2) == -1153.58, gfp.neg_ll()
    # (the reference: central differences of the log-likelihood in 50 digits)
    assert np.allclose(se_gfp, [0.1162745, 0.1212814, 0.3159581, 1.193109],
                       rtol=1e-5), se_gfp
    assert se_gfp[3] > gfp.params[3], se_gfp
    assert 0.5 * stats.chi2(1).sf(lr_gf) > 0.2, lr_gf
    assert np.allclose(GenFPrentice.sf(t, 0.0, 0.7, 0.0, 1.0),
                       surv.LogLogistic.sf(t, 1.0, np.sqrt(2) / 0.7),
                       rtol=1e-12)
    assert np.allclose(GenFPrentice.sf(t, 1.0, 0.7, 0.5, 1e-6),
                       GenGammaPrentice.sf(t, 1.0, 0.7, 0.5), rtol=1e-4)

``flexsurv``'s ``dist = "genf"`` agrees (log-likelihood :math:`-1153.58`,
:math:`P = 0.549` with a standard error of 1.19). The standard error of
:math:`P` is larger than :math:`P` itself, and the likelihood ratio
against the generalised gamma is small: since :math:`P = 0` is on the edge
of its range, the p-value is half the :math:`\chi^2_1` tail, and it is far
above 0.05. The generalised F adds nothing here. Four parameters ask a lot
of the data (and the fit takes some seconds, since every step
differentiates the incomplete beta function); on smaller samples the
search can run off towards :math:`P \to 0` or a large :math:`P`, and
SurPyval warns that the likelihood has no finite maximum. Then fit the
generalised gamma, or fix :math:`P` with ``fixed``.

**Regression.** Each recipe takes covariates as any distribution does:
``surv.AFT``, ``surv.PH``, ``surv.PO`` and ``surv.AH`` (see
:doc:`Regression Modelling with SurPyval`). ``flexsurv``'s covariates on
:math:`\mu` are the accelerated failure time model,
:math:`R(t \mid Z) = R_0(e^{\beta' Z} t)`, which shifts :math:`\mu` by
:math:`-\beta' Z`; so SurPyval's coefficient, which is positive for a
shorter life, is ``flexsurv``'s with the sign flipped. On ``lung``, with
``sex`` (1 male, 2 female):

.. jupyter-execute::

    sex = lung['sex'].to_numpy(float)
    ggp_aft = surv.AFT(GenGammaPrentice).fit(x_l, sex, c=c_l)
    print(ggp_aft.params, ggp_aft.standard_errors())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(ggp_aft.params, [5.4972, 0.7513, 1.0156, -0.3931],
                       atol=5e-4), ggp_aft.params
    assert round(-ggp_aft.neg_ll(), 2) == -1148.65, ggp_aft.neg_ll()

``flexsurvreg(Surv(time, status) ~ sex, dist = "gengamma")`` gives
:math:`\mu = 5.497`, :math:`\sigma = 0.751`, :math:`Q = 1.016` and a
``sex`` coefficient of :math:`+0.393` (standard error 0.132), the same
fit with the opposite sign: women in ``lung`` live longer.
``surv.AFT(GenFPrentice)`` matches ``dist = "genf"`` in the same way. A
proportional hazards, proportional odds or additive hazards model on the
same baseline is one word different, and the AIC compares them:

.. jupyter-execute::

    forms = {'AFT': ggp_aft}
    for name, family in [('PH', surv.PH), ('PO', surv.PO), ('AH', surv.AH)]:
        forms[name] = family(GenGammaPrentice).fit(x_l, sex, c=c_l)
    for name, m in forms.items():
        print(f"{name}: sex coefficient {m.params[-1]:+.4f}, "
              f"AIC {m.aic():.1f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _aic = {k: m.aic() for k, m in forms.items()}
    assert max(_aic.values()) - min(_aic.values()) < 4, _aic
    assert forms['PH'].params[-1] < 0 < forms['PO'].params[-1], _aic

The four AICs are within a few units of one another, so these data cannot
tell the forms apart. Read each coefficient by its own model's rule: a
negative PH coefficient is a lower hazard for women, and a positive PO
coefficient (which multiplies the odds of *surviving*) says the same.

The inverse Gaussian takes covariates in the same way. Under the AFT model
a covariate scales time, and a scaled inverse Gaussian is again inverse
Gaussian (both :math:`\mu` and :math:`\lambda` scale), so the fit can be
checked against a likelihood written with ``scipy.stats.invgauss`` and
maximised by ``scipy.optimize``:

.. jupyter-execute::

    from scipy import optimize

    rng_ig = np.random.default_rng(11)
    Z_ig = rng_ig.binomial(1, 0.5, 300).astype(float)
    # AFT: time is scaled by exp(-0.6 Z)
    t_ig2 = stats.invgauss(2 / 3, scale=3.0 * np.exp(-0.6 * Z_ig)).rvs(
        random_state=rng_ig)
    c_ig2 = (t_ig2 > 5).astype(int)
    t_ig2 = np.minimum(t_ig2, 5.0)

    ig_aft = surv.AFT(InvGauss).fit(t_ig2, Z_ig, c=c_ig2)
    print(ig_aft.params, ig_aft.standard_errors())

    def ig_aft_neg_ll(p):
        mu, lam, beta = p
        scale = np.exp(-beta * Z_ig)
        d = stats.invgauss(mu / lam, scale=lam * scale)
        return -np.sum(np.where(c_ig2 == 0, d.logpdf(t_ig2), d.logsf(t_ig2)))

    by_scipy = optimize.minimize(ig_aft_neg_ll, [1.5, 2.5, 0.3],
                                 method='Nelder-Mead',
                                 options=dict(xatol=1e-10, fatol=1e-12,
                                              maxiter=20000))
    print(by_scipy.x)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(ig_aft.params, by_scipy.x, rtol=1e-5), by_scipy.x
    assert np.isclose(ig_aft.neg_ll(), by_scipy.fun, rtol=1e-10)
    assert abs(ig_aft.params[-1] - 0.6) < 2 * ig_aft.standard_errors()[-1]

The two agree, and the coefficient is within two standard errors of the
0.6 simulated. ``surv.PH(InvGauss)``, ``surv.PO(InvGauss)`` and
``surv.AH(InvGauss)`` fit in the same way.

All these regression families put the covariates on the scale (AFT) or on
the hazard, odds or cumulative hazard as a whole (PH, PO, AH). Covariates
on a shape parameter, such as ``flexsurv``'s ``anc = list(sigma = ~ sex)``,
are not available through them.

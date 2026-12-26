Bayesian Fitting with SurPyval
==============================

With plenty of failures, the data say what a life distribution is. With
three failures they say much less, but the engineer, the clinician or the
manufacturer often knows more than the data show: "wear-out, a Weibull
shape of about 2", "a B10 of around 5,000 hours", "it is the same design
as last year's fleet". A Bayesian fit puts that knowledge, the **prior**,
together with the data, by Bayes' rule, and gives back a model that is
used like any other SurPyval model.

``Weibull.fit_bayes(x, c, priors=...)`` takes the data exactly as
``Weibull.fit`` does (any censoring, truncation, counts and intervals) and
returns a :class:`~surpyval.bayes.BayesianParametric`:

- its ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``, ``mean`` and
  ``random`` describe **the life of the next unit**, with the uncertainty
  about the parameters averaged in (the *posterior predictive*);
- ``cri``, ``quantile_cri``, ``mean_cri`` and ``param_cri`` say **how sure
  we are**: credible intervals, read as "there is a 95% chance the B10
  lies between these two values, given the prior and the data".

A credible interval is not a confidence interval. A confidence interval is
a statement about the method (95% of such intervals contain the truth); a
credible interval is a statement about this parameter, given what was
believed and what was seen. A Bayesian model's ``cb`` refuses and points to
``cri``.

Few failures and a belief about the shape
-----------------------------------------

Forty pump seals: three have failed, at 2,100, 3,400 and 4,050 hours, and
37 are still running. The seals wear out, and from the manufacturer's data
and experience the Weibull shape is "about 2, somewhere between 1.5 and
3".

.. jupyter-execute::

    import numpy as np
    import surpyval as sp

    x = np.r_[2100, 3400, 4050, np.linspace(1500, 6000, 37)]
    c = np.r_[0, 0, 0, np.ones(37)]

    mle = sp.Weibull.fit(x, c)
    print(mle.param_cb("beta").round(2))

With three failures, the maximum-likelihood fit's 95% confidence interval
on the shape runs from about 1 to 6.5: the data alone can hardly tell
early failures from wear-out.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _cb = mle.param_cb("beta")
    assert round(_cb[0]) == 1 and round(_cb[1], 1) == 6.5, _cb

Say what is believed, and fit:

.. jupyter-execute::

    belief = {"beta": sp.prior.around(2, between=(1.5, 3))}
    model = sp.Weibull.fit_bayes(x, c, priors=belief, unit="hours")
    model

The summary reads from the top: the data, the priors as they were built
("about 2, 90% between 1.5 and 3" is a LogNormal whose 5% and 95% points
are 1.5 and 3), the posterior's medians and 95% credible intervals, the
B10 life and the mean life with theirs, and what the prior did: it
narrowed the shape's interval by about 70% against the maximum-likelihood
interval, while the scale, which was given no prior, came from the data
alone. The last line says how it was computed (below).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lo, _hi = model.param_cri("beta")
    _mlo, _mhi = mle.param_cb("beta")
    assert round(100 * (1 - (_hi - _lo) / (_mhi - _mlo)), -1) == 70

The model answers the usual questions. The chance that a new seal
survives 5,000 hours, with the 95% credible interval on that reliability:

.. jupyter-execute::

    print(model.sf(5000).round(3), model.cri(5000).round(3))

The B10 life comes in two forms, and they answer different questions:

.. jupyter-execute::

    print(model.qf(0.1).round(0))               # 10% of new seals fail by
    print(model.quantile_cri(0.1, point=True).round(0))  # our best B10
    print(model.quantile_cri(0.1).round(0))    # its 95% credible interval

``qf(0.1)`` is the age by which 10% of new seals will have failed, all
things considered: the uncertainty in the parameters is averaged in, which
spreads the distribution and pulls its early quantiles in. It is what a
spares forecast or a reliability block diagram needs. ``quantile_cri``
is about the population's B10 itself: its posterior median, the single
best guess, and the interval it lies in. With few failures the two differ
(here about 4,700 against 4,900 hours).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(float(model.qf(0.1)), -2) == 4700, model.qf(0.1)
    _b10 = float(model.quantile_cri(0.1, point=True))
    assert round(_b10, -2) == 4900, _b10

``model.plot()`` draws the data on Weibull paper with the predictive
curve, its credible band and, dashed, the maximum-likelihood fit, so what
the prior did is visible at a glance; ``model.plot_posterior()`` draws
each parameter's prior and posterior, and their joint contours.

.. jupyter-execute::

    ax = model.plot()

.. jupyter-execute::

    fig = model.plot_posterior()

A belief about a B-life
-----------------------

People seldom think in shapes and scales. "Our B10 is around 5,000 hours;
we'd be surprised if it were under 3,000 or over 8,000. And it wears out."
``prior.on_quantities`` takes the belief as said, one statement for each
free parameter:

.. jupyter-execute::

    belief = sp.prior.on_quantities(
        sp.Weibull,
        B10=sp.prior.around(5000, between=(3000, 8000)),
        beta=sp.prior.between(1.2, 4),
    )
    sp.prior.check(sp.Weibull, belief)

``prior.check`` shows what the prior says before any data, in the terms
people use. Here its B10 is between 3,000 and 8,000 hours with 90%
probability, as said, and so the prior is exactly the belief: SurPyval
carries the density of the B10 and the shape to the Weibull's parameters
by the change of variables, with nothing approximated. Run it on any
prior: a "vague" prior often says something nobody believes (a LogNormal
with a spread of 10 on alpha puts B10 anywhere from a nanosecond to
geological time).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _t = sp.prior.check(sp.Weibull, belief).table["B10"]
    assert round(_t[1], -2) == 3000 and round(_t[2], -2) == 8000, _t

.. jupyter-execute::

    sp.Weibull.fit_bayes(x, c, priors=belief, unit="hours")

The same works with the reliability at a time (``R_at={2000:
sp.prior.between(0.9, 0.99)}``), with the mean or median, or with any
quantile (``quantile={0.5: ...}``).

Last year's fleet as the prior for a new design
-----------------------------------------------

Last year's fleet of 60 units gave a good Weibull fit. This year's units
are a new design, so far with two failures among 20:

.. jupyter-execute::

    last_year = sp.Weibull.fit(sp.Weibull.random(60, 9000, 1.8,
                                                 random_state=2025))
    x_new = np.r_[3900, 6100, np.linspace(1000, 5000, 18)]
    c_new = np.r_[0, 0, np.ones(18)]
    print(sp.Weibull.fit(x_new, c_new).param_cb("beta").round(1))

Two failures say little: the maximum-likelihood shape's interval runs
from about 3.6 to 20. The new design is similar, but not the same, so the
old fleet is counted as half as much evidence:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _cb = sp.Weibull.fit(x_new, c_new).param_cb("beta")
    assert round(_cb[0], 1) == 3.6 and round(_cb[1]) == 20, _cb

.. jupyter-execute::

    prior = sp.prior.from_model(last_year, weight=0.5)
    new = sp.Weibull.fit_bayes(x_new, c_new, priors=prior)
    new

``from_model`` takes the old fit's estimates and their covariance (how
sure they were and how they move together), so a fit from 60 failures
counts for a lot and one from five for little; ``weight`` discounts it
(0.5 counts it as half the evidence) and ``widen`` loosens it further; and
``param="beta"`` takes only one parameter's prior from it. The weight is a
judgement: try two and compare. Where the old data are at hand,
``prior.from_data(x_old, c_old, weight=0.5)`` uses their likelihood itself
(a *power prior*), which is exact, and better with few old failures. A
model known only by its numbers (a handbook, a data sheet) is
``prior.from_params(sp.Weibull, [9000, 1.8], within=0.2)``: each within
about 20%. Neither ``from_model`` nor ``from_params`` carries an offset
``gamma``: give it a prior of its own beside theirs, or use the old data.

Is the new design's B10 longer than the old one's?

.. jupyter-execute::

    new.compare_to(last_year, on="qf", p=0.10)

The answer is a probability, with the assumption it rests on.

As data arrive
--------------

``update`` adds data to a Bayesian fit. It keeps the original prior and
all the data, so updating in steps gives exactly the posterior of fitting
everything at once:

.. jupyter-execute::

    first = sp.Weibull.fit_bayes(x[:20], c[:20], priors={
        "beta": sp.prior.around(2, between=(1.5, 3))})
    both = first.update(x[20:], c[20:])
    print(np.allclose(both.params, model.params))

Units that were running at the last update and are still running (or have
since failed) are the same units: pass the current records with
``replace=True``, so that no unit counts twice.

Comparing fits: WAIC and leave-one-out
--------------------------------------

Which belief predicts the seals better: wear-out (the shape about 2),
random failures (an Exponential), or early failures (a shape below 1)?
AIC compares maximum-likelihood fits and ignores the priors. For Bayesian
fits the question is how well each predicts a seal it has not seen,
averaged over its posterior: the *expected log predictive density*
(``elpd``), estimated by leaving out each unit in turn (``loo()``) or by
WAIC (``waic()``). Higher is better; ``ic`` is ``-2 elpd``, on AIC's
scale.

.. jupyter-execute::

    random = sp.Exponential.fit_bayes(
        x, c, priors={"failure_rate": sp.prior.between(1e-6, 1e-3)})
    early = sp.Weibull.fit_bayes(
        x, c, priors={"beta": sp.prior.around(0.8, between=(0.5, 1.2))})
    comparison = sp.bayes.compare(
        {"wear-out": model, "random": random, "early": early})
    comparison

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _t = comparison.table
    assert comparison.best == "wear-out"
    assert round(_t["random"]["elpd_diff"], 1) == -0.9, _t
    assert round(_t["random"]["se_diff"], 1) == 0.7, _t
    assert round(_t["early"]["elpd_diff"], 1) == -1.5, _t

Wear-out comes first, but by less than one and a half standard errors of
the difference from random failures: three failures cannot tell the two
apart. Read ``se_diff``, not ``se``: each fit's own standard error is
large (the three failures and 37 survivors predict very differently),
but the fits are scored on the same seals, and the paired difference
cancels most of it.

Every row counts through its own likelihood term (a survivor's
probability of surviving, an interval's probability, a truncated row's
term over the probability of its window), and a row with count ``n`` is
``n`` units. Each fit is scored from its one posterior, without
refitting, by :math:`p(y_i \mid y_{-i}) = 1 / E[1 / p(y_i \mid \theta)]`:

- a conjugate fit in closed form, exactly;
- a grid fit by the grid's quadrature. ``edge`` is each row's
  share of its leave-one-out posterior in the grid's outermost cells, and
  ``loo()`` warns above 0.001: without that row the data say much less,
  and the grid, laid for the full posterior, may not hold it;
- a Laplace fit's draws, and draws from another sampler
  (``from_draws``), by Pareto-smoothed
  importance sampling (Vehtari, Gelman and Gabry, 2017; Vehtari, Simpson,
  Gelman, Yao and Gabry, 2024), as R's ``loo`` and ArviZ do, taking the
  draws as independent. ``pareto_k`` is each row's diagnostic, and
  ``loo()`` warns, counting the rows, above
  :math:`\min(1 - 1/\log_{10} S, 0.7)` for :math:`S` draws.

WAIC is :math:`\mathrm{lppd} - p_\mathrm{WAIC}`, with
:math:`p_\mathrm{WAIC}` the posterior variance of each row's
log-likelihood; it warns when a row's term is above 0.4, where it is
unreliable and ``loo()`` is the better estimate. The standard errors are
:math:`\sqrt{N}` times the standard deviation of the units' values (with
divisor :math:`N - 1`, as R's ``loo``).

Many parameters: the Laplace approximation
------------------------------------------

The grid computes the posterior exactly, but only for one to three free
parameters: a grid in more dimensions needs too many points. Past three
(an offset and a limited-failure proportion on a Weibull, say), and
whenever ``method="laplace"`` is asked for, SurPyval uses the *Laplace
approximation*.

**What it is, in words.** Find the single most probable set of parameter
values (the peak of the posterior), measure how quickly the posterior
falls away from that peak in every direction, and take the posterior to
be the bell-shaped (normal) distribution with that centre and that
spread. It is done where posteriors are closest to bell-shaped: on the
log of a positive parameter and the logit of a proportion. Every
interval and prediction is then carried back to the parameters' own
scales, so a shape's interval is still above zero and a proportion's is
still between 0 and 1.

**The answer does not depend on your units.** The search for the peak
(for the grid and for the Laplace approximation alike) measures each
parameter in units of its own uncertainty: the maximum-likelihood
standard error along that parameter's axis, and for a regression
coefficient one over its covariate's spread. So lives in hours or in
millionths of an hour, or a covariate in grams or tonnes, give the same
posterior, carried into the new units: in SurPyval's tests, times
multiplied by 1e-6 to 1e6 change no survival probability or interval by
more than one part in a million. Only the search's steps use these
units: a prior still means what it says in the units of your data.

**When it is good.** With a moderate or large amount of data, a
posterior is close to normal on that scale, and the approximation is
then close to the exact answer: in SurPyval's tests, 100 Weibull lives
(30% censored) give means and 90% interval ends within 0.2 standard
deviations of the grid's exact ones, and an Exponential's interval moves
to within 1% of the exact (conjugate) one by 1,000 lives.

**When it is not.** With very few failures, or a parameter pressed
against a bound (an offset near the first failure, a proportion near 1),
the posterior is skewed, and a symmetric bell misses one of its tails.
A small sample does some of this to an ordinary regression too: with 40
units, about 30% of them censored, the 90% interval of a ``WeibullPH``'s
density (``cri(t, Z, on="df")``) held the truth in 87% of 1,200 simulated
data sets, and that of its survival in 89%.
Then use the grid (up to three free parameters, exact), or sample the
exact posterior with PyMC through :mod:`surpyval.pymc`.

**How it checks itself.** Every Laplace fit compares the exact posterior
with its normal at 4,096 points drawn from the normal: where the ratio
of the two has a heavy tail, the normal is missing mass. The heaviness of
that tail is the *Pareto k* (``model.diagnostics["pareto_k"]``, also in
the summary and in ``diagnose()``): below 0.5 the approximation is good,
up to 0.7 usable, and above 0.7 poor, and the fit warns. A skewed
posterior can still give a moderate k, so there is a second check: how
far reweighting the draws towards the exact posterior (below) would move
each parameter's 2.5%, 50% and 97.5% points. Past 10% of the 95%
interval's width (``diagnostics["shift"]``) the fit warns and names the
point. The draws come from a scrambled Sobol sequence with a fixed seed,
so a fit gives the same numbers on every run.

.. jupyter-execute::
    :stderr:

    x4 = sp.Weibull.random(150, 100, 2, random_state=5) + 50
    c4 = (x4 > 170).astype(int)
    four = sp.Weibull.fit_bayes(
        np.minimum(x4, 170), c4, offset=True, lfp=True,
        priors={"beta": sp.prior.between(1, 4),
                "lfp_p": sp.prior.between(0.5, 0.99)})
    print(four.method, round(four.diagnostics["pareto_k"], 2))
    print(four.param_cri("gamma").round(1))

**A correction.** ``importance=True`` reweights the normal's draws
towards the exact posterior (Pareto-smoothed importance sampling: each
draw weighted by the ratio of the exact density to the normal's, the
largest ratios smoothed). It costs nothing more than the check, and in
the tests it brings a two-parameter fit's means and interval ends to
within 0.01 standard deviations of the grid's. It is used only where the
Pareto k is at most 0.7; above that the weights cannot be trusted
either, and the fit says so.

**The formulas.** With :math:`\phi` the free parameters on the
unconstrained scale and :math:`\ell(\phi) = \log p(\phi) + \log
L(\phi)` the log posterior there (the prior including the change of
scale), the approximation is

.. math::

    p(\phi \mid D) \approx \mathcal{N}\left(\hat\phi,\,
    \left[-\nabla^2 \ell(\hat\phi)\right]^{-1}\right),
    \qquad \hat\phi = \arg\max \ell(\phi),

the Hessian by central differences. A plain Laplace fit's parameter
quantiles are the normal's own, exactly; functions of the parameters
(``sf``, a B-life) are averaged over the draws. The log evidence is
:math:`\ell(\hat\phi) + \tfrac{d}{2}\log 2\pi + \tfrac12 \log
|\Sigma|`, or, reweighted, the importance-sampling estimate
:math:`\log \tfrac1S \sum_s e^{\ell(\phi_s)} / q(\phi_s)`. The
Pareto k is that of Yao, Vehtari, Simpson and Gelman (2018), "Yes, but
did it work?: evaluating variational inference".

Flexible families: a prior on the shape
---------------------------------------

The ``GeneralizedGamma`` and the ``GeneralizedF`` hold the Weibull, the
lognormal and the gamma (and the ``GeneralizedF`` the log-logistic) as
members, so their extra shapes say *which kind* of distribution the data
look like. That is exactly what a moderate sample hardly pins down: far
out along ``Q`` (or as ``P`` grows) the likelihood flattens towards a
limit of the family instead of falling away, and with every parameter
flat the posterior has no finite mass. ``fit_bayes`` refuses such a fit
and says so, rather than return an interval that only reflects where
the grid stopped.

The remedy is a weakly informative prior on the shape alone: one that
says "somewhere near the familiar members" without choosing between
them. For the ``GeneralizedGamma``, ``Q`` from a ``Normal(0, 1)`` puts
the lognormal (``Q = 0``), the Weibull and the gamma (``Q = 1``, ``Q =
sigma``) well inside its range and anything past ``|Q| = 2`` in its
tails; ``mu`` and ``sigma`` can stay flat, as the data fix them.

.. code-block:: python

    import numpy as np
    import surpyval as sp

    rng = np.random.default_rng(746)
    true = sp.GeneralizedGamma.from_params([2.0, 0.5, 0.7])
    t = true.qf(rng.uniform(size=60))
    cens = rng.uniform(0, 12, 60)
    x, c = np.minimum(t, cens), (cens < t).astype(int)

    model = sp.GeneralizedGamma.fit_bayes(
        x, c=c, priors={"Q": sp.Normal.from_params([0.0, 1.0])})

On these 60 lives (52% censored) ``Q`` has a 95% credible interval of
-0.009 to 1.56, against the maximum-likelihood -0.015 to 1.44: the
prior only stops the tails, and the summary reports that ``Q`` "came
mostly from the data". The grid is exact here (three parameters) and
takes about ten seconds.

For the ``GeneralizedF`` give ``P`` a prior as well, as a range on its
own scale, for example ``sp.prior.between(0.05, 5)``. On 100 lives from
``GeneralizedF(2, 0.5, 0.5, 1)`` (27% censored, drawn as above with
censoring times up to 25) and ``Q`` from ``Normal(0, 1)``, a flat ``P``
gets an interval of 0.006 to 26 (maximum likelihood: 1e-4 to 530),
because the likelihood is nearly as high at the generalised gamma edge
(``P`` near 0) as anywhere; with the range it is 0.053 to 4.1. Four
parameters are past the grid, so the fit is the Laplace approximation,
and its Pareto k says how far to trust it: 0.86 with ``P`` flat (poor),
0.56 with the range. (``surpyval.pymc`` has no ``GeneralizedF`` yet: it
needs an incomplete beta function, which torch, whose families are kept
the same as PyMC's, does not have.)

Regression: a prior on an effect
--------------------------------

Small accelerated tests are where a prior on an effect matters most. A
power-law life model says the life falls as the voltage to a power
``n``; past tests of the same insulation put ``n`` near -2, give or take
0.5. Fifteen units at three voltages, and the life at the use voltage of
10 with its credible interval:

.. code-block:: python

    from surpyval.life_models import Power

    fitter = sp.AcceleratedLife(sp.Weibull, Power)
    model = fitter.fit_bayes(
        x, Z=voltage,
        priors={"n": sp.Normal.from_params([-2.0, 0.5]),
                "beta": sp.prior.around(2, between=(1.2, 4))},
    )
    model.param_cri("n")                 # the exponent's credible interval
    model.sf(100.0, [[10.0]])            # reliability at use, predictive
    model.quantile_cri(0.1, [[10.0]])    # the B10 at use, with its interval

The proportional hazards and accelerated failure time fitters take the
same: ``sp.WeibullPH.fit_bayes(x, Z, c, priors={"coef_0": ...})``, a
coefficient by its name (``coef_0``, or its column's with
``fit_bayes_from_df``). The result is a
:class:`~surpyval.bayes.BayesianRegression`: ``sf``, ``ff``, ``df``,
``hf``, ``Hf`` and ``qf`` at covariates are the posterior predictive
(the uncertainty in the parameters averaged in), ``cri(x, Z, on=...)``,
``quantile_cri`` and ``param_cri`` the credible intervals, and
``compare()`` sets each prior, the maximum-likelihood estimate and the
posterior side by side.

A regression has at least three parameters (the baseline's and one per
covariate), so it is computed by the Laplace approximation of the
section above, with the same checks (``diagnostics["pareto_k"]`` and
``["shift"]``, a warning where it is poor) and the same
``importance=True`` correction. With a few dozen failures it is close to
exact: in the tests, an exponential model's reweighted posterior is
within 0.6% of the exact interval's width, and with flat priors and 400
units the posterior medians are the maximum-likelihood estimates and the
posterior spreads their standard errors (within 0.01%). For the exact
posterior of a small or awkward regression, sample it with PyMC through
:mod:`surpyval.pymc`.

A covariate may be far from 0, such as a calendar year or a temperature in
kelvin: the posterior is worked out with the baseline at the covariates'
means, and reported at covariates of 0 as ever. Where the baseline at 0 is
past the largest (or the smallest) number a computer holds, which takes a
covariate near 1000 with a coefficient near 1, a warning says so, and it is
reported at the means instead: ``param_cri("alpha")`` refuses,
``param_cri("alpha_at_means")`` answers, and ``model.center`` holds those
means. Every prediction is unchanged. A prior on ``alpha`` is
a belief about the baseline at 0, so to state one about lives like those in
the data, subtract a typical value from the covariate first.

A coefficient of ``exp(beta'Z)`` that is given no prior gets
``Normal(0, 2.5 / sd)``, ``sd`` its covariate's standard deviation in the
data: a change of 2.5 in the log hazard (or the log life) for one
standard deviation of the covariate is one prior standard deviation,
which is weak, and the same whatever the covariate's unit. The
proportional odds fitters (``WeibullPO.fit_bayes`` and the others) take
the same default, on the log odds ratio. An additive hazards
coefficient (``ExponentialAH.fit_bayes`` and the others) is a hazard
added per unit of its covariate, so its default is
``Normal(0, 2.5 r / sd)`` with ``r`` the data's failures per unit of
time at risk (each row's time from its entry): weak, and the same
whatever the unit of time. An additive hazards model stops where its
hazard, :math:`h_0 + \beta'Z`, would be below 0 at a row of the data,
which a normal's draws do not know, so its draws are always reweighted
by the exact posterior (as ``importance=True`` does for the other
families): a draw outside the model has no weight, and a credible
interval at a covariate of the data stays in range. The engine's
check for reweighting is the Pareto k (at most 0.7, with at least
half the draws inside the model); where it fails and a draw is outside
the model, the fit is refused, saying whether the edge or a posterior
far from normal is the cause and that a prior on the parameters the
data hardly determine may cure it. At covariates
beyond the data's the hazard of some draws can still be below 0, and
the survival above 1, as for the maximum-likelihood fit. A fit that
ends with the hazard at 0 at an observation (the edge of where the
model is defined; ``fit`` warns of it) has no normal approximation and
is refused, naming a proportional hazards fit. The summary
and ``model.default_priors`` say which priors were chosen this way. Any
other parameter with no prior is flat on its unconstrained scale, as for
a distribution, and refused where the data do not determine it. Not
covered, and refused with what to use: weights, penalties (a prior on a
coefficient is the Bayesian penalty), time-varying covariates, and the
semi-parametric models other than Cox. The Cox model has a Bayesian fit
of its own, next; the regressions with a flexible baseline, with
covariates on every parameter and with a shared frailty have their own
sections below, and the table in "Which families have a Bayesian fit"
lists every family.


Cox regression: a prior on a hazard ratio, no baseline family
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Cox model leaves the baseline hazard to the data, and
``CoxPH.fit_bayes`` keeps that. Of 432 men released from prison, 114
were arrested again within the year; the covariates are whether a man
had financial aid, his age and his number of prior convictions.

.. jupyter-execute::

    from surpyval.datasets import load_rossi_static

    df = load_rossi_static()
    df["c"] = 1 - df["arrest"]
    columns = dict(x_col="week", Z_cols=["fin", "age", "prio"], c_col="c")

    model = sp.CoxPH.fit_bayes_from_df(df, **columns)
    model

The baseline is a piecewise-constant hazard with a cut at every distinct
time in the data, and each height's prior is flat on its log. With those
defaults the coefficients' likelihood, the heights integrated out, is
Cox's partial likelihood, so the posterior is
``CoxPH.fit`` with a prior on each coefficient: the hazard ratio of
financial aid is 0.71 (95% credible interval 0.48 to 1.02), where the
maximum partial likelihood fit gives 0.71.

Where failure times are tied, both take Efron's ties by default. An
interval with ``m`` tied failures is cut into ``m`` equal steps with one
failure and one height each, and the tied units' weight at risk falls by
an equal share from step to step; the heights integrated out, that is
Efron's partial likelihood, exactly. ``tie_method="breslow"`` keeps one
height for all of them: the textbook Bayesian Cox model (Kalbfleisch
1978, "Non-parametric Bayesian analysis of survival time data", JRSS B
40; Ibrahim, Chen and Sinha 2001, *Bayesian Survival Analysis*, chapter
3), whose likelihood is Breslow's. Either is an approximation for times
that were grouped by rounding, as it is in ``CoxPH.fit``; Efron's is the
closer, and without ties the two are the same. The last column of the
summary is the maximum partial likelihood fit with the same ties.

.. jupyter-execute::

    cox = sp.CoxPH.fit_from_df(df, **columns)
    print(np.exp(cox.params).round(3))
    for name, (median, low, high) in model.hazard_ratios().items():
        print(f"{name}: {median:.3f} ({low:.3f} to {high:.3f})")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _hr = model.hazard_ratios()["fin"]
    assert [round(v, 2) for v in _hr] == [0.71, 0.48, 1.02], _hr
    assert round(float(np.exp(cox.params[0])), 2) == 0.71
    assert len(df) == 432 and int(df["arrest"].sum()) == 114
    assert model.method == "grid" and model.tie_method == "efron"
    assert cox.tie_method == "efron"

The predictions are posterior predictive, with the uncertainty in the
coefficients and in the baseline averaged in, and ``cri`` is their
credible interval. For a man of 25 with three prior convictions and no
aid, the chance of a year without arrest is 0.73 (0.67 to 0.79); the
Cox fit's estimate and confidence bound are 0.72 (0.66 to 0.78).

.. jupyter-execute::

    man = [[0, 25, 3]]
    print(model.sf(52, man).round(3), model.cri(52, man).round(3))
    print(cox.sf(52, man).round(3), cox.cb(52, man).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(float(model.sf(52, man)), 2) == 0.73
    # (the interval's ends are from seeded draws: within their Monte
    # Carlo error of the numbers quoted)
    assert np.allclose(model.cri(52, man), [0.67, 0.79], atol=0.008)
    assert round(float(np.ravel(cox.sf(52, man))[0]), 2) == 0.72
    assert cox.cb(52, man).round(2).ravel().tolist() == [0.66, 0.78]
    assert model.sf(53, man) == model.sf(52, man)

What the Bayesian fit adds is the prior. Suppose an earlier trial put
the hazard ratio of financial aid at 0.7, give or take 10% (a normal on
its log with a spread of 0.1):

.. jupyter-execute::

    informed = sp.CoxPH.fit_bayes_from_df(
        df, priors={"fin": sp.Normal.from_params([np.log(0.7), 0.1])},
        **columns)
    median, low, high = informed.hazard_ratios()["fin"]
    print(f"{median:.2f} ({low:.2f} to {high:.2f})")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert [round(v, 2) for v in (median, low, high)] == [0.70, 0.59, 0.83]

The interval is now 0.59 to 0.83: this study's 114 arrests alone could
not rule out a ratio of 1, and with the earlier trial they do.

How it is computed, and what it takes:

- Given the coefficients, each height's posterior is a gamma
  distribution in closed form (its prior's shape plus the failures in
  the interval, its prior's rate plus the time at risk there weighted by
  ``exp(beta'z)``; with Efron's ties, one such for each step of a tied
  interval). So the heights are integrated out, and the
  coefficients' posterior comes from the engines above: exactly, on the
  grid, for one to three coefficients, and by the Laplace approximation
  with its checks beyond. The baseline is then drawn exactly given draws
  of the coefficients. There is no sampler.
- Right censoring, delayed entry (``tl``), counts ``n`` and ``strata``
  (a baseline each; prediction takes ``stratum=``). Left- and
  interval-censored rows, weights, penalties and time-varying covariates
  are refused, each with what to use (``IntervalCoxPH.fit``, a
  parametric fitter's ``fit_bayes``, ``fit``).
- ``sf``, ``ff``, ``Hf`` and ``qf`` at covariates, ``cri`` and
  ``quantile_cri``, ``param_cri`` and ``hazard_ratios()``,
  ``baseline()`` (the posterior of the baseline's cumulative hazard),
  ``draw_models()`` and ``function_cri``. ``waic()`` and ``loo()``
  refuse: the marginal likelihood is not a sum over rows.
- **After the last time in the data every function and interval holds
  its value there**, as the Cox fit's does: the fit adds no hazard
  where it has no data. That is a convention, not knowledge that
  nothing fails later; a quantile not reached by then is ``nan``.
- **Where there are no failures the default says "none", not "unknown".**
  With no prior on the heights, an interval with no failure has height
  0, the limit of its posterior. So before the first failure (where a
  unit left or entered earlier), and in a stratum with no failure at
  all, survival is 1 and its credible interval is ``[1, 1]``, as
  ``CoxPH.fit``'s estimate and bounds are. That is the limit's value,
  not knowledge that nothing fails there; a ``baseline_prior`` gives
  those intervals a width. Both fits warn of a stratum with no failure,
  naming it with its number of units: its baseline survival is
  undefined, so merge it with another stratum or drop the
  stratification.
- ``sf``, ``ff``, ``Hf`` and ``baseline()["H0"]`` are closed forms given
  the coefficients, averaged over the engine's points. The credible
  intervals come from 4,096 joint draws made with a fixed seed (the same
  on every call; fewer, down to 256, on a grid so fine that draws times
  intervals would pass 25 million, as ``diagnostics["baseline_draws"]``
  says): at 4,096 an interval's end has a Monte Carlo standard error of
  about 0.04 of the function's posterior standard deviation.
- Where a covariate orders the failures completely, the partial
  likelihood has no maximum in its coefficient. ``CoxPH.fit`` warns; so
  does this fit, whose posterior for that coefficient then rests on its
  prior.

Two options change the baseline. ``breakpoints=`` gives a coarser grid
(the cuts, or a number of intervals at the quantiles of the failure
times): a piecewise-exponential model, no longer Cox's in the limit. It
counts each unit's time at risk up to its own time, so tied failures need
no method there, and ``tie_method`` is refused with ``breakpoints``.
``baseline_prior=`` centres the heights on a guess of the baseline's
cumulative hazard, from a distribution, an earlier fit or a function of
time, held as firmly as ``baseline_strength`` units followed over the
whole grid would hold it (Kalbfleisch's gamma process). **The guess is
of the baseline at covariates of 0, so the fit then depends on where
the covariates are measured from** (the default does not): measure them
from a value for which there is a guess (an age from 25, not from
birth). The guess must rise over every interval of the grid. With a guess,
the cuts may go past the data, and the baseline there is the prior's
(held after the last cut):

.. jupyter-execute::

    df["age25"] = df["age"] - 25
    guessed = sp.CoxPH.fit_bayes_from_df(
        df, x_col="week", Z_cols=["fin", "age25", "prio"], c_col="c",
        breakpoints=[13, 26, 39, 52, 78, 104],
        baseline_prior=sp.Weibull.from_params([150.0, 1.3]),
        baseline_strength=20)
    print(guessed.cri([52, 104], [[0, 0, 3]]).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _both = guessed.cri([52, 104], [[0, 0, 3]])
    assert np.diff(_both[1]) > 2 * np.diff(_both[0]), _both
    assert guessed.sf(105, [[0, 0, 3]]) == guessed.sf(104, [[0, 0, 3]])

The interval at two years, where there are no data, is the prior's and
more than twice as wide as at one.


Cured fractions and mixtures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**A cured fraction with covariates.** In a mixture-cure regression some
units never fail (patients cured, parts without the defect), and the
covariates move both how many fail at all (the *incidence*, ``lfp_p``
at the reference row, with its coefficients on the logit scale) and when
the rest fail (the *latency*). ``MixtureCure(dist).fit_bayes`` puts
priors on all of them; a coefficient given none gets ``Normal(0, 2.5 /
sd)``, ``sd`` its covariate's standard deviation, as the other
regressions' do (on the logit scale, a change of 2.5 in the log odds of
ever failing for one standard deviation of the covariate). ``lfp_p``
given none is uniform on (0, 1), a proper prior; a prior flat on its
logit is refused on any data, because the cure model holds the model
with no cure (``lfp_p`` at 1), where its likelihood levels off at a
positive value, so that posterior has no finite mass. The posterior is
the Laplace approximation, with its checks.

.. code-block:: python

    import surpyval as sp

    # 150 units followed to 40 hours; z = 1 for the new supplier
    model = sp.MixtureCure(sp.Weibull).fit_bayes(
        x, Z, c,
        priors={"lfp_p_coef_0": sp.Normal.from_params([-0.5, 0.5])})
    model.cure_probability([[1.0]])   # 0.33: never fail, new supplier
    model.cure_cri([[1.0]])           # 0.24 to 0.43
    model.cri(20.0, [[1.0]])          # survival to 20 hours: 0.26 to 0.45

A cured fraction is only known from a *plateau*: units still under
observation, and not failing, long after the failures have thinned out.
With too short a follow-up the data cannot tell a cured unit from one
that has not failed yet. The fit then warns, saying how it knows
(Maller and Zhou's check, ``model.mle.follow_up()``), and the cure
fraction's posterior rests on its prior. Where the data show no cured
fraction at all (the maximum-likelihood ``lfp_p`` runs to 1) it warns as
the maximum-likelihood fit does. Give ``lfp_p`` a prior from what is
known (``sp.prior.between(0.6, 0.95)``: "60% to 95% of units at the
reference row fail eventually"), or follow the units for longer.

**When the normal cannot be trusted, the fit refuses.** With short
follow-up the posterior of the cure fraction is far from normal: on 150
simulated units followed to 0.9 of the latency's scale (the
coefficients held at 0, so that the exact posterior is on the grid), the
normal's 95% interval of ``lfp_p`` is 0.25 to 0.92 where the exact one is
0.44 to 0.99. Its check (the Pareto k, 0.71) says so, and above 0.7 the
fit refuses, saying to give ``lfp_p`` an informative prior or to sample
the exact posterior with PyMC; reweighting cannot repair it there. With
a k between 0.5 and 0.7 it returns the approximation flagged "poor", and
``importance=True`` corrects it: followed to twice the scale (k 0.68),
the plain normal's interval of ``lfp_p`` is 0.614 to 0.766, the
reweighted one 0.622 to 0.776, the exact 0.621 to 0.783.

**Mixtures of lives.** ``MixtureModel.fit_bayes`` refuses. A mixture's
likelihood is the same whichever component is called the first, so its
posterior has a peak for every numbering of the components (*label
switching*), and neither a single normal nor the grid describes it.
Sample it with PyMC through ``surpyval.pymc.mixture_likelihood``, which
numbers the components in order of their scale or location, the first
the shortest-lived, so that the labels cannot switch (see "Mixtures" in
:doc:`PyMC with SurPyval`).

Checked against: the maximum-likelihood fit (with ``lfp_p`` uniform and
the other priors flat, the posterior density on the parameters' own
scales peaks at it), the exact posterior on the grid (above), and
simulation-based calibration of the coverage of the intervals
(300 repetitions, 200 units: the 90% intervals held the truth in 0.87 to
0.90 of them for the five parameters, no fit refused).

**The shape sits a little high, and** ``importance=True`` **puts it right.** In
those 300 repetitions the truth of ``beta`` was on average at the 0.435 point
of its posterior, not the 0.5 of an exact one (a uniformity test's p-value
0.0005; an independent review had found 0.459 in 400 others). The cause is the
normal approximation on ``log beta``, not the model or the priors: on the
same data sets the reweighted posteriors had it at 0.478 (Monte Carlo
standard error 0.017, p-value 0.26), and their 90% intervals held it 0.903 of
the time in place of 0.867. The exact posterior on the grid, with the
coefficients held (16 of the data sets), differs from the normal the same
way. The shift is about a tenth of a posterior standard deviation; the other
parameters move by a quarter of that or less. Where the shape matters, pass
``importance=True``.

A flexible baseline: the Royston-Parmar spline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Weibull baseline draws a straight line for the log cumulative hazard
against log time, and a Cox model draws no curve at all, only steps.
The Royston-Parmar model is between them: a smooth spline through a few
knots, which bends where the data bend, with covariates that multiply
the hazard as in a Cox model. ``RoystonParmarPH.fit_bayes`` gives it a
full posterior: the baseline as well as the coefficients, so a credible
interval for a hazard ratio *and* for the survival, the hazard or a
quantile at any covariates. It is the Bayesian proportional hazards
model for someone who does not want to choose a baseline family.

The data are 432 people released from prison and followed for a year
(Rossi, Berk and Lenihan 1980): the week of their first rearrest, and
whether they had financial aid, their age and their number of prior
convictions.

.. jupyter-execute::

    from surpyval.datasets import load_rossi_static

    rossi = load_rossi_static()
    rossi["censored"] = 1 - rossi["arrest"]
    spline = sp.RoystonParmarPH.fit_bayes_from_df(
        rossi, x_col="week", c_col="censored",
        Z_cols=["fin", "age", "prio"])
    print(np.exp(spline.params[4]).round(2),
          np.exp(spline.param_cri("fin")).round(2))

The hazard ratio of financial aid is 0.70, with a 95% credible interval
of 0.48 to 1.02: aid probably lowers the rate of rearrest, by something
between a half and nothing. The coefficient itself, -0.35, is what the
Cox model gives (-0.35), as it should be: both are proportional hazards
models, and the spline is flexible enough not to distort the effect.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _hr = np.exp(spline.params[4])
    _lo, _hi = np.exp(spline.param_cri("fin"))
    assert round(_hr, 2) == 0.70, _hr
    assert round(_lo, 2) == 0.48 and round(_hi, 2) == 1.02, (_lo, _hi)
    _cox = sp.CoxPH.fit_from_df(
        rossi, x_col="week", c_col="censored",
        Z_cols=["fin", "age", "prio"])
    assert round(spline.params[4], 2) == -0.35, spline.params
    assert round(_cox.params[0], 2) == -0.35, _cox.params

What the Cox model does not give is the baseline with its uncertainty.
For a 25-year-old with three prior convictions, the chance of going a
year without rearrest, without aid and with it, each with its credible
interval, and the week by which one in ten such people (without aid) is
rearrested:

.. jupyter-execute::

    without, aided = [[0.0, 25.0, 3.0]], [[1.0, 25.0, 3.0]]
    print(spline.sf(52.0, without).round(2),
          spline.cri(52.0, without).round(2))
    print(spline.sf(52.0, aided).round(2),
          spline.cri(52.0, aided).round(2))
    print(spline.qf(0.1, without).round(0),
          spline.quantile_cri(0.1, without).round(0))

Without aid the chance is 0.73 (0.66 to 0.79), with it 0.80 (0.74 to
0.85); and one in ten is rearrested by week 23, give or take (18 to 30).
``spline.hf`` and ``spline.Hf`` are the hazard and the cumulative
hazard at covariates, and ``cri(x, Z, on="hf")`` or ``on="Hf"`` their
intervals.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _s0, _s1 = spline.sf(52.0, without), spline.sf(52.0, aided)
    assert round(float(_s0), 2) == 0.73 and round(float(_s1), 2) == 0.80
    _c0, _c1 = spline.cri(52.0, without), spline.cri(52.0, aided)
    assert [round(float(v), 2) for v in _c0] == [0.66, 0.79], _c0
    assert [round(float(v), 2) for v in _c1] == [0.74, 0.85], _c1
    assert round(float(spline.qf(0.1, without))) == 23
    _q = spline.quantile_cri(0.1, without)
    assert [round(float(v)) for v in _q] == [18, 30], _q
    assert np.all(spline.hf([26.0], without) > 0)
    assert np.all(np.diff(spline.cri([26.0], without, on="Hf")) > 0)

**The knots are fixed, and not every spline is a survival curve.** The
knots are placed on the data as ``fit`` places them (at quantiles of the
log failure times; ``df`` is one more than the number between the two
at the ends) and then held: the posterior is of the spline's
coefficients ``gamma_0, gamma_1, ...`` on those knots, and of the
covariates' coefficients. A spline is a survival curve only where it
never falls in log time (the cumulative hazard cannot decrease). The
posterior is on the coefficients that are, and 0 elsewhere. A normal's
draws do not know where that set ends, so these fits are always
reweighted by the exact posterior, as ``importance=True`` does for
other families: a draw that is not a survival curve gets no weight and
is left out of the result, and ``diagnostics["outside_model"]`` says how
many were. Here one of the 1,024 was, and the approximation's check (a
Pareto k of 0.44) is good.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert spline.diagnostics["outside_model"] == 1, spline.diagnostics
    assert round(spline.diagnostics["pareto_k"], 2) == 0.44
    assert spline.diagnostics["approximation"] == "good"
    assert len(spline.posterior.weights) == 1023

With few failures for the number of knots, many draws fall outside, and
where the posterior is cut off so close to its peak that the reweighting
cannot be trusted (or peaks on that edge) the fit refuses, saying to
use a smaller ``df`` (``RoystonParmarRegression(df=2)``; ``df=1`` has no
knot between the ends) or the Weibull fit, which has no spline.

**Priors.** A coefficient of a covariate given no prior gets
``Normal(0, 2.5 / sd)``, as the other regressions' do (on the log
hazard ratio; on the log odds ratio for ``RoystonParmarPO``). A spline
coefficient given none is flat. The spline is in log time, so its
coefficients have no unit: the same data in weeks and in days give the
same posterior, with ``gamma_0`` moved by ``-gamma_1 log 7``; a prior
on ``gamma_0`` is therefore a statement in the data's unit of time.

Without covariates, ``RoystonParmar.fit_bayes(x, c, df=3)`` is the same
model of one population (on the hazard, odds or probit ``scale``), with
``sf``, ``hf``, ``Hf``, ``qf``, ``cri`` and ``quantile_cri`` of the
time alone.

Checked against: the maximum-likelihood fit (with flat priors and 600
units the posterior medians are within 0.2 posterior standard deviations
of the estimates and the spreads within 10% of the standard errors); the
exact posterior on the grid for the splines small enough for it (the
2.5%, 50% and 97.5% points within a tenth of the exact interval's
width); the same posterior, a credible interval's ends to 1e-4, with
the times multiplied by 1e-3 and 1e3, a covariate by 1/731 and 731 and
its origin moved by 50 and by 1,000; and the coverage studies of
``tests/calibration/test_coverage_laplace_families.py``.

Covariates on every parameter, zero inflation and bounded hazards
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Distributional(dist)`` lets the covariates move every parameter of a
distribution (a Weibull's shape as well as its scale), each through its
own link. Its ``fit_bayes`` is the mixture-cure regression's, one layer
up:

.. code-block:: python

    model = sp.Distributional(sp.Weibull).fit_bayes(x, Z, c)
    model.parameter_names    # alpha, beta, alpha_coef_0, beta_coef_0
    model.param_cri("beta_coef_0")  # does the shape move with Z?
    model.cri(40.0, [[1.0]])        # survival at Z = 1, with its interval

A coefficient given no prior gets ``Normal(0, 2.5 / sd)`` on its link's
scale (a log, a logit) and the same whatever the units. Where the link
is the identity on a parameter that is a time (the location ``mu`` of a
Normal, Gumbel or Logistic), the coefficient is a time per unit of the
covariate, and the default is ``Normal(0, 2.5 s / sd)`` with ``s`` the
standard deviation of the data's times, so that it means the same in
hours as in days (and ``2.5 / (s sd)`` for a Gompertz's ``shape``, one
over a time). The distribution's own parameters at the reference row
are flat on their unconstrained scales.

``ZeroInflated(dist).fit_bayes`` is for units that may fail at time 0
(dead on arrival): ``f0``, the probability of that at the reference
row, is uniform on (0, 1) where given no prior, and the result adds
``doa_probability(Z)`` and ``doa_cri(Z)``. A quantile of the predictive
distribution is 0 up to that probability, as the maximum-likelihood
model's is. Where a group of units (a level of ``f0``'s covariates) has
no failure at time 0, or a covariate of ``f0`` separates the failures
at 0 from the rest, the data say nothing about ``f0`` there and its
posterior is the prior's: the fit warns, naming the group and its
units, unless the ``f0`` coefficients are given priors (or are fixed).

``PromotionTimeCure(dist).fit_bayes`` is the cure model whose cumulative
hazard rises to a ceiling ``theta`` (so a fraction ``exp(-theta)`` is
never to fail): ``theta`` given no prior is Exponential with rate 1,
under which that cure fraction is uniform on (0, 1). A prior flat on
``log(theta)`` is refused, for the mixture-cure model's reason: as
``theta`` grows the model becomes the one with no cure, where the
likelihood levels off, so the posterior would have no finite mass. Its
result has ``cure_probability(Z)`` and ``cure_cri(Z)``, and it warns
where follow-up was too short to show a plateau.

Every parameter of these models is searched and drawn on its
unconstrained scale and every link keeps its parameter in range, so no
draw is outside the model, and an interval of a probability stays
inside (0, 1). What can go wrong is a posterior far from normal: a
probability next to 0 or 1, a cure fraction that short follow-up hardly
fixes, or few failures for the number of coefficients. The
approximation's check sees it: above a Pareto k of 0.7 the fit refuses,
saying which prior would help, and between 0.5 and 0.7 it is returned
flagged "poor", which ``importance=True`` corrects.

A shared frailty
~~~~~~~~~~~~~~~~

Units of one group (a site, a batch, a patient with several
infections) often share something unmeasured that raises or lowers all
their hazards together: a *frailty*. ``WeibullFrailty.fit_bayes`` (and
``Frailty(dist, family=...)`` with a gamma, log-normal, inverse
Gaussian or positive stable frailty) gives the posterior of the
baseline, the covariates' effects and ``theta``, which says how much
the groups differ; each group's own frailty is integrated out, exactly
as ``fit`` integrates it.

.. code-block:: python

    model = sp.WeibullFrailty.fit_bayes(x, Z, c, groups=site)
    model.param_cri("theta")       # how much the sites differ
    model.cri(8.0, [[1.0]])        # a unit of a new site: survival to 8
    model.sf(8.0, [[1.0]], frailty=1.0)   # a unit of an average site
    model.function_cri(lambda m: m.kendall_tau)  # dependence in a site

``theta`` has no unit. Given no prior it is Exponential with rate 1
(uniform on (0, 1) for the positive stable family, whose ``theta`` is
Kendall's tau). It cannot be flat on its log scale: at ``theta = 0``
the model is the proportional hazards model without frailty, and the
likelihood levels off at that model's as ``theta`` shrinks, so such a
posterior has no finite mass. ``theta`` is searched and drawn on its
log scale, so no draw is outside the model; but where the data do not
rule a small ``theta`` out the posterior of ``log(theta)`` has a long
shoulder towards 0 that no normal has, so these fits too are always
reweighted by the exact posterior. Where the data show little or no
frailty the reweighting itself cannot be trusted (a Pareto k above
0.7), and the fit refuses, naming what works: the fit without frailty
(``WeibullPH.fit_bayes``), or, if frailty is known to be there, a
prior that keeps ``theta`` away from 0
(``sp.prior.between(0.2, 1.0)``). ``waic`` and ``loo`` leave out a
group at a time, since the units of a group are not separate
observations.

An activation energy from the literature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A temperature-accelerated test at three temperatures seldom pins down
the activation energy on its own, and it is the number the extrapolation
to the use temperature hangs on. The failure mechanism's activation
energy is often known roughly from the literature, say about 0.7 eV,
fairly surely between 0.6 and 0.8.

**Check the unit before writing the prior.** SurPyval's ``Arrhenius``
life model is :math:`L(T) = b\,e^{a / T}` with ``T`` in kelvin, so its
parameter ``a`` is the activation energy *divided by Boltzmann's
constant*, in kelvin: 0.7 eV is ``a`` = 8,123 K, not 0.7. The prior is
written on ``a``, so the belief in eV is divided by the constant:

.. code-block:: python

    import numpy as np
    import surpyval as sp
    from surpyval.life_models import Arrhenius

    K_B = 8.617333262e-5                     # Boltzmann's constant, eV / K

    # 36 units, 12 at each of 85, 105 and 125 C; the test stops at 6,000 h
    T = np.repeat(np.array([85.0, 105.0, 125.0]) + 273.15, 12)
    scale = 2e-6 * np.exp((0.7 / K_B) / T)
    x = sp.Weibull.random(36, 1.0, 2.5, random_state=3) * scale
    c = (x > 6000.0).astype(int)
    x = np.minimum(x, 6000.0)

    fitter = sp.AcceleratedLife(sp.Weibull, Arrhenius)
    model = fitter.fit_bayes(
        x, T[:, None], c,
        priors={"a": sp.prior.around(0.7 / K_B,
                                     between=(0.6 / K_B, 0.8 / K_B))},
        importance=True,
    )
    model.param_cri("a") * K_B           # the activation energy, in eV
    use = [[55.0 + 273.15]]
    model.quantile_cri(0.1, use)         # the B10 life at 55 C

With the data alone (no prior on ``a``) the activation energy's 95%
credible interval is 0.53 to 0.92 eV; with the prior it is 0.60 to 0.80
eV, and the B10 life at 55 C, an extrapolation 30 C below the lowest
test temperature, narrows from 17,000-125,600 hours to 23,300-79,200.
A prior mistakenly written in eV (``sp.prior.between(0.6, 0.8)`` on
``a``) is caught: the fit warns that the data disagree with it, since
their own estimate of ``a`` is in the thousands.

Beliefs about a life, earlier fits, and checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A belief is often about a life at some condition rather than about a
parameter: "the B10 at the use stress is between 20,000 and 40,000
hours". ``sp.prior.on_function`` states it on any function of the
regression model, and ``sp.prior.on_quantities`` carries it to the
parameters; ``instead_of`` names the parameter whose prior the
statement stands in place of (here the scale), and the others keep
theirs:

.. code-block:: python

    belief = sp.prior.on_quantities(
        fitter,
        sp.prior.on_function(lambda m: m.qf(0.1, use),
                             sp.prior.between(20_000, 40_000),
                             name="B10 at 55 C"),
        instead_of="b",
    )
    model = fitter.fit_bayes(x, T[:, None], c, priors=belief)

An earlier regression is a prior in two ways.
``sp.prior.from_model(earlier)`` takes its estimates and their
covariance as a joint normal (``weight=`` counts the old evidence for
less; an earlier *Bayesian* regression is taken exactly, its priors and
its data). ``sp.prior.from_fit(earlier, weight=)`` takes its data
themselves as a power prior: at ``weight=1`` it is the fit of the old
and new rows together (to 2e-5 in the tests).

``model.loo()`` and ``model.waic()`` estimate how well the regression
predicts a row it has not seen (a row is the unit), and
``sp.bayes.compare`` ranks regressions fitted to the same rows by them:
a model with a covariate against the same model without it, say. In the
tests the leave-one-out values match leaving each row out exactly (an
exponential model in two groups, where that has a closed form) within
0.02 a row.

``model.diagnose()`` gathers the checks in one report: the Laplace
approximation's, any disagreement between the data and the priors, and
posterior predictive checks on the number of failures, the total time
on test and the shortest time, each simulated for the same units at the
same covariates and censored as the data were.

Reliability growth and repairable systems: Crow-AMSAA and the HPP
-----------------------------------------------------------------

A reliability growth test has few failures, and the question asked of it
is rarely "what is ``beta``?". It is "what is the MTBF now, what will it
be after another 400 hours, how many failures should we plan for, and
have we met the requirement?". Each has a plain Bayesian answer.

In words: the failures say how the failure intensity is changing (for
the Crow-AMSAA power law, a shape ``beta`` below 1 is growth). A prior
says what was believed before the test: about the growth rate, about the
MTBF the system should have reached, or the previous test phase's
result. The posterior combines them, and every answer above is read from
it.

.. code-block:: python

    import surpyval as sp
    from surpyval.recurrent import CrowAMSAA

    # one prototype, tested to 400 hours: 11 failures
    x = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
    c = [0] * 11 + [1]

    model = CrowAMSAA.fit_bayes(
        x, c=c,
        priors={"beta": sp.prior.around(0.7, between=(0.4, 1.2))},
    )
    model.mtbf_cri()                    # the MTBF now: 25 to 113 hours
    model.mtbf_cri(800.0)               # projected to 800 hours: 24 to 154
    model.count(duration=100.0)         # failures in the next 100 hours
    model.mtbf_probability(30.0)        # P(MTBF now >= 30 hours) = 0.92

The posterior median of the MTBF now is 51 hours (the maximum-likelihood
estimate is 41), with a 95% credible interval of 25 to 113; with no
prior at all it is 22 to 125. The next 100 hours are expected to bring
2.0 failures, and with 90% probability between 0 and 5:
``model.count`` is the *predictive* distribution, a Poisson count whose
mean is itself uncertain, so it is wider than a Poisson at the fitted
values. The probability that the MTBF now is at least 30 hours is 0.92.

``count`` takes several periods at once: ``model.count(duration=[50, 100,
200])`` gives the next 50, the next 100 and the next 200 hours, each its own
period and not a running total. ``start`` and ``end`` take arrays too. The
result's ``mean`` then has one value a period, and ``pmf``, ``cdf``,
``quantile`` and ``interval`` one row a period.

The posterior of a Crow-AMSAA fit has two parameters, so it is computed
on the grid: exact, with a stated integration error, and no
approximation to check. (The grid is laid on the expected number of
failures by the end of the test and the shape, not on ``alpha`` and
``beta`` directly, whose posterior is a curved ridge with few failures.)

**A belief about the MTBF, not a parameter.** ``alpha`` means little to
most people; the MTBF at the end of the test means a lot. State the
belief there, in place of a prior on ``alpha``:

.. code-block:: python

    belief = sp.prior.on_quantities(
        CrowAMSAA,
        mtbf_at={400.0: sp.prior.between(40, 80)},
        instead_of="alpha",
    )
    model = CrowAMSAA.fit_bayes(
        x, c=c,
        priors=[belief,
                {"beta": sp.prior.around(0.7, between=(0.4, 1.2))}],
    )

``intensity_at`` and ``cif_at`` (the expected number of failures by a
time) are stated the same way, and ``sp.prior.on_function`` takes any
other function of the model.

**The previous test phase as the prior.** With the earlier phase's
fitted model ``phase1`` at hand:

.. code-block:: python

    model = CrowAMSAA.fit_bayes(
        x2, c=c2, priors=sp.prior.from_fit(phase1, weight=0.5))

``from_fit`` uses the earlier phase's data themselves, their likelihood
raised to ``weight``: 1 says the design did not change between the
phases (the fit is then that of both phases' systems together), and a
lower weight discounts the old evidence because fixes were made. The
weight is a judgement; try two and compare.
``sp.prior.from_model(phase1)`` uses the earlier estimates and their
covariance instead, and takes an earlier Bayesian fit exactly.

**A constant rate, and no failures.** ``HPP.fit_bayes`` with a Gamma
prior on the rate is the gamma-Poisson pair, in closed form: a prior
``Gamma(a, b)`` (worth ``a`` failures in ``b`` hours) and ``r`` failures
in ``T`` hours give ``Gamma(a + r, b + T)``. It answers the question a
maximum-likelihood fit cannot: after 100 hours with **no** failures,

.. code-block:: python

    from surpyval.recurrent import HPP

    model = HPP.fit_bayes(
        [100.0], c=[1],
        priors={"lambda": sp.Gamma.from_params([2.0, 100.0])})
    model.mtbf_probability(50.0)        # 0.908

the rate is ``Gamma(2, 200)``, and the probability that the MTBF is at
least 50 hours is 0.908.

``model.loo()`` and ``model.waic()`` take **one system as the unit**
(its whole history is one observation of the process), so
``sp.bayes.compare`` between a Crow-AMSAA and an HPP fit asks which
predicts a new system better; with one system there is nothing to leave
out. ``model.diagnose()`` runs posterior predictive checks on the number
of events, the share of them in the later half of each system's
observation (which a wrong trend gets wrong) and the most events on one
system (which a fleet of unlike systems gets wrong).

Checked against: the closed form for the shape (with no priors and a
common end ``T``, ``beta`` is Gamma(N - 1, rate ``sum log(T / t)``), to
0.2%), the maximum-likelihood estimate (the posterior's peak with no
priors), PyMC (two frozen references: every posterior point within 2.3
of the sampler's own Monte Carlo standard errors), and simulation-based
calibration (300 repetitions each: the 90% intervals held the truth in
0.93 and 0.91 of them for ``alpha`` and ``beta``, 0.86 and 0.89 for the
HPP's rate, all inside three standard errors of 0.90; 0.90 and 0.91 for
a proportional intensity's rate and coefficient on the grid, and 0.87 to
0.92 for one of four parameters by the Laplace approximation).

Other intensities, covariates and failure causes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every NHPP intensity but the spline (``SplineNHPP``) has ``fit_bayes``,
with the same priors and results: ``Duane``, ``CoxLewis`` and the software
reliability growth models. Each has two or three parameters, so each posterior is computed
on the grid. A model with a finite number of faults (``GoelOkumoto`` and
the like) fitted to data that show no levelling off has no posterior
without priors, and says so: give its parameters priors.

**Covariates.** ``ProportionalIntensityHPP.fit_bayes(x, Z, i, c)`` and
``ProportionalIntensityNHPP.fit_bayes(x, Z, i, c, baseline=CrowAMSAA)``
put priors on the baseline's parameters and on the covariates'
coefficients. A coefficient with no prior gets the regressions' default,
``Normal(0, 2.5 / sd)`` with ``sd`` its covariate's standard deviation
over the systems, stated in ``default_priors`` and the summary. Results
are given for a covariate set (one kind of system):

.. code-block:: python

    from surpyval.recurrent import CrowAMSAA, ProportionalIntensityNHPP

    model = ProportionalIntensityNHPP.fit_bayes(
        x, Z, i, c, baseline=CrowAMSAA)
    harsh = [1.0]
    model.mtbf_cri(harsh)                     # the MTBF now, harsh duty
    model.count(harsh, duration=100.0)        # failures in the next 100
    model.mtbf_probability(40.0, harsh)       # P(MTBF >= 40)

With up to three free parameters (a baseline with one covariate) the
posterior is on the grid; beyond, it is the Laplace approximation, with
its checks in ``diagnostics`` and ``importance=True`` to correct it. In
the tests the Laplace intervals are within 3% to 6% of the exact (grid)
interval's width on twelve systems, and within 0.2% once reweighted.

**Failure causes.** ``CauseSpecificNHPP.fit_bayes(x, i, c, e=causes)``
fits one process a cause. The causes' likelihoods are separate, so each
cause has its own posterior (``model.models[cause]``, the process's own
Bayesian fit of that cause's events). Priors are one set for every
cause or a set a cause (``priors={"seal": {"beta": ...}}``). Each result
takes the cause, or ``event=None`` for all causes together, whose
intervals combine the causes' posteriors by 4,000 joint draws with a
fixed seed:

.. code-block:: python

    from surpyval.recurrent import CauseSpecificNHPP

    model = CauseSpecificNHPP.fit_bayes(x, i, c, e=causes)
    model.cri(400.0, "seal", on="mtbf")       # counting seal failures
    model.cri(400.0, on="mtbf")               # counting every failure
    model.mtbf_probability(30.0)              # the system requirement

Repairable systems: how good is a repair?
-----------------------------------------

When a repairable system is fixed after each failure, the question is
often how good the repair is: as good as new (a renewal), as bad as old
(only the failed part is made good, so the system carries on ageing),
or somewhere between. The imperfect-repair models put a number on it:
Kijima's ``q`` (``GeneralizedRenewal``: 0 as good as new, 1 as bad as
old), and the repair efficiency ``rho`` of the arithmetic reduction of
age (``ARA``: 1 as good as new, 0 as bad as old) or of intensity
(``ARI``: 0 as bad as old, 1 the largest reduction).

Only the order and spacing of each system's failures say anything about
the repair, so with a few failures a system it is poorly determined, and
the data are often consistent with one end of its range. The
maximum-likelihood estimate then sits on that end, with no standard
error. The Bayesian fit answers the question a maintainer asks: how much
belief lies near each end?

.. code-block:: python

    import surpyval as sp
    from surpyval.recurrent import ARA

    # three pumps, observed to 60 weeks, 13 failures
    x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 5, 18, 30, 50, 60]
    i = [1] * 6 + [2] * 5 + [3] * 5
    c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    # the life from bench tests of new pumps (a non-repairable fit)
    life = sp.Weibull.fit([12.0, 9.5, 15.2, 7.8, 11.4, 18.9, 10.3, 13.7])

    model = ARA.fit_bayes(x, i, c=c, m=2,
                          priors=sp.prior.from_model(life))
    model.repair_mass(within=0.05)    # 0.71 near perfect repair
    model.param_cri("rho")            # 0.86 to 0.999
    model.next_failure_sf(10.0)       # each pump: no failure in 10 weeks
    model.count(20.0)                 # failures in the next 20 weeks
    model.count([5.0, 10.0, 20.0])    # in the next 5, 10 and 20 weeks
    model.mcf([20.0, 60.0])           # expected failures of a new pump

The repair efficiency's maximum-likelihood estimate is 1, on the end of
its range; the posterior's median is 0.97, its 95% credible interval
0.86 to 0.999, and the probability that it is within 0.05 of perfect
repair is 0.71 (within 0.1, 0.92); of minimal repair, 2e-5. The prior on
the repair efficiency was left out, so it is uniform on (0, 1) (stated
in ``default_priors``; a Kijima ``q``'s default is uniform from 0 to 2,
from as good as new to twice as bad as old). ``next_failure_sf`` gives,
for each pump from its own history, the chance of no failure in the next
10 weeks (0.32, 0.03 and 0.10: the second has run 16 weeks since its last
failure), with the uncertainty in the parameters averaged in;
``next_failure_cri`` its credible interval and ``next_failure_qf`` its
quantiles. ``count`` is the predictive distribution of the number of
failures over the three pumps in the next 20 weeks (mean 5.6, 90%
between 4 and 8), from 10,000 simulated futures with a fixed seed, each
under a posterior draw of its own; its ``mean_se`` is the Monte Carlo error of
the mean. (``draws=400`` simulates 25 futures under each of 400 draws, which is
quicker. They share the draw's parameters, so they are not independent, and
the error is larger.)

``mcf`` is the expected number of failures of a new pump, averaged over the
posterior. It is calculated, not simulated: at a few hundred parameter sets
(:doc:`Recurrent Event Analysis` says how), a smooth surface is put through
those, and the surface is averaged over the whole posterior. Parameter sets the
surface has not seen check it, until the average is within about 0.1%.

Where the posterior gives any weight to repairs under which infinitely many
failures fit in a finite time (a Kijima II ``q`` above 1 with a wear-out life),
the expected number is infinite, and ``mcf`` gives ``inf`` with a warning.
``count`` is still the thing to use: its probabilities and limits are finite,
``infinite`` is the chance of infinitely many failures, and ``finite_mean`` the
mean without them. A prior that rules such repairs out
(``priors={"q": sp.prior.uniform(0, 1)}``) makes the expected number finite.

**Why the life's prior matters.** With an Exponential life (a Weibull
``beta`` of 1) the age a repair leaves makes no difference, so every
repair efficiency fits equally well. With no prior on the life the
posterior spreads towards ``beta = 1``, where the repair is not
determined: on these data, the repair efficiency's interval is then
0.04 to 0.997, and the fit warns that the data say little about the
repair (it does wherever the repair parameter's posterior 95% interval
is at least 75% as wide as its prior's). A prior on the life from
comparable lives
(``prior.from_model(life_fit)``, or ``weight=`` to count it for less)
keeps the life where the evidence puts it, and the data then speak about
the repair. The prior on the repair efficiency itself is a judgement:
``sp.Beta.from_params([a, b])`` or ``sp.prior.uniform(low, high)``.

**How the grid holds mass against an end.** The posterior of the repair
parameter and a two-parameter life is exact, computed on a grid, not by
the Laplace approximation (a normal cannot be piled against an end of a
range). The grid is laid out slice by slice along the repair parameter,
on its unconstrained scale (the logit of ``rho``, the log of ``q``),
where the end of the range is at infinity and mass near it is a long
tail. Walking out from the peak in growing steps, the grid follows the
tail until the density is ``1e-8`` of the peak's (for the example, 21
standard deviations of the peak's curvature towards ``rho = 1``, to
within ``2e-11`` of it), or to a uniform prior's end, where the density
stops and the grid ends exactly (only the prior's end: where the
likelihood itself is zero depends on the life's parameters, as for an
ARI intensity that a large reduction turns negative, the walk looks for
the life's support again in each slice). Across each slice, the life's
parameters are laid on their conditional peak and spread, which change
along the repair parameter. A second grid offset by half a cell checks
the first, and both are refined until they agree, both in each
parameter's quantiles and in the mass near each end of the repair
parameter's range. The mass within a
distance of an end is then the posterior probability of an interval the
grid holds: on the example, refining the grid from 121 to 241 slices
(and from 37 to 61 points across each) moves the mass within 0.05 of
perfect repair from 0.70735 to 0.70736. With more parameters (a three-parameter life)
the fit is the Laplace approximation, with its checks; fix one
(``prior.fixed``) to keep the grid.

**Do the times between failures grow or shrink?** That is the question the G1
renewal process asks (``GeneralizedOneRenewal``): each time between failures is
``1 + q`` times the one before, so ``q = 0`` is a renewal process, a ``q`` below
0 a system that gets worse at every repair, and one above 0 a system that gets
better. On the same pumps:

.. code-block:: python

    from surpyval.recurrent import GeneralizedOneRenewal

    model = GeneralizedOneRenewal.fit_bayes(x, i, c=c)
    model.param_cri("q")              # 0.30 to 0.81
    print(model.summary())            # that q < 0: 0.00017

Each time between failures is 1.3 to 1.8 times the one before (95%), and the
probability that they shrink is 0.0002. Neither end of the range of ``q`` is a
kind of repair, so ``repair_mass`` gives only the probability that ``q`` is near
0, and the summary adds that it is below. Given no prior, ``q`` is uniform from
-0.5 to 1 (each time half the one before, to each twice it), and the fit warns
where the posterior lies against either end.

With a ``q`` below 0, infinitely many failures fit in a finite time. So the
expected number is infinite, and ``mcf`` gives ``inf``, for almost every fit
whose prior allows it, this one included. ``count`` says how much that matters
(here not at all: ``infinite`` is 0, and ``finite_mean`` is 4.25 failures of a
new pump in 60 weeks), and a prior of ``sp.prior.uniform(0, 1)`` gives a finite
``mcf`` (4.26).

``model.loo()`` and ``model.waic()`` take one system as the unit, and
``model.diagnose()`` checks the number of failures, the most on one
system and the shortest gap between failures against replicates.

Checked against: an independent brute-force integration (a midpoint
rule on 10 million points) of the evidence (to 2e-5 in its log) and of
the repair efficiency's distribution function (to 2e-3, and the mass
within 0.05 of each end to 1e-3); the maximum-likelihood fit (with flat
priors the posterior's peak); the identity of Kijima I with ARA of
memory 1 (``rho = 1 - q``: the two posteriors agree to the grid's
accuracy); PyMC (a frozen reference, NUTS with the likelihood written
from the model's definition: every posterior point within 0.7% of the
95% interval's width, and the mass within 0.05 of perfect repair 0.270
against the sampler's 0.269); and simulation-based calibration with truths piled against
perfect repair (in a reduced run of 40 repetitions a scenario, the
repair parameter's 90% intervals held the truth in 0.95 and 0.90 of them
with truths piled against perfect repair for Kijima I and ARA, 0.875 for
Kijima II and 0.95 for ARI, every parameter inside the rule; the full
study, 300 a scenario, runs with the calibration studies). G1 is checked
against a brute-force integration of its own, and by the same calibration:
in the full study its 90% intervals held the truth in 0.90 (``q``), 0.91
(``alpha``) and 0.91 (``beta``) of 300 repetitions.

Degradation paths: a small fleet
--------------------------------

Five units are read every 100 hours to 1,000, and each one's wear follows a
line of its own; a unit fails when its line reaches 450. How much do the
lines vary from unit to unit? Five of them say only roughly, and every
prediction rests on it. ``DegradationAnalysis.fit(...).predict_rul`` takes
its estimate of that as known. ``DegradationAnalysis.fit_bayes`` averages
over all that the readings and the priors allow:

.. code-block:: python

    import numpy as np
    from surpyval.degradation import DegradationAnalysis

    rng = np.random.default_rng(1)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 5)
    i = np.repeat(np.arange(5), 10)
    a = np.repeat(rng.normal(10.0, 3.0, 5), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 5), 10)
    y = a + b * x + rng.normal(0, 3.0, x.size)

    model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
    model.param_cri("sd_b")      # how the rates vary: 0.015 to 0.12
    model.ff(1200)               # a new unit fails by 1,200 h: 0.091
    model.quantile_cri(0.1)      # the fleet's B10: 928 to 1,368 h

    # a unit that was not in the fleet, read twice
    unit = model.predict_rul([100, 200], [42, 71])
    unit.rul_interval            # 1,089 to 1,477 h left (95%)

The fitted model's interval for the same unit is 1,106 to 1,404 hours: a
quarter shorter, for want of what five units do not tell. The difference
grows as the fleet shrinks. In 600 simulated fleets of five units, the fitted
model's 95% interval held the failure time of a unit read three times in 78%
of them, and this one's in 94%; with twenty units they held it in 94% and 95%.

The parameters are the fleet's mean line, ``a`` and ``b``; how the units
vary about it, ``sd_a``, ``sd_b`` and ``corr_a_b``; and how the readings
scatter about a unit's line, ``sd_noise``. ``sf``, ``ff`` and ``qf`` are for
one new unit, all uncertainty included; ``cri`` and ``quantile_cri`` are for
the fleet, the share of its units that has failed. There is no mean life: a
rate drawn from a normal can be 0 or negative, and such a unit never fails.

**A unit's own readings count for the fleet too.** A unit that is not in the
fleet is one more unit, and with five that matters, so ``predict_rul`` lets
its readings move what is known of the fleet, as if it had been in the fit.
Two units asked for one after the other each see the fleet and their own
readings, never each other's; to have them share, fit with both. A unit of
the fleet is asked for by its label, ``predict_rul(unit=2)``, and is not
counted twice. Where a unit's readings contradict the fleet's, the
posterior is computed again with the unit in it, which takes as long as the
fit did: a second or so for a few units, and a few seconds for hundreds read
at times of their own.

**The priors.** A parameter left out has a flat prior: ``a``, ``b``, the
correlation and ``log sd_noise`` as elsewhere, and ``sd_a`` and ``sd_b`` on
themselves, not on their logs. A spread's readings never rule out 0 (units
that are all alike), and a prior flat on its log would put infinite mass
there. With these it takes three units with readings at two times or more,
and a reading to spare; with fewer the fit is refused, and says which
parameter needs a prior. With three to five units the intervals are wide.
Nothing is wrong: that is what so few units say. What helps is an earlier
fleet, here at half its weight, for three new units read to 500 hours:

.. code-block:: python

    import surpyval as sp

    earlier = sp.prior.from_model(model, weight=0.5)
    new = DegradationAnalysis.fit_bayes(
        x_new, y_new, i_new, threshold=450, priors=earlier)
    new.quantile_cri(0.1)        # B10: 573 to 1,259 h; alone 38 to 1,304

The earlier fleet's readings themselves are the prior, not a summary of
them. Priors on ``a`` and ``b`` are normal (``prior.around``,
``prior.between``), as the fleet's mean is integrated out in closed form;
the others may be anything.

**The paths.** ``linear``, ``logarithmic`` and ``lloyd-lipow``: linear in
two parameters, so that a unit's likelihood and the time it crosses the
threshold are both exact. The others are refused by name, and so are paths
that depend on stress (``Z=``, ``links=``, ``acceleration=``).

The posterior is exact to a stated error, in a few seconds. The four
parameters that are not integrated out are summed on two lattices half a
cell apart, refined until they agree; as a function of ``sd_a`` and
``sd_b`` the posterior runs smoothly through 0, so a spread of 0 is a value
like any other there, where a normal approximation would fail.

Degradation processes: Wiener and gamma
---------------------------------------

Five units are read every 10 hours to 100 hours, and the wear rises by
about 0.5 an hour with noise; a unit fails when its wear reaches 100.
``WienerProcess.fit_bayes`` (or ``GammaProcess.fit_bayes``, for wear that
never goes down) takes the readings as ``fit`` does and puts priors on
the drift ``mu`` and the diffusion ``sigma`` (and on any stress
coefficients). With two or three free parameters the posterior is on
the grid, exact to its stated error.

.. code-block:: python

    from surpyval.degradation import WienerProcess

    model = WienerProcess.fit_bayes(t, y, i, threshold=100)
    model.param_cri("mu")            # 0.409 to 0.569 an hour
    model.quantile_cri(0.1)          # B10 life: 148.4 to 202.0 hours
    model.quantile_cri(0.1, point=True)  # its best guess, 172.4 hours
    model.qf(0.1)                    # a new unit's B10: 167.8 hours
    model.mean_cri()                 # mean life: 175.9 to 244.7 hours

The life is the time a unit's wear first reaches the threshold (its
*first passage*). As for the distributions, ``sf``, ``ff`` and ``qf``
are for a new unit with all the uncertainty included (so its B10 is
earlier than the B10 at the best-guess parameters), and ``cri`` and
``quantile_cri`` are the population's credible intervals. ``mean`` is
the posterior median of the mean life, since a slow process that is
still credible can make the posterior mean very large.

**Remaining life.** A unit at a wear of 60 has 40 to go, and the
increments are independent, so its remaining life is a fresh passage
over 40:

.. code-block:: python

    rul = model.predict_rul(60.0)
    rul.median        # 80.2 hours: an even chance either side
    rul.interval      # 52.7 to 125.2: where this unit's life lies (95%)
    rul.median_cri    # 69.0 to 95.4: the population's median, credible
    rul.cri([50.0, 100.0])   # bands on the chance of lasting that long

The interval is for this one unit; the credible interval of the median
is the uncertainty in the parameters alone, and narrows with more
readings, while the unit's own spread does not.

**A drift from an earlier fleet.** Two new units with only their own
readings put the B10 between 150 and 245 hours. The earlier fleet's
drift, counted at half weight, narrows it to 155 to 216:

.. code-block:: python

    import surpyval as sp

    old = WienerProcess.fit(t, y, i, threshold=100)
    drift = sp.prior.from_model(old, param="mu", weight=0.5)
    model = WienerProcess.fit_bayes(
        t_new, y_new, i_new, threshold=100, priors={"mu": drift})

``sp.prior.from_fit(earlier_bayesian_fit, weight=...)`` takes the
earlier fleet's readings themselves (their likelihood raised to the
weight); at weight 1 it is the same as fitting both fleets' readings
together.

**A belief about the life.** "The B10 is about 170 hours, between 140
and 200" stands in place of a prior on the drift:

.. code-block:: python

    belief = sp.prior.on_quantities(
        WienerProcess,
        B10=sp.prior.around(170, between=(140, 200)),
        instead_of=["mu"],
    )
    model = WienerProcess.fit_bayes(
        t_new, y_new, i_new, threshold=100, priors=[belief])

``on_quantities`` takes the first-passage life's B-lives, ``R_at`` and
``mean`` for either process, at the reference stress, from the fit's
``y0``.

The starting level ``y0`` is the maximum-likelihood fit's (given, or
estimated from the readings) and held: it is not in the likelihood of
the increments.

**Readings off a coarse gauge.** A gauge that reads wear to the nearest
2, when an interval adds only about 1 of spread, turns every increment
into a whole number of steps, some of them zero. Taken as exact, those
readings look more scattered than the wear is, and the posterior puts
the shape rate ``alpha`` too low. Give the step as ``gauge`` (with
``rounding``, ``exact_start`` and ``gauge_method`` as for ``fit``) and
the posterior is built on the likelihood ``GammaProcess.fit(...,
gauge=)`` maximises: the probability that each unit's true path passes
through the bins of its readings. For five units whose wear is a gamma
process with ``alpha`` 2 and ``beta`` 4, read every 10 hours to 100 (the
``GammaProcess.fit_bayes`` example):

.. code-block:: python

    y_read = np.round(y / 2.0) * 2.0
    model = GammaProcess.fit_bayes(t, y_read, i, 100, gauge=2.0)
    model.param_cri("alpha")    # 1.12 to 3.65: holds the true 2
    GammaProcess.fit_bayes(t, y_read, i, 100).param_cri("alpha")
    # 0.68 to 1.50 with the readings taken as exact

With no priors the posterior's peak is that fit's estimate; as the
step shrinks the posterior becomes the one of exact readings; and in
200 simulated fleets read off such a gauge the gauge fit's intervals
hold the truth at their level while the fit that ignores the gauge
falls well short (``test_sbc_process_bayes_gauge.py``). The exact
method carries each unit's path through 16 cells of each bin, so it
costs about ten times the ``"independent"`` approximation: a few
seconds to a minute on the grid with two parameters, minutes with a
stress coefficient.

**A stress profile.** A fit with stress takes one stress row ``Z``, or
a stress profile (a ``StepSchedule``), in ``sf``, ``ff``, ``qf``,
``cri``, ``quantile_cri`` and ``predict_rul``. Under a profile a unit
ages at the rate of the stress in force, so its clock is piecewise
linear in time; each posterior point runs its own clock at its own
stress coefficients, and the results are those of the fitted model at
every point at once:

.. code-block:: python

    from surpyval import StepSchedule

    profile = StepSchedule.from_changepoints([0, 60, 120], [1.0, 2.0, 1.5])
    model.sf([90.0, 150.0], profile)    # a new unit, all uncertainty in
    model.cri([90.0, 150.0], profile)   # the population's band
    model.predict_rul(60.0, Z=profile)  # time zero of the profile is now

For ``predict_rul`` the profile starts now. ``model.mean(profile)`` and
``model.mean_cri(profile)`` give the mean life under the profile and its
credible interval, at every posterior point at once. In words: through
each step of the profile the unit's clock runs at that step's pace, so
the time it spends alive in the step is the time its clock spends
alive over the step's stretch of clock, divided by the pace. For the
Wiener process that stretch has a closed form (the Inverse Gaussian's
partial mean); for the gamma process it is one integral, taken on a
fixed rule. With :math:`I(u) = \int_0^u S_0(\tau)\,d\tau` the
reference-clock survival's integral and :math:`AF_k` the pace of step
:math:`k`, which takes the clock from :math:`\tau_k` to
:math:`\tau_{k+1}`,

.. math::

    E[T] = \sum_k \frac{I(\tau_{k+1}) - I(\tau_k)}{AF_k},

the last step running on for ever (a cyclic profile is laid out until
what is left is below 1e-12 of the whole). A step at a stress so low
that the clock all but stops (storage, or an idle spell) is integrated
in calendar time instead, since its stretch of clock is too short for
the difference of :math:`I`: its calendar length then counts in full.
It agrees with the fitted model's mean under the profile, point by
point, to about 1e-9, and with a direct integration of the calendar
survival through an idle step to 1e-9.

With no priors the Wiener posterior is the textbook one: flat on ``mu``
and on ``log sigma`` is :math:`p(\mu, \sigma^2) \propto 1/\sigma^2`, so
:math:`\sigma^2` is :math:`S / \chi^2_{n-1}` and :math:`\mu` a Student
:math:`t_{n-1}` about :math:`\hat\mu = \sum \Delta y / \sum \Delta t`
with scale :math:`\sqrt{S / ((n-1) \sum \Delta t)}`, where
:math:`S = \sum (\Delta y - \hat\mu \Delta t)^2 / \Delta t` over the
:math:`n` increments. The tests hold the grid to it to 0.2% of the 95%
intervals' widths.

Competing risks and multi-state models
--------------------------------------

A part that can fail in two ways, wear and cracking, has a life
distribution for each, and the first to happen ends its life. The
likelihood of such data splits into one factor a cause: a part that
cracked contributes the crack's density and the chance it had not yet
worn out, and a part still running contributes the chance it has done
neither. So with priors stated a cause at a time, what is learned about
one cause does not depend on what is believed about the other, and each
cause's posterior is simply the ordinary Bayesian fit of its
distribution, with the other cause's failures treated as parts still
running when they were removed. ``ParametricCompetingRisks.fit_bayes``
does exactly that, and combines the fits:

.. code-block:: python

    import surpyval as sp
    from surpyval.univariate.competing_risks import ParametricCompetingRisks

    x = [12, 25, 31, 40, 44, 52, 60, 71, 80, 80]
    e = ["wear", "crack", "wear", "wear", "crack", "wear", "crack",
         "wear", None, None]
    # three cracks: a constant crack rate; wear-out with a shape of about 3
    model = ParametricCompetingRisks.fit_bayes(
        x, e, dist={"wear": sp.Weibull, "crack": sp.Exponential},
        priors={"wear": {"beta": sp.prior.around(3, between=(2, 5))}})

    model.models["wear"]          # wear's own BayesianParametric fit
    model.cif(50.0, "wear")       # P(a new part has worn out by 50)
    model.cri(50.0, "wear")       # the 95% credible interval on it
    model.quantile_cri(0.1)       # the B10 life, failing from any cause
    model.probability_of_cause("crack")

Priors are one set for every cause or a set a cause, as for the
cause-specific intensities. The predictions for a new part (``sf``,
``ff``, ``cif``, ``qf``) are the posterior predictive, and exact: since
the causes' posteriors are independent, the chance a new part survives
every cause is the product of its chances of surviving each, and its
chance of wearing out by ``t`` is the integral of wear's predictive
density against the other causes' predictive survival. The credible
intervals come from 4,000 joint draws (one from each cause's posterior)
with a fixed seed, so the numbers repeat.

**Failures found at an inspection.** A part found cracked at the
40-hour inspection, having been working at 20 hours, failed somewhere
in between, and it was the crack that got it first. The chance of that
is not the crack's own chance of happening between 20 and 40 hours: wear
was at work too, and a part that wore out first in that window would
have been found worn, not cracked. So the part's contribution to the
likelihood is the chance that its first failure of any kind came in the
window *and* was the crack: at each moment in the window, the chance the
part is still whole times the crack's hazard, added up over the window,

.. math::

    \int_{x_l}^{x_r} h_{\text{crack}}(u)\, S(u)\, du,
    \qquad S(u) = S_{\text{crack}}(u)\, S_{\text{wear}}(u),

the crack's cumulative incidence over the window
(:math:`\mathrm{CIF}_{\text{crack}}(x_r) - \mathrm{CIF}_{\text{crack}}(x_l)`),
not :math:`F_{\text{crack}}(x_r) - F_{\text{crack}}(x_l)`. A part found
failed at its first inspection (``c = -1``) has the window from its
entry (or from the start). This is the likelihood ``fit`` maximises for
such rows, and because it holds both causes' parameters the posterior
no longer splits: ``fit_bayes`` then fits every cause's parameters
together, on the grid for up to three free parameters in all (two
Exponential causes, or a Weibull and an Exponential) and by the Laplace
engine beyond. ``model.joint`` says which was done, ``model.posterior``
is the joint posterior (its parameters named ``wear.beta``,
``crack.failure_rate``), and each of ``model.models`` is its cause's
marginal. Priors are still one set for every cause or a set a cause:
a parameter at a time, or a cause's joint prior
(``prior.on_quantities`` with a belief about a cause's B10 life,
``prior.from_model`` with an earlier fit of that cause,
``prior.MultivariateNormal``), which is put on that cause's parameters
(``wear.alpha`` and ``wear.beta``) and means exactly what it means in the
cause's own fit. The window's integral is taken at every
posterior point on the cause's own probability scale, by a 48-point
Gauss-Legendre rule (to about 1e-9 against adaptive quadrature in the
tests). With flat priors the posterior's peak is the maximum-likelihood
estimate, and with no windows in the data the joint fit gives the same
posterior as the fit a cause at a time.

A part found failed whose cause was not recorded (``e`` missing, ``c``
of 2, or -1 for a window from its entry) is taken too, by ``fit`` and
``fit_bayes`` alike: all it says is that the part's first failure, of
whichever kind, came in the window, so its contribution is the all-cause
survival over the window, :math:`S(x_l) - S(x_r)` (the sum of the
causes' incidences over it). It tells the fit mostly about how long
parts last; about which cause ended them it says only a little, through
the shape of the all-cause survival. This assumes that whether a cause
goes unrecorded does not depend on which cause it was (an inspection
that cannot tell wear from a crack is fine; one that records cracks and
loses the cause of worn parts is not, and would bias the split). WAIC and leave-one-out
(``model.result.waic()``, ``loo()``) take left truncation (``tl``) on
this path: each row's log-likelihood carries its own entry term.

The same holds for a **multi-state model**: units moving between
healthy, degraded and failed, say, with a distribution for the hazard of
each move. Its likelihood is a factor a transition, so
``ParametricMultiState.fit_bayes`` fits each transition's distribution
by Bayes' rule on the spells in its starting state, and the
probabilities of being in each state follow from joint draws through
the model's own equations:

.. code-block:: python

    from surpyval.multistate import ParametricMultiState

    model = ParametricMultiState.fit_bayes(x, e, state, tl=tl)
    model.occupancy(240.0, "failed")       # P(a new unit is failed)
    model.occupancy_cri(240.0, "failed")   # its 95% credible interval
    model.length_of_stay(240.0, "degraded")

A state occupation probability for a new unit is the mean over 1,000
joint draws (``model.draws``; fixed seed), so it carries a Monte Carlo
error of about its spread over the draws divided by 31; the transitions'
posteriors themselves are exact. A model of two states (working, then
failed) is the distribution's own Bayesian fit, posterior for posterior.

**With covariates.** The regression forms split the same way: each
cause's (or transition's) hazard is a regression on the covariates, its
likelihood a factor of its own, so each posterior is that regression's
own ``fit_bayes`` on the cause-specific data (the Laplace engine, as for
every regression). The results are for one set of covariates at a time:

.. code-block:: python

    from surpyval import ParametricCompetingRisksRegression
    from surpyval.multistate import ParametricMultiStateRegression

    model = ParametricCompetingRisksRegression.fit_bayes(x, Z, e)
    unit = model.at([1.0])            # a unit with Z = 1
    unit.cif(10.0, "wear")            # P(it has worn out by 10)
    unit.cri(10.0, "wear")            # the 95% credible interval
    unit.quantile_cri(0.1)            # its all-cause B10 life
    model.cif(10.0, [1.0], "wear")    # the same, in one call

    ms = ParametricMultiStateRegression.fit_bayes(
        x, Z, e, state, tl=tl, i=unit_id)
    ms.occupancy(120.0, [1], "failed")
    ms.occupancy_cri(120.0, [1], "failed")

Priors are one set for every cause (transition) or a set each, named as
the regression names its parameters (``coef_0``, or a covariate's
column; ``beta``); a coefficient given none has the regressions' default,
:math:`\mathrm{Normal}(0, 2.5 / \mathrm{sd})`. A unit's predictions at
its covariates are the posterior predictive, as without covariates; the
competing-risks intervals come from 1,024 joint draws, each draw's
regressions evaluated at the covariates, and the multi-state
probabilities from 1,000. A model of one cause, or of two states, is the
regression's own Bayesian fit.

States seen only at visits
--------------------------

Often nobody sees the moment a machine wears out: it is sound at one
inspection and worn at the next. The chance of what was seen between two
inspections then depends on every move the machine could have made in
between, seen or not, so the transitions can no longer be fitted one at a
time. ``ParametricPanelMultiState.fit_bayes`` (and
``ParametricPanelMultiStateRegression.fit_bayes``, with covariates) puts
one posterior on all the transitions' parameters together, with the same
likelihood ``fit`` maximises.

.. jupyter-execute::

    from surpyval.multistate import ParametricPanelMultiState

    # five machines, seen at a few inspections each
    visits = dict(
        x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
        s=["ok", "ok", "worn", "failed", "ok", "worn", "worn", "ok",
           "worn", "failed", "ok", "ok", "worn", "ok", "ok", "worn"],
        i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        transitions=[("ok", "worn"), ("worn", "failed")],
    )
    panel = ParametricPanelMultiState.fit_bayes(
        **visits, dist=sp.Exponential,
        priors={("ok", "worn"): {"failure_rate": sp.prior.between(0.1, 2)},
                ("worn", "failed"): {
                    "failure_rate": sp.prior.between(0.05, 1)}})
    print(panel.param_cri(("ok", "worn"), "failure_rate").round(2))
    print(round(panel.occupancy(2.0, "worn"), 2),
          panel.occupancy_cri(2.0, "worn").round(2))

**Say something about every parameter.** Inspections can leave a rate
open at both ends. If nothing seen needs a move, a rate of zero explains
the data as well as any other. If a machine can be repaired, wearing out
and being repaired many times between two inspections looks the same as
doing each once, so rates however high explain the data too. Without a
prior such a rate has no credible interval, whatever the data. So every
parameter needs a prior here, and a fit without one is refused, naming
the parameter, saying why and showing what to write. The one exception is
the rate of an ``Exponential`` transition where the data provably settle
it: some machine was seen in the state at two inspections running, the
state cannot be come back to, something seen needs the move, and every
row is a plain visit. A regression's coefficients have their usual
default, :math:`\mathrm{Normal}(0, 2.5 / \mathrm{sd})`.

A maximum-likelihood rate of 0 (a move never needed) is no obstacle: with
a prior on that rate the posterior is the prior, pulled down by the time
machines spent in the state without making the move.

Two software reliability models
-------------------------------

A single test campaign says little about how many faults a program has.
The ``JelinskiMoranda`` model's best estimate of the number often has an
upper bound of infinity, and where failures do not slow down it has no
estimate at all. But something is usually known: the size of the program,
or the faults found in the last release. Stated as a prior, it gives a
finite answer:

.. jupyter-execute::

    from surpyval.recurrent import JelinskiMoranda, LittlewoodVerrall

    days = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    print("faults left, 95% confidence:",
          JelinskiMoranda.fit(days).remaining_faults_cb())
    jm = JelinskiMoranda.fit_bayes(
        days, priors={"N": sp.prior.between(12, 40)})
    print("faults left, 95% credible:  ", jm.remaining_faults_cri())
    print("none left, probability:", jm.remaining_faults_cdf(0).round(3))
    print("20 more days with no failure:",
          jm.next_failure_sf(20.0).round(2), jm.cri(20.0).round(2))

The number of faults is a whole number, and is treated as one: the
posterior is a sum over 12, 13, 14, ... faults with the rate integrated
at each, so there is no approximation to check. ``N`` **must have a
prior**, on any data. As ``N`` grows and each fault's rate falls, the
model turns into a steady failure rate, which every data set allows, so
without a prior a million faults would be as likely as twenty. The rate
``phi`` may be left out: it is then flat on its log.

``LittlewoodVerrall`` supposes instead that each fix may help or harm,
the failure rate being drawn afresh each time from a gamma distribution
with shape ``alpha``, which **must have a prior** too, for the same
reason: as it grows the model turns into one whose rates have no scatter,
which every data set allows. The rates' relative spread from one fix to
the next is ``1 / sqrt(alpha)``, so a spread believed to be between 30%
and 100% is an ``alpha`` between 1 and 11:

.. jupyter-execute::

    gaps = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(
        40, random_state=1)
    lv = LittlewoodVerrall.fit_bayes(
        gaps, gaps=True, priors={"alpha": sp.prior.between(1, 11)})
    print(lv.param_cri("alpha").round(1))
    print(lv.next_failure_sf(10.0).round(2), lv.cri(10.0).round(2))

``beta0`` and ``beta1`` may be left out. They are then flat on their ratio
to ``alpha``, which is the typical time between failures, and not on their
own scale. The difference matters: a prior flat on ``beta0`` and
``beta1`` themselves favours a large ``alpha``, in proportion to its
square, whatever is said about ``alpha`` itself.

**When there is no interval.** The panel models with two parameters or
more, and ``LittlewoodVerrall`` with ``method="laplace"``, use the Laplace
approximation with its draws always reweighted by the exact posterior.
These posteriors can be very skewed, so the fit is checked twice, and
*refused* rather than warned about:

- a Pareto k above 0.7 is refused, as reweighting cannot be trusted;
- the posterior is then drawn a second time from a distribution with
  heavier tails (a Student t with 5 degrees of freedom, placed where the
  first draws put the posterior). If the two sets of draws put any
  parameter's 2.5%, 50% or 97.5% point further apart than 10% of its 95%
  interval's width, the fit is refused.

The draws you get, in ``model.posterior`` and behind every interval, are
the **second** set. In ``model.diagnostics``, ``second_pareto_k`` and
``ess`` are theirs; ``pareto_k`` and ``shift`` belong to the first set,
and ``draws_apart`` is the largest gap between the two, as a share of an
interval's width. ``summary()`` says which is which.

The second check is there because k alone misses cases. In 201 simulated
Littlewood-Verrall campaigns compared with the exact grid, 20 of the 189
fits with a k below 0.7 had a limit more than half a posterior standard
deviation off. The second set of draws caught 18 of those, and flagged no
fit that was within a quarter. A refusal says what to do: use the exact
grid (up to three free parameters), or say more in the priors.

Which families have a Bayesian fit
----------------------------------

Every Bayesian fit here is priors times a likelihood of a fixed, finite
set of parameters, turned into a posterior by one of three engines:
closed form where the prior is conjugate, the self-checking grid for one
to three free parameters, the Laplace approximation beyond. A family
whose likelihood is of that kind has a ``fit_bayes``; one whose baseline
is not a finite set of parameters, whose estimate solves an equation
that is not a likelihood, or whose likelihood integrates each unit's
random effects, does not, and asking it for one is refused by name with
what to use.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Family
     - ``fit_bayes``
   * - The life distributions (``Weibull``, ``LogNormal``, ...; with an
       offset, a limited failure population or zero inflation)
     - Closed form where conjugate, the grid for one to three free
       parameters, Laplace beyond.
   * - ``MixtureModel``
     - Refuses (label switching), naming
       ``surpyval.pymc.mixture_likelihood``.
   * - ``RoystonParmar`` (a spline, no covariates)
     - Laplace, always reweighted by the exact posterior; the grid on
       request for up to three coefficients.
   * - Proportional hazards, accelerated failure time and accelerated
       life regressions (``WeibullPH``, ``WeibullAFT``,
       ``AcceleratedLife``)
     - Laplace (the grid on request, up to three free parameters).
   * - Proportional odds and additive hazards regressions
       (``WeibullPO``, ``ExponentialAH``)
     - Laplace; an additive hazards fit always reweighted, and refused
       on the edge of its support.
   * - ``RoystonParmarPH``, ``RoystonParmarPO``
     - Laplace, always reweighted; refused where the posterior is cut
       off too close to its peak, naming a smaller ``df``.
   * - ``Distributional``, ``ZeroInflated``, ``PromotionTimeCure``,
       ``MixtureCure``
     - Laplace; refused above a Pareto k of 0.7, naming a prior.
   * - ``WeibullFrailty`` and every ``Frailty(dist, family=...)``
     - Laplace, always reweighted; refused where the data show little
       or no frailty, naming the fit without it.
   * - ``ParametricCompetingRisks`` and its regression
     - Each cause's own Bayesian fit, composed.
   * - ``ParametricMultiState`` and its regression
     - Each transition's own Bayesian fit, composed.
   * - ``CrowAMSAA`` and the other NHPP forms, ``HPP``, the software
       growth models
     - Closed form, the grid, or Laplace, by the shared rule.
   * - ``ProportionalIntensityNHPP``, ``ProportionalIntensityHPP``,
       ``CauseSpecificNHPP``
     - The grid or Laplace, by the shared rule.
   * - ``GeneralizedRenewal``, ``GeneralizedOneRenewal``, ``ARA``,
       ``ARI``
     - The grid or Laplace, by the shared rule.
   * - ``WienerProcess``, ``GammaProcess``
     - Closed form, the grid or Laplace.
   * - ``CoxPH``
     - A piecewise-constant baseline with gamma priors on its heights
       (Kalbfleisch's gamma process): the heights integrate out in
       closed form, the coefficients by the grid or Laplace; see "Cox
       regression" above.
   * - ``IntervalCoxPH``, ``ProportionalOdds``, ``AdditiveHazards``,
       ``AalenAdditive``, ``CoxAalen``
     - Refuse (a baseline with no parametric form), naming
       ``WeibullPH``, ``WeibullPO`` or ``WeibullAH.fit_bayes`` and the
       Royston-Parmar fits.
   * - ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Refuse (an estimating equation, not a likelihood), naming
       ``WeibullAFT.fit_bayes`` and its ``quantile_cri``.
   * - ``CoxFrailty``, ``CoxMixedEffects``
     - Refuse, naming ``WeibullFrailty.fit_bayes``.
   * - ``AndersenGill``, ``PrenticeWilliamsPeterson``,
       ``WeiLinWeissfeld``, ``RecurrentCoxFrailty``, ``GhoshLin``,
       ``CauseSpecificAndersenGill``
     - Refuse, naming ``ProportionalIntensityNHPP.fit_bayes`` and
       ``CauseSpecificNHPP.fit_bayes``.
   * - ``SplineNHPP``
     - Refuses, naming ``CrowAMSAA.fit_bayes``.
   * - ``CauseSpecificFrailty``
     - Refuses, naming ``CauseSpecificNHPP.fit_bayes``, without the frailty.
   * - ``CompetingRisksProportionalHazards``, ``FineGray``
     - Refuse, naming ``ParametricCompetingRisksRegression.fit_bayes``.
   * - ``MultiStateProportionalHazards``
     - Refuses, naming ``ParametricMultiStateRegression.fit_bayes``.
   * - ``ParametricPanelMultiState`` and its regression
     - The grid for one free parameter, Laplace beyond, always reweighted
       and checked twice; refused without the priors it needs, and where
       a check fails.
   * - ``PanelMultiState`` and its regression
     - Refuse, naming ``ParametricPanelMultiState.fit_bayes`` with
       ``Exponential`` transitions (``ExponentialPH`` in the regression),
       which is the same model.
   * - ``JelinskiMoranda``
     - Exact: a sum over the whole numbers of faults. ``N`` needs a prior.
   * - ``LittlewoodVerrall``
     - The grid (Laplace on request, checked twice). ``alpha`` needs a
       prior.
   * - The copulas and ``Vine``
     - Refuse (margins fitted first and held, a two-stage
       pseudo-likelihood), naming ``fit`` and each margin's own
       ``fit_bayes``.
   * - ``CopulaRegression``
     - Refuses (no Bayesian target is written for its joint likelihood),
       naming ``fit`` and its bounds, and each margin's own ``fit_bayes``.
   * - The joint models (``WeibullJointPH``, ``WeibullJointAFT``,
       ``JointFrailty``)
     - Refuse (random effects integrated for every unit), naming
       ``fit``.
   * - ``CompetingRisksFrailty``
     - Refuses, naming ``WeibullFrailty.fit_bayes`` on the failures of any
       cause and ``ParametricCompetingRisksRegression.fit_bayes`` without
       the frailty.
   * - ``DiscreteTimeCompetingRisks``
     - Refuses, naming ``ParametricCompetingRisksRegression.fit_bayes`` on
       the counts as times.
   * - ``DiscreteTimeMultiState``
     - Refuses, naming ``ParametricMultiStateRegression.fit_bayes`` on the
       counts as times.
   * - ``DiscreteTimeRegression``
     - Refuses, naming ``WeibullPH.fit_bayes`` on the periods as
       interval-censored times.
   * - ``DegradationAnalysis``
     - Exact, for the ``linear``, ``logarithmic`` and ``lloyd-lipow``
       paths: the fleet's mean in closed form, the rest on a lattice of its
       own. Takes three units with the default priors. The other paths, and
       paths that depend on stress, are refused.
   * - ``DestructiveDegradation`` and the path models themselves
     - Refuse, naming ``WienerProcess.fit_bayes`` and
       ``GammaProcess.fit_bayes``.
   * - The non-parametric estimators (``KaplanMeier``, ``Turnbull``,
       the mean cumulative functions, ``MultiState``,
       ``CompetingRisks``), trees and forests, the panel-count models,
       ``LandmarkCox``, ``RelativeSurvival``
     - Refuse (no likelihood of a fixed set of parameters), each naming
       a parametric fit with a ``fit_bayes``, or ``fit``.
   * - ``CauseSpecificProportionalIntensity``, ``BinomialRegression``,
       ``ExcessHazard``, ``Dabrowska``, the discrete growth models and the
       equivalence
       fits
     - Refuse (none has been written, or the estimate is a step
       function), each naming the nearest model with a ``fit_bayes``, or
       ``fit`` and its bounds.

What every Bayesian fit reports
-------------------------------

The distributions' fits, the regressions' and the other families' are the
same computation: priors on a model's parameters times the likelihood the
family's own ``fit`` uses. One rule chooses how the posterior is
computed, and every result says which was used:

1. **in closed form** where the prior and the data are conjugate (a Gamma
   prior on a constant rate, for one);
2. **on the grid** for one to three free parameters: the exact
   posterior, to a stated integration error;
3. **by the Laplace approximation** beyond three, with its two checks
   against the exact posterior (the Pareto k and the shift of the
   interval's ends) and ``importance=True`` to correct it.

There is no sampler in SurPyval. For the exact posterior of a model with
more than three free parameters, sample it with PyMC through
:mod:`surpyval.pymc`.

Beside its intervals, each result gives:

- ``summary()``: the data, each prior (those SurPyval chose are marked
  "default" and listed in ``default_priors``), the posterior beside the
  maximum-likelihood estimate, and the engine with its checks;
- a note, and a warning at the fit, where **the data disagree with a
  prior**: a parameter whose maximum-likelihood estimate (what the data
  say alone) lies outside the central 99% of the prior given for it
  (``diagnostics["prior_conflict"]``). Neither is taken as right; the
  note says to look. For the panel multi-state and Littlewood-Verrall
  models the data must also rule out the end of that range nearest the
  estimate (at 99%, by the likelihood ratio): a rate estimated at 0, or
  a coefficient that ran off, may say nothing against the prior;
- ``function_cri(fn)`` and ``probability(condition)``: the credible
  interval of any function of the fitted model, and the posterior
  probability that a requirement is met;
- ``waic()`` and ``loo()``, per *unit* of the data (a row of lives; one
  system's whole history for a recurrent-event process);
- ``ppc()``, a **posterior predictive check**. In words: simulate a few
  hundred data sets from the fitted model, each from one posterior draw
  and under the observed design (the same units, covariates and
  observation windows), and see whether a summary of the real data, such
  as the number of failures, sits among the simulated ones. If the real
  value is in the extreme 2.5% at either end, the model does not
  reproduce that feature of the data. ``diagnose()`` gathers this with
  the engine's checks and the prior conflicts in one report.

A belief about a quantity the model implies, rather than about a
parameter, is stated with ``sp.prior.on_function``: any function of the
fitted model (a B10 life at a use stress, the MTBF at the end of a test).
``sp.prior.on_quantities`` carries it to the parameters by the change of
variables; ``instead_of=`` names the parameters the statements replace
the priors of, and the others keep their own. An earlier fit of any
family is a prior through ``sp.prior.from_model`` (its estimates and
covariance, or exactly for an earlier Bayesian fit) or
``sp.prior.from_fit`` (its data, as a power prior with a ``weight``).

Priors: the helpers, and their dangers
--------------------------------------

A prior on a parameter is any SurPyval distribution
(``sp.Gamma.from_params([2, 1])``, ``sp.Beta.from_params([...])`` for a
proportion) or one of the helpers:

- ``prior.around(m, between=(a, b), mass=0.9)``: "about ``m``, almost
  surely between ``a`` and ``b``"; a LogNormal for a positive parameter, a
  logit-normal for a proportion, a Normal on the real line;
- ``prior.between(a, b)``: "somewhere between ``a`` and ``b``";
- ``prior.uniform(a, b)``: "anything from ``a`` to ``b`` equally", which is
  not "no opinion": it rules out everything else, and it is not uniform on
  any other scale. Where it cuts the posterior off, a very small predicted
  probability (about one in a million, or less) can be a few percent out,
  and with a uniform prior on a quantity (a B10 life, by
  ``prior.on_quantities``) a small one up to about 0.2%: a much
  larger ``points=`` (the default is 61 for two parameters) brings either
  nearer;
- ``prior.flat()``: no opinion, flat on the log scale for a positive
  parameter. It is the default for a parameter given no prior, and it is
  allowed only where the data determine the parameter (old data given as
  a prior with ``prior.from_data`` or ``as_prior()`` count with the new):
  with no failures, a flat prior on the scale is refused, with what to do
  instead, and so is a fit in which every parameter is flat where the
  maximum-likelihood fit has no verified maximum;
- ``prior.fixed(v)``: the value is known, as ``fixed=`` in ``fit``.

A prior that puts mass where the parameter cannot be (a Normal on a
shape, which must be positive) is refused. Where the data contradict a
prior, the fit warns, with the prior's interval and the posterior median,
and takes neither side: check both.

The formulas
------------

Bayes' rule: the posterior density of the parameters :math:`\theta` given
the data :math:`D` is

.. math::

    p(\theta \mid D) = \frac{p(\theta) \, L(\theta; D)}{\int p(\theta)
    \, L(\theta; D) \, d\theta},

where :math:`p(\theta)` is the prior and :math:`L` the likelihood: the
same one ``fit`` maximises, a product of :math:`f(x)` for each failure,
:math:`S(x)` for each unit still running, :math:`F(x)` for each left
censored unit, :math:`F(r) - F(l)` for each interval, each divided by
:math:`S(t_l) - S(t_r)` for a truncated one. The denominator is the
*evidence* (``model.log_evidence``, for Bayes factors, where every prior
is proper).

The predictive survival function averages the parameters out,

.. math::

    S_{\text{pred}}(t) = \int S(t \mid \theta) \, p(\theta \mid D) \,
    d\theta,

and is a proper distribution: :math:`F = 1 - S`, :math:`f = -S'`,
:math:`h = f / S`, and ``qf`` inverts ``ff``. The credible interval on
:math:`S(t)` is the 2.5% and 97.5% points of :math:`S(t \mid \theta)` over
the posterior.

**How it is computed.** For the textbook cases the posterior is in closed
form: an Exponential with a Gamma(:math:`a, b`) prior on its rate and
data that are exact or right censored (with any late entry) has the
Gamma(:math:`a + r, b + T`) posterior, :math:`r` the failures and
:math:`T` the total time on test, and a Lomax predictive; a Normal's mean
with its spread known, and a Bernoulli with a Beta prior, are the others.
Otherwise, for one to three free parameters, SurPyval integrates on a grid:
on the parameters' unconstrained scale (logs of positive parameters,
logits of proportions), along the posterior's own axes at its peak,
widened until the density at every edge is below :math:`10^{-8}` of the
peak, and laid twice, offset by half a cell. Half the difference between
the two grids' summaries is the integration error the summary reports; it
must be below 0.1% of the 95% interval's width (0.5% with three free
parameters), or the grid is refined, and past its budget the fit refuses
with the numbers. No random numbers are involved: the same data and
prior give the same answer on every machine. Past three free parameters,
or with ``method="laplace"``, the Laplace approximation is used instead
(next section).

**Very small and very large probabilities.** A chance of failure of one
in a million million is as much a number as one of a half, and it is
where a safety case or a rare adverse event lives. The predictive
``ff`` is therefore the posterior average of each parameter value's own
failure function, :math:`F_{\text{pred}}(t) = \sum_i w_i F(t \mid
\theta_i)`, and not :math:`1 - S_{\text{pred}}(t)`: a double next to 1
holds about sixteen digits, so the subtraction would leave eight digits
of a probability of :math:`10^{-8}` and none of one of :math:`10^{-16}`.
``sf`` is the same average of the survival functions, so it keeps its
digits far past the data (whichever of the two is larger is one minus the
other, so they always sum to 1); ``Hf`` is :math:`-\log(1 - F)` (as ``log1p``)
while less than half have failed and :math:`-\log S` after, and stays
finite where ``sf`` itself underflows. The credible intervals from
``cri`` are built the same way, and ``qf`` solves on the log of ``ff`` up
to the median and on the log of ``sf`` above it, so
``model.qf(1e-12)`` and ``model.qf(1 - 1e-12)`` are both found (a limited
failure population's quantile is infinite above the proportion that ever
fails).

**Many points: a table.** A grid of two or three free parameters has tens
of thousands of points, and each value of the predictive is a sum over
all of them, too slow for a calculation that asks for tens of thousands
of values (an optimal replacement age, an integral). Where the posterior
has more than 2,000 points, the first predictive value builds a table:
the predictive cumulative hazard :math:`H(t)` is summed exactly at a few
hundred times and read between them by a cubic in :math:`\log H` against
:math:`\log t` (against :math:`t` for a distribution on the whole line),
with the exact slope at each time, so ``sf``, ``ff``, ``Hf``, ``hf`` and
``df`` come from one curve and stay a proper distribution. The times are
placed adaptively: each stretch is checked against the full sum at two
points and split until ``sf`` and ``ff`` (relative to itself, so a small
failure probability keeps its digits) are within :math:`3 \times
10^{-7}` and ``hf`` within ten times that. A stretch that cannot be
brought within that (near the posterior points' own offsets, say), and
the far tails (where the points have a failure or survival probability
below :math:`10^{-10}`), use the full sum, so nothing is extrapolated:
``sf``, ``ff`` and ``Hf`` are within :math:`10^{-6}` of the full sum,
relative, and ``hf`` and ``df`` within :math:`10^{-5}`. Building it
takes under a second for 37,500 points; after it a value takes
microseconds. Set ``model.predictive_table = False`` for the full sum
everywhere.

**Random lives.** ``model.random(size, random_state)`` takes one uniform
number per life. With a closed-form predictive the life is its quantile
at that number. Otherwise the number picks a parameter value by where it
falls among the cumulative weights :math:`w_i`, and its place within that
value's share, rescaled to (0, 1), is the probability at which that
value's own quantile function gives the life. The draws follow the
distribution that ``sf``, ``ff`` and ``qf`` describe, and the same seed
gives the same lives.

The posterior itself is ``model.posterior``: ``draws(k, random_state)``,
``to_dataframe()``, ``density(points)`` (exact for the grid), and
``marginal(name)``; ``model.draw_models(k)`` gives ordinary models, one
per draw. :meth:`~surpyval.bayes.BayesianParametric.from_draws` builds a
Bayesian model from another sampler's draws, and
:func:`surpyval.bayes.log_likelihood_fn` gives SurPyval's likelihood, at
many parameter points at once, to any sampler.

References: Gelman et al., *Bayesian Data Analysis* (3rd ed., 2013);
Hamada, Wilson, Reese and Martz, *Bayesian Reliability* (2008); Meeker,
Escobar and Pascual, *Statistical Methods for Reliability Data* (2nd ed.,
2021), chapter 16; Ibrahim and Chen, "Power prior distributions for
regression models" (2000); Talts et al., "Validating Bayesian inference
algorithms with simulation-based calibration" (2018).

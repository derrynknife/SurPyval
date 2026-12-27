Shared Frailty Models
=====================

A frailty model adds an unobserved multiplicative random effect shared
by every observation in a group, so that units from the same group are
correlated:

.. math::

    h(x \mid Z, w) = w \, h_0(x) \, e^{\beta' Z}

with the frailty :math:`w` drawn once per group from a distribution with
mean one and variance :math:`\theta`. Setting :math:`\theta = 0`
recovers the ordinary proportional-hazards model, so the fitted
:math:`\theta` measures how much of the variation is between groups
rather than within them.

Use this when observations arrive in clusters that share something you
have not measured -- repairs on the same machine, patients at the same
hospital, components from the same batch. Treating them as independent
understates the uncertainty.

Factory::

    from surpyval import Frailty, Weibull
    model = Frailty(Weibull).fit(x, Z=Z, c=c, groups=unit_id)

Pre-built instances: ``ExponentialFrailty``, ``WeibullFrailty``,
``LogNormalFrailty``, ``GammaFrailty``.

The frailty is Gamma-distributed by default, so it integrates out of
each group's likelihood in closed form. ``Frailty(dist,
family="lognormal")`` takes a log-normal frailty instead, :math:`w =
e^{v}` with :math:`v \sim N(0, \theta)` (the parameterisation of R's
``frailtypack`` and ``coxme``: ``theta`` is then the variance of the log
frailty, and the median frailty is 1), whose group integrals are computed
by adaptive Gauss-Hermite quadrature with 30 nodes (accurate to about
:math:`10^{-10}` in each group's log-likelihood for :math:`\theta \le
1`, :math:`10^{-7}` at 2 and :math:`10^{-5}` at 5). ``frailty_variance``
(the variance of the frailty scaled to mean 1) and ``kendall_tau`` put the
two families on one scale. Rows may be exact, right-, left- or
interval-censored, with or without delayed entry (see `Delayed entry, and
left and interval censoring`_). At least two groups are needed; a row with a missing group label (``None``, ``NaN``) is dropped,
with a warning, and a missing ``group=`` at prediction gives ``nan``. The fitted model predicts the *marginal* (population) curve
by default, or the curve conditional on an observed group's posterior
frailty (``group=``) or on a given frailty (``frailty=``). Like the
parametric regression models it reports ``neg_ll()``, ``aic()``,
``bic()`` and ``aic_c()`` (``theta`` counted as a parameter), so a
frailty fit can be compared directly with the proportional-hazards fit it
reduces to at ``theta = 0``. ``fit(..., penalizer=...)`` adds a ridge, lasso or
elastic-net penalty on the coefficients (the baseline and ``theta`` are not
penalised); where its objective is smallest at ``theta = 0`` it is the
penalised proportional-hazards fit (``WeibullPH.fit(..., penalizer=...)`` for
``WeibullFrailty``). See the penalised regression section of
:doc:`/Regression Modelling with SurPyval`.

``CoxFrailty`` fits the gamma frailty with the baseline left unspecified
(a Cox baseline), by EM over the frailties with ``theta`` maximising the
profile likelihood -- the fit of R's ``coxph(... + frailty(id, dist =
"gamma"))``::

    from surpyval import CoxFrailty
    model = CoxFrailty.fit(x, Z=Z, c=c, groups=unit_id)

It predicts like the parametric models, from a step baseline as ``CoxPH``
does, and reports R's integrated likelihood (its ``loglik``) as
``log_likelihood``, which ``aic()`` and ``bic()`` penalise.

``CoxFrailty.fit(..., family="lognormal")`` fits the log-normal frailty
with a Cox baseline instead: each group's frailty is :math:`e^{v}` with
:math:`v \sim N(0, \theta)`, a random intercept on the log hazard. It is
fitted by maximum likelihood as R's ``coxme(... + (1 | id))``: for a
given :math:`\theta` the coefficients and each group's :math:`v` maximise
the penalised partial likelihood, and :math:`\theta` maximises its
Laplace approximation to the integrated partial likelihood, reported as
``log_likelihood``. ``frailties`` are :math:`e^{\hat v}`, each group's
predicted (posterior-mode) log-frailty exponentiated; ``theta``'s
standard error is from the curvature of its profile likelihood. R's
``coxph(... + frailty(id, dist = "gaussian"))`` fits the same penalised
partial likelihood but chooses :math:`\theta` by a different rule (an
approximate REML rather than maximum likelihood); at the same
:math:`\theta` (``theta=``) the two fits agree.

Delayed entry, and left and interval censoring
----------------------------------------------

``fit`` takes ``tl``, the time each row came under observation, and rows
that are left-censored (``c=-1``) or interval-censored (``c=2``, or an
``x`` of ``[left, right]`` pairs); ``fit_from_df`` takes ``tl_col``,
``xl_col`` and ``xr_col``. These belong to the parametric baselines:
``CoxFrailty`` takes exact and right-censored rows only.

**Delayed entry.** The units that reach their entry are the less frail
ones. What that says of the groups depends on how they came to be in the
data, which the data cannot show, so ``entry_selects`` states it, beside
``tl``. With :math:`H_i(t) = e^{\beta' Z_i} H_0(t)` and :math:`A = \sum_i
H_i(t_{L,i})`:

``entry_selects="groups"`` (the default)
    A group is in the data, with the units it has, because all of them had
    survived to entry (pairs of twins both alive at enrolment). Such groups
    are less frail than the population, and the likelihood is divided by
    the probability of the group's survival, the frailty's Laplace
    transform at :math:`A`:

    .. math::
        L_g = \frac{E\big[\prod_i L_i(u)\big]}{E\big[e^{-uA}\big]}

``entry_selects="units"``
    The groups are in the data whatever became of their units (every
    hospital of a region), and each row is a unit picked among those alive
    at its entry. The groups' frailties are the population's, and each row
    is divided by its own survival given the frailty, which counts the time
    at risk only, as a Cox model's risk sets do:

    .. math::
        L_g = E\Big[\prod_i \frac{L_i(u)}{e^{-u H_i(t_{L,i})}}\Big]

Without a frailty the two are the same. With one they are far apart, and a
fit under the wrong one says nothing of it: in simulations with ``theta``
0.6 and entries up to the baseline's scale (10), ``"groups"`` on units picked
among survivors gave a scale of 6 to 8 and a ``theta`` near 0.4, and
``"units"`` on groups kept for their survival a scale of 13. The model
prints which it was fitted with, and keeps it as ``model.entry_selects``.

Two kinds of row belong to neither. *Units known to have failed before
entry* must not be left out of their group: give each as a left-censored row
at the time it was due to enter, and give no row a ``tl``; the groups are
then whole. *Successive stretches of one unit's life* are not separate rows
under ``"groups"``: its survival to the second stretch is already the first
one's censoring, and would be divided out twice.

**Left and interval censoring.** An event known to lie in :math:`(l, r]` has
the probability :math:`e^{-uH(l)} - e^{-uH(r)}` given the frailty (a
left-censored row is an interval from its entry, or from 0). The product of
:math:`m` of them expands into :math:`2^m` Laplace transforms of alternating
sign, which cancel, so the mean over the frailty is computed by quadrature
over :math:`\log u` instead. Its error in a group's log-likelihood is below
:math:`10^{-11}`, relative or absolute (:math:`10^{-10}` for the log-normal
frailty), against 30 and more digits, in groups of up to 300 such rows (40
for the log-normal). A fit takes several times as long as one to exact times, and
likelihood-ratio bounds up to a minute or so.

.. code:: python

    # Units inspected at 4, 8, 12, ...: each failed between two inspections
    pairs = np.column_stack([last_seen_working, found_failed])
    model = WeibullFrailty.fit(pairs, Z=Z, groups=site, tl=joined,
                              entry_selects="units")

The bounds, the penalised fit, the predictions and
``surpyval.diagnostics.frailty.zero_variance_test`` use every row. Not
available for these rows, each a ``ValueError`` that says what to use:

- left- and interval-censored rows with ``family="positive_stable"``, whose
  density has no closed form to integrate over (delayed entry is taken);
- ``fit_bayes``, whose posterior is built on exact and right-censored rows;
- ``model.diagnose()``, whose residuals and refits are too.

Inverse Gaussian and positive stable frailties
----------------------------------------------

The frailty family is a modelling choice: it decides how strongly the
groups' event times hang together early and late in their lives. Two
more families are offered, with the parametric baselines (``Frailty(dist,
family=...)``), with the Cox baseline (``CoxFrailty.fit(...,
family=...)``) and for repairable units (``frailty=`` on ``CrowAMSAA``,
``Duane``, ``CoxLewis``, ``ProportionalIntensityNHPP`` and the other models
of :doc:`/counting/shared_frailty`).

* ``family="inverse_gaussian"``: the frailty has mean 1 and variance
  :math:`\theta`, as the gamma's, but a heavier right tail (at variance
  0.5, :math:`P(u > 5)` is 0.0017 against the gamma's 0.0005). As the
  frailest groups fail, the spread of the survivors' frailties shrinks
  under it (their squared coefficient of variation is 0.50, 0.41, 0.29,
  0.15 and 0.07 at a cumulative hazard of 0, 0.5, 2, 10 and 50), while
  under the gamma it stays at :math:`\theta`: its dependence fades late
  in life, between the positive stable frailty's (strongest early) and
  the gamma's (which lasts).
* ``family="positive_stable"``: the frailty has no finite mean (its right
  tail is heavy), and in exchange the model stays one of proportional
  hazards once the frailty is integrated out: the population curve of a
  unit from an unknown group is that of a proportional hazards model whose
  coefficients are those of the conditional model multiplied by the
  stable index :math:`a = 1 - \theta`. Here ``theta`` is not a variance:
  it is :math:`1 - a`, which is Kendall's tau between two event times of
  a group, from 0 (``theta = 0``, the frailty fixed at 1: independence)
  towards 1 (complete dependence).

How to read the coefficients. With any frailty, ``exp(coef)`` is the
hazard ratio of two units *of the same group* (given the frailty). With
the positive stable frailty the hazard ratio of two units from the
population (the frailty averaged over) is :math:`e^{a \beta}`: the
conditional effect attenuated by the stable index. ``sf`` and ``hf``
without ``group=`` or ``frailty=`` give that population curve. With the
other families the population curves are not of proportional hazards,
and no single marginal hazard ratio exists.

What is identified. Only the dependence within groups identifies
``theta``: with one unit per group a parametric frailty model's ``theta``
is confounded with the baseline's shape. Under the positive stable
frailty the frailty's scale is that of the baseline (it has no mean to
fix at 1), and the frailties a fit reports for its groups (their
posterior means given their data, which are finite) are on that scale.
:attr:`frailty_variance` is ``inf`` for it; compare families by
``kendall_tau`` (which is :math:`\theta / (\theta + 2)` for the gamma,
:math:`\theta` for the positive stable, and
:math:`\tfrac12 - 1/\theta + 2\theta^{-2} e^{2/\theta} E_1(2/\theta)`
for the inverse Gaussian) and by ``aic()``.

The formulas. Each group's contribution to the marginal likelihood is
:math:`I(D, H) = \int_0^\infty u^D e^{-uH} \, dG(u)` for a group with
:math:`D` events and summed cumulative hazard :math:`H`, which is
:math:`(-1)^D L^{(D)}(H)`, the :math:`D`-th derivative of the frailty's
Laplace transform :math:`L`. Both families have closed forms for a whole
number of events (a fractional count is refused; the positive stable's
recursion costs the square of the count, so a group with more than 1000
events is refused for it):

* inverse Gaussian, :math:`L(s) = \exp((1 - \sqrt{1 + 2\theta s}) /
  \theta)`: with :math:`q = \sqrt{1 + 2\theta H}`,
  :math:`\log I = (1 - q)/\theta - D \log q + \log \sum_{k<D}
  \frac{(D - 1 + k)!}{k!\,(D - 1 - k)!} (\theta / 2q)^k` (a Bessel
  function of half-integer order);
* positive stable, :math:`L(s) = \exp(-s^a)`: :math:`I = e^{-H^a}
  \sum_{j=1}^{D} c_{D,j} H^{ja - D}` with :math:`c_{d+1,j} = a
  c_{d,j-1} + (d - ja) c_{d,j}` from :math:`c_{0,0} = 1`.

Both are checked against direct integration over the frailty's density
(the positive stable's by Kanter's integral representation) and the
positive stable's against arbitrary-precision derivatives of
:math:`e^{-s^a}`. The Cox fit of these families is EM on the full
likelihood with the baseline's jumps as parameters (Breslow's ties;
Efron's are refused where event times are tied, since they have no full
likelihood): the E-step is each group's posterior mean frailty
:math:`I(D + 1, A) / I(D, A)`, the M-step the Cox partial likelihood with
the log-frailties as offsets, and ``theta`` maximises the profile of the
marginal likelihood, reported as ``log_likelihood`` (on the scale of the
full likelihood, not R's integrated likelihood that the gamma fit
reports; ``log_likelihood_no_frailty`` is on the same scale). The
standard errors of the coefficients and of ``theta`` are from the
observed information of that likelihood, the baseline's jumps profiled
out.

At the boundary. Where the data show no frailty the estimate of
``theta`` is 0 and the fit is the one without frailty (``WeibullPH``,
``CoxPH`` with Breslow's ties, or the plain counting process), with a
warning. ``theta`` then has no Wald standard error or interval (``nan``):
on the boundary its estimate is 0 about half the time when the truth is
0. Test ``theta = 0`` by twice the gain in log-likelihood over the fit
without frailty against a 50:50 mixture of 0 and :math:`\chi^2_1`
(halve the :math:`\chi^2_1` p-value). The test is conservative: on data
with no frailty the fit lands on ``theta = 0`` in more than half of the
data sets, and the test's size at a nominal 5% was 2.5% to 3.5% over 400
simulated no-frailty data sets in the review of these families.

Not offered for these families yet: penalised fits, ``diagnose()``, the
joint frailty model (``JointFrailty``) and, for the positive stable
frailty of repairable units, the population's mean count (``cif``,
``iif`` and ``mcf`` without ``frailty=``, which is infinite) and
intervals on each cluster's frailty; each is refused, or ``nan``, with
the reason.

Mixed-effects Cox models
------------------------

When the groups come in more than one layer -- wards within hospitals,
or batches crossed with machines -- or when the effect of a covariate
itself differs from group to group, use ``CoxMixedEffects``, the
counterpart of R's ``coxme``. In plain words: every grouping factor gives
each of its groups a random multiplier on the hazard (and, if you ask, a
random change to a covariate's effect), drawn from a normal distribution
on the log scale whose variance the fit estimates. A group with few
events is pulled towards the average (shrinkage). The fixed coefficients
compare two units of the same groups.

The model is

.. math::

    h_i(t) = h_0(t) \exp\Big(\beta' Z_i + \sum_{\text{terms } t}
    v_{ti}' b_{t, g_t(i)}\Big), \qquad b_{t, g} \sim N(0, \Sigma_t),

where ``v`` holds a 1 (a random intercept) and any random-slope
covariates, and :math:`b_{t,g}` are group ``g``'s random effects for term
``t``, independent between groups and between terms. The fit is
``coxme``'s (Ripatti and Palmgren 2000; Therneau, Grambsch and Pankratz
2003): for given variances, :math:`\beta` and the :math:`b` maximise the
penalised partial likelihood :math:`PL(\beta, b) - \tfrac12 b'
\Sigma^{-1} b`; the variances maximise the Laplace approximation to the
integrated partial likelihood. Ties are Efron's or Breslow's, and counts,
late entry (``tl``) and strata are taken as ``CoxPH`` takes them.

The random effects are given with ``groups=`` (a random intercept), with
``RandomEffect`` terms, or in ``fit_from_df`` with the bar notation of
``coxme`` and ``lme4``::

    from surpyval import CoxMixedEffects, RandomEffect

    # a random intercept per centre
    model = CoxMixedEffects.fit(x, Z=Z, c=c, groups=centre)
    # a correlated random intercept and slope of column 0 per centre
    model = CoxMixedEffects.fit(
        x, Z=Z, c=c, random_effects=RandomEffect(centre, slopes=[0])
    )
    # wards nested in hospitals, crossed with batches
    model = CoxMixedEffects.fit(
        x, Z=Z, c=c,
        random_effects=[
            RandomEffect(hospital),
            RandomEffect((hospital, ward)),
            RandomEffect(batch),
        ],
    )
    # the same in a DataFrame
    model = CoxMixedEffects.fit_from_df(
        df, x_col="time", c_col="censored", Z_cols=["trt", "age"],
        random_effects="(1 | hospital/ward) + (1 | batch)",
    )

In the bar notation ``(1 | g)`` is a random intercept, ``(1 + trt | g)``
a correlated intercept and slope, ``(0 + trt | g)`` a slope alone,
``(1 + trt || g)`` an independent intercept and slope, and ``(1 | a/b)``
``b`` nested in ``a``. A slope must say whether the term has an intercept:
``(trt | g)`` is refused, because ``lme4`` and ``coxme`` read it
differently. A random slope is a covariate of the fixed part too.

The model reports what ``coxme`` reports. ``beta``, ``summary()`` and
``param_cb`` give the fixed coefficients with Wald intervals, from the
inverse of the penalised information. ``variance_components()`` gives
each term's variances, standard deviations and correlations;
``variance_cb()`` their profile-likelihood intervals (a lower bound of 0
where the data cannot rule a variance of 0 out); ``random_effects`` each
group's predicted random effects (``coxme``'s ``ranef``).
``log_likelihood`` is the integrated log-likelihood (the one ``aic()``
and ``bic()`` penalise, by the fixed coefficients and the variance
parameters), ``log_likelihood_penalised`` and ``log_likelihood_fitted``
the penalised partial likelihood at the fit with and without its penalty,
``log_likelihood_null`` its value at :math:`\beta = 0, b = 0` and
``df_penalised`` the penalised fit's effective degrees of freedom.
``lr_test()`` tests all the random effects against the Cox model: a
variance of 0 is on the edge of its range, so with one variance the
p-value is half the chi-square's (the 50:50 mixture), with several
independent variances the binomial mixture, and with correlations the
plain chi-square, which is conservative.

Predictions (``sf``, ``Hf``, ``ff``, ``hf``, ``df``, ``qf``) are marginal
by default, as ``CoxFrailty``'s: the random effects of every term not
named in ``group=`` are averaged over, the curve of a unit from a group
not yet seen. ``group=label`` (``group={"hospital": 3, "batch": 2}`` with
several terms) conditions on an observed group's predicted random
effects, and ``marginal=False`` sets the remaining random effects to 0
(a typical group, the curve ``coxme`` predicts). ``stratum=`` picks a
stratum's baseline. The baseline is a step
function, as ``CoxPH``'s.

A worked example, the lung cancer data with a random intercept per
institution:

.. code:: python

    >>> from surpyval import CoxMixedEffects
    >>> from surpyval.datasets import load_lung
    >>> df = load_lung()
    >>> df["censored"] = 1 - df["status"]
    >>> model = CoxMixedEffects.fit_from_df(
    ...     df, x_col="time", c_col="censored", Z_cols=["age", "sex"],
    ...     random_effects="(1 | inst)",
    ... )
    >>> model.lr_test()["p_value"]
    1.0
    >>> model.variance_cb().round(3)
                           estimate  lower  upper
    term parameter
    inst var((Intercept))       0.0    0.0  0.104

The institutions do not differ detectably: the variance is 0 (the fit is
``CoxPH``'s, on the 227 rows with an institution), and the data rule out a
variance above about 0.10, a standard deviation of 0.32 in the log
hazard. (One row has no institution and is dropped, with a warning.)

Not available: ``random()`` (the baseline is a step function: use a
parametric frailty model), ``diagnose()`` (test the random effects with
``lr_test()``, and check the fixed part with ``CoxPH.fit(...).diagnose()``),
weights, and interval- or left-censored data (use ``Frailty(Weibull,
family="lognormal")``). The random-effects design is held as a dense
matrix, so a model with many thousands of groups is slow.

.. autofunction:: surpyval.univariate.regression.frailty.Frailty

.. autoclass:: surpyval.univariate.regression.frailty.frailty_fitter.FrailtyFitter
    :members: fit, fit_from_df

.. autoclass:: surpyval.univariate.regression.frailty.frailty_model.FrailtyModel
    :members:

.. autoclass:: surpyval.univariate.regression.frailty.cox_frailty.CoxFrailtyFitter
    :members: fit, fit_from_df

.. autoclass:: surpyval.univariate.regression.frailty.cox_frailty.CoxFrailtyModel
    :members:

.. autoclass:: surpyval.univariate.regression.frailty.cox_mixed_effects.CoxMixedEffectsFitter
    :members: fit, fit_from_df

.. autoclass:: surpyval.univariate.regression.frailty.cox_mixed_effects.CoxMixedEffectsModel
    :members:

.. autoclass:: surpyval.univariate.regression.frailty.cox_mixed_effects.RandomEffect

The frailty families' integrals
-------------------------------

.. autofunction:: surpyval.univariate.regression.frailty.families.inverse_gaussian_log_integral

.. autofunction:: surpyval.univariate.regression.frailty.families.positive_stable_log_integral

.. autofunction:: surpyval.univariate.regression.frailty.families.inverse_gaussian_kendall_tau

.. autofunction:: surpyval.univariate.regression.frailty.families.kendall_tau

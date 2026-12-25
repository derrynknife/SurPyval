Generalised Gamma Distribution
==============================

**In plain words.** The generalised gamma is one family that contains
three of the most used lifetime distributions: the Weibull, the
lognormal and the gamma (and with them the exponential). Its third
parameter, ``Q``, says which of them the data look most like, so one fit
answers "Weibull or lognormal?" with a number and a standard error rather
than a choice between two separate fits. Its hazard can rise, fall, rise
then fall, or (for some ``Q``) fall then rise, which makes it a common
default in medical and economic survival analysis, where it is the
standard flexible parametric model (Cox, Chu, Schneider and Muñoz, 2007).

``GeneralizedGamma`` is an instance of the class below: call its ``fit``
to estimate the parameters from data (exact, censored and truncated, with
an offset if wanted), or ``from_params`` for known parameters; both
return a :doc:`Parametric <parametric_class>` model.

Parameters
----------

The parameterisation is Prentice's (1974), the one R's ``flexsurv`` calls
``gengamma``, so results compare one to one with ``flexsurvreg``:

- ``mu``, any real number: the location of the log time;
- ``sigma``, positive: the scale of the log time;
- ``Q``, any real number: the shape.

With the standardised log time :math:`w = (\ln x - \mu)/\sigma` and
:math:`q = Q^{-2}`, a gamma variable :math:`G` of shape :math:`q` gives
the log time as :math:`w = \ln(G/q)/Q`, so

.. math::

    S(x) = \begin{cases}
    1 - P\left(q,\, q e^{Q w}\right) & Q > 0, \\
    1 - \Phi(w) & Q = 0, \\
    P\left(q,\, q e^{Q w}\right) & Q < 0,
    \end{cases}
    \qquad
    f(x) = \frac{|Q|\, q^{q}}{\sigma x\, \Gamma(q)}
    \exp\left\{q\left(Q w - e^{Q w}\right)\right\},

where :math:`P` is the regularised lower incomplete gamma function and
:math:`\Phi` the standard normal distribution function.

.. note::
   Three parameters can be more than the data determine, most of all where
   the data are intervals and look like a power law, the limit as ``Q``
   runs off. The likelihood is then nearly level along a line on which
   ``mu``, ``sigma`` and ``Q`` change together, and where on it the fit
   stops means little. The fit says so where the standard error of ``Q`` is
   more than ten times ``Q`` (or than 10): the standard errors and Wald
   bounds of the parameters can then be wrong by a factor of two, while
   those of the curve inside the range of the data (``cb``,
   ``quantile_cb``) hardly depend on it.

Special cases
-------------

Each is the generalised gamma with one or two parameters fixed, so a
likelihood-ratio test of it is a fit with ``fixed=`` (one degree of
freedom per fixed parameter):

=======================  =====================================  ===============================
Fixed                    Is                                     In SurPyval
=======================  =====================================  ===============================
``Q = 0``                lognormal, ``mu``, ``sigma``            ``LogNormal(mu, sigma)``
``Q = 1``                Weibull, scale :math:`e^{\mu}`,         ``Weibull(exp(mu), 1/sigma)``
                         shape :math:`1/\sigma`
``Q = sigma``            gamma, shape :math:`1/\sigma^2`,        ``Gamma(1/sigma**2,``
                         rate :math:`e^{-\mu}/\sigma^{2}`        ``exp(-mu)/sigma**2)``
``Q = sigma = 1``        exponential, rate :math:`e^{-\mu}`      ``Exponential(exp(-mu))``
=======================  =====================================  ===============================

The gamma case ties ``Q`` to ``sigma`` rather than fixing it, so it is
tested by comparing with ``Gamma.fit`` on the same data (the
log-likelihoods are the same function there).

.. code:: python

    import surpyval as surv
    from scipy import stats

    gg = surv.GeneralizedGamma.fit(x, c=c)
    weibull = surv.GeneralizedGamma.fit(x, c=c, fixed={"Q": 1})
    lr = 2 * (weibull.neg_ll() - gg.neg_ll())
    p = stats.chi2(1).sf(lr)   # small p: the data are not Weibull

How it is computed
------------------

At ``Q = 0`` the gamma shape :math:`q` is infinite, and near it the
incomplete gamma functions are asked for a shape of :math:`10^{8}` at a
point within a fraction of a percent of it, where the usual algorithms
lose digits (scipy's log cdf was -15.49 where it is -15.06 at
:math:`Q = 10^{-4}`, :math:`w = -5`), and a formula with :math:`q \ln q`
and :math:`\ln\Gamma(q)` in it cancels (R's ``dgengamma`` loses 4e-7 of
the density at :math:`Q = 10^{-4}`). SurPyval instead:

- writes the log density as :math:`-\ln\sqrt{2\pi} -
  \operatorname{stirlerr}(q) - w^2 h(Qw) - \ln(\sigma x)`, with
  :math:`h(y) = (e^y - 1 - y)/y^2` and Stirling's remainder as a series in
  :math:`Q^2`, so nothing cancels and it is exactly the lognormal's at
  ``Q = 0``;
- takes the survival and distribution functions, for :math:`|Q| < 0.1`,
  from Temme's uniform expansion of the incomplete gamma function written
  in :math:`(w, Q)`, which is smooth through ``Q = 0`` (and is the normal
  there); elsewhere from the incomplete gamma functions, with the log of
  each tail computed directly so neither rounds to 0 or 1;
- has derivatives in every parameter, including ``Q`` at and across 0, so
  the fit, its standard errors and every bound work wherever the
  lognormal is the answer.

Against R's ``flexsurv`` 2.3.2 the density, distribution function, log
survival function and quantiles agree to 1e-10 or better at parameters
with both signs of ``Q``, and the fits to survival's ``lung`` data (right
censored, and left truncated) agree in log-likelihood to 1e-6 and in the
estimates to a hundredth of a standard error
(``surpyval/tests/reference/test_generalized_gamma.py``).

Limits that no member reaches
-----------------------------

As ``Q`` falls to :math:`-\infty` with :math:`\sigma |Q| = 1/A` held, the
time tends to a Pareto law from an age :math:`c` on, :math:`S(x) =
(c/x)^A`; as ``Q`` grows, to its mirror image, a power law up to :math:`c`,
:math:`F(x) = (x/c)^A`. No member is either, but members come as near them
as any, in likelihood too. Without truncation the best of the two is quick
to work out: from exact and right censored times, the Pareto law's is
:math:`c` the first failure and :math:`A = d / \sum \ln(x_i / c)` over the
units that lived past :math:`c`, :math:`d` failures in all.

On small samples such a law is often more likely than any member. On
failures at known ages alone (no censored or truncated rows, and no
``fixed``, ``offset``, ``zi`` or ``lfp``) that is settled before the fit,
for every parameter value: there is a maximum exactly when some member is
above the better of the two laws. Data on which none is are refused with
``NoFiniteMaximumError``, which names the law and the best of the Weibull,
LogNormal and Gamma to fit in its place. That is common: of samples of 10
failures from a Weibull or a LogNormal, about 60 to 70 in 100 have no
maximum, of 30 failures 3 to 16 in 100. Near a tie, where it can't tell, the
fit is made as before. ``fixed={'Q': ...}`` always has a maximum on such data.

Where there is a maximum, the same ceiling over every parameter value proves
the fit to be within ``1e-6`` of it, and ``maximum`` is ``'verified'``, with
``maximum_gap`` the bound. Next to the LogNormal (``|Q|`` below 0.1) the shapes
are bounded in ``Q`` itself, where the likelihood is smooth through the
LogNormal, and the rest as elsewhere. Fits from Weibull, LogNormal and Normal
ages are proven at every size tried up to 100,000 distinct ages, the proof
taking under a second. The proof's work is limited (steps of the proof, not
seconds, so the same data always get the same label), and a fit whose proof
runs out is ``'not proven'`` as before: so are fits to 300,000 distinct ages
and more, while ages rounded into groups were proven up to 900,000 rows.
Bootstrap and jackknife refits are not proven.

With other rows the peak a search finds is compared with the laws after the
fit: on 200 random samples of 5 to 40 units from ordinary distributions, a
quarter of the 167 fits with a verified peak were below one, by up to 2.0 in
log-likelihood. The fit then warns "A local maximum", naming the law, its
``c`` and its ``A``, and ``maximum`` is ``'local maximum'``. The estimates
are those of the peak, and so are the standard errors and the Wald bounds; a
likelihood-ratio bound can leave out values that the limit allows. Data like
that look bounded at one end, by a first age before which nothing fails (an
offset fit, ``offset=True``, can say so) or by a last one, or are too few for
three parameters. Rows with truncation, and fits with ``zi`` or ``lfp``, are
not compared.

Moments
-------

:math:`E[X^m] = e^{m\mu}\, q^{-m\sigma/Q}\, \Gamma(q + m\sigma/Q) /
\Gamma(q)` (:math:`e^{m\mu + m^2\sigma^2/2}` at ``Q = 0``). For a
negative ``Q`` the upper tail is heavy: the ``m``-th moment is infinite
once :math:`m\sigma|Q| \geq 1`, and ``mean`` and ``moment`` say ``inf``.

What it does not do
-------------------

- **Probability-plot fitting** (``how="MPP"``) is refused: the straight-line
  axis is the quantile of the standardised log time, which depends on
  ``Q``, the parameter being estimated (as for the gamma). ``plot()``
  draws on the fitted ``Q``, where the axis is the right one; fit by
  ``"MLE"`` (the default), ``"MPS"``, ``"MSE"`` or ``"MOM"``.
- **Covariates** go on ``mu`` through ``AFT(GeneralizedGamma)`` (as
  flexsurv's ``gengamma`` with covariates), or on any parameter through
  ``Distributional(GeneralizedGamma)`` (flexsurv's ``anc=``; see
  :doc:`../Distributional Regression`); the proportional hazards and odds
  families take it as any baseline, but are not closed-form
  reparameterisations of it, so they fit at the covariates as given (see
  :doc:`../regression analysis`).

.. autoclass:: surpyval.univariate.parametric.distributions.generalized_gamma.GeneralizedGamma_
   :members:
   :inherited-members:

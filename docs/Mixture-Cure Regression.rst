Mixture-Cure Regression
=======================

Most survival models assume that every unit fails eventually. Often that
is not true:

- only the parts with a manufacturing defect fail of it; the sound ones
  never do, however long they run;
- some patients are cured, and never have the relapse the study follows;
- some customers never cancel, some borrowers never default.

The mark of such data is a survival curve that **levels off above zero**:
after a while the failures stop, with many units still under observation.

A mixture-cure model treats the population as two groups. A unit is
*susceptible* (it will fail) with some probability, and a susceptible
unit has a time to failure with an ordinary lifetime distribution. A
mixture-cure *regression* lets covariates act on both parts, and so
answers two different questions at once:

- **Who fails?** Which lots, sites or patients have a higher chance of
  ever failing. This is the *incidence*.
- **When?** Among those that do fail, what makes failure come sooner.
  This is the *latency*.

A covariate can matter for one and not the other. A bad production lot
may contain more defective parts without the defective parts failing any
faster; a treatment may cure more patients without delaying relapse in
those it does not cure. An ordinary regression, with one effect per
covariate, cannot tell these apart.

Without covariates this is the limited-failure-population model that the
distributions already fit (``Weibull.fit(x, c, lfp=True)``, see
:doc:`Parametric SurPyval Modelling`). ``MixtureCure`` is that model
with covariates. The API reference is :doc:`regression/mixture_cure`.

A warranty example: a defect that depends on the lot
----------------------------------------------------

A controller fails early when a solder joint is defective. Two things
were recorded for each of 1,500 units: whether it came from a production
lot made after a process change (``late_lot``), and the thermal load at
its site (``load``, standardised). Units have been in service for between
300 and 500 days. The data are simulated, so the truth is known: the
defect is more common in the late lots and at high load, and the late
lots' defective units also fail sooner.

.. jupyter-execute::

    import numpy as np
    import pandas as pd
    import surpyval as sp

    rng = np.random.default_rng(5)
    n = 1500
    late_lot = rng.binomial(1, 0.5, n)
    load = rng.normal(size=n)
    p_defect = 1 / (1 + np.exp(-(-0.5 + 1.0 * late_lot + 0.5 * load)))
    defective = rng.random(n) < p_defect
    life = 100 * np.exp(-0.4 * late_lot) * rng.weibull(2.0, n)
    in_service = rng.uniform(300, 500, n)
    failed = defective & (life < in_service)
    df = pd.DataFrame(
        {
            "days": np.where(failed, life, in_service),
            "c": np.where(failed, 0, 1),
            "late_lot": late_lot,
            "load": load,
        }
    )

The Kaplan-Meier curve shows the plateau: failures stop after about 250
days with roughly half the units still running.

.. jupyter-execute::

    km = sp.KaplanMeier.fit(df["days"], c=df["c"])
    ax = km.plot()

Fit the model. ``WeibullMixtureCure`` is ``MixtureCure(Weibull)``: a
Weibull life for the defective units and a logistic regression for the
chance of being defective.

.. jupyter-execute::

    model = sp.WeibullMixtureCure.fit_from_df(
        df, x_col="days", c_col="c", Z_cols=["late_lot", "load"]
    )
    model

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p = dict(zip(model.parameter_names, model.params))
    assert model.maximum == "not proven"
    assert round(_p["lfp_p"], 2) == 0.39, _p
    assert round(_p["lfp_p_late_lot"], 1) == 1.1, _p
    assert round(np.exp(_p["lfp_p_late_lot"]), 1) == 2.9, _p
    assert round(_p["alpha_late_lot"], 2) == 0.42, _p
    assert round(np.exp(-_p["alpha_late_lot"]), 2) == 0.65, _p
    assert abs(_p["alpha_load"]) < 0.05, _p

How to read it:

- ``alpha`` and ``beta`` are the Weibull scale and shape of a defective
  unit's life at the reference row (an early lot at average load), and
  ``lfp_p`` is the probability there of being defective: 0.39. It is the
  same name as the univariate fit's limited-failure proportion.
- ``lfp_p_late_lot`` and ``lfp_p_load`` are the incidence's coefficients,
  on the logit scale, so ``exp`` of one is an odds ratio. A late lot has
  ``exp(1.1) = 2.9`` times the odds of containing the defect.
- ``alpha_late_lot`` and ``alpha_load`` are the latency's coefficients,
  with the sign of SurPyval's AFT models: positive means shorter. A late
  lot's defective units have ``exp(-0.42) = 0.65`` times the life of an
  early lot's. Load shows no effect on *when* a defective unit fails
  (``alpha_load`` is near 0, as simulated): it only makes the defect more
  likely.

Every coefficient has the same sign convention: **positive is worse**, a
higher chance of failing or an earlier failure.

The two parts for a given unit:

.. jupyter-execute::

    rows = pd.DataFrame({"late_lot": [0, 1], "load": [0.0, 0.0]})
    print("defective :", model.susceptible_probability(rows).round(3))
    print("sound     :", model.cure_probability(rows).round(3))
    print(
        "median life of a defective unit:",
        model.qf(0.5, rows, susceptible=True).round(1),
    )

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _pi = model.susceptible_probability(rows)
    assert _pi[1] > _pi[0] + 0.2, _pi

``sf``, ``ff``, ``hf`` and the rest are the *population's*: the survival
of a unit whose status is not known, which levels off at the cure
probability. With ``susceptible=True`` they are the latency's, the
functions of a unit that does fail.

.. jupyter-execute::

    late = pd.DataFrame({"late_lot": [1], "load": [0.0]})
    t = [50, 100, 200, 400]
    print("population :", model.sf(t, late).round(3))
    print("defective  :", model.sf(t, late, susceptible=True).round(3))
    print("95% bounds at 400 days:", model.cb(400, late).round(3))

Is a unit that is still running sound?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The field question is about the units still in service. A new unit from
a late lot is sound with probability ``cure_probability``. One that has
already run 150 days without failing is much more likely to be sound,
because most of the defective ones would have failed by then:

.. jupyter-execute::

    ages = [0, 50, 100, 150, 250]
    model.cure_given_survival(ages, late).round(3)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _cgs = model.cure_given_survival(ages, late)
    assert np.all(np.diff(_cgs) > 0), _cgs
    assert _cgs[3] > 0.9, _cgs

This is the number to plan a recall or a spares buy with: of the late-lot
units still running at a given age, the share that will never fail.

Choosing what acts on what
~~~~~~~~~~~~~~~~~~~~~~~~~~

By default every covariate acts on the incidence and on the latency's
life parameter (the scale of a Weibull or log-logistic, ``mu`` of a
log-normal, the rate of a gamma or exponential). ``covariates`` chooses,
by parameter; with a data frame, ``formulas`` gives each part its own
formula:

.. jupyter-execute::

    chosen = sp.WeibullMixtureCure.fit_from_df(
        df,
        x_col="days",
        c_col="c",
        formulas={"lfp_p": "late_lot + load", "alpha": "late_lot"},
    )
    chosen.parameter_names

.. jupyter-execute::

    print("AIC, load on both parts  :", round(model.aic(), 1))
    print("AIC, load on incidence   :", round(chosen.aic(), 1))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert chosen.aic() < model.aic(), (chosen.aic(), model.aic())

Dropping the load from the latency lowers the AIC: the data agree that
it does not change when a defective unit fails. A covariate on the shape
is possible too (``covariates={"beta": [...]}``), as in a
:doc:`distributional regression <Distributional Regression>`, of which
this model is a member: the fits, checks, bounds (``cb``, ``param_cb``
and ``param_cb`` with ``Z``, with Wald, likelihood-ratio and bootstrap methods),
weights, ``to_dict`` and ``from_dict`` are that family's.

One bound behaves differently. A quantile, the age by which a fraction
``p`` of the units have failed, is infinite when ``p`` is at or above the
chance of ever failing. So the likelihood-ratio bound on a quantile
(``quantile_cb(p, Z, method="lr")``) has an infinite upper end whenever
the data cannot rule out that so few units ever fail: whenever the
likelihood-ratio lower bound on ``lfp_p`` at that row is at or below ``p``.
It is an honest answer, saying the data do not bound that quantile from
above.

A medical example: who relapses, and when
-----------------------------------------

In a trial, some patients given a treatment never relapse. Two questions
are asked of the treatment: does it cure more patients, and does it delay
relapse in those it does not cure? The data here are simulated with a
treatment that does the first and not the second, and a log-normal time
to relapse (in months), followed for five to eight years.

.. jupyter-execute::

    rng = np.random.default_rng(11)
    n = 800
    treated = rng.binomial(1, 0.5, n)
    relapses = rng.random(n) < np.where(treated == 1, 0.45, 0.70)
    months = np.exp(rng.normal(2.3, 0.7, n))
    follow = rng.uniform(60, 96, n)
    seen = relapses & (months < follow)
    trial = pd.DataFrame(
        {
            "months": np.where(seen, months, follow),
            "c": np.where(seen, 0, 1),
            "treated": treated,
        }
    )
    cure = sp.LogNormalMixtureCure.fit_from_df(
        trial, x_col="months", c_col="c", Z_cols=["treated"]
    )
    cure.summary().round(3)

.. jupyter-execute::

    arms = pd.DataFrame({"treated": [0, 1]})
    print("cured:", cure.cure_probability(arms).round(3))
    print("odds ratio of relapse:", np.exp(cure.params[-1]).round(2))
    print("95% interval:", np.exp(cure.param_cb("lfp_p_treated")).round(2))
    print("p-value, effect on time to relapse:", round(cure.p_values[3], 2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _c = cure.cure_probability(arms)
    assert round(_c[0], 1) == 0.3 and _c[1] > 0.5, _c
    assert np.exp(cure.param_cb("lfp_p_treated"))[1] < 1
    assert cure.p_values[3] > 0.05, cure.p_values

About 30% of the untreated and over half of the treated are cured, an
odds ratio of relapse well below 1, while the coefficient on the time to
relapse (``mu_treated``) is not distinguishable from 0. A Cox or AFT
model of the same data would report one diluted "treatment effect" and
break its own assumptions doing it (the hazards of the two arms are not
proportional when one arm has more cured patients).

Was follow-up long enough?
--------------------------

A cure fraction can only be seen if the units were followed past the
point where the susceptible ones have failed. If follow-up stops while
failures are still arriving, the data cannot tell "30% never fail" from
"30% have not failed *yet*", and the fitted cure probability is a guess
that depends on the latency distribution chosen. No model can fix that.

A small example shows why. Of 40 units on test 14 failed, ever closer
together, and the test stopped at hour 12 with 26 still running. Are those 26
units that never fail, or only units whose time had not come? A plain Weibull, in
which every unit fails in the end, explains them all: failures were coming
faster and faster when the test stopped. So a cured share adds nothing, and the
best one is 0. The fit says so in a warning: ``lfp_p``, the share that can fail,
is 1, and the life is the plain Weibull's:

.. jupyter-execute::
    :stderr:

    failed = [2, 4, 6, 7, 8, 9, 9.5, 10, 10.4, 10.8, 11.1, 11.4, 11.7, 11.9]
    x = np.r_[failed, np.full(26, 12.0)]
    c = np.r_[np.zeros(14), np.ones(26)].astype(int)
    nothing = np.zeros((40, 0))  # no covariates
    short = sp.WeibullMixtureCure.fit(x, nothing, c=c)
    print("share that can fail:", short.params[2])

The check behind that is a sum. Under the best plain fit, take each running
unit's odds of having failed by its age, :math:`F/S`, and add them up. A
cured share fits better only if the sum is *above* the number of failures:
the plain fit then expects more failures among the units still running than
the failures seen can account for.

.. jupyter-execute::

    def odds(x, c):
        plain = sp.Weibull.fit(x, c)
        running = x[c == 1]
        return float((plain.ff(running) / plain.sf(running)).sum())

    print("stopped at 12:", round(odds(x, c), 1), "against 14 failures")
    x[c == 1] = 30.0  # the same failures, and nothing more until 30
    print("stopped at 30:", round(odds(x, c), 1), "against 14 failures")
    model_30 = sp.WeibullMixtureCure.fit(x, nothing, c=c)
    print("share that can fail:", round(model_30.params[2], 2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert short.params[2] == 1 and short.maximum == "verified"
    assert odds(x, c) > 14 > odds(np.minimum(x, 12.0), c)
    assert model_30.maximum == "verified"
    assert round(model_30.params[2], 2) == 0.35

If a longer follow-up is out of reach, a cured share has to come from
elsewhere: give it a prior (:doc:`Bayesian Fitting with SurPyval`).

Two checks:

- **Look at the Kaplan-Meier curve.** It should be flat at the end, with
  a good number of units still at risk on the flat part.
- ``model.follow_up()`` is Maller and Zhou's check. It compares the
  length of the plateau (from the last failure to the end of follow-up)
  with how the failures were spaced before it, and returns a p-value:
  small means the failures had died away before follow-up ended.

.. jupyter-execute::

    model.follow_up()

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.follow_up()["sufficient"]

When the data have no plateau at all, the best susceptible probability is 1,
for every unit or for those of one group. Without covariates on ``lfp_p`` that
is a value it can take, at the end of its range: the fit is the latency's own
regression, with ``lfp_p`` = 1 and a warning that says so. ``lfp_p`` then has
no standard error and no Wald bound, and the Wald bounds of the others take it
as known. Its likelihood-ratio bound ends at 1 and says how large a share of
units that never fail the data still allow (with the usual critical value, which
at an end of the range errs on the wide side):

.. jupyter-execute::
    :hide-output:
    :stderr:

    x_all = [5, 8, 11, 14, 15, 19, 22, 26, 30, 41]   # every unit failed
    z_all = [0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    all_failed = sp.WeibullMixtureCure.fit(
        x_all, Z=z_all, covariates={"alpha": [0]}
    )

.. jupyter-execute::

    all_failed.params[2], all_failed.param_cb("lfp_p", method="lr")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert all_failed.params[2] == 1
    assert all_failed.maximum == "verified"

With covariates on ``lfp_p`` the likelihood has no maximum inside the model:
their coefficients would be infinite. Where that can be proven the fit refuses
(``NoFiniteMaximumError``), names the group, and says to fit the latency
alone; elsewhere it warns "No finite maximum", naming ``lfp_p``, and
``model.maximum`` is ``"no finite maximum"``. It can be proven for a
Weibull, LogNormal, Gamma or Exponential latency on failures and units
still running whose covariates only name groups (see `Is it the best
fit?`_).

The fit also refuses data in which

- every unit failed, and ``lfp_p`` has covariates, or a covariate separates
  the units that failed from those that did not, as a group in which none
  failed does;
- the covariates of the latency reproduce every failure age exactly, as
  with one failure age in each group. The latency then tightens around
  those ages without end, however many units were still running: they
  count as ones that never fail. (An Exponential cannot.)

Units that were each looked at once, failed by then or not, at a few ages say
no more than the share that had failed at each. Where the model has more
parameters than there are such looks (a group at an age counts once) and
reaches the shares, many fits are equally good, and the fit refuses with "No
single best fit". Look at units at more ages, or fix a parameter.

Is it the best fit?
-------------------

``model.maximum`` says ``"verified"`` where the fit is *proven* to be the
highest point of the likelihood, over every value of the parameters, to
within ``model.maximum_gap`` (at most 1e-6). That needs a Weibull,
LogNormal, Gamma or Exponential latency, failures at known ages and units
still running, all watched from the start, and covariates that only name
groups: a 0/1 column, or the columns of a factor, on the share alone or on
the share and the latency's life. With such covariates the likelihood has
one peak (for a Weibull, one at each shape, and every shape is covered).

With a covariate that is a number, such as a load, the likelihood can have
two peaks, and nothing seen at one of them tells that it is the lower. The
fit then searches from several starts, keeps the highest peak it finds and
says ``"not proven"``. The likelihood can also be higher still where the
coefficients of ``lfp_p`` run off and the share switches between none and
all at some value of the covariate. The fit keeps the peak inside, calls it
a ``"local maximum"`` and warns: with few failures, leave the covariate off
``lfp_p`` or make groups of its values.

The model
---------

A unit with covariates :math:`z` is susceptible with probability
:math:`\pi(z)`, and a susceptible unit's life has survival function
:math:`S_u(t \mid z)`. The population's survival is

.. math::

    S(t \mid z) = 1 - \pi(z) + \pi(z)\, S_u(t \mid z),

which falls to the cure probability :math:`1 - \pi(z)`, not to 0.

**Incidence.** :math:`g(\pi(z)) = g(\pi) + x_\pi(z)' b_\pi`, with
:math:`g` the logit (the default; logistic regression), the probit or the
complementary log-log link, chosen by ``MixtureCure(latency,
incidence=...)``. ``lfp_p`` is :math:`\pi` at the reference row.

**Latency.** A Weibull, log-normal, log-logistic, gamma or exponential
distribution whose parameters depend on the covariates through their own
links, as in a :doc:`distributional regression <Distributional
Regression>`: a scale as :math:`\alpha(z) = \alpha\, e^{-x' b}` (the AFT
model), a location as :math:`\mu(z) = \mu - x' b`, a rate as
:math:`\lambda(z) = \lambda\, e^{x' b}`. For a Weibull latency, a
coefficient :math:`b` on the scale is a log hazard ratio of
:math:`\beta\, b` among the susceptible, :math:`\beta` the shape.

**Likelihood.** Both parts are fitted together by maximum likelihood.
Each kind of observation contributes what the population model says of
it:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Observation
     - Contribution
   * - Failed at :math:`t`
     - :math:`\pi\, f_u(t)`
   * - Still running at :math:`t` (right censored)
     - :math:`1 - \pi + \pi\, S_u(t)`
   * - Failed before :math:`t` (left censored)
     - :math:`\pi\, F_u(t)`
   * - Failed between :math:`l` and :math:`r` (interval censored)
     - :math:`\pi\, (F_u(r) - F_u(l))`
   * - Entered observation at age :math:`a` (left truncated)
     - divided by :math:`1 - \pi + \pi\, S_u(a)`

A unit still running is either cured or a susceptible unit that has not
failed yet; the likelihood adds the two. Counts ``n`` and weights ``w``
multiply each row's term. The covariance is the inverse of the observed
information (the robust one for a weighted fit), and the fit reports
whether it reached a verified maximum (``model.maximum``).

With no covariates on either part the fit is the distribution's own
limited-failure fit, ``latency.fit(x, c, lfp=True)``, to the last digit
of the likelihood. The fits are checked against R's ``flexsurvcure``.

**The chance that a survivor is cured** follows from Bayes' rule:

.. math::

    P(\text{cured} \mid T > t, z)
    = \frac{1 - \pi(z)}{1 - \pi(z) + \pi(z)\, S_u(t \mid z)} .

The promotion-time model: a ceiling on the hazard
-------------------------------------------------

A second way to get a cured fraction is to put a ceiling on the
cumulative hazard instead of splitting the population in two. Picture
each unit carrying a random number of hidden causes of failure -- cancer
cells left after treatment, latent flaws in a part -- on average
:math:`\theta`, each of which would cause the event after a time drawn
from a distribution :math:`F_0`. The unit fails at the first, and never
fails if it carries none, which happens with probability
:math:`e^{-\theta}`. Its survival is

.. math::

    S(t \mid z) = \exp\{-\theta(z)\, F_0(t)\},

and its cumulative hazard :math:`\theta(z) F_0(t)` rises to the ceiling
:math:`\theta(z)`. This is the *promotion-time* (or *bounded cumulative
hazard*, *non-mixture*) cure model, ``PromotionTimeCure``. By default the
covariates act on :math:`\theta` through a log link, so the model is a
proportional hazards model: ``exp`` of a coefficient is a hazard ratio,
the same at every age, as in Cox regression. In the mixture model the
covariates move the cured fraction and the timing of failures
separately; here one coefficient moves both together.

.. code:: python

    import surpyval as sp

    model = sp.WeibullPromotionTimeCure.fit(x, Z, c=c)
    model.cure_probability(Z_new)          # exp(-theta(z))
    model.summary()                        # exp(coef) is a hazard ratio
    model.sf(t, Z_new, susceptible=True)   # a unit that does fail

``WeibullPromotionTimeCure``, ``LogNormalPromotionTimeCure``,
``LogLogisticPromotionTimeCure``, ``GammaPromotionTimeCure`` and
``ExponentialPromotionTimeCure`` are built; ``PromotionTimeCure(F0)``
takes any of Weibull, Exponential, Gamma, LogNormal, LogLogistic,
Rayleigh, InverseGaussian, BirnbaumSaunders, GeneralizedGamma and
ExpoWeibull. Covariates on F0's parameters as well are given with
``covariates={"theta": [...], "alpha": [...]}``. The model shares
everything else with the mixture model: the bounds (Wald,
likelihood-ratio, bootstrap), ``follow_up()``, ``cure_given_survival``,
``susceptible=True``, the refusal (or, where it cannot be proven, the
warning) when follow-up shows no plateau (then :math:`\theta` runs to
infinity and the cure fraction to 0, and the model to fit is the uncured
one: ``WeibullPH`` for a Weibull F0), and the saved form.

It is checked against a likelihood written out independently and
maximised by a general optimiser, against ``WeibullPH`` in the limit of
no cure, and by simulation (the coverage of its Wald intervals is in
the calibration suite). It agrees with R's ``flexsurvcure``
(``mixture = FALSE, link = "loglog"``, whose ``theta`` is the cure
fraction :math:`e^{-\theta}` and whose coefficients are SurPyval's) to
1e-9 in the log-likelihood and a few 1e-6 in the estimates, standard
errors, survival, cure fraction and its Wald bounds, once
``flexsurvcure`` is run to a tight tolerance (``control = list(reltol =
1e-14)``): its default stops about 2e-6 short of the maximum, which moves
the coefficients by about 2e-4.

**What** ``susceptible=True`` **returns.** It is the life of a unit that
does fail, :math:`(S(t) - e^{-\theta}) / (1 - e^{-\theta})`, not
:math:`F_0`: it depends on :math:`\theta`, so a covariate on
:math:`\theta` moves the timing of the units that fail as well as how
many do (a unit with more latent causes fails sooner, at the first of
them). That is the main difference in reading from the mixture model.

**Identifiability.** With covariates on :math:`\theta` alone the model
is well determined by data with a plateau. Putting covariates on F0's
parameters as well asks the data to separate a covariate's effect on
the ceiling from its effect on the shape of the rise, which only a long
plateau does well; expect wide intervals, and compare with the
:math:`\theta`-only fit. With a heavy-tailed F0 (log-normal,
log-logistic) the cure fraction rests on extrapolating F0 beyond the end
of follow-up: check ``follow_up()``, and compare F0s by AIC.

**A bound on the cure fraction.** Both cure models have
``cure_probability_cb``, with a row for each row of covariates:

.. code:: python

    model.cure_probability_cb([[1.0, 0.0]])               # Wald
    model.cure_probability_cb([[1.0, 0.0]], method="lr")  # or "bootstrap", "bca"

The cure fraction, :math:`e^{-\theta(z)}` here and :math:`1 - \pi(z)` in
the mixture model, falls as :math:`\theta` or :math:`\pi` rises, so its
lower bound is that parameter's upper bound at the row
(``param_cb("theta", Z=...)``) taken through the function, and the other way
round.

**Prefer** ``method="lr"`` **unless the units were followed well past the last
failures.** Where failures are still arriving when the study ends, the share
is read from the shape of the fitted curve, and the Wald bound is too sure of
it. In a study of the coverage (300 units followed to the median life, a
share of 0.3), nominal 95% Wald bounds held the share in 81% of
promotion-time fits, and in 37% of mixture-cure ones, 43% of which had no
Wald bound at all; the likelihood-ratio bounds held it in 96% and 97%.
Followed past every life, both kinds held it in 95%. ``cure_probability_cb``
warns where more than 15% of the failures came in the last fifth of the
study, but where the hazard does not rise a study can end too early without
showing it.

**One sample.** Without covariates the model is a distribution of its own,
``PromotionTime(F0)``, fitted like any other, and ``distribution_at(z)``
gives one for a unit with covariates :math:`z`:

.. code:: python

    law = sp.PromotionTime(sp.Weibull)
    law.fit(x, c=c)                      # alpha, beta, theta
    model.distribution_at([1.0, 0.0])    # a PromotionTime(Weibull) model

For one sample, ``Weibull.fit(x, c=c, lfp=True)`` gives much the same curve,
and is the one to use unless the hidden causes are the point. It is not the
same model: with the same :math:`F_0`, no promotion-time curve is a
limited-failure one. The Exponential is the exception that needs nothing
new: :math:`\exp\{-\theta(1 - e^{-\lambda t})\}` is a ``Gompertz`` with
shape :math:`-\lambda` and rate :math:`\lambda\theta`, which is what
``distribution_at`` returns for it.

Known limits
------------

- Too short a follow-up is refused with a proof, where ``lfp_p`` has
  covariates, for a Weibull, LogNormal, Gamma or Exponential latency whose
  covariates only name groups. For a
  LogLogistic, with late entry, with left or interval censored units, or
  with a covariate that is a number, the fit can only warn.
- In the same cases ``model.maximum`` is ``"not proven"`` at best. So it is
  for a fit with ``lfp_p`` = 1 of a Weibull or LogLogistic whose follow-up is
  too short and whose latency has covariates, and for any with a coefficient
  held at a value.
- Next to the edge of the rule above, within rounding, whether there is a best
  fit cannot be told: the fit goes through, with a cured share near 0, and
  ``model.maximum`` is ``"not proven"``.
- A promotion-time cure with a LogNormal latency just past that edge has its
  best fit at a ``theta`` too large for the search to reach. The fit then
  stops short of it, by very little in the likelihood, and ``model.maximum``
  is ``"not proven"``.

What is not built
-----------------

- **A semi-parametric (Cox) latency**, as in R's ``smcure``: the latency
  here is parametric. A flexible parametric choice (compare the
  latencies by AIC) covers most uses.
- **A dead-on-arrival fraction** (zero inflation) in the same model: that
  is its own model, :doc:`Zero-Inflated Regression`.
- **The incidence estimated by a general classifier** (a gradient-boosted
  or random-forest model in place of the link).
- **Latencies on the whole line** (normal, Gumbel, logistic): a time to
  failure is positive.
- **Covariate paths** (``fit_tvc``), as for every distributional
  regression.

References
----------

- Berkson, J. and Gage, R. P. (1952). Survival curve for cancer patients
  following treatment. *Journal of the American Statistical Association*
  47, 501-515.
- Farewell, V. T. (1982). The use of mixture models for the analysis of
  survival data with long-term survivors. *Biometrics* 38, 1041-1046.
- Maller, R. A. and Zhou, X. (1996). *Survival Analysis with Long-Term
  Survivors*. Wiley.
- Meeker, W. Q. (1987). Limited failure population life tests:
  application to integrated circuit reliability. *Technometrics* 29,
  51-65.
- Peng, Y. and Dear, K. B. G. (2000). A nonparametric mixture model for
  cure rate estimation. *Biometrics* 56, 237-243.
- Chen, M.-H., Ibrahim, J. G. and Sinha, D. (1999). A new Bayesian
  model for survival data with a surviving fraction. *Journal of the
  American Statistical Association* 94, 909-919.
- Yakovlev, A. Y. and Tsodikov, A. D. (1996). *Stochastic Models of
  Tumor Latency and Their Biostatistical Applications*. World
  Scientific.
- Amdahl, J. (2022). *flexsurvcure: Flexible Parametric Cure Models*. R
  package.

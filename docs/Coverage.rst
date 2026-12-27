Coverage of the Confidence Bounds
=================================

A 95% confidence interval is meant to hold the true value in 95% of the
data sets it could have been computed from. Whether a method does that is
a property of the method, at a given model, sample size and kind of data:
it can be checked by simulation. Draw many data sets from a model whose
true parameters are known, compute the interval on each, and count how
often it holds the truth. That share is the interval's *observed
coverage* at that design.

SurPyval's calibration studies (``surpyval/tests/calibration``) do this
for the package's bounds. The full studies run weekly on the released code
(and by hand, where noted below); the release run executes only a
quick smoke version of each, which checks that the study runs and is not
a coverage result. This page tabulates what a full run of every study
printed (named just below): one row per checked cell, with the design it
was measured at. The numbers are
reported as they are. A coverage below the nominal level at n = 30 says
how the method behaves at n = 30 for that model; it is not a claim about
other sample sizes or models. :doc:`Trusting a Bound` sets this beside the
other ways a bound can mislead, and says how to check one.

.. include:: coverage/run.rst.inc

Checking a bound's coverage yourself
------------------------------------

The studies are a representative set: they check the package's methods
and catch regressions, but they cannot cover every model, function,
method, level and design. A fitted parametric model can check one of its
own bounds at your design with ``coverage_check``. It takes the fitted
model as the truth, simulates ``n_sim`` data sets from it with your
design (the same number of units and the same censoring), refits the
model to each with its own options, computes the bound you ask for on
each refit, and reports the share that hold the fitted model's value,
with its Monte Carlo standard error :math:`\sqrt{c(1 - c)/n_{sim}}`.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    import warnings

    # The check's notice of a long run is estimated from the clock, so on a
    # slow build machine it would print to stderr, which fails the build.
    # Only that notice is ignored: any other warning still fails it.
    warnings.filterwarnings(
        "ignore",
        message=r"coverage_check: \d+ replicates, about \d+ fits in all ",
        category=UserWarning,
    )

.. jupyter-execute::

    import surpyval as surv

    x = [26, 48, 130, 93, 28, 73, 79, 38, 117, 31, 68, 84, 73, 93, 118,
         150, 54, 103, 110, 56, 150, 150]
    c = [0] * 15 + [1] + [0] * 4 + [1, 1]
    model = surv.Weibull.fit(x, c=c)
    check = model.coverage_check([50, 100], on="sf", n_sim=200,
                                 random_state=1)
    print(check)

The three units still running at 150 are read as a test stopped at that
time (type I censoring), and every simulated data set is censored there
too.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (check.design, check.censor_time) == ("type1", 150.0), check

What the result means
~~~~~~~~~~~~~~~~~~~~~

- **It is the coverage at the fitted parameters**, not at the unknown
  true ones. Where a bound's coverage changes slowly with the parameters
  and the fit is good, the two are close; near the edge of a parameter's
  space, or with very few failures, they may not be.
- **It is a Monte Carlo estimate.** A bound that holds its level gives a
  coverage within two or three standard errors of the nominal
  ``1 - alpha_ci``; 1000 replicates (the default) measure a 95% coverage
  to about 0.007.
- **A replicate whose simulation or refit failed, whose bound raised on the
  refit, or whose bound is** ``nan`` **is counted as a miss**: a bound the
  method did not produce did not cover. The package's bounds refuse data they
  have no bound for and fail numerically with the same ``ValueError``, so the
  check does not try to tell the two apart: each is a miss. The result counts
  them by kind (``failed`` for the refits, ``bound_failed`` for the bounds,
  ``nan_bounds``), and a warning at the end says how many, with the first
  message of each kind (the bound failures by exception type). A bound that
  fails on many data sets of your design is itself a finding: check another
  ``method`` the same way. The misses below and above the truth are counted too
  (``below``, ``above``), so a bound that is short on one side shows it.
- **What refuses the check.** Before simulating anything the check calls the
  bound once on your own fit, with the same arguments; if the bound refuses
  there (an exact interval on type I censored data, say), the check refuses
  with the bound's own message: the bound is not offered for this fit. If no
  replicate produced a bound (every one failed or gave ``nan``), the check
  refuses too: there is no coverage to report. A ``TypeError``,
  ``AttributeError`` or ``NameError`` on a replicate is an error in code, not
  in the data: it is raised, not counted.
- It checks one bound at one design. It does not replace the package's
  own correctness tests.

Any bound of the model can be checked: ``on="sf"``, ``"ff"``, ``"Hf"``,
``"hf"`` or ``"df"`` (``cb``), ``on="param"`` with the parameter's name
as ``x`` (``param_cb``), ``on="quantile"`` with the probabilities as
``x`` (``quantile_cb``) and ``on="mean"`` (``mean_cb``), with any
``method``, ``alpha_ci`` and ``bound`` the bound takes. The lower 95%
bound on the B10 life, by the Wald method (pass ``method="lr"`` for the
likelihood-ratio bound, which takes longer):

.. jupyter-execute::

    check = model.coverage_check(0.1, on="quantile", bound="lower",
                                 n_sim=200, random_state=2)
    print(check.coverage, check.standard_error)

This is what the check is for: with 22 units, 19 of them failures, the
Wald lower bound on the B10 life covers 0.885 here, about three of its
standard errors short of the nominal 0.95. The Wald bound on a quantile
far in the tail is a quadratic approximation that small samples do not
support; the likelihood-ratio bound (``method="lr"``) is the one to try
next, and the same call checks it.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(float(check.coverage[0]), 3) == 0.885, check.coverage
    assert round(float((0.95 - check.coverage[0])
                       / check.standard_error[0])) == 3, check

How the design is reproduced
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The check reads the censoring from the data (``design=None``), and says
which it simulated (``check.design``):

- **complete** data: each data set is as many draws as the data have
  units (the sum of the counts ``n``);
- **type I**: every censored unit at one time above every failure: each
  draw past that time is censored there;
- **type II**: every censored unit at the last failure, a test stopped at
  its ``r``-th failure: each data set keeps its first ``r`` draws and
  censors the rest there. The same data could be a test stopped at that
  time with a failure falling on it (type I), so the check warns that it
  read them as type II; ``design=`` that time simulates type I, and
  ``design="type2"`` says it was type II;
- **random** censoring, anything else: each unit's censoring time is
  drawn from the Kaplan-Meier estimate of the censoring distribution (the
  reverse Kaplan-Meier, the censored units as its events). Where that
  estimate does not reach 0 (the largest observation is a failure), what
  it leaves is put at the largest observation, the end of follow-up.

``design=`` overrides it: one of ``"complete"``, ``"type1"``, ``"type2"`` and
``"random"``, a censoring time (type I there), or one censoring time per unit.
A censoring time must lie above the start of the model's support (above 0 for a
lifetime distribution, any number for one on the whole line, such as the
Normal). Left- and interval-censored and truncated data, weighted fits,
limited-failure and zero-inflated models and discrete or custom distributions
are refused for now, with the reason and what to do instead: simulate data sets
by hand with ``model.random`` and refit each, or use a bootstrap bound, which
resamples the data as they are.

The cost
~~~~~~~~

A check is ``n_sim`` refits and ``n_sim`` bounds. A bootstrap or BCa bound is
nested: each replicate's bound is ``n_boot`` refits of its own (and the
jackknife's one per unit for BCa), so ``n_sim=1000`` with ``n_boot=200`` is two
hundred thousand fits. After its second replicate (the first carries one-off
start-up costs) the check warns of a nested bound's cost, and of any check it
estimates will take over a minute, with the number of fits and the time it
expects from the second replicate's; interrupt it and pass a smaller ``n_sim``
(or ``n_boot``) for a quicker, less precise check. ``check.fits`` and
``check.seconds`` record what a check did.

Regression models
~~~~~~~~~~~~~~~~~

A parametric regression (the proportional hazards and accelerated
failure time families, ``WeibullPH``, ``ExponentialAFT`` and so on) has
the same check, with the covariates. Each simulated data set has the
fit's units, **each at its own observed covariate row**, and each unit's
lifetime is drawn from the fitted model at that row; the censoring is
read from the data over the whole sample, as above. A function, quantile
or mean bound is checked at one covariate row, ``Z``:

.. jupyter-execute::

    import numpy as np

    rng = np.random.default_rng(7)
    Z = np.column_stack([rng.binomial(1, 0.5, 40), rng.uniform(20, 60, 40)])
    life = surv.Weibull.random(40, 10, 2.5, random_state=8)
    life = life * np.exp(0.5 * Z[:, 0] - 0.01 * Z[:, 1])
    c = (life > 14).astype(int)
    aft = surv.WeibullAFT.fit(np.minimum(life, 14).round(2), Z=Z, c=c)
    check = aft.coverage_check([5.0], Z=[[1.0, 40.0]], n_sim=100,
                               random_state=1)
    print(check)

The units still running at 14 are read as type I censoring there.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (check.design, check.censor_time) == ("type1", 14.0), check

It measures the coverage at the fitted parameters **and at the observed
covariates**: a study of other covariate values is a different design. The
result records the row (``check.Z``), which is taken in the forms the bound
takes: a number for a one-covariate model, a 1-D row, ``[[...]]``, or, for a
fit with named covariates, a Series, dict or one-row DataFrame read by name (as
the model's own ``sf`` reads it). Random censoring is drawn from the reverse
Kaplan-Meier estimate of the whole sample, which assumes the censoring does not
depend on the covariates; the result's ``note`` says so. One censoring time per
unit (``design=``) is taken in the order of the rows given to the fit, for a
fit of one row a unit with no row dropped. A fit from a DataFrame or a formula,
its coefficients named by their columns, is refitted to the same design matrix,
and its parameters, fixed ones included, are matched by position. A
Royston-Parmar fit whose knots its fitter placed has them placed again by the
same rule on each simulated data set, as a user refitting would; knots the user
gave are kept (the fit records which), and the ``note`` says which.
Time-varying covariates, truncated and left- or interval-censored data,
weighted and penalised fits, the distributional, mixture-cure, zero-inflated
and promotion-time regressions, the proportional odds, additive hazards and
accelerated life families, a discrete or custom baseline, aliased coefficients,
a model without its data, and ``bound_options={"cluster": ...}`` (it labels
your rows) are refused for now, saying why and what to use instead; the
semi-parametric (Cox) and frailty models have no check yet.

Checking one bound yourself
---------------------------

``coverage_check`` (above) says how often a *method* holds the truth over
many data sets. It does not say whether the number in front of you is right.
``bound_check`` does, for a bound on a parameter or on a function of the
parameters: it holds it at the bound, refits everything else, and reports how
much worse the fit gets,

.. math::
    \text{drop} = 2\,\bigl(\text{neg\_ll}(\text{held})
    - \text{neg\_ll}(\text{fit})\bigr).

A likelihood-ratio bound is by definition where that drop reaches the
chi-squared critical value with one degree of freedom: 3.8415 for a two-sided
95% bound. The refit uses none of the code that searched for the bound, so
the two are independent. A parameter is held by the ordinary ``fit``
(``fixed=``); a function by a fit over every parameter that keeps the function
at the bound. Where the bound is measured from a limit of the family that fits
better than the fit (an ``ExpoWeibull`` and a ``GeneralizedF`` can warn of one),
so is the drop.

.. jupyter-execute::

    x = [26, 48, 130, 93, 28, 73, 79, 38, 117, 31, 68, 84, 73, 93, 118,
         150, 54, 103, 110, 56, 150, 150]
    c = [0] * 15 + [1] + [0] * 4 + [1, 1]
    model = surv.Weibull.fit(x, c=c)
    check = model.bound_check("beta")
    print(check)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert check.status == ["agrees", "agrees"], check
    assert round(check.expected, 4) == 3.8415, check

A bound on a function is named as ``coverage_check`` names it:
``on=`` is ``"sf"``, ``"ff"``, ``"Hf"``, ``"hf"`` or ``"df"`` with a time,
``"quantile"`` with a probability, or ``"mean"``:

.. jupyter-execute::

    print(model.bound_check(0.1, on="quantile").status)
    print(model.bound_check(100, on="sf", bound="lower").status)
    print(model.bound_check(on="mean", alpha_ci=0.2).status)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.bound_check(0.1, on="quantile").agrees
    assert model.bound_check(100, on="sf", bound="lower").agrees
    assert model.bound_check(on="mean", alpha_ci=0.2).agrees

What each verdict means:

- **agrees**: the bound is on the edge of the likelihood-ratio region.
- **short**: the drop is smaller than expected. The region goes on past the
  bound, so the bound is too close to the estimate.
- **past**: the drop is larger than expected. The bound is past the region,
  or the held refit stopped short of its maximum.
- **wrong side**: the bound is on the other side of the estimate from the one
  it bounds. **missing**: the method gave no bound (``nan``).
- **open**: the bound is the edge of its space (0, infinity, or an end the data
  set), or the most or the least the function can be near it (an Exponential's
  density at a time has a highest value over its rate). There is nothing past it
  to hold, so it is not judged; look inside it with ``values=``.
- **not held**: an upper bound of 0, or a lower one with all of its space below
  it (``Hf`` at infinity), cannot be held itself. Hold values past it with
  ``values=``: one inside the region shows that the bound is short.
- **better fit**: the held refit fits better than the model, so the model is
  not at its maximum. Refit it from another start (``init=``).
- **not confirmed**, **model not at a maximum** or **refit failed**: the held
  refit, or the model's own fit, reached no verified maximum, or the held
  refit raised, so the check cannot confirm the bound. On a ``Beta4`` with an end not
  held, a drop that is as expected is *not confirmed* too: the search can miss a
  part of the region there, and so can the check.

A drop agrees when it is within 1e-4 of the one expected, as a share of it. A
bound short of its region, or past it, by 1% of its distance from the estimate
does not agree on an ordinary fit; on a side where the likelihood is almost
level, a drop changes so little that the check cannot place the bound that
closely.

``check.agrees`` is the answer for the whole bound, for a script to read:
``True`` only where every side asked for was judged and agrees; ``False`` where
any side is short, past, on the wrong side, missing or could not be confirmed
(or one of ``values`` past the bound is inside the region); ``None`` where no
side fails but one is open, so was not judged, and for a method with no drop to
expect.

**What it does not show.** A matching drop says nothing about how often such
intervals hold the true value: that is the method's coverage, which
``coverage_check`` measures (`Checking a bound's coverage yourself`_). A
matching drop shows that the bound is on the
region's edge, not that no other piece of the region lies further out.
``values=`` is how to look: it holds the parameter at further values, and says
which are inside the region. ``check.plot()`` draws every value held against
the expected drop, with no further fits:

.. jupyter-execute::

    check = model.bound_check("beta", values=[1, 1.5, 2, 3, 4, 5])
    print(check.status)
    check.plot();

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert "inside, past the bound" not in check.status, check
    assert check.status[2] == check.status[-1] == "outside", check

A bound by another method (``method="wald"``, ``"bootstrap"``, ``"bca"`` or
``"exact"``) has no drop to expect and gets no verdict. The p-value is what to
read: the level the likelihood gives that bound. Both ends of a 95% Wald
interval are meant to have 0.05:

.. jupyter-execute::

    print(model.bound_check("beta", method="wald").p_value)

A one-sided likelihood-ratio bound at ``alpha_ci`` has the p-value
``2 * alpha_ci``, as its tail is on one side only.

The parametric regressions have the same check, on their own rows: of a
baseline parameter or a coefficient, and of a function at one covariate row
(``model.bound_check(10, on="sf", Z=[1.0])``). A model without its data, a fit
not by maximum likelihood, a fit with weights, a parameter that was fixed or
aliased, and a quantile of a discrete distribution are refused, with what to do
instead. Bounds on a restricted mean, a mean residual life or a conditional
survival, and along a covariate path (``rmst_cb``, ``mrl_cb``, ``cs_cb``,
``cb_tvc``), are not checked this way yet.

How to read a table
-------------------

Each row is one cell of one study:

- **Method**: the bound method (Wald, likelihood ratio, percentile or BCa
  bootstrap, exact, and others), as the study calls it.
- **Target**: the quantity the interval is for: a parameter
  (``param_cb``), a function at a time (``cb(on='sf')`` at the true 10%
  quantile is written ``cb(on='sf') at q0.1``), a quantile, a mean, a
  coefficient, a cumulative incidence and so on.
- **Interval**: two-sided, or a one-sided lower or upper bound, whose
  coverage is the share of data sets with the truth on the covered side.
- **n**: the sample size of each simulated data set, as the study sets it
  (units, subjects or systems).
- **Censoring**: the censoring or truncation of the simulated data
  ("none" for complete data), at the rate the study states.
- **R**: the number of simulated data sets (replicates).
- **Nominal**: the level the interval is built for (for a test, its
  nominal size, or the power the design promises).
- **Observed**: the share of the R data sets whose interval held the
  truth (for a test, the share that rejected).
- **MC SE**: the Monte Carlo standard error of the observed share,
  :math:`\sqrt{p(1 - p)/R}` at the nominal :math:`p`, as the studies use
  it. It is the spread to expect from simulation alone: with R = 300 at
  95%, 0.0126; with R = 1000, 0.0069.
- **Below** and **Above** (where the study prints them): the share of
  data sets with the truth below the lower bound, and above the upper
  bound, so a one-sided shortfall shows.
- **Study**: the study file and test it comes from, which states the
  design in full (the truth, how the data are drawn, the seeds).

Each study also checks its cells against a tolerance fixed before its
first run (three Monte Carlo standard errors and a small allowance,
``surpyval/tests/calibration/_montecarlo.py``). Since the maintainer's
decision of 15 December 2026 the studies report: a result outside its
tolerance does not hold back a release. The tolerance is not shown here.

Some tables are not of coverage, and say so in their title: **test size**
(the share of data sets drawn under the null hypothesis that a test
rejects, against its nominal size), **power**, and **standardised bias**
(the mean error of an estimate over the replicates divided by its
standard deviation over them, against 0), and **reported / observed
standard error** (the root mean square of the standard errors a model
reported, divided by the spread of its estimates, against 1). Since the
maintainer's decision of 16 December 2026 both are taken over the same
replicates, those whose fit reported a finite standard error; before it,
a fit with an estimate and no standard error counted in the spread but
not in the root mean square. The ratios on these pages are as that run
recorded them; later runs use the same-replicates rule, which gives the
same ratio wherever every fit reported its standard error.

A cell that is not on these pages has no result recorded from this run:
nothing on them is estimated or interpolated.

Where a method is known to cover below its level in some design, the
documentation of that method says so, and some calls warn: for example
the case bootstrap of a Uniform's ends, which cannot spread past the
sample's extremes (Bickel and Freedman, 1981), warns on every call, and
``method='exact'`` or ``method='lr'`` are the Uniform's bounds.

The Wald bound on a density, ``cb(t, on='df')``, is too narrow near a time
at which the density hardly changes with a parameter: its width is taken
from the slope of the density there. For an exponential life that is near
one over the rate, the mean life. In an ``ExponentialPH`` (200 units,
right-censored, 300 data sets) the 95% Wald bound held the truth in 84% and
85% of them at 0.8 and 1.2 times that mean, and the likelihood-ratio bound
of the same data in 96% and 98%. No warning is given. Near there use
``method='lr'``, or bound the survival or the hazard instead.

The tables
----------

.. toctree::
   :maxdepth: 1

   coverage/parametric-distributions
   coverage/non-parametric-estimators
   coverage/regression
   coverage/competing-risks
   coverage/multi-state-models
   coverage/recurrent-events-and-reliability-growth
   coverage/degradation
   coverage/joint-models
   coverage/frailty-and-random-effects
   coverage/multivariate-copulas
   coverage/weighted-data
   coverage/bayesian
   coverage/tests-size-and-power
   coverage/other

Results recorded in the studies
-------------------------------

A study whose cells are outside its tolerance in a known, investigated
way is marked as an expected failure, and pytest does not keep the
output of an expected failure, so the run's log has no line for it. The
studies record the numbers of those cells in their code (the cells
outside the tolerance, and for some the whole design's mean), with the
run they came from; a few studies record results of a run by hand, or
of a design they do not check. They are listed here as the studies
record them, with the date or run the study gives. The other cells of
those studies have no result from this run.

.. include:: coverage/recorded.rst.inc

What is not here yet
--------------------

- **Studies that did not finish in this run**: the jobs
  ``pool-joint-frailty`` (``test_coverage_joint_frailty``'s recovery and
  coverage), ``new-families-generalized-f-lr`` (the GeneralizedF's
  likelihood-ratio bounds in ``test_coverage_new_families``) and
  ``joint-marker-causes`` (``test_coverage_joint_marker_causes``) reached
  their time limits, so they printed no result.
- **Studies run by hand**, in no hosted run
  (``.github/calibration_plan.py``'s ``BY_HAND``):
  ``test_coverage_multistate_panel_cycles`` and, since v0.36,
  ``test_coverage_joint_marker_causes``, whose 200 fits had not finished
  when the weekly run stopped them at 345 minutes (GitHub allows a job
  six hours). The equal precision (Nair) lower band of
  ``test_coverage_nonparametric`` was run by hand too (its recorded
  result is in the table above); from v0.36 it runs weekly.
- **Studies that print their results in another form**, which the
  script does not read yet: the simulation-based calibration of the
  Bayesian fits (``test_sbc_*``), the Laplace-approximation studies
  (``test_coverage_laplace*``, ``test_coverage_mixture_cure_bayes``,
  ``test_coverage_promotion_time_cure``, ``test_cox_bayes_pymc``), the
  Garwood intervals of ``test_coverage_person_years``, the refits of
  ``test_refit_registry`` (each model's parameters recovered from its own
  simulated data), the likelihood-ratio sweeps of the conformance suite,
  the calibration-marked tests outside ``surpyval/tests/calibration``,
  the Brier score and AUC bias studies (``test_metric_bias``), the
  bivariate estimators' bias (``test_bias_bivariate_estimators``),
  ``test_size_interval_gray``, ``test_planning_precision``, the joint
  models' edge cases (``test_joint_correlation_edge``,
  ``test_joint_spread_at_zero``, ``test_joint_tiny_spread``) and the
  copula recovery studies (``test_recovery_copula_nd_*``).
- **Printed lines with no design row yet**: the refits of
  ``test_refit_registry`` (each registered model's parameters recovered
  from data simulated from it), which are recovery checks, not coverage:

.. include:: coverage/not-tabulated.rst.inc

Making the tables again
-----------------------

The tables are generated by ``scripts/coverage_tables.py`` (standard
library only) from three files in ``docs/_data``:

- ``calibration_results.csv``: every report line of a passed study in a
  run's job logs, with its study file and test. ``parse`` writes it from
  a directory of saved logs (``gh run view RUN --job ID --log``, one file
  a job): nothing in it is computed.
- ``coverage_design.csv``: written by hand from each study's code, one
  row per study (or per group of its lines): the section, model, method,
  target, the names of a line's cells, the interval's side, n, the
  censoring, R and the study's slack. Where the label ends in ``*``,
  ``{rest}`` in the target is what it matched, so one row serves every
  line of a study that names them. ``render`` checks every row's R and
  slack against the tolerance each line printed, and stops if one
  disagrees.
- ``coverage_recorded.csv``: the coverages recorded in the studies' code
  for the studies with no printed line.

.. code-block:: bash

    python scripts/coverage_tables.py parse LOGDIR --repo . \
        --run RUN --commit SHA --date YYYY-MM-DD --version X.Y \
        --source "which run, in words" \
        --out docs/_data/calibration_results.csv
    python scripts/coverage_tables.py render \
        --results docs/_data/calibration_results.csv \
        --design docs/_data/coverage_design.csv \
        --recorded docs/_data/coverage_recorded.csv --out docs/coverage

After a later full run of the studies (a weekly run, not the release
run's smoke version), ``parse`` its logs and ``render`` again; a new
study, or a changed label, shows in the list above until it has a design
row.

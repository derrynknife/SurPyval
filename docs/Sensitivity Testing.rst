Sensitivity Testing
===================

Some items can be tried only once: a detonator fires or it does not, an
airbag inflates or it does not, a component breaks under a drop or it
survives. Each unit has a threshold, the smallest stress (voltage, drop
height, impact energy, dose) at which it responds, and a test can only ask
whether that threshold is below the stress chosen for the unit. A
*sensitivity test* (also called a go/no-go or quantal-response test)
chooses those stresses one unit at a time and estimates the distribution of
the thresholds: its mean, its spread, and the stress at which a given share
of units respond. The "all-fire" level, at which 99.9% respond, and the
"no-fire" level, at which 0.1% do, are the usual targets.

``surpyval.test_planning`` has the analysis and two sequential designs:

- :func:`~surpyval.test_planning.sensitivity_fit`: the probit (or logit)
  fit, with the fitted model's bounds;
- the **up-and-down** (Bruceton) test of Dixon and Mood (1948), the test
  of MIL-STD-331, with :func:`~surpyval.test_planning.up_and_down_next_level`
  and Dixon and Mood's estimates,
  :func:`~surpyval.test_planning.dixon_mood`;
- **Neyer's D-optimal test** (Neyer 1994),
  :func:`~surpyval.test_planning.neyer_next_level`.

As everywhere in SurPyval, a confidence level is given as ``alpha_ci``,
the significance level (``alpha_ci=0.05`` for 95% confidence).

The fit
-------

A unit that responds at stress :math:`x` has its threshold at or below
:math:`x`: it is *left censored* at :math:`x`. A unit that does not respond
is *right censored* there. So go/no-go data are censored data of the
thresholds, and the probit fit is the maximum-likelihood fit of a normal
distribution to them: the share of units responding at stress :math:`x` is
:math:`\Phi((x - \mu)/\sigma)`. The logit fit uses a logistic
distribution, and either can be fitted to log stress (a lognormal or
log-logistic distribution), which is common for drop heights and energies.

:func:`~surpyval.test_planning.sensitivity_fit` makes that conversion and
returns the fitted SurPyval distribution, so everything a fitted model
does is there: ``ff(x)`` is the share responding at ``x``, ``qf(p)`` the
stress at which a share ``p`` respond, and ``param_cb``, ``quantile_cb``
and ``cb`` bound them. With the few dozen units of a sensitivity test the
likelihood-ratio bounds (``method="lr"``) are the ones to use: the Wald
bounds assume the likelihood is quadratic, and here it is far from it,
above all for the extreme percentiles. (The bootstrap bounds are refused
and say why: a sensitivity test may choose each stress from the responses
before it, so its units are not independent draws and a resample of them
is not a run of the test. The likelihood does not depend on such a rule,
so the likelihood-ratio and Wald bounds can be computed; their level is
asymptotic. For go/no-go data at stresses fixed in advance, fit the
distribution to the censored thresholds directly for its bootstrap.)

Redrawing each response at its recorded stress from the fit (a parametric
bootstrap) is not offered, because it errs on the unsafe side: the fitted
spread is too small in a small test, and the refits repeat that. In
simulations of 28 to 100 units the stress at which 99.9% respond lay above
its 95% upper bound in 8 to 14% of the tests, where 2.5% is meant. The
likelihood-ratio interval held that stress 93.5 to 96% of the time.

The fit needs a *zone of mixed results*: at least one response at a lower
stress than some unit that did not respond. Without one, a normal
distribution ever narrower between the highest no-go and the lowest go
explains the data ever better, and there is no estimate of the spread;
the fit refuses, saying where to test next.

The up-and-down test
--------------------

Dixon and Mood's test, devised for explosives at Bruceton in the 1940s,
needs only a first stress and a step. After a response the next unit is
tested one step lower; after no response, one step higher. The stresses
wander about the median threshold, and the test is analysed by pencil and
paper. Dixon and Mood recommend a step between half and twice the
standard deviation of the thresholds.

The worked example below is a test with steps of 0.2, tabulated as the
number of responses and of non-responses at each stress:

.. jupyter-execute::

    from surpyval.test_planning import dixon_mood, sensitivity_fit

    stress = [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0]
    response = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0]
    n = [1, 2, 1, 9, 2, 7, 10, 1, 7, 1]
    estimate = dixon_mood(stress, response, n=n)
    estimate

Dixon and Mood use only the less frequent outcome, here the 20 responses
(there are 21 non-responses), numbering its stresses from the lowest at
which it occurred: the mean threshold is 3.45 and the standard deviation
about 0.265. The formula for the standard deviation holds when
:math:`(NB - A^2)/N^2` is above 0.3; below that the function warns, and
the fit is the estimate to use.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(estimate.mu, 2) == 3.45, estimate.mu
    assert round(estimate.sigma, 3) == 0.265, estimate.sigma
    assert estimate.N == 20 and estimate.spread > 0.3, estimate

Dixon and Mood's estimates have no bounds here: the paper reads their
standard errors from charts, and they are poor in small samples. The
probit fit of the same data gives nearly the same estimates, and bounds
that hold in small samples:

.. jupyter-execute::

    model = sensitivity_fit(stress, response, n=n)
    print(model.params)
    print(model.param_cb("mu", method="lr"))
    print(model.qf(0.999), model.quantile_cb(0.999, method="lr"))

The fit puts the mean at 3.457 and the spread at 0.260, with a 95%
likelihood-ratio interval for the mean of 3.33 to 3.60. The all-fire
level, 4.26, is known far less well: its interval runs from 3.91 to 5.53.
Extreme percentiles depend on the tail of the assumed distribution, which
a test of 41 units centred on the median barely sees.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _mu, _sigma = model.params
    assert (round(_mu, 3), round(_sigma, 3)) == (3.457, 0.26), model.params
    _lo, _hi = model.param_cb("mu", method="lr")
    assert (round(_lo, 2), round(_hi, 2)) == (3.33, 3.6), (_lo, _hi)
    assert round(model.qf(0.999), 2) == 4.26, model.qf(0.999)
    _lo, _hi = model.quantile_cb(0.999, method="lr")
    assert (round(_lo, 2), round(_hi, 2)) == (3.91, 5.53), (_lo, _hi)

To run an up-and-down test, ask
:func:`~surpyval.test_planning.up_and_down_next_level` for each stress
with the results so far. With ``distribution=surpyval.LogNormal`` the
steps are equal on the log scale (``step`` in log units) and Dixon and
Mood's estimates are of log stress.

.. jupyter-execute::

    from surpyval.test_planning import up_and_down_next_level

    up_and_down_next_level([3.6, 3.4, 3.6], [1, 0, 0], start=3.6, step=0.2)

Neyer's D-optimal test
----------------------

The up-and-down test spends its units near the median, which tells little
about the spread, and its result depends on a well-chosen step. Neyer's
test (1994) needs guesses of the range of the mean, ``[mu_min,
mu_max]``, and of the standard deviation, ``sigma_guess``, and is
insensitive to how good they are. It runs in three parts:

1. Find a response and a non-response, by steps that grow quickly from
   the middle of the guessed range, then halve the gap between the lowest
   response and the highest non-response until it is no wider than
   ``sigma_guess``.
2. Until a response lies below a non-response, test at the D-optimal
   stress for a mean at the gap's middle and a spread of ``sigma_guess``,
   reduced by a fifth after each such test.
3. Then fit the data by maximum likelihood and test at the D-optimal
   stress for the estimates: the stress whose result adds most to the
   determinant of the information about the mean and the spread. For a
   probit model this settles near :math:`\mu \pm 1.138\sigma`.

:func:`~surpyval.test_planning.neyer_next_level` gives the next stress
from the results so far, and says which rule chose it. Here is the test
of Neyer's paper (his Table 1), with a mean guessed to lie between 0.6
and 1.4 and a spread of 0.1, both far too small:

.. jupyter-execute::

    from surpyval.test_planning import neyer_next_level

    stress = [1.0, 1.2, 1.4, 1.8, 2.6, 4.2, 3.4, 3.8, 4.0, 4.1,
              4.28, 4.52, 5.55, 5.24, 6.37, 6.08, 7.38, 7.09, 6.89, 6.74]
    response = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                0, 0, 1, 0, 1, 0, 1, 1, 1, 1]
    for i in (0, 5, 6, 10, 11, 20):
        step = neyer_next_level(stress[:i], response[:i], 0.6, 1.4, 0.1)
        print(i, round(step.level, 4), step.part, step.rule)

The first five units do not respond as the stress grows from 1 to 2.6;
the sixth, at 4.2, does. The gap is halved down to 0.1, a part 2 test at
4.28 overlaps the outcomes, and the D-optimal tests follow. These are the
stresses Neyer's procedure gives in Roediger's R package ``gonogo``, to
the six decimals it prints (within 2e-5 where it uses the probit fit,
which R finds less precisely). The test was recorded with stresses
rounded to 0.01; pass the stresses actually used, and the next level
takes them into account.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _steps = {
        i: neyer_next_level(stress[:i], response[:i], 0.6, 1.4, 0.1)
        for i in (5, 10, 11)
    }
    assert round(_steps[5].level, 4) == 4.2, _steps[5]
    assert round(_steps[10].level, 2) == 4.28, _steps[10]
    assert _steps[10].rule == "overlap" and _steps[11].part == 3, _steps

At the end of the test, the fit:

.. jupyter-execute::

    model = sensitivity_fit(stress, response)
    print(model.params)
    print(model.param_cb("sigma", method="lr"))

The spread is estimated at 1.04, ten times the guess, with a 95% interval
of 0.54 to 2.74: twenty units say a good deal about the spread when they
are placed for it.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(model.params[1], 2) == 1.04, model.params
    _lo, _hi = model.param_cb("sigma", method="lr")
    assert (round(_lo, 2), round(_hi, 2)) == (0.54, 2.74), (_lo, _hi)

The test runs on the logistic model with ``distribution=surpyval.Logistic``,
and on log stress with ``surpyval.LogNormal`` or ``surpyval.LogLogistic``
(``mu_min`` and ``mu_max`` are then stresses and ``sigma_guess`` is in log
units).

References
----------

Dixon, W. J. and Mood, A. M. (1948). A method for obtaining and analyzing
sensitivity data. *Journal of the American Statistical Association* 43,
109-126.

Neyer, B. T. (1994). A D-optimality-based sensitivity test.
*Technometrics* 36, 61-70.

Roediger, P. A. (2020). gonogo: an R implementation of test methods to
perform, analyze and simulate sensitivity experiments. arXiv:2011.11177.

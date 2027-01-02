Service Intervals
=================

Greasing a bearing doesn't make it new. It makes it wear slowly again:
the longer since the last grease, the faster it wears, until the next
one. Changing an engine's oil works the same way, and so does changing the
water of a vase. A service like these resets the *rate* of ageing and not
the age.

``ServiceAgeing(Weibull)`` fits such a life. From each item's age at its
end and the times it was serviced, it learns how fast the item ages as
time passes since a service, together with the life itself. Then it
answers the question that matters: how long would items last if they were
serviced every 100 hours, or every 400?

The API reference is :doc:`univariate/service_ageing`.

The model in one line
---------------------

A time :math:`s` after a service an item ages :math:`r(s)` times as fast
as just after it. Its **effective age** is that rate added up over its
life,

.. math::
    v(t) = \int_0^t r(s(u))\,du ,

and it fails by age :math:`t` with probability :math:`F(v(t))`, :math:`F`
a Weibull (or a ``LogNormal``, ``LogLogistic``, ``Gamma`` or
``Exponential``). The rate has one of two shapes:

- ``rate="exponential"``, the default: :math:`r(s) = e^{b s}`;
- ``rate="power"``: :math:`r(s) = 1 + (s / \theta)^p`, where
  :math:`\theta` is how long after a service the rate has doubled.

A worked example: greasing machines
-----------------------------------

150 machines run in three groups, greased about every 100, 200 or 400
hours (never exactly on time). Each has been followed for 800 to 3,000
hours, and two in three have failed. The data are simulated, so the truth is
known: the life of a machine greased all the time would be Weibull with a
scale of 3,000 hours and a shape of 2.5, and :math:`b = 0.004`, so 400
hours after a grease a machine ages 5 times as fast.

.. jupyter-execute::

    import numpy as np
    import pandas as pd
    import surpyval as sp

    rng = np.random.default_rng(3)
    truth = sp.WeibullServiceAgeing.from_params([3000, 2.5, 0.004])
    rows = []
    for machine in range(150):
        planned = [100, 200, 400][machine % 3]
        greased = np.cumsum(planned * rng.uniform(0.85, 1.15, 60))
        life = float(truth.with_services(greased).qf(rng.random()))
        end = min(life, rng.uniform(800, 3000))
        rows.append(
            {
                "planned": planned,
                "hours": round(end, 1),
                "greased": greased[greased < end].round(1).tolist(),
                "c": 0 if life <= end else 1,
            }
        )
    df = pd.DataFrame(rows)
    df.head()

Each row is one machine: its hours at its failure (``c = 0``) or now, if
it is still running (``c = 1``), and the hours at which it was greased.

.. jupyter-execute::

    model = sp.WeibullServiceAgeing.fit_from_df(
        df, "hours", "greased", c_col="c", unit="hours"
    )
    model

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.maximum == "verified"
    assert round(df["c"].mean(), 2) == 0.36
    assert round(model.params[0]) == 2740 and round(model.params[2], 4) == 0.0036
    assert round(model.rate_share, 2) == 1.0
    assert round(float(model.ageing_rate(400)), 1) == 4.2
    _lo, _hi = model.ageing_rate_cb(400).round(1)
    assert (_lo, _hi) == (2.8, 6.2)
    assert model.rate_lr_test()["p_value"] < 1e-8
    assert model.rate_score_test()["p_value"] < 1e-7

How to read it:

- **Reading.** What the rate does, in words. ``model.reading(400)`` says
  it at 400 hours: 4.2 times as fast (95% interval 2.8 to 6.2).
- **From the servicing: 100%.** How much of what the fit knows of the rate
  comes from the machines having been greased at different times, and not
  from having assumed a Weibull. More on it below: look at it first.
- **Test of no effect.** A small p-value says that the time since a grease
  matters.
- ``alpha`` and ``beta`` are the life of a machine greased all the time,
  the best that greasing could do.

What an interval does to the life
---------------------------------

.. jupyter-execute::

    every = [100, 200, 400]
    pd.DataFrame(
        {
            "mean life": model.mean_at_interval(every),
            "10% failed by": model.qf_at_interval(0.1, every),
            "truth, mean": truth.mean_at_interval(every),
        },
        index=pd.Index(every, name="greased every"),
    ).round(0)

How many times as long does a machine last greased every 100 hours as every
400? The estimate, and its 95% interval:

.. jupyter-execute::

    print(model.interval_effect(100, than=400).round(2))
    print(model.interval_effect_cb(100, than=400).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.interval_effect(100, than=400).round(2) == 1.78
    assert model.interval_effect_cb(100, than=400).round(2).tolist() == [1.48, 2.12]
    assert round(float(truth.interval_effect(100, than=400)), 2) == 1.92

So greasing four times as often makes a machine last about 1.8 times as
long (1.5 to 2.1; the truth is 1.92). Whether that is worth it depends on
what a grease costs.

``model.at_interval(100)`` is the life at one interval as a model of its
own, with ``sf``, ``hf``, ``qf``, ``mean``, ``random``, ``cb`` and the
rest. ``model.with_services([...])`` is the same for services at given
ages, such as a machine's own past ones and those planned for it.

.. jupyter-execute::

    import matplotlib.pyplot as plt

    hours = np.linspace(0, 4000, 801)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for gap in every:
        life = model.at_interval(gap)
        a.plot(hours, life.sf(hours), label=f"every {gap} h")
        b.plot(hours[:241], life.hf(hours[:241]), label=f"every {gap} h")
    a.set(xlabel="hours", ylabel="share still running", ylim=(0, 1))
    b.set(xlabel="hours", ylabel="hazard per hour", ylim=(0, None))
    a.legend(frameon=False)
    b.legend(frameon=False)
    fig.tight_layout()

The hazard falls back at every grease and climbs until the next, while the
machine as a whole goes on ageing.

Every bound (``param_cb``, ``cb``, ``cb_at_interval``,
``quantile_cb_at_interval``, ``mean_cb_at_interval``, ``interval_effect_cb``,
``ageing_rate_cb``) is Wald by default. ``method="lr"`` gives the likelihood-ratio bound, and
``method="bootstrap"`` or ``"bca"`` resamples the items, each with its
services.

For the age by which some fraction have failed, prefer ``method="lr"``. The
rate of ageing drops at each service, so such an age near a service moves at
one speed up and another down, and the Wald bound takes it as one.

An interval longer than any gap in the data is a guess about the rate's
shape that the data can't check, and a prediction that uses one warns.

When the data can't tell
------------------------

The rate is learned by comparing items of the same age, one just serviced
and another not for a while. Without such items there is nothing to
compare.

**Nobody serviced before their end.** Every item then has the same
effective age, and any rate of ageing fits as well, with another life to
match. The fit refuses:

.. jupyter-execute::

    try:
        sp.WeibullServiceAgeing.fit(df["hours"], [[]] * len(df), df["c"])
    except ValueError as error:
        print(error)

**Everybody serviced on one schedule.** The same is true, unless the
services come so often that the life's own shape can't imitate what
happens between two of them. Here the machines had one or two services in a
life, all at the same ages. The fit gives an answer, and warns that it
comes from having assumed a Weibull:

.. jupyter-execute::

    import warnings

    same = [np.arange(1000, h, 1000) for h in df["hours"]]
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        alike = sp.WeibullServiceAgeing.fit(df["hours"], same, df["c"])
    print(told[0].message)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert len(told) == 1 and round(alike.rate_share, 2) == 0.51, alike.rate_share

The number is ``model.rate_share``, and it stays on the model and in its
printout: the share of what the fit knows of the rate that would be left if
the life could have any smooth shape. ("Any smooth shape" is the fitted
life's hazard times a smooth curve in the effective age, with 6 numbers of
its own that are free to bend it.) Under 80% the fit warns. It matters
because the assumed family is never quite right, and a fit that leans on its
shape turns that error into an effect of servicing that isn't there. In a
trial of 150 items on one schedule, with one or two services in a life and no
effect of them, a Weibull fitted to lives that weren't Weibull found a
"significant" effect in 23% of the samples for one kind of life and in 58%
for another, where 5% is right.

A high share is not a guarantee. ``rate_score_test`` asks whether the time
since a service matters **without assuming any life at all**: at each
failure, was the machine that failed longer past its grease than the others
still running at that age?

.. jupyter-execute::

    model.rate_score_test()

If that test sees nothing and the fit does, trust the test, and try
another distribution.

What to do about data that can't tell? Lengthen the interval on some items,
shorten it on others, and use what lateness there already is: a service
that came late is as good as an experiment.

Which shape for the rate?
-------------------------

The exponential is the default. It has one parameter, and that one can go
below 0: then an item ages *slower* the longer it is left alone, which is
how servicing that does harm would show. The power rate can only rise. Hold
its power for a straight line (``p = 1``), or let the fit find it, and
compare them by ``aic`` (lower is better):

.. jupyter-execute::

    line = sp.WeibullServiceAgeing.fit_from_df(
        df, "hours", "greased", c_col="c", rate="power", fixed={"p": 1}
    )
    curve = sp.WeibullServiceAgeing.fit_from_df(
        df, "hours", "greased", c_col="c", rate="power"
    )
    pd.DataFrame(
        {
            name: [fit.aic(), *fit.mean_at_interval(every)]
            for name, fit in {
                "exponential": model, "line": line, "power": curve
            }.items()
        },
        index=["aic", *(f"mean life, every {g} h" for g in every)],
    ).round(1)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(model.aic(), 1) == 1563.6 and round(line.aic(), 1) == 1566.6
    assert round(curve.aic(), 1) == 1563.5
    assert curve.param_cb("p", method="lr")[0] > 1

They say much the same of the life between 100 and 400 hours, which is
where the data are. That is usual: what an interval does is known far
better than the exact shape of the rate.

Fitting ``p`` as well asks a lot of the data. Where the longest time since
a service is a failure's, the likelihood has no highest point at all: a
rate that jumps just there makes that one failure as likely as you please.
The fit then gives the ordinary peak and its ``maximum`` says ``"local
maximum"``; where there is no such peak it refuses, and says to hold ``p``.

Not only machines: how long cut flowers last
--------------------------------------------

Cut flowers wilt faster in stale water, and fresh water slows the wilting
down but takes no days off the flowers' age. Here is a log of 72
vases (simulated), with one row each time the water was changed and a last
row for the day the flowers wilted (``fresh = 0``) or were thrown out still
fresh (``fresh = 1``):

.. jupyter-execute::

    rng = np.random.default_rng(8)
    flowers = sp.WeibullServiceAgeing.from_params([16, 5, 0.25])
    log = []
    for vase in range(72):
        changes = np.cumsum(rng.choice([1, 2, 3, 4, 6], 40))
        day = float(flowers.with_services(changes).qf(rng.random()))
        end = min(day, 12)
        log += [(vase, t, 1) for t in changes[changes < end]]
        log.append((vase, round(end, 1), int(day > 12)))
    log = pd.DataFrame(log, columns=["vase", "day", "fresh"])
    log.head(6)

.. jupyter-execute::

    vases = sp.WeibullServiceAgeing.fit_timeline_from_df(
        log, "vase", "day", "fresh", unit="days"
    )
    print(vases.reading(4))
    print(vases.qf_at_interval(0.5, [1, 2, 4]).round(1))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _half = vases.qf_at_interval(0.5, [1, 4]).round(1).tolist()
    assert _half == [14.9, 9.1], _half
    assert vases.rate_share > 0.8

Half the vases would last 15 days with fresh water every day, and 9 with
fresh water every four.

An item that failed and was replaced is two items in such a log: give the
new one a label of its own, and count its age from its own start.

What the likelihood is
----------------------

Between two services a gap :math:`g` apart an item ages
:math:`R(g) = \int_0^g r(s)\,ds`: :math:`(e^{b g} - 1) / b` for the
exponential rate, :math:`g + g (g / \theta)^p / (p + 1)` for the power. So
the effective age is a sum over an item's gaps, with nothing cut into small
steps.

- A failure contributes :math:`f(v)\,r(s)`: the density of the effective
  age times how fast the item was ageing at that moment, which is what turns
  it into a density in time.
- An item still running contributes :math:`S(v)`, one that failed between
  two inspections (``c = 2``) :math:`S(v_1) - S(v_2)`, and one that came
  under observation late (``tl``) is divided by :math:`S(v)` at its entry.
  Give all its services since new, those before ``tl`` too. One found
  failed (``c = -1``) was alive then, so it failed between ``tl`` and ``x``.

How it relates to the other models:

- :class:`WeibullAFT <surpyval.univariate.regression.accelerated_failure_time.aft_fitter.AFTFitter>`
  with a covariate that changes with time (``fit_tvc_timeline``) comes to
  the same fit if the time since a service is given to it in ever smaller
  steps. Here there are no steps.
- :doc:`Equivalent Time Scales` combine two clocks, one of which can count
  services, but take each unit's *average* use up to its end. This model
  uses when the services were.
- Renewal models with imperfect repair (:doc:`Recurrent Event Modelling with SurPyval`)
  are for a repair that takes off age. Here the age stays.

References
----------

Cox, D. R. and Oakes, D. (1984). *Analysis of Survival Data*. Chapman and
Hall. Section 5.2.

Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal
Statistical Society B* 34, 187-220.

Bickel, P. J., Klaassen, C. A. J., Ritov, Y. and Wellner, J. A. (1993).
*Efficient and Adaptive Estimation for Semiparametric Models*. Johns Hopkins
University Press.

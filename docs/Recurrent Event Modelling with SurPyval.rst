Recurrent Event Modelling with SurPyval
=======================================

This section aims to show how you can use SurPyval to model counting
processes: items that experience the same kind of event again and again. For
the concepts and mathematics behind these models — the HPP, the NHPP (Duane,
Cox-Lewis, Crow-AMSAA), the renewal and virtual-age models, and the mean
cumulative function — see the :doc:`Recurrent Event Analysis` page. Every
class used here is documented in full under :doc:`surpyval.counting`.

Everything recurrent lives in ``surpyval.recurrent``. The page works through
the data format first, then the non-parametric and parametric (Poisson
process) models, then the renewal (imperfect-repair) models, and finishes with
gapped observation, event types and saving models. Covariate (regression)
models have their own page, :doc:`Recurrent Event Regression Modelling with
SurPyval`.

Recurrent Event SurPyval Modelling
----------------------------------

First, we will look at how recurrent event data is given to SurPyval, then
start with a simple non-parametric model.

Recurrent event data in SurPyval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every recurrent model in SurPyval takes the same ``xicn`` arrays (see
:doc:`Conventions`), one row per event:

- ``x`` — the time of each event, measured as the item's **cumulative** time
  (its age, or calendar time since it entered service), *not* the time since
  the previous event;
- ``i`` — which item each row belongs to (defaults to a single item);
- ``c`` — the censoring flag: ``0`` for an observed event, ``1`` for the
  end-of-observation row (the item is still running but we stopped watching);
  ``2`` and ``-1`` are used for counts of events, described below;
- ``n`` — the number of events a row stands for (defaults to 1): a count
  only on a row of ``c=2`` or ``c=-1``. An observed event (``c=0``) and
  the end-of-observation row (``c=1``) stand for one, so ``n > 1`` there
  is refused; repeat the row for simultaneous events.

The rows of each item must describe a coherent timeline. An item can have at
most one right-censored row and it must be its last row: it makes no sense to
stop watching an item and then record another event. Rows do not need to be
sorted — SurPyval sorts them by item and time.

The single most important decision when preparing the data is **how
observation of each item ended**:

- If an item was watched until a fixed time :math:`T` (the end of a study, or
  "today"), add a row at :math:`T` with ``c=1``. This is *time-truncated*
  data, and the time between the last event and :math:`T` — during which
  nothing happened — is information the model uses.
- If observation stopped at an event (a test run until the tenth failure,
  say), give just the events. This is *failure-truncated* data.

Here is the same set of events analysed both ways. With the censoring row the
model knows the system then ran 12 more hours without failing, so it estimates
a lower intensity with much less of a trend:

.. jupyter-execute::

    from surpyval.recurrent import CrowAMSAA
    import numpy as np

    events = np.array([4.0, 10, 17, 21, 29, 33, 37, 40])

    failure_truncated = CrowAMSAA.fit(events)
    time_truncated = CrowAMSAA.fit(
        np.append(events, 52.0), c=np.append(np.zeros(len(events)), 1)
    )
    print("observed to the last event :", failure_truncated.params.round(3))
    print("observed until t = 52      :", time_truncated.params.round(3))

Crow-AMSAA's ``beta`` is the shape of the intensity: above 1 means events are
getting more frequent. Treated as failure-truncated, the system seems to be
wearing out (``beta`` about 1.4); knowing about the quiet final 12 hours,
``beta`` is about 1.0 — a roughly constant rate. Forgetting the censoring row
is the most common mistake in recurrent-event analysis; it makes a system
look worse than it is.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(failure_truncated.params[1], 1) == 1.4
    assert round(time_truncated.params[1], 1) == 1.0
    # "a lower intensity with much less of a trend"
    assert time_truncated.iif(40) < failure_truncated.iif(40)

Two further arguments describe how the items came to be in the data.
``tl`` gives a left-truncation (delayed entry) time — the item was already
in service when observation began — and ``tr`` a right-truncation time: the
item is in the data *because* it failed by ``tr``, as in a repair or
warranty-claim database that holds only the units that came back. ``tr`` is
not the end of observation, which is a ``c=1`` row (or, without one, the
item's last event). Both may be a
scalar (every item), one value per row, constant within an item, or one value
per item in the sorted order of the item ids (``np.unique(i)``; with as many
rows as items the values are read per row), and every event must come after
the item's entry (the intensity models also accept
them together as an ``(N, 2)`` array ``t``). Items observed over several
disjoint periods use ``windows`` (see `Gapped (multi-window) observation`_).
The intensity models accept all of these, dividing each right-truncated
item's likelihood by the chance it failed by ``tr`` (see `Delayed entry and
right truncation`_ for a worked example); the non-parametric MCF accepts
``tl`` and ``windows``; the renewal models accept ``tl``, taking each item
to be as new at its entry (see `Renewal Modelling in SurPyval`_). The MCF,
the renewal and cause-specific models and the trend tests refuse ``tr``:
they cannot account for the selection.

Event logs usually arrive as a table, one row per event with a column naming
the unit. Every recurrent fitter's ``fit_from_df`` reads one, given the names
of its columns: ``x_col`` and, as needed, ``i_col``, ``c_col``, ``n_col``,
``tl_col`` and ``tr_col`` (the names the regression and competing-risks
``fit_from_df`` use). Every other ``fit`` option (``how``, ``dist``,
``init``, ...) is passed straight through, and the model is the one ``fit``
gives on the same columns:

.. jupyter-execute::

    import pandas as pd

    log = pd.DataFrame({
        "hours": [120, 380, 610, 700, 90, 400, 520, 650],
        "truck": [1, 1, 1, 1, 2, 2, 2, 2],
        "c":     [0, 0, 0, 1, 0, 0, 0, 1],
    })
    from_log = CrowAMSAA.fit_from_df(log, x_col="hours", i_col="truck", c_col="c")
    print(from_log.params.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    same = CrowAMSAA.fit(log["hours"], log["truck"], log["c"])
    assert np.allclose(from_log.params, same.params)

The Bayesian fit reads a table the same way. ``fit_bayes_from_df`` (on the
Poisson-process fitters, the proportional-intensity regressions and
``CauseSpecificNHPP``) takes the column arguments of the fitter's own
``fit_from_df``, and passes ``priors``, ``method``, ``importance`` and
``points`` to ``fit_bayes`` unchanged, so the posterior is the one
``fit_bayes`` gives on the same columns as arrays. A regression's
coefficient is named by its covariate's column, in ``priors`` and in the
result.

From a SurpyvalData
~~~~~~~~~~~~~~~~~~~

Every recurrent ``fit`` also takes a ``SurpyvalData`` with each row's unit,
``i`` (see :doc:`Conventions`): ``CrowAMSAA.fit(data)``. In plain words, a
unit's rows are its history, in time order:

- ``x`` is the unit's age at each row: an event, or the last time it was seen;
- ``c = 1`` closes the record (the unit was still running when we stopped
  watching), and ``c = 0`` is an event;
- ``a = 1`` marks an event that ended the unit for good (scrapped, written
  off), and ``a = 0`` an event the unit carried on from;
- ``e`` is the event's type (its failure mode), for the cause-specific
  models, and ``Z`` the covariates, for the regressions;
- ``n`` and ``tl`` / ``tr`` are the counts and the observation window, as
  above. A row whose ``tl`` is after the previous row's ``x`` starts a new
  period of observation after a gap, which is given to the fit as
  ``windows``.

The fit is exactly that of the arrays the rows stand for. Here pump P1 was
watched to 500 hours, not watched until 800, then watched to 1,400; pump P2
was scrapped at its fourth failure, at 650 hours:

.. jupyter-execute::

    from surpyval import SurpyvalData

    inf = np.inf
    pumps = SurpyvalData(
        x=[120, 380, 500, 900, 1150, 1400, 90, 400, 520, 650],
        c=[0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
        tl=[-inf, -inf, -inf, 800, -inf, -inf, -inf, -inf, -inf, -inf],
        a=[0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        i=["P1"] * 6 + ["P2"] * 4,
        unit="hours",
    )
    pump_model = CrowAMSAA.fit(pumps)
    print(pump_model)

Apart from ``JointFrailty``, ``TerminalMCF`` and ``GhoshLin``, none of the
recurrent models models a terminal event, so a unit that ended for good (``a = 1``) is fitted as an
event followed by the end of its observation: what the arrays give for a unit with no ``c = 1`` row. The
model's ``notes`` say so, and say where ``a`` was read rather than given
(an event on a unit's last row with no ``a`` is read as ``a = 1``). A unit
whose last row is an event with ``a = 0`` and no ``c = 1`` row is also taken
to be watched until that event, with a note. Covariates that change within a
unit (rows with different ``Z``) are fitted by the model's ``fit_tvc``, for
the models that have one; ``fit_from_df(..., a_col=...)`` reads ``a`` from a
table and adds the same notes. Data without ``i``, in more than one state
(``s``), or with what the model has no argument for is refused, saying what
to use.

The joint frailty model (``JointFrailty``, see :doc:`counting/joint_frailty`)
does model the terminal event, as do ``TerminalMCF`` (see
:doc:`counting/terminal_mcf`) and ``GhoshLin`` (:doc:`counting/ghosh_lin`),
so their ``fit(data)`` read the event
with ``a = 1`` as the unit's terminal event and a ``c = 1`` row as the end of
its record without one; where ``a`` was read rather than given, its notes say
that the last event was taken as the terminal event, and to give ``a = 0`` on
a last event that was an ordinary one. The panel-count models
(``PanelCountMCF``, ``PanelCountRegression`` and their ``CauseSpecific``
forms) take counts found at inspections, which have no rows in a ``SurpyvalData``: they take arrays (or
``fit_from_df``) and refuse a ``SurpyvalData`` in words.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _same = CrowAMSAA.fit(
        [120, 380, 900, 1150, 90, 400, 520, 650],
        i=["P1"] * 4 + ["P2"] * 4,
        windows={"P1": [(0, 500), (800, 1400)], "P2": [(0, 650)]},
    )
    assert np.array_equal(pump_model.params, _same.params)
    assert "terminal event" in pump_model.notes[0]

Non-Parametric Counting Model with Surpyval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Creating a Non-Parametric MCF with surpyval is easy. Simply collect the data and
pass it to the ``fit`` call of the ``NonParametricCounting`` class.


.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting
    import numpy as np

    x = [1, 2, 3, 4, 5, 6, 7]

    model = NonParametricCounting.fit(x)
    model.plot()

This shows the expected number of events at any time. The model is a step
function since it is non-parametric and we have made no assumptions about the
count between observed events. The plot also draws pointwise 95% confidence
bounds in red (``plot_bounds=False`` hides them, ``alpha_ci`` changes their
level and ``ax`` draws on an existing axes), but with a single item there is
no item-to-item variation to measure, so there are no bounds to draw.
One system tells you about that system, not about the population.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(model.var == 0)

The result of this is a Non-Parametric Counting model that can be used just like
all other models in surpyval. It is important to note that the ``fit`` function
takes the values of x as the *cumulative* time to the event, not the inter-arrival
time. If you do have inter-arrival data (which is sorted in the correct order)
all you need do is take the cumulative sum of the observations along the length
of the array. For example:

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting
    import numpy as np

    interarrival_times = [1, 1, 2, 4, 3, 1, 2, 1]
    x = np.cumsum(interarrival_times)

    model = NonParametricCounting.fit(x)

With several items, take the cumulative sum *within* each item, never across
the whole array.

We can then use this model to estimate the number of failures at any time. For
example, let's say we wanted to know how many failures we would expect to see
after 10 units of time. We can do this by using the ``mcf`` method of the model.

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting
    import numpy as np

    interarrival_times = [1, 1, 2, 4, 3, 1, 2, 1]
    x = np.cumsum(interarrival_times)

    model = NonParametricCounting.fit(x)
    model.mcf(10)


The above two examples use only one item, but we can get the expected number
of events based on data from any number of items. Let's say we had three items
observed until the last event. Let's do some modelling.

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting
    import numpy as np

    x = [1, 2, 3, 4, 5, 6, 7, 1, 4, 6, 9, 2, 7, 8, 9]
    i = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]

    model = NonParametricCounting.fit(x, i=i)
    model.plot()

Here we have the expected number of events over time based on the observations
of three different items.

These functions work with censoring as well. We need to keep in mind that the
only right censored points we can have for an item is the last. This is because
it doesn't make any sense to have a right censored point followed by another
event. The same is true for left censored and truncated data. Therefore the
"timeline" for a single item must be coherent for the model to work.

Let's look at how we can use right censoring.

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting
    import numpy as np

    x = [1, 2, 3, 4, 5, 6, 7, 1, 4, 6, 9, 2, 7, 8, 9]
    i = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    c = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]

    model = NonParametricCounting.fit(x, i=i, c=c)
    model.plot()

The fitted model keeps the pieces of the estimate: the distinct observed times
``x`` (event and censoring times), the number of items at risk ``r`` and the
number of events ``d`` at each time, the running MCF ``mcf_hat`` and its
variance ``var``. Item 1 stops being observed at 7, so from time 8 only two
items are at risk:

.. jupyter-execute::

    print("x   :", model.x)
    print("r   :", model.r)
    print("d   :", model.d)
    print("MCF :", model.mcf_hat.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.r[model.x == 7][0] == 3 and model.r[model.x == 8][0] == 2

Let's say this data was for the time, in years,
between repairs on home air conditioners of a specific model. We can then use
this model to estimate the number of repairs we would need on a newly installed
air conditioner. Let's say we wanted to know how many repairs we would expect to see
after 8 years. We can do this by using the ``mcf`` method of the model.

.. jupyter-execute::

    model.mcf([8, 10])

If however, we wanted to know how many repairs were needed after 10 years, we
could not do so since the data only goes up to 9 years: the model returns
``nan`` rather than guess. To address this we would instead need to use a
parametric model.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.x.max() == 9 and np.isnan(model.mcf([10])[0])

If you do know that no more repairs happen after the last observed time up to
some horizon (or simply want the curve held flat there), say so with
``set_support(lower, upper)``. The MCF, and its bounds from ``mcf_cb``, are
then 0 from ``lower`` to the origin (time 0 here), hold the value at the last
observed time up to ``upper``, and are ``nan`` outside ``[lower, upper]``,
for either ``interp``. The bounds must contain the origin and the last
observed time; either may be infinite. ``set_support`` returns the model, and
``to_dict`` saves the bounds with it. The same method on a
``CauseSpecificMCF`` bounds every cause's MCF.

.. jupyter-execute::

    held = NonParametricCounting.fit(x, i=i, c=c).set_support(-5, 12)
    held.mcf([-6, -1, 8, 10, 12, 13])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _m = held.mcf([-6, -1, 8, 10, 12, 13])
    assert np.isnan(_m[[0, -1]]).all() and _m[1] == 0
    assert (_m[3:5] == model.mcf([9])[0]).all()

Confidence bounds come from ``mcf_cb``. By default they are two-sided 95%
bounds, returned as ``[lower, upper]`` columns (the array is a
``ConfidenceBounds``, which also names them: ``bounds.lower`` and
``bounds.upper``, and prints them labelled) and computed on the log scale
so they cannot go negative (``bound_type="plain"`` gives the symmetric
estimate :math:`\pm` *t* standard errors instead); ``bound="lower"`` or
``"upper"`` gives a one-sided bound and ``alpha_ci`` sets the level
(the default 0.05 gives 95% bounds). The variance behind them is the
jackknife one, each item left out in turn, which allows for items differing
in their rates (see :doc:`Recurrent Event Analysis`), with Student's t on
Bell and McCaffrey's count of its degrees of freedom at each age, a number
of the risk sets alone: the items less one where every item is watched
throughout, fewer where the age is reached by a few. That holds its level
with few items far better than the Lawless-Nadeau robust variance with the
normal quantile, which R's ``reda::mcf`` and SurPyval before 0.36 give and
``variance="robust"`` asks for: with 5 items a 95% interval of the robust
kind held 65% to 92% of the time in simulations, the default 93% to 100%.
Where only about a tenth of the items are still watched, the default held
92% to 100% with 5 to 10 items, and over a long stretch watched by 3 or 5
of up to 30 items 94% to 98%; the bounds are pointwise (``mcf_cb``'s notes
give the numbers).
From the first event at which one item alone is still watched the bounds
are NaN, with a warning saying from which age: that item's events tell
nothing of how the items differ, and an interval would keep its width
while the MCF rises on its steps alone. With two items left the count is
about one: the interval held 90% to 100% of the time in the study, but it
is wide and says little; just after the others leave it can be short,
where neither of the two has had an event since.
``mcf_cb(..., method="bootstrap", n_boot=..., random_state=...)`` gives the case bootstrap's
percentile bounds instead: the items are drawn with replacement, each with all its events, and the
MCF refitted to each resample (Cook and Lawless, 2007, section 3.7). ``mcf`` and ``mcf_cb`` also accept
``interp="linear"`` to join the steps with straight lines instead (the
estimate and its bounds both rising from 0 at time 0 to the first event):

.. jupyter-execute::

    print("95% bounds at 6.5  :", model.mcf_cb(6.5).round(2))
    bounds = model.mcf_cb(6.5)
    print("lower, upper at 6.5:", bounds.lower.round(2), bounds.upper.round(2))
    print("90% upper at 6.5   :", model.mcf_cb(6.5, bound="upper", alpha_ci=0.1).round(2))
    print("normal bounds, 6.5 :", model.mcf_cb(6.5, bound_type="plain").round(2))
    print("linear MCF at 6.5  :", model.mcf(6.5, interp="linear").round(3))

The ``NonParametricCounting`` model also supports **left truncation** (delayed
entry): an item that was already in service before observation began only joins
the at-risk set once its entry time is passed (it is observed over
:math:`(t_l, T]`, so an event exactly at its ``tl`` is refused), and events up to
that entry are estimated over a smaller risk set. Pass the entry time with ``tl``, either as
a scalar for every item, as one value per row (the same on every row of an
item) or as one value per item in the sorted order of the item ids:

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting

    x = [2, 3, 5, 3, 4, 6]
    i = [1, 1, 1, 2, 2, 2]
    c = [0, 0, 1, 0, 0, 1]

    model = NonParametricCounting.fit(x, i=i, c=c, tl=1.0)
    model.mcf(4)

An item stays at risk up to the end of its observation, its
end-of-observation (``c=1``) row. Here item 1 is watched until 5, so it is
still at risk at item 2's event at 4 even though its own last event was at 3:

.. jupyter-execute::

    x = [2, 3, 5, 3, 4, 6, 8]
    i = [1, 1, 1, 2, 2, 2, 2]
    c = [0, 0, 1, 0, 0, 0, 1]

    model = NonParametricCounting.fit(x, i=i, c=c)
    print("x :", model.x)
    print("r :", model.r)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.r[model.x == 4][0] == 2

Counts of events (``c=2`` or ``c=-1`` rows) are not yet supported by the
non-parametric risk-set construction; SurPyval raises an error for these
rather than return a wrong MCF. For such data use a parametric intensity
model.

Histories that end in a terminal event
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A machine is repaired until it is scrapped; a patient is readmitted until
death. ``NonParametricCounting`` reads the end of every record as the end of
watching, so it estimates how many events a unit *would* have if it could
not be scrapped. To know how many events units *do* have, scrapped ones
included, with no more after scrapping, use ``TerminalMCF``. It takes one
more column, ``terminal``: 1 on the closing row (``c = 1``) of a unit the
terminal event ended, 0 where watching simply stopped.

Two hundred simulated machines, watched for up to 15 years, in which those
that fail often are also scrapped sooner:

.. jupyter-execute::

    from surpyval.recurrent import JointFrailty, NonParametricCounting, TerminalMCF

    truth = JointFrailty.from_params(
        recurrent=(10.0, 1.2), terminal=(20.0, 1.5), theta=0.5, alpha=1.0
    )
    machines = truth.random(200, end=15.0, random_state=1)
    actual = TerminalMCF.fit(**machines)
    unscrapped = NonParametricCounting.fit(
        machines["x"], i=machines["i"], c=machines["c"]
    )
    print("repairs per machine by 15        :", actual.mcf(15).round(2))
    print("95% bounds                       :", actual.mcf_cb(15).round(2))
    print("the model they were drawn from   :", truth.mcf(15).round(2))
    print("treating scrapping as censoring  :", unscrapped.mcf(15).round(2))
    print("machines not yet scrapped at 15  :", actual.terminal_survival.sf(15).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _b = actual.mcf_cb(15)
    assert _b.lower < truth.mcf(15) < _b.upper < unscrapped.mcf(15)

Which to use:

- **``TerminalMCF``** for what happens to units as they are: the repairs a
  fleet will need, the admissions a group of patients will have. A low
  curve can mean few events or early terminal events, so read it with
  ``terminal_survival``, the Kaplan-Meier estimate of the terminal event.
- **``NonParametricCounting``** where records end for reasons unrelated to
  the unit (the end of the study, units sold), or where the question is the
  rate of events of a unit kept in service and scrapping is independent of
  it.
- **``JointFrailty``** (:doc:`counting/joint_frailty`) to say *how* the
  terminal event depends on the recurrences, to include covariates or to
  look past the data, given a Weibull form for both. It takes the same
  arrays.

- **``GhoshLin``** (:doc:`counting/ghosh_lin`) for the effect of covariates
  on the curve ``TerminalMCF`` estimates, with no form given to it: a worked
  example is on :doc:`Recurrent Event Regression Modelling with SurPyval`.

``mcf_cb``, ``set_support``, ``plot``, delayed entry ``tl`` and saving work as
for ``NonParametricCounting``. ``mcf_diff`` compares two groups' curves, as
in the next section.

Comparing two groups' MCFs
~~~~~~~~~~~~~~~~~~~~~~~~~~

Do the pumps on site A fail more often than those on site B? Do patients
on a new treatment have fewer repeat admissions? Fit one MCF per group and
pass both to :func:`~surpyval.recurrent.mcf_diff`. It gives two answers:

- **how far apart the curves are at each time**: the MCF of group a minus
  the MCF of group b, the extra events per item group a has had by then,
  with a confidence interval at each time;
- **whether the groups' event rates differ over the whole follow-up**: a
  test that adds up, time by time, how much faster one group's MCF
  climbs than the other's, giving more say to the times when both groups
  have many items under observation.

(:func:`~surpyval.recurrent.intervention_test` asks a different question:
whether the same systems changed at an intervention.)

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting, mcf_diff

    # Site A: three pumps watched for 12 months; site B: three for 10.
    a = NonParametricCounting.fit(
        [2, 5, 9, 12, 4, 8, 11, 12, 6, 12],
        i=[1, 1, 1, 1, 2, 2, 2, 2, 3, 3],
        c=[0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
    )
    b = NonParametricCounting.fit(
        [7, 10, 3, 10, 5, 9, 10],
        i=[1, 1, 2, 2, 3, 3, 3],
        c=[0, 1, 0, 1, 0, 0, 1],
    )
    result = mcf_diff(a, b)
    print("difference at 6 and 10 :", result.diff([6, 10]).round(3))
    print("95% interval at 10     :", result.diff_cb(10).round(3))
    print(result)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(result.diff(10) - 2 / 3) < 1e-12
    assert result.p_value > 0.05 and result.tests["linear"]["p_value"] > 0.05
    assert result.tests["constant"]["reference"] == "t"

Here site A has had two-thirds of a failure more per pump than site B by
month 10, but with three pumps per site the interval runs from -1.38 to 2.72
and neither test finds a clear difference (p-values 0.39 and 0.38). Three
pumps a site can be split into two groups of three in only 20 ways, too few
for a permutation p-value below 0.1, so the tests are referred to Student's
t, which holds its level too, and the printout says so. The interval is
wide for the same reason: its standard error is the jackknife one (each
pump left out in turn), and its t has about 3 degrees of freedom. The
interval of R's ``reda::mcfDiff``, ``result.diff_cb(10,
variance="robust")``, runs from -0.40 to 1.73: with three pumps a site it
is too narrow, and says so in a warning. ``result.plot()`` draws the
difference with its interval and a line at zero. The difference stops at the end of the shorter follow-up
(month 10 here): past it one group's MCF is not estimated, so ``diff``
returns NaN.

The formulas. With :math:`\hat M_a` and :math:`\hat M_b` the groups'
Nelson-Aalen MCFs, the difference :math:`\hat M_a(t) - \hat M_b(t)` has
variance :math:`\hat V_a(t) + \hat V_b(t)`, the sum of the groups'
jackknife variances (each item of a group left out in turn; the groups are
independent), and the interval is the difference plus or minus Student's
t, on Satterthwaite's degrees of freedom :math:`(\hat V_a + \hat V_b)^2 /
(\hat V_a^2 / (n_a - 1) + \hat V_b^2 / (n_b - 1))`, standard errors. With
``variance="robust"`` it is the Lawless-Nadeau robust variances and
:math:`\pm z` standard errors, which are too narrow with few items. The
interval is pointwise, one time at a time: scanned over the follow-up for
a time where it leaves out 0, it finds one by chance in many data sets
with no difference (from 4% with 3 items a group to half with 30, the
more times, the more often). Whether the groups differ at all is the
test's answer, which weighs the whole follow-up at once; there is no
simultaneous band. The tests are
the pseudo-score tests of Cook, Lawless and Nadeau (1996). With
:math:`r_a(t), r_b(t)` the items under observation and
:math:`d\hat M(t) = d(t) / r(t)` each MCF's step at :math:`t`,

.. math::
    U = \sum_j w(t_j) \big(d\hat M_a(t_j) - d\hat M_b(t_j)\big),
    \qquad
    w(t) = \frac{r_a(t)\, r_b(t)}{r_a(t) + r_b(t)},

over the times both groups are observed, up to the last such time
:math:`\tau`. ``tests["constant"]`` uses :math:`w` as it is;
``tests["linear"]`` multiplies it by :math:`(\tau - t)/\tau`, giving early
times more weight, which compares the average gap between the curves
rather than the gap at the end. :math:`U` is divided by its robust
standard error: each group's share of its variance is the jackknife one,
the group's part of :math:`U` with each of its items left out in turn, so
it allows for items differing in their rates. Its p-value is the share of
the ways of splitting the items into groups of the same sizes (all of
them up to 10,000, 999 at random past that, ``n_perm=``) whose statistic
is at least as large as the observed one: a permutation test, which holds
its level with few items. ``method="t"`` refers it to Student's t with
Satterthwaite's degrees of freedom instead (with every item watched for
the same time it is Welch's t test of the items' numbers of events), as
the permutation test does where its splits are too few to reach the
level. ``method="chi2"`` is the test as Cook, Lawless and Nadeau published
it: :math:`U^2 / \widehat{Var}(U)` against chi-squared with one degree of
freedom, with the Lawless-Nadeau robust variance (each item's weighted
deviations from its group's steps, summed and squared), or, with
``test_variance="poisson"``, a variance that assumes every item follows
one Poisson process and is too small when they do not. The differences,
their variances and the chi-squared tests match R's ``reda::mcfDiff`` and
``reda::mcfDiff.test``.

The chi-squared test rests on large-sample theory, and with few items its
variance is too small. In simulations of groups that are the same, a 5%
chi-squared test rejected 14% to 21% of the time with 3 items per group, 9%
to 14% with 5, 6% to 9% with 10 and 4.5% to 7% with 30; the permutation
test 1.5% to 6% and the t test 1.5% to 7%, in each of 48 designs
(``surpyval/tests/calibration/test_coverage_mcf_diff.py``). With
``method="chi2"``, below 10 items in either group a warning says so. It
also says so where the items of a group do not differ at all, as in a
group without events: that group's share of the variance is then 0. Where
the items of neither group differ (three machines with three failures each,
against three with none) the whole variance is 0, which does not mean that
the difference is known exactly: the bounds and the p-value are NaN, and
``test_variance="poisson"`` still gives a test if every item of a group has
events at the same rate. The bounds of one group's own MCF, ``mcf_cb``, are
NaN for the same reason at a time by which every item had had the same
number of events, as they are for a single item.

Where a terminal event ends some histories, pass two ``TerminalMCF`` fits.
The null hypothesis is then that units of the two groups have the same mean
number of events by every time of the common follow-up, those that the
terminal event has ended included:

.. jupyter-execute::

    harsh = JointFrailty.from_params(
        recurrent=(10.0, 1.2), terminal=(12.0, 1.5), theta=0.5, alpha=1.0
    ).random(200, end=15.0, random_state=2)
    result = mcf_diff(actual, TerminalMCF.fit(**harsh), random_state=1)
    print(result)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert result.p_value < 0.05

Both groups were simulated with the same rate of repairs in service; in the
second machines are scrapped sooner, and so are repaired fewer times. The
groups can differ in the mean because their rates differ, because their
terminal events do, or both, and the test does not say which: compare the
groups' ``terminal_survival`` too. It also cannot see a difference in the
rates that a difference in the terminal events hides in the mean. The
weight is the same :math:`w` with :math:`r(t) = Y(t) / \hat S(t-)`, the
units at risk over the chance of being without the terminal event, which is
the number of units still followed whether or not it has happened to them.

The tests are the same ones, and there is no Poisson variance. The
permutation test moves whole units between the groups, each with its
events, its terminal event and its time under observation, and estimates
each group's :math:`\hat S` and mean again every time. That treats the
units as exchangeable between the groups where the hypothesis holds, so
the terminal event and the follow-up as alike too: where the means are the
same and those are not, the test is not exact. In simulations with 5 to 20
units a group it held its level there too: a 5% test rejected 4.2% to 5.5%
of the time with a terminal hazard eight times as high in one group, or
one group watched for less time, and 2.6% to 5.4% with groups alike. The
chi-squared test (``method="chi2"``) rejected 11% to 14% with 5 units a group
(``surpyval/tests/calibration/test_coverage_terminal_mcf_diff.py``).

For more than two groups, or groups and other
covariates, use ``GhoshLin``.

Trend tests before fitting
~~~~~~~~~~~~~~~~~~~~~~~~~~

Before choosing a parametric model it is worth asking whether the rate of
events is changing at all. ``laplace`` and ``mil_hdbk_189c`` test the null
hypothesis of a homogeneous Poisson process (no trend) directly on the event
times; no model is fitted. They take the event times ``x``, the item ids
``i`` and the observation end ``T`` — a scalar, one value per item, or a
dict keyed by item. Leave ``T`` out for failure-truncated data, and the last
event of each item is treated as the end of its window. Data in the fitters'
form, ``x``, ``i`` and ``c``, can be passed as they are with ``c=`` by
keyword: an item's ``c = 1`` row ends its window (the third positional
argument is ``T``, so ``laplace(x, i, c)`` raises an error saying so).
Items observed from a later start (delayed entry: records that begin when
monitoring starts, or a unit commissioned during the study) take it as
``tl``, in the same forms as ``T``; each item is then tested on its own
window ``(tl, T]``.

.. jupyter-execute::

    from surpyval.recurrent import laplace, mil_hdbk_189c

    # inter-arrival times shrinking: failures are speeding up
    x = [20, 32, 41, 48, 54, 59, 63, 67, 70, 73, 76, 78, 80, 82, 84]

    print(laplace(x, T=85))
    print()
    print(mil_hdbk_189c(x, T=85, alternative="increasing"))

Both tests find strong evidence of an increasing intensity, so an HPP would be
a poor model. The ``alternative`` argument chooses a two-sided test (the
default) or a one-sided test for ``"increasing"`` (deterioration) or
``"decreasing"`` (reliability growth). The result carries ``statistic``,
``p_value``, ``direction``, ``trend``, ``n_events`` and ``n_systems`` (and
``dof`` for the MIL-HDBK-189C test). ``direction`` is only the way the
statistic points; ``trend`` is the test's conclusion, ``"increasing"`` or
``"decreasing"`` only when ``p_value`` is below the significance level
``alpha_ci`` (default 0.05, set by keyword) and ``"none"`` otherwise:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert laplace(x, T=85).p_value < 0.01
    assert mil_hdbk_189c(x, T=85, alternative="increasing").p_value < 0.01

.. jupyter-execute::

    result = laplace([3, 11, 14, 22, 30, 35], T=40)
    print(result.direction, "/", result.trend, "- p-value", round(result.p_value, 3))

Here the statistic leans (slightly) towards a decreasing rate, but the
p-value is far from small: with six events there is no evidence of any
trend, and ``trend`` is ``"none"``.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert result.direction == "decreasing" and result.trend == "none"
    assert result.p_value > 0.5

With delayed entry each item's events are compared with the centre of its
own window. Here the second item entered the study at 30 and was watched to
80:

.. jupyter-execute::

    x1 = [10, 19, 27, 34, 40, 45, 49, 52, 54]
    x2 = [35, 48, 60, 66, 71, 75, 78]
    result = laplace(x1 + x2, i=[1] * 9 + [2] * 7,
                     T={1: 60, 2: 80}, tl={1: 0, 2: 30})
    print(round(result.statistic, 3), round(result.p_value, 3))

The statistic is the sum of the event times less their null means, 9 x 30
and 7 x 55, over the square root of the summed variances, 9 x 60² / 12 and
7 x 50² / 12. A fitted model's ``trend_test()`` reads each item's entry from
the ``tl`` it was fitted with.

A trend test asks whether the rate changes gradually with age. Whether it
changed at a known time -- a design change or a corrective action -- is
the question of :func:`~surpyval.recurrent.intervention_test`, worked
through in :doc:`Intervention Analysis with SurPyval`.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    hand = (sum(x1) + sum(x2) - 9 * 30 - 7 * 55) / np.sqrt(
        9 * 60**2 / 12 + 7 * 50**2 / 12
    )
    assert abs(result.statistic - hand) < 1e-12

Parametric Recurrent Event Models with Surpyval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Just as is the case with single event survival analysis, non-parametric models
are not always the best choice. In the case of recurrent events, we can use
parametric models to model the number of events at any time. This is done by
assuming a form for the intensity of the process. This also has the same
limitations as per single event survival analysis. That is, given we use a
parametric representation of the intensity we are making assumptions about the
shape of the cumulative intensity function. This allows us to extrapolate
above the highest observed values but may not be a good fit to the data.

Let's fit a parametric model.

.. jupyter-execute::

    from surpyval.recurrent import HPP
    import numpy as np

    x = [1, 2, 3, 4, 5, 6, 7, 1, 4, 6, 9, 2, 7, 8, 9]
    i = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    c = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]

    model = HPP.fit(x, i=i, c=c)
    model.plot()

The plot shows the fitted cumulative intensity (blue) with a shaded 95%
confidence band, over the non-parametric MCF of the data (red steps). This
model is a good fit to the data, although it is just a straight line. But
we can extrapolate above the highest observed value. Let's say we wanted to
know how many events would happen up to "15", we can do this with the ``cif``
method of the model.

.. jupyter-execute::

    model.cif(15)

This means that we would expect to see 7.2 events up to "15" (in whatever units
this model is in): the fitted rate is 12 events in 25 item-time units of
observation, 0.48 per unit. Let's see a different example:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(float(model.cif(15)), 1) == 7.2
    assert c.count(0) == 12 and 7 + 9 + 9 == 25
    assert np.isclose(model.params[0], 12 / 25)

.. jupyter-execute::

    x = [1, 5, 8, 10, 12, 13, 13, 14]
    HPP.fit(x).plot()


This HPP model, in this case, is not a good fit to the data. This is because
the model assumes that the accumulation of events will tend to be a straight
line whereas the data appears to be increasing over time. In this case, we have
made a poor assumption in using the HPP model. Let's try another one.


.. jupyter-execute::

    from surpyval.recurrent import Duane
    x = [1, 5, 8, 10, 12, 13, 13, 14]

    model = Duane.fit(x)
    model.plot()

This is clearly a much better fit. The Duane model is a power law,
:math:`\Lambda(t) = b\,t^{\alpha}`; in SurPyval its ``alpha`` is the exponent
and ``b`` the scale:

.. jupyter-execute::

    model

An exponent above one confirms what the plot shows — events are arriving
faster as time goes on.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.params[0] > 1, model.params

Every fitted intensity model has the same prediction methods: ``cif`` (the
expected number of events by :math:`t`), ``iif`` (the instantaneous event
rate at :math:`t`), ``mcf`` (the same as ``cif`` for these models) and
``inv_cif`` (the time by which a given number of events is expected):

.. jupyter-execute::

    print("expected events by t=20   :", model.cif(20).round(2))
    print("event rate at t=20        :", model.iif(20).round(3))
    print("time of the 12th event    :", model.inv_cif(12).round(2))

Comparing the intensity models on a fleet
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four intensity models serve most fleets: ``HPP`` (constant rate), ``CrowAMSAA`` and
``Duane`` (the power law, in two parameterisations) and ``CoxLewis`` (a
log-linear intensity). To see how they compare, let's make data where we
know the answer. ``from_params`` builds a model from known parameters, and
``time_terminated_simulation_data`` simulates items from it, each observed
until ``T`` (the simulated data ends every item with a ``c=1`` row at ``T``).
Here four systems follow a Crow-AMSAA process with :math:`\alpha = 8` and
:math:`\beta = 1.6` and are watched for 50 hours:

.. jupyter-execute::

    from surpyval.recurrent import HPP, CrowAMSAA, Duane, CoxLewis
    import numpy as np

    true_model = CrowAMSAA.from_params([8.0, 1.6])
    data = true_model.time_terminated_simulation_data(50, items=4, random_state=49)
    x, i, c = data.x, data.i, data.c
    print("events per system:", [int((c[i == k] == 0).sum()) for k in (1, 2, 3, 4)])

Now fit each model and compare the information criteria (``aic()`` and
``bic()``, methods as on every fitted model; lower is better):

.. jupyter-execute::

    fits = {m.name: m.fit(x, i, c) for m in (HPP, CrowAMSAA, Duane, CoxLewis)}
    for name, fit in fits.items():
        print(f"{name:28s} AIC {fit.aic():7.2f}   params {fit.params.round(3)}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _aic = {k: f.aic() for k, f in fits.items()}
    assert max(_aic, key=_aic.get) == "Homogeneous Poisson Process"
    assert np.isclose(_aic["Crow-AMSAA"], _aic["Duane"])
    assert _aic["Crow-AMSAA"] < _aic["Cox-Lewis"] < _aic["Crow-AMSAA"] + 2
    _a, _b = fits["Crow-AMSAA"].params
    assert round(_a, 1) == 8.4 and round(_b, 1) == 1.6, (_a, _b)
    _alpha_d, _b_d = fits["Duane"].params
    assert np.isclose(_alpha_d, _b, rtol=1e-4)
    assert np.isclose(_b_d, _a ** -_b, rtol=1e-3)

Several lessons are in this small table:

- The HPP is clearly worst: the data has a trend.
- Crow-AMSAA recovers the true parameters well (roughly 8.4 and 1.6) and has
  the lowest AIC.
- Duane has *exactly* the same AIC as Crow-AMSAA. It is the same power-law
  process: its ``alpha`` equals Crow-AMSAA's ``beta``, and its ``b`` equals
  :math:`\alpha_{CA}^{-\beta_{CA}}`.
- Cox-Lewis is not far behind. Over the observed 50 hours the two shapes are
  hard to tell apart — but they disagree badly beyond it:

.. jupyter-execute::

    ca, cl = fits["Crow-AMSAA"], fits["Cox-Lewis"]
    t = np.array([50.0, 100.0])
    print("Crow-AMSAA expected events :", ca.cif(t).round(1))
    print("Cox-Lewis  expected events :", cl.cif(t).round(1))
    print("true model                 :", true_model.cif(t).round(1))

Both models agree at 50 hours, where there is data, and differ by a large
margin at 100 hours. Extrapolation is only as good as the assumed shape, so
check any long-range forecast against more than one plausible model.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(ca.cif(50.0) - cl.cif(50.0)) < 0.5
    assert cl.cif(100.0) > 1.5 * ca.cif(100.0)

A rate that falls and rises again
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each of these models can only rise or only fall. A machine often has early
faults that thin out, a quiet middle life, and then wear. ``SplineNHPP`` lets
the data give the shape: the log of the cumulative intensity is a restricted
cubic spline in the log of time, with as many knots as you ask for between the
first and the last failure. Six machines, each watched for 1,000 hours:

.. jupyter-execute::

    from surpyval.recurrent import SplineNHPP

    x_b = [5, 21, 402, 811, 958, 1000, 12, 95, 733, 902, 1000,
           2, 48, 640, 871, 989, 1000, 31, 150, 780, 940, 1000,
           9, 60, 550, 850, 1000, 17, 270, 700, 925, 975, 1000]
    i_b = [1] * 6 + [2] * 5 + [3] * 6 + [4] * 5 + [5] * 5 + [6] * 6
    c_b = [int(t == 1000) for t in x_b]

    spline = SplineNHPP(knots=2).fit(x_b, i_b, c_b)
    power = CrowAMSAA.fit(x_b, i_b, c_b)
    t = [10, 50, 200, 500, 900]
    print("failures per 1,000 hours at", t)
    print("  spline    :", (1000 * spline.iif(t)).round(1))
    print("  power law :", (1000 * power.iif(t)).round(1))

The spline's rate falls from about 37 to about 1 failure per 1,000 hours and
rises again to about 5. The power law sees only the average of the two.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _r = 1000 * spline.iif([10, 200, 900])
    assert _r.round(0).tolist() == [37.0, 1.0, 5.0], _r
    _p = power.iif(t)
    assert np.all(np.diff(_p) < 0) or np.all(np.diff(_p) > 0)

With no interior knots ``SplineNHPP`` *is* the power law. How many to use is
your choice; ``compare`` fits a few numbers and lists their AIC:

.. jupyter-execute::

    print(SplineNHPP.compare(x_b, i_b, c_b, knots=(0, 1, 2, 3)).round(1))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _table = SplineNHPP.compare(x_b, i_b, c_b, knots=(0, 1, 2, 3))
    assert _table["aic"][2] < _table["aic"][0] - 10
    assert abs(_table["aic"][3] - _table["aic"][2]) < 2

Two knots do much better than none, and a third adds little. Three
cautions:

- The bounds are given the knots, their number and their places. After
  choosing the number from the same data they are somewhat too narrow.
- Too many knots for the data can give a curve that falls in a gap between
  failures, which a cumulative intensity cannot do. The fit then refuses and
  asks for fewer.
- Beyond the last failure the curve goes on as a power law, at the slope that
  the last few failures happened to have. ``forecast`` and
  ``expected_events`` warn when they go there; compare such a forecast with a
  simpler model's.

``SplineNHPP`` takes late entry, counts between inspections and ``frailty=``
as the others do, and is a ``baseline=`` of ``ProportionalIntensityNHPP``. It
has no ``fit_bayes``, no least squares and no ``time_to_intensity`` (a rate
that falls and rises can pass a target twice), and says so when asked.

Delayed entry and right truncation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose monitoring of the same fleet only started some time after the systems
entered service: two were watched from new, two from 20 hours and two from 30
hours, so failures before those times were never recorded. We simulate six
systems from the true model and delete what monitoring would have missed. The
entry time goes in ``tl``, one value per row:

.. jupyter-execute::

    full = true_model.time_terminated_simulation_data(50, items=6, random_state=48)
    entry = {1: 0.0, 2: 0.0, 3: 20.0, 4: 20.0, 5: 30.0, 6: 30.0}
    seen = np.array([t >= entry[k] for t, k in zip(full.x, full.i)])
    x_d, i_d, c_d = full.x[seen], full.i[seen], full.c[seen]
    tl_d = np.array([entry[k] for k in i_d])
    print("failures recorded:", int((c_d == 0).sum()), "of", int((full.c == 0).sum()))

    print("fit with tl     :", CrowAMSAA.fit(x_d, i_d, c_d, tl=tl_d).params.round(3))
    print("tl ignored      :", CrowAMSAA.fit(x_d, i_d, c_d).params.round(3))
    print("all failures    :", CrowAMSAA.fit(full.x, full.i, full.c).params.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _with = CrowAMSAA.fit(x_d, i_d, c_d, tl=tl_d).params
    _all = CrowAMSAA.fit(full.x, full.i, full.c).params
    assert np.all(np.abs(_with / _all - 1) < 0.05), (_with, _all)
    assert round(CrowAMSAA.fit(x_d, i_d, c_d).params[1], 1) == 2.3

With ``tl`` the likelihood only integrates each system's intensity from its
entry time, and the estimates are close to those from the complete record
(the true values are 8 and 1.6). Ignoring the delayed entry treats the
unmonitored early hours as hours without failures, which invents a strong
wear-out trend (``beta`` about 2.3). The non-parametric MCF corrects for
delayed entry through its risk set in the same way:

.. jupyter-execute::

    t = [10, 25, 50]
    print("MCF with tl :", NonParametricCounting.fit(x_d, i_d, c_d, tl=tl_d).mcf(t).round(2))
    print("tl ignored  :", NonParametricCounting.fit(x_d, i_d, c_d).mcf(t).round(2))
    print("true model  :", true_model.cif(t).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _truth = true_model.cif(t)
    _with = NonParametricCounting.fit(x_d, i_d, c_d, tl=tl_d).mcf(t)
    _without = NonParametricCounting.fit(x_d, i_d, c_d).mcf(t)
    assert np.all(np.abs(_with - _truth) < np.abs(_without - _truth))

**Right truncation** is a selection: the data hold only the systems that
failed by ``tr``, as a repair database holds only the units that came in.
Here 200 systems are simulated, each watched to 50 hours, and only those with
a failure by 10 hours are kept. Fitted as they are, the kept systems look
less reliable than the fleet, since the ones that did not fail early are
missing; with ``tr=10`` each system's likelihood is divided by the chance it
failed by then, and the estimates come back to the fleet's:

.. jupyter-execute::

    fleet = true_model.time_terminated_simulation_data(50, items=200, random_state=7)
    failed_by_10 = {
        k for k in np.unique(fleet.i)
        if ((fleet.i == k) & (fleet.c == 0) & (fleet.x <= 10)).any()
    }
    kept = np.isin(fleet.i, list(failed_by_10))
    x_s, i_s, c_s = fleet.x[kept], fleet.i[kept], fleet.c[kept]
    print("systems kept      :", len(failed_by_10), "of 200")
    print("fit with tr=10    :", CrowAMSAA.fit(x_s, i_s, c_s, tr=10.0).params.round(3))
    print("selection ignored :", CrowAMSAA.fit(x_s, i_s, c_s).params.round(3))
    print("whole fleet       :", CrowAMSAA.fit(fleet.x, fleet.i, fleet.c).params.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _with = CrowAMSAA.fit(x_s, i_s, c_s, tr=10.0).params
    _without = CrowAMSAA.fit(x_s, i_s, c_s).params
    assert abs(_with[0] - 8) < abs(_without[0] - 8)

The end of an item's observation is never ``tr``: it is a ``c=1`` row (or
the item's last event), and ``tr`` may come before or after it.

Interval-counted (grouped) data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sometimes the exact event times are unknown and only the number of events
between inspections is recorded. Give each inspection interval as an
``[start, end]`` pair in ``x`` with ``c=2``, and the number of events found
in ``n`` (0 for an inspection that found none). A count of events since new up to a time can be given as a
left-censored row (``c=-1``). The HPP and NHPP models accept these rows,
alone or mixed with exact events (when mixing, write an exact event at
:math:`t` as the pair ``[t, t]`` with ``c=0``, and the end of observation as
``[T, T]`` with ``c=1``):

.. jupyter-execute::

    from surpyval.recurrent import CrowAMSAA, HPP

    # two systems inspected every 10 hours; n is the number of events found
    x = [[0, 10], [10, 20], [20, 30], [30, 40]] * 2
    n = [2, 3, 5, 6, 1, 4, 4, 7]
    i = [1, 1, 1, 1, 2, 2, 2, 2]
    c = [2] * 8

    grouped = CrowAMSAA.fit(x, i=i, c=c, n=n)
    print("Crow-AMSAA params :", grouped.params.round(3))
    print("HPP rate          :", HPP.fit(x, i=i, c=c, n=n).params.round(3))

The HPP rate is the total count divided by the total observed time
(32 events in 80 system-hours). The residual diagnostics shown below need exact
event times, so they are not available for grouped data.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert sum(n) == 32
    assert np.isclose(HPP.fit(x, i=i, c=c, n=n).params[0], 32 / 80)

Counts at inspections (panel counts)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When each unit is inspected at its own times and only the number of events
since the previous inspection is recorded -- pumps checked every few hundred
hours, with the failures found at each check counted; patients seen at
clinic visits, with the new tumours counted -- the data are *panel counts*.
Many inspections find nothing, and those zeros matter: they say no events
happened in the interval. ``PanelCountMCF`` estimates the mean cumulative
function (the expected number of events per unit by each time) from such
data without assuming a process or a shape; the theory is in
:doc:`Recurrent Event Analysis` (Panel Counts). The data are one row per
inspection: the unit, the inspection time (from the start of the unit's
observation) and the count since the previous inspection.

Here, 40 pumps are inspected every 300 to 900 hours over their first 5000
hours of service:

.. jupyter-execute::

    import numpy as np
    import pandas as pd
    from surpyval.recurrent import PanelCountMCF

    # Failures of each pump follow a power law (mean (t / 1000)^1.4), faster
    # on some pumps than others; only the counts found at inspections are kept
    pump_rng = np.random.default_rng(7)
    pump_rows = []
    for pump in range(40):
        pump_rate = pump_rng.gamma(2.0, 0.5)
        failures = np.cumsum(pump_rng.exponential(size=50)) / pump_rate
        failures = 1000 * failures ** (1 / 1.4)
        hours, seen = 0.0, 0
        while True:
            hours += pump_rng.uniform(300, 900)
            if hours > 5000:
                break
            found = int(np.sum(failures <= hours)) - seen
            seen += found
            pump_rows.append((pump, round(hours), found))
    pump_log = pd.DataFrame(pump_rows, columns=["pump", "hours", "found"])
    print(pump_log.head(5))

    pump_mcf = PanelCountMCF.fit_from_df(
        pump_log, "hours", "found", i_col="pump", unit="hours"
    )
    pump_mcf

The estimate is a non-decreasing step function with a step only where the
data say the mean can change. Its bounds resample whole pumps and refit
(the bootstrap), so they do not assume the pumps share one rate:

.. jupyter-execute::

    t_query = [1000, 2500, 4500]
    print("MCF   :", pump_mcf.mcf(t_query).round(2))
    print("bounds:", pump_mcf.mcf_cb(t_query, n_boot=200, random_state=1).round(2).tolist())

The default estimator is the maximum likelihood one (Wellner and Zhang);
``how="pseudo"`` gives the isotonic regression of the cumulative counts
(Sun and Kalbfleisch), which is exact and fast but uses the data less
fully when units are inspected at different times. The same counts fit a
parametric model through the grouped-count likelihood: each inspection
interval is a ``[previous, this]`` pair with ``c=2``, and a count of 0 is
allowed there:

.. jupyter-execute::

    from surpyval.recurrent import CrowAMSAA

    pump_pseudo = PanelCountMCF.fit_from_df(pump_log, "hours", "found", i_col="pump", how="pseudo")
    pump_log = pump_log.sort_values(["pump", "hours"])
    pump_start = pump_log.groupby("pump")["hours"].shift(fill_value=0)
    pump_ca = CrowAMSAA.fit(
        np.c_[pump_start, pump_log["hours"]], i=pump_log["pump"], c=np.full(len(pump_log), 2), n=pump_log["found"]
    )
    print("pseudo-likelihood MCF:", pump_pseudo.mcf(t_query).round(2))
    print("Crow-AMSAA            :", pump_ca.cif(t_query).round(2), "shape", pump_ca.params[1].round(2))

The parametric fit assumes the counts are Poisson; here the pumps differ
in their rates, so its bounds would be too narrow, while the shape of the
curve agrees with the non-parametric estimate.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (pump_log["found"] == 0).any()
    assert np.all(np.diff(pump_mcf.mcf_hat) >= 0)
    assert abs(pump_ca.params[1] - 1.4) < 0.3

**Covariates: the proportional means model.** ``PanelCountRegression``
fits :math:`E[N(t) \mid Z] = \Lambda_0(t) e^{\beta' Z}`, with the
baseline left unspecified, by the pseudo-likelihood (the default, R
``spef``'s ``"MPL"``) or the likelihood. :math:`e^{\beta}` is the ratio of
the expected counts at every time. Here a simulated clinic-visit study:
120 patients, about half on a treatment that truly halves the expected
number of new lesions (:math:`\beta = \ln 0.5 \approx -0.69`), each seen
at visits one to six months apart for three years, with the new lesions
counted at each visit, and patients differing in their underlying rates:

.. jupyter-execute::

    from surpyval.recurrent import PanelCountRegression

    clinic_rng = np.random.default_rng(11)
    clinic_rows = []
    for patient in range(120):
        treated = int(clinic_rng.random() < 0.5)
        rate = 0.15 * clinic_rng.gamma(2.0, 0.5) * 0.5**treated  # per month
        month = 0
        while True:
            gap = int(clinic_rng.integers(1, 7))
            if month + gap > 36:
                break
            month += gap
            clinic_rows.append(
                (patient, month, clinic_rng.poisson(rate * gap), treated)
            )
    clinic = pd.DataFrame(
        clinic_rows, columns=["patient", "month", "new_lesions", "treated"]
    )

    clinic_model = PanelCountRegression.fit_from_df(
        clinic, "month", "treated", "new_lesions", i_col="patient"
    )
    print(clinic_model)
    print("ratio of expected lesions, treated / untreated:",
          np.exp(clinic_model.params[0]).round(3))
    print("95% bootstrap interval for beta:",
          clinic_model.param_cb("treated", n_boot=200, random_state=1).round(3))

The estimated ratio is close to the true 0.5, and its interval comes from
resampling whole patients, so it allows for patients differing in their
rates. ``how="MLE"`` uses the counts in each interval rather than
their running totals; the two estimators agree when the model holds and
the visit times carry no information about the counts, and differ in how
they weight the visits. Standard errors and intervals for either come
from the same bootstrap (``standard_errors``, ``param_cb``, ``mcf_cb``).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(clinic_model.params[0] - np.log(0.5)) < 0.35

**Counts split by failure mode.** Where each count says how many events
were of each cause, ``CauseSpecificPanelCountMCF`` estimates every cause's
mean cumulative function, and ``CauseSpecificPanelCountRegression`` fits
the proportional means model to every cause, with its own baseline and
coefficients. The data have one row per inspection *and cause*, with the
cause in ``e``. Here 60 simulated pumps are inspected at their own times
for seal and motor failures; one factor a pump makes its failures of both
kinds more or less frequent, and harsh service (every other pump) triples
the seal failures and does nothing to the motors:

.. jupyter-execute::

    from surpyval.recurrent import (
        CauseSpecificPanelCountMCF, CauseSpecificPanelCountRegression
    )

    mode_rng = np.random.default_rng(5)
    mode_rows = []
    for pump in range(60):
        harsh = pump % 2
        factor = mode_rng.gamma(2.0, 0.5)
        visits = np.sort(mode_rng.choice(np.arange(1, 25), 4, replace=False))
        gaps = np.diff(np.r_[0, visits])
        seal = mode_rng.poisson(factor * 0.05 * 3**harsh * gaps)
        motor = mode_rng.poisson(factor * 0.06 * gaps)
        for month, s, m in zip(visits, seal, motor):
            mode_rows.append((pump, month, harsh, s, m))
    checks = pd.DataFrame(
        mode_rows, columns=["pump", "month", "harsh", "seal", "motor"]
    )
    # One row per inspection and cause
    checks = checks.melt(
        ["pump", "month", "harsh"], var_name="mode", value_name="found"
    )
    modes_mcf = CauseSpecificPanelCountMCF.fit_from_df(
        checks, "month", "found", i_col="pump", e_col="mode"
    )
    print(modes_mcf)
    print("seal, motor and total by month 20:",
          modes_mcf.mcf(20, "seal").round(2),
          modes_mcf.mcf(20, "motor").round(2),
          modes_mcf.total_mcf(20).round(2))
    print("95% bounds on the total:",
          modes_mcf.total_mcf_cb(20, n_boot=300, random_state=1).round(2))

    modes_reg = CauseSpecificPanelCountRegression.fit_from_df(
        checks, "month", "harsh", "found", i_col="pump", e_col="mode"
    )
    table = modes_reg.coefficients(n_boot=300, random_state=1)
    table.filter(like="exp(coef)").round(2)

What to know about these two models:

- **An inspection with no row for a cause is refused.** The count is most
  likely 0, but it could be a row that was forgotten, which would lower
  that cause's mean without a word. Give every inspection a row for every
  cause (``n = 0`` where none was found), or, for an inspection that found
  nothing at all, one row with ``n = 0`` and no cause. If the log lists
  only what was found and every cause was looked for each time, say so
  with ``unlisted="zero"``. A cause that was *not* looked for at an
  inspection has an unknown count, not 0: fit ``PanelCountMCF`` to that
  cause's own inspections.
- **Events of unknown cause are refused.** Give them a label of their own,
  such as ``"unknown"``: the total then counts them, and each named
  cause's mean is of the events known to be its own.
- **Each cause's estimate is the single-cause fit of its own counts**
  (``models[cause]``), whether or not the causes are independent.
- **The causes of one unit are correlated**, so the bounds on the total
  (``total_mcf_cb``, ``total_cif_cb``) resample whole units with all their
  causes, and a comparison of two causes should too: ``bootstrap`` returns
  every cause's refit to each resample.
- **The total is the sum of the causes' estimates.** Where all units are
  inspected at the same times it is ``PanelCountMCF`` of the counts added
  over the causes; otherwise the two can differ a little, as each fit makes
  its own estimate non-decreasing.

The ratio of the harsh effect on seals to that on motors, from the joint
refits:

.. jupyter-execute::

    betas, _ = modes_reg.bootstrap(300, random_state=1)
    motor, seal = 0, 1  # the order of modes_reg.event_types
    ratio = np.exp(betas[:, seal, 0] - betas[:, motor, 0])
    print(np.nanquantile(ratio, [0.025, 0.975]).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert modes_reg.event_types == ["motor", "seal"]
    assert abs(modes_reg.models["seal"].params[0] - np.log(3)) < 0.6
    assert abs(modes_reg.models["motor"].params[0]) < 0.6
    assert np.nanquantile(ratio, 0.025) > 1

Least squares, and models from parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The NHPP models (``CrowAMSAA``, ``Duane``, ``CoxLewis``) are fitted by maximum
likelihood by default, with the search started from a least-squares fit
(``init`` starts it from values of your own instead). ``how="MSE"`` stops at
that least-squares fit of the cumulative intensity to the non-parametric MCF,
which takes late entry (``tl``), places a count in an interval (``c = 2``)
at the interval's midpoint, and has no place for right truncation (``tr``) or
left-censored counts (``c = -1``): those are refused. It has no likelihood,
so AIC, standard errors and confidence bounds are not available for such a fit
(the ``HPP`` is fitted by maximum likelihood only):

.. jupyter-execute::

    x, i, c = data.x, data.i, data.c
    mse = CrowAMSAA.fit(x, i, c, how="MSE")
    print("MSE params:", mse.params.round(3))
    print("MLE params:", ca.params.round(3))
    try:
        mse.aic()
    except ValueError as err:
        print(err)

Data with no best fit
~~~~~~~~~~~~~~~~~~~~~

On some data no parameters are the best: the fit keeps improving as one of
them runs off to 0 or to infinity. Such data are refused before the search,
with the reason and what to do instead (:doc:`Proof Record` has the condition
for every model, with data on either side of it). With exact event times
(``c = 0`` and ``c = 1`` rows):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Model
     - Maximum likelihood has no answer when
   * - ``HPP``
     - there is no event
   * - ``CrowAMSAA``, ``Duane``
     - every event is at the latest time any item was watched to; or no
       item was watched from time 0, and the events come so soon after the
       start that a power law falls too slowly to follow them
   * - ``CoxLewis``
     - every event is at the latest time any item was watched to, or every
       event is at the earliest
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``
     - the events come no earlier, on average, than they would at a
       constant rate (for the last two, a rate rising in proportion to
       time)
   * - ``MusaOkumoto``
     - no curve of the model is more likely than a constant rate or, where
       no item was watched from time 0, a rate that falls as ``1 / t``: it
       is fitted, and then compared with them
   * - ``CrowAMSAADiscrete``
     - every failure is in the first configuration, or every one in the
       last

Counts over intervals say less. The models above but ``HPP`` are refused where
every event was counted in the first interval watched, or every one in the
last, and where there is one interval only, which any shape fits equally.
``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects`` are refused on the
events' average time where all the items were watched over the same time, and
with watches of different lengths only where no curve is more likely than the
constant (or rising) rate. Other counts are fitted, and the fit compared with
what the model tends to as its parameters run off. Where it is no more likely
than that, it warns "No finite maximum" and says so in ``model.maximum``: its
parameters are only where the search stopped. ``InflectionS`` is compared so
with exact times too: with ``b`` next to 0 and ``psi`` next to -1 it tends to
the curve ``c x / (k + x)``, which can be more likely than any of its own.

``how="MSE"`` has rules of its own, because it fits a curve to the MCF and
does not look at the likelihood. None of these models has a closest curve
where the MCF is the same at every time in the data (no event comes after
the first of them), and ``CrowAMSAA``, ``Duane`` and ``CoxLewis`` have none
where it is 0 until the last time. The growth models are also refused where
no curve is closer than a straight line (a parabola, for
``YamadaDelayedS`` and ``RayleighDefects``). So data can have a fit by one
method and not by the other:

.. jupyter-execute::

    print(CrowAMSAA.fit([4, 9], c=[0, 1]).params.round(3))
    try:
        CrowAMSAA.fit([4, 9], c=[0, 1], how="MSE")
    except ValueError as err:
        print(err)

With priors on the parameters, ``fit_bayes`` has an answer on any of these
data: the priors hold what the data leave open.

A bootstrap can draw such data from a fit that is itself sound. Its refits of
``CrowAMSAA``, ``Duane`` and ``CoxLewis`` to them are kept where their search
stopped, so that they count toward the end of the interval that they ran to,
and one warning says how many there were.

Models from parameters
~~~~~~~~~~~~~~~~~~~~~~

``from_params`` (on ``HPP``, ``CrowAMSAA`` and every other intensity model)
builds a model from known parameters without any data. It
predicts and simulates like a fitted model, but has no likelihood or data, so
inference, diagnostics and ``plot`` are not available. Each model's summary
says how it was obtained (``Fitted by : MLE``, ``MSE ...`` or ``given
parameters``):

.. jupyter-execute::

    from surpyval.recurrent import HPP

    HPP.from_params([0.5])

Simulating from a fitted model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Any intensity model — fitted, or built with ``from_params`` — can simulate new
items. There are four methods. The ``..._data`` versions return the simulated
events themselves (with ``x``, ``i``, ``c`` and ``n`` attributes), ready to be
refitted; the others return the non-parametric MCF of the simulated items:

- ``time_terminated_simulation(T, items)`` /
  ``time_terminated_simulation_data(T, items)`` watch each item until time
  ``T``;
- ``count_terminated_simulation(events, items)`` /
  ``count_terminated_simulation_data(events, items)`` watch each item until
  it has had ``events + 1`` events (the extra event closes the window). The
  MCF version keeps only the part of the curve below ``events``, where it is
  not yet distorted by the items dropping out. A model whose intensity
  falls away fast enough that its expected number of events over all time,
  ``cif(inf)``, is finite (a ``CoxLewis`` with ``beta < 0``) raises a
  ``ValueError``: an item may never have that many events, so use the
  time-terminated versions for it.

Pass ``random_state`` for a reproducible result. The time-terminated versions also
take ``tol`` and ``max_events``: a sequence whose events pile up before ``T`` (a
process heading for an asymptote: 50 events in a row that do not move the time at
all in double precision) or that reaches ``max_events`` events before it is
stopped at its last event, with a warning. With a ``tol``, in the model's unit
of time, a sequence also stops at its first gap below it. Simulation is a good way to check
that a model does what you think, or to see how much data you need to
estimate it — here, how precisely one system watched for 50 hours pins down
the shape parameter:

.. jupyter-execute::

    betas = []
    for seed in range(20):
        sim = true_model.time_terminated_simulation_data(50, items=1, random_state=seed)
        betas.append(CrowAMSAA.fit(sim.x, sim.i, sim.c).params[1])
    print("beta estimates from one system: %.2f to %.2f" % (min(betas), max(betas)))

A single system gives only a rough idea of the shape; the four-system fleet
above did much better.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert max(betas) - min(betas) > 1, betas

Expected counts and prediction intervals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fitted ``cif`` is the *expected* number of events. Its uncertainty,
from the uncertainty in the parameters, is given by ``cif_cb`` (see the next
section). But the *actual* number of events in a future period is random even
if the model is exactly right: for a Poisson process the count in
:math:`(t_1, t_2]` is Poisson distributed with mean
:math:`\Lambda(t_2) - \Lambda(t_1)`. :func:`surpyval.forecast` gives the
expected count from each unit's current age and the prediction interval of the
fleet's count, for one horizon or the end of each period. How many failures
should the systems in our fleet expect in their next 10 hours, each from 50 to
60, and in each 5-hour half?

.. jupyter-execute::

    import surpyval as surv

    fleet = surv.forecast(ca, age=[50, 50, 50, 50], horizon=[5, 10],
                          alpha_ci=0.1)
    print(fleet)
    print("each system, by 60 hours:", fleet.per_unit[:, -1].round(2))

For a fitted model ``age`` can be left out: the units are then the fitted
items, each from the end of its own observation (and, for a
proportional-intensity model, with its own covariates). ``per_unit`` holds
each unit's expected count (``unit_expected`` times ``n``, the units at each
age), and ``probability`` its chance of at least one failure. Because counts
are whole numbers the interval covers *at least* 90%.

The interval carries the uncertainty of the fitted parameters as well as the
count's: the expected count's logarithm is taken as normal about its estimate,
with its delta-method standard error, and the count as Poisson given it.
``uncertainty=None`` takes the parameters as exact, and gives the Poisson
interval of the expected count. That one is too narrow with little data, and
the more the further ahead: of the 90% intervals of a Crow-AMSAA fleet's
failures one test length ahead (from 4 to 55 failures seen), it held 56% to
59%, the default 94% to 95%.

.. jupyter-execute::

    known = surv.forecast(ca, age=[50, 50, 50, 50], horizon=[5, 10],
                          alpha_ci=0.1, uncertainty=None)
    print("by 60 hours, parameters taken as exact:", known.lower[-1], "to",
          known.upper[-1], "; with their uncertainty:", fleet.lower[-1], "to",
          fleet.upper[-1])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    from scipy.stats import poisson

    expected = float(ca.cif(60) - ca.cif(50))
    assert np.isclose(fleet.per_unit[0, -1], expected)
    assert np.allclose(fleet.expected, known.expected)
    assert fleet.uncertainty == "fit"
    assert known.upper[-1] == poisson.ppf(0.95, 4 * expected)
    _cover = poisson.cdf(known.upper[-1], 4 * expected) - poisson.cdf(
        known.lower[-1] - 1, 4 * expected
    )
    assert _cover >= 0.9, _cover
    assert np.all(fleet.lower <= known.lower)
    assert np.all(fleet.upper >= known.upper)

Units that differ: a shared frailty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Poisson process fitted to a fleet says that every unit has the same
intensity, so that their counts differ only by chance. Units of one kind
usually differ by more than that: some simply fail more often, for reasons
no covariate records. Fitting the plain model to such a fleet gets the
average intensity about right, but its standard errors and its forecast
intervals are too narrow.

``frailty="gamma"`` (or ``"lognormal"``) on ``CrowAMSAA.fit``, ``Duane.fit``,
``CoxLewis.fit``, the other intensity models' but ``HPP``'s, and
``ProportionalIntensityNHPP.fit`` gives each unit an
unobserved factor ``u`` on its intensity, :math:`u \lambda(t)`, drawn from a
distribution with mean 1 and variance ``theta`` (for the log-normal,
``log u`` is normal with variance ``theta``). ``theta`` is estimated with the
intensity's parameters; ``theta = 0`` is the model without frailty. Six
pumps watched for 60 hours, with between 1 and 11 failures each:

.. jupyter-execute::

    import numpy as np
    import surpyval as surv
    from surpyval.recurrent import CrowAMSAA

    counts = np.array([1, 1, 2, 3, 8, 11])
    x_f = np.concatenate(
        [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
    )
    i_f = np.repeat(np.arange(1, 7), counts + 1)
    c_f = (x_f == 60).astype(int)

    plain = CrowAMSAA.fit(x_f, i_f, c_f)
    frail = CrowAMSAA.fit(x_f, i_f, c_f, frailty="gamma")
    print(frail)
    print(frail.frailty_test())
    print("standard error of alpha:",
          plain.standard_errors()[0].round(2), "without,",
          frail.standard_errors()[0].round(2), "with the frailty")

``frailty_test()`` is the likelihood-ratio test of ``theta = 0``: do the units
differ by more than Poisson counts would? (``theta = 0`` is on the edge of
its range, so the p-value is half the usual chi-square tail.) Where the
estimate is 0 the fit warns, and is the plain fit.

``frailties()`` gives each unit's predicted frailty: its observed count over
its expected one, shrunk towards 1, with an interval. ``cif``, ``iif`` and
``mcf`` are for the population by default and for a unit of known frailty
with ``frailty=``:

.. jupyter-execute::

    table = frail.frailties()
    print(table.round(2))
    print("expected failures by 60 hours: a typical unit",
          frail.mcf(60).round(2), "; pump 6",
          frail.mcf(60, frailty=table["frailty"][6]).round(2))

The forecast of a frailty model carries that spread. With ``age`` left out it
forecasts the fitted units, each with the frailty its own history suggests;
with ``age`` it forecasts new units, whose frailties are unknown (their
counts are then negative binomial for the gamma frailty, not Poisson):

.. jupyter-execute::

    print(frail.forecast(horizon=30))
    new = frail.forecast(horizon=60, age=[0.0])
    old = surv.forecast(plain, horizon=60, age=[0.0])
    print("one new pump's failures in 60 hours:",
          new.lower, "to", new.upper, "; the plain fit says",
          old.lower, "to", old.upper)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert frail.maximum == "not proven" and frail.theta > 0.3
    assert frail.frailty_test()["p"].iloc[0] < 0.01
    assert frail.standard_errors()[0] > plain.standard_errors()[0]
    assert table["frailty"][6] > 2 and table["frailty"][1] < 0.5
    assert new.upper[0] > old.upper[0]

Units that share a frailty (the pumps of one site) are named with
``cluster``: ``{unit: cluster}``, or one label per row. The fit needs at
least two clusters and the time of every failure (counts between inspections
are fitted by ``PanelCountRegression``), without right truncation, by maximum
likelihood. ``cif_cb``, ``iif_cb``, ``mcf_cb`` and ``param_cb`` give the
delta method's bounds, the likelihood ratio's (``method="lr"``) and the
cluster bootstrap's (``method="bootstrap"`` or ``"bca"``: the clusters
resampled, each copy with a frailty of its own). The plain fits' residual diagnostics and
``diagnose()`` assume Poisson counts and are not offered on the frailty fit;
compare the two fits with ``frailty_test()`` and ``aic()``. The forecast
interval of a gamma frailty carries the fitted parameters' uncertainty, as the
Poisson one does (``uncertainty=None`` takes them as exact); a log-normal
frailty's takes them as exact, with a warning that says so. See
:doc:`counting/shared_frailty`.

Where the units differ *and* so do the sites they stand on, one frailty is
not enough: one per unit ignores that neighbours are alike, and one per site
that they are not the same. ``nested=True`` gives each unit its own frailty
within its site's. Here are fifteen pumps on five sites:

.. jupyter-execute::

    counts = np.array([1, 4, 0, 3, 9, 2, 12, 5, 21, 4, 1, 7, 26, 9, 15])
    x_n = np.concatenate(
        [np.r_[60 * (np.arange(n) + 0.5) / max(n, 1), 60] for n in counts]
    )
    i_n = np.repeat(np.arange(1, 16), counts + 1)
    c_n = (x_n == 60).astype(int)
    site = {pump: "ABCDE"[(pump - 1) // 3] for pump in range(1, 16)}

    nested = CrowAMSAA.fit(
        x_n, i_n, c_n, frailty="gamma", cluster=site, nested=True
    )
    print(nested)
    print(nested.frailty_test().round(4).to_string())

``theta_cluster`` is the variance between sites and ``theta_item`` that
between the pumps of a site. ``frailty_test()`` tests each with the other
estimated, and both together. ``frailties()`` predicts each pump's factor from
its own history and its neighbours', and ``frailties(of="cluster")`` each
site's. A pump with no failure yet is expected to fail more on a bad site than
on a good one, and the forecast says so; ``units=`` picks the pumps to
forecast, one site's for example:

.. jupyter-execute::

    print(nested.frailties(of="cluster").round(2))
    print(nested.forecast(horizon=30, units=[1, 2, 3]))
    for place in ("A", "E"):
        ahead = nested.forecast(horizon=60, age=[0.0], cluster=[place])
        print("a new pump on site", place, ":", ahead.expected.round(1),
              "failures in 60 hours,", ahead.lower, "to", ahead.upper)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert nested.maximum == "not proven"
    assert min(nested.theta_cluster, nested.theta_item) > 0.1

The bounds are the shared frailty's; the bootstrap resamples whole sites with
their pumps. See :doc:`counting/nested_frailty`.

Inference and model checking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fitted parametric recurrence model is more than a point estimate. Every
model fit by maximum likelihood exposes the usual likelihood quantities for
comparing models — the ``log_likelihood`` (a number) and the ``neg_ll()``,
``aic()`` and ``bic()`` methods, spelt as on every other fitted model (before
v0.23 ``aic`` and ``bic`` were attributes). Let's go back to the Duane model of
the single system from earlier:

.. jupyter-execute::

    model = Duane.fit([1, 5, 8, 10, 12, 13, 13, 14])
    print("log-likelihood:", round(model.log_likelihood, 3))
    print("AIC:", model.aic(), " BIC:", model.bic())

It also carries the uncertainty of the fitted parameters. ``standard_errors()``
returns the standard error of each parameter (from the observed information),
``covariance()`` the full covariance matrix, and ``param_cb`` gives a
confidence interval on a named parameter — computed on a transformed scale so
the interval respects the parameter's support (a rate, for instance, cannot go
negative):

.. jupyter-execute::

    print("parameters :", model.parameter_names)
    print("std errors :", model.standard_errors())
    print("alpha 95% CI:", model.param_cb("alpha"))

With only eight events the interval on the exponent ``alpha`` is wide and
includes 1: this single system does not, on its own, prove the rate is
increasing.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lo, _hi = model.param_cb("alpha")
    assert _lo < 1 < _hi

That parameter uncertainty propagates to the fitted curve. ``plot()`` draws a
delta-method confidence band around the cumulative intensity function (set
``plot_bounds=False`` to hide it, or ``alpha_ci`` to change its level), and
``cif_cb`` returns the band directly, as ``[lower, upper]`` columns. Like
every interval in SurPyval, they take the total tail probability ``alpha_ci``
(default 0.05, i.e. 95% bounds) rather than a confidence level, and
``bound="lower"`` or ``"upper"`` gives a one-sided bound:

.. jupyter-execute::

    model.plot()

.. jupyter-execute::

    model.cif_cb([5, 10, 14])

``iif_cb`` bounds the intensity in the same way, and ``mtbf_cb`` the
instantaneous mean time between failures, ``mtbf(x) = 1 / iif(x)``; a lower
bound on the MTBF is the reciprocal of an upper bound on the intensity, and
``mtbf_cb`` does that flip for you.

Having a model is not the same as having a *good* model. SurPyval provides three
complementary checks. First, a **trend test** on the fitted data — the same
Laplace / Military-Handbook tests used to decide whether a time-varying
intensity was warranted in the first place (``test="mil_hdbk_189c"`` selects
the second, and ``alternative`` works as for the standalone functions):

.. jupyter-execute::

    result = model.trend_test()
    print(result.direction, "/", result.trend, "- p-value", round(result.p_value, 3))

The statistic points to an increasing rate, but with a p-value of about 0.2
the evidence is weak and no trend is concluded at the 5% level — consistent
with the wide interval on ``alpha`` above.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert result.direction == "increasing" and result.trend == "none"
    assert round(result.p_value, 1) == 0.2

Second, **residuals**. Via the time-rescaling theorem, the fitted model turns
the event times into what should be a unit-rate Poisson process, so the
cumulative-hazard residuals are (under the model) an i.i.d. Exp(1) sample with
mean 1:

.. jupyter-execute::

    print(model.residuals().round(3))

(The zero is the second event at 13: two events at the same time are no time
apart on any scale.) ``residuals(kind="pit")`` transforms them to what should
be uniform values, and ``residuals(kind="martingale")`` gives one value per
item — observed minus expected number of events — which is the easiest way to
spot items that fail more (positive) or less (negative) often than the model
expects. On the fleet:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.flatnonzero(model.residuals() == 0).tolist() == [6]

.. jupyter-execute::

    print("martingale residuals:", ca.residuals(kind="martingale").round(2))
    print("mean of the Exp(1) residuals:", ca.residuals().mean().round(3))

The last system had five more failures than the fleet model expects and the
second three fewer. For counts of around twenty, whose Poisson standard
deviation is between four and five, that is ordinary variation; residuals
several times larger would point to a system that is genuinely different.
(The mean of the Exp(1) residuals sits a little below one because each
system's final, censored gap — from its last failure to 50 hours — is not
part of the residuals; see the caution on the :doc:`Recurrent Event Analysis`
page.)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _mart = ca.residuals(kind="martingale")
    assert np.round(_mart).tolist() == [-2, -3, 0, 5], _mart
    _counts = np.array([(data.c[data.i == k] == 0).sum()
                        for k in (1, 2, 3, 4)])
    assert np.all((_counts >= 15) & (_counts <= 25))        # around twenty
    assert np.all((np.sqrt(_counts) > 3.8) & (np.sqrt(_counts) < 5))
    assert 0.9 < ca.residuals().mean() < 1

Third, a **goodness-of-fit test**. ``cramer_von_mises`` measures how far the
transformed event times fall from uniformity and calibrates the statistic with
a parametric bootstrap, so its p-value accounts for the parameters having been
estimated. A large p-value means the fitted intensity is consistent with the
data. Each bootstrap replicate is a full refit, so keep ``n_boot`` modest
while exploring (the default is 1000):

.. jupyter-execute::

    gof = model.cramer_von_mises(n_boot=100, random_state=2)
    print("statistic", round(gof.statistic, 3), " p-value", round(gof.p_value, 3))

A p-value of about 0.7 gives no reason to doubt the power law for this
system. The result object also records ``n_boot`` (the replicates actually
used; any failed refits are reported in a warning), ``n_events`` and
``n_systems``.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(gof.p_value, 1) == 0.7, gof.p_value

The same inference and diagnostic methods are available on the
proportional-intensity regression models and the renewal models below.

Renewal Modelling in SurPyval
-----------------------------

In contrast to the above, where the cumulative count of events are assumed to
have an underlying rate of occurrence, renewal models assume that there is an
underlying distribution of the inter-arrival times where each subsequent
inter-arrival time is affected by some restoration factor.

All four renewal models — ``GeneralizedRenewal``, ``GeneralizedOneRenewal``,
``ARA`` and ``ARI`` — take the same ``x``, ``i``, ``c`` and ``n`` arrays as the
intensity models, plus a ``dist`` (the lifetime distribution, Weibull by
default) and the model's own options; ``ARI`` takes a ``baseline`` intensity
model in place of the ``dist``. Each item has exact event times and at
most a final right-censored row. An item is observed from new, or from an
entry time given in ``tl`` (delayed entry), where it is taken to be **as new**
-- virtual age 0, as after an overhaul -- since its state then is unknown:
its times count from its entry, and the fitted model's ``data`` hold them so.
They all return a
:doc:`RenewalModel <counting/renewal_model>`, which has no closed-form
cumulative intensity. Its ``mcf`` and ``plot`` calculate the expected number of
events (:doc:`Recurrent Event Analysis` says how), and
``method="simulation"`` averages many simulated items instead. Each simulated
failure adds an
exponential amount to the lifetime's cumulative hazard at the item's virtual age and solves for
the age that reaches it, so the draws stay exact at long horizons, where an
old item's survival is far too small to hold in a double; past a cumulative
hazard of 20 the age is found by Newton's method with the hazard rate,
in two or three steps.

Reliability growth: the demonstrated MTBF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a test-fix-test growth programme the question at the end of the test is
whether the *demonstrated* MTBF -- the instantaneous MTBF at the end of the
test, :math:`T` -- has reached the requirement, at some confidence. For a
Crow-AMSAA fit, ``mtbf_cb(T, method="exact")`` gives Crow's (1982) exact
bounds, the ones MIL-HDBK-189C tabulates: the estimate times coefficients
that depend only on the number of failures. They apply to a time-terminated
test (every system observed from 0 to the same :math:`T`) or a
failure-terminated test of one system, at the end of the test only; other
data raise, and the default ``method="wald"`` (the delta method) applies at
any time. Here three prototypes are each tested to 2000 hours:

.. jupyter-execute::

    rng = np.random.default_rng(578)
    T = 2000.0
    x, i, c = [], [], []
    for unit in (1, 2, 3):
        k = rng.poisson(17)
        times = np.ceil(10 * T * rng.uniform(size=k) ** (1 / 0.55)) / 10
        x += [*np.sort(times), T]
        i += [unit] * (k + 1)
        c += [0] * k + [1]

    growth = CrowAMSAA.fit(x, i, c=c)
    print("beta              :", growth.params[1].round(3))
    print("demonstrated MTBF :", growth.mtbf(T).round(1))
    print("80% lower (Crow)  :", growth.mtbf_cb(T, alpha_ci=0.2, bound="lower",
                                              method="exact").round(1))
    print("80% lower (Wald)  :", growth.mtbf_cb(T, alpha_ci=0.2,
                                              bound="lower").round(1))

With 46 failures the two lower bounds are close (about 257 and 259.5 hours
against an estimate of 309). With few failures they part: Crow's bound is
exact for a failure-terminated test and errs on the safe side (covers at least
its level) for a time-terminated one, while the Wald bound is only
approximate. The MTBF is that of one prototype.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (np.asarray(c) == 0).sum() == 46
    assert round(float(growth.mtbf(T))) == 309
    _crow = growth.mtbf_cb(T, alpha_ci=0.2, bound="lower", method="exact")
    _wald = growth.mtbf_cb(T, alpha_ci=0.2, bound="lower")
    assert round(float(_crow)) == 257 and abs(float(_wald) - 259.5) < 0.1, (_crow, _wald)

Reliability growth: projecting delayed fixes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The other half of a growth programme is the *projection*: the MTBF expected
once the fixes delayed to the end of the test are in. It needs each failure's
**failure mode** and a classification of the modes (MIL-HDBK-189C, section
6):

- **A modes** will not be fixed;
- **BC modes** were fixed during the test;
- **BD modes** will be fixed after it, each fix removing a fraction ``d`` of
  its mode's intensity, its *fix-effectiveness factor* (FEF).

``CrowAMSAA.projection`` takes the data as ``fit`` does, plus a ``modes``
array (one label per row; the ``c=1`` rows' labels are ignored), a ``fef``
dict of the BD modes and their factors, and optionally ``bc``, the BD modes
fixed during the test; every other mode is an A mode. Here a prototype is
tested to 400 hours:

.. jupyter-execute::

    x = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
    modes = ["b1", "a1", "b2", "b1", "b3", "a2", "b2", "b4", "b1", "a1",
             "b3", None]
    c = [0] * 11 + [1]
    fef = {"b1": 0.8, "b2": 0.7, "b3": 0.75, "b4": 0.6}

    projection = CrowAMSAA.projection(x, modes, fef, c=c)
    print(projection)
    print(projection.modes)

The test demonstrates 36.4 hours; the delayed fixes take each BD mode's
intensity (``N_i / T``) down to ``(1 - d_i) N_i / T``, and the projection
adds back :math:`\bar d\, h(T)`: the fixes are judged on the modes seen, but
new BD modes were still turning up at the end of the test (:math:`h(T)`, the
rate of the power law fitted to the modes' first occurrences), and those
are not fixed yet. The projected MTBF, 62.8 hours, is the AMSAA-Crow
projection; the growth potential, 78.4 hours, is what the same factors
would reach if every BD mode were found and fixed. With modes fixed during
the test (``bc=``) the system grew while it was tested, and the
demonstrated intensity is the Crow-AMSAA one at the end of the test (Crow's
extended model), from the bias-corrected shape :math:`(N - 1)/N \cdot
\hat\beta`, as in MIL-HDBK-00189A's test-fix-find-test example. The test must be
time-terminated (every system run to the same ``T``, given as its ``c=1``
row); several systems are taken to have run side by side, and the
intensities and MTBFs are those of one system.

The handbooks do not agree on one detail. MIL-HDBK-00189A bias-corrects
both shapes it uses, the Crow-AMSAA shape of the whole test (by
:math:`(N - 1)/N`) and the shape of the BD modes' first occurrences (by
:math:`(K - 1)/K`); that is the default here, and it demonstrates an MTBF of
7.85 and projects 11.29 on the handbook's 56-failure example. MIL-HDBK-189C
prints the same example with the plain maximum-likelihood shapes (0.9268 and
0.7970), which demonstrates 7.71 and projects 10.82 (10.83 before the
handbook rounds its terms). Pass ``bias_corrected=False`` to reproduce it.
Nothing else changes, and the result records which was used
(``projection.bias_corrected``). The handbook's own test-find-test example
gives both, 14.81 plain and 15.13 corrected, and recommends the corrected
one. Only exact failure times are taken, so the rule 189C gives for grouped
data (always the plain shape) does not arise.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(projection.demonstrated_mtbf, 1) == 36.4
    assert round(projection.projected_mtbf, 1) == 62.8
    assert round(projection.growth_potential_mtbf, 1) == 78.4

Generalised Renewal Process with SurPyval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Generalized Renewal Process modelling is simple with SurPyval:

.. jupyter-execute::

    from surpyval import Weibull
    from surpyval.recurrent import GeneralizedRenewal, NonParametricCounting
    import numpy as np

    x = np.array([1, 2, 3, 4, 4.5, 5, 5.5, 5.7, 6])

    model = GeneralizedRenewal.fit(x, dist=Weibull)
    model

The restoration factor ``q`` of about 0.16 means each repair removes most, but
not all, of the ageing since the previous repair: the item is
better-than-old-but-worse-than-new. The fitted lifetime distribution itself is
available as ``model.model`` (an ordinary SurPyval distribution, with ``sf``,
``hf`` and so on), ``model.q`` holds the restoration factor and
``model.kijima_type`` the Kijima type. As with the intensity models, ``init``
(the restoration factor followed by the distribution's parameters) starts the
search from your own values instead of the built-in starts, and
``GeneralizedRenewal.from_params(params, q, kijima=..., dist=...)``
builds a model from known values for simulation; ``GeneralizedOneRenewal``,
``ARA`` and ``ARI`` have the same method (``ARI``'s takes ``baseline=``).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(model.q, 2) == 0.16, model.q

The expected number of events of the model has no closed form, but it can be
calculated: ``model.mcf(t)`` gives it to about 1e-6, and ``model.plot()`` draws
it. ``count`` gives the probability of each number of events:

.. jupyter-execute::

    print("expected events by 2, 4, 6:   ", model.mcf([2, 4, 6]).round(3))
    print("P(7, 8, 9, 10 events by 6):", model.count(6).pmf([7, 8, 9, 10]).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(model.count(6).pmf(np.arange(60)) @ np.arange(60), model.mcf(6))
    _sim = model.mcf([2, 4, 6], items=20000, random_state=1)
    assert np.allclose(model.mcf([2, 4, 6]), _sim, rtol=0.02)

We can also simulate the model. Let's do that and compare it to a
non-parametric description of the MCF:

.. jupyter-execute::

    np_model = model.count_terminated_simulation(len(x), 1000, random_state=1)
    ax = np_model.plot()
    NonParametricCounting.fit(x).plot(ax=ax)

We have simulated the model we created up to the number of failures we saw in
the data with the ``count_terminated_simulation`` method. This method takes
two arguments, the first is the number of failures to simulate up to and the
second is the number of simulations to run. The more simulations you run the
more accurate the model will be. The method returns a ``NonParametricCounting``
model that can be used to plot the results. (``model.mcf(t)`` simulates too, to
the latest of the times ``t``, if you give it ``items`` or ``random_state``.)

You can see that the cumulative intensity function of the model is a very good
fit to the data. You can also see that it is "wavy." This is because the
underlying distribution is Weibull with a reasonably high shape parameter. This
means that the first inter-arrival time is going to be within a relatively
narrow period. After the first failure, and the subsequent restoration, the
next inter-arrival time is going to be in a larger range since it will be the
sum of the first inter-arrival time and the second inter-arrival time. This
process continues for each subsequent inter-arrival time. Eventually the waves
will become smaller as the mixing of previous inter-arrival times makes the
spread of the next inter-arrival time larger and larger. It looks essentially
like a smooth line at the higher values.

SurPyval uses the Kijima Type i as the default. Let's change this to
Kijima Type ii and see what happens.

.. jupyter-execute::

    from surpyval import Weibull
    from surpyval.recurrent import GeneralizedRenewal, NonParametricCounting
    import numpy as np

    x = np.array([1, 2, 3, 4, 4.5, 5, 5.5, 5.7, 6])

    model_ii = GeneralizedRenewal.fit(x, dist=Weibull, kijima="ii")

    np_model = model_ii.count_terminated_simulation(len(x), 1000, random_state=1)
    ax = np_model.plot()
    NonParametricCounting.fit(x).plot(ax=ax)

We can see that this model is not as good a fit as the kijima type i model, and
the information criteria agree:

.. jupyter-execute::

    print("Kijima i  AIC:", round(model.aic(), 2), " q =", round(model.q, 3))
    print("Kijima ii AIC:", round(model_ii.aic(), 2), " q =", round(model_ii.q, 3))

The Kijima-II fit has pushed ``q`` to (essentially) zero — perfect repair, an
ordinary Weibull renewal process — because Kijima-II's virtual age, which
keeps forgetting old damage, cannot reproduce the steadily shortening gaps between failures the way
Kijima-I's ever-growing age can. This implies that the restoration that is done only
repairs damage done since the last event. We could then use this model, via the
non-parametric simulations of it, to estimate the number of events up to a
given time.

.. note::

    On some data a Kijima model has no best fit. For the times of Kaminskiy and
    Krivtsov used below (``load_g1_kaminskiy_krivtsov()``), the Kijima-II
    log-likelihood nears -44.53 as ``q`` runs off and reaches it nowhere. The
    fit is kept at its ordinary peak, perfect repair with -45.99, its
    ``maximum`` is ``"local maximum"``, and a warning says which limit fits
    better. Kijima I has a best fit to the same data, at ``q = 17.0`` with
    -45.26. :doc:`proofs/repair` says exactly when there is one.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model_ii.aic() > model.aic() and model_ii.q < 1e-3

How well do the data determine q?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The restoration factor reads on one scale: ``q = 0`` is a repair as good as
new, ``q = 1`` one as bad as old (minimal repair: the process is then the
non-homogeneous Poisson process of the distribution's cumulative hazard, the
Crow-AMSAA power law for a Weibull), and ``q > 1`` a repair that leaves the
system worse than just before it failed. Only the order and spacing of each
system's failures tell the model about ``q``, so it is often poorly
determined, and the printed model gives every parameter's standard error and
Wald 95% interval (``model.summary()`` returns the table). Here eight haul
trucks are simulated under minimal repair, so the true ``q`` is 1:

.. jupyter-execute::

    rng = np.random.default_rng(8)
    rows = []
    for k in range(8):
        T = rng.uniform(6000, 12000)
        N = rng.poisson(2e-4 * T**1.35)
        ts = np.sort(T * rng.random(N) ** (1 / 1.35))
        rows += [(h, k, 0) for h in ts] + [(T, k, 1)]
    hours, truck, c_trucks = map(np.array, zip(*rows))

    trucks = GeneralizedRenewal.fit(hours, truck, c_trucks)
    trucks

The estimate, 2.63, would say every repair makes the truck worse, but its
interval runs from 0.09 (almost as good as new) to 74.5. The question the data
can answer is which kinds of repair they rule out, and the last line of the
printout answers it: ``repair_test()`` refits the model with ``q`` held at
perfect repair (``q = 0``, an ordinary Weibull renewal process) and at
minimal repair (``q = 1``, the Crow-AMSAA power law), and tests the fit
against each by likelihood ratio:

.. jupyter-execute::

    test = trucks.repair_test()
    test

.. jupyter-execute::

    print(f"vs perfect: LR = {test.perfect.statistic:.1f}, p = {test.perfect.p_value:.1g}")
    print(f"vs minimal: LR = {test.minimal.statistic:.2f}, p = {test.minimal.p_value:.2f}")

Perfect repair is rejected (p = 2e-9) and minimal repair is not (p = 0.53):
the trucks are consistent with minimal repair, and the Crow-AMSAA model, one
parameter simpler, describes them as well as the fitted ``q`` does. At the
level ``alpha_ci`` (default 0.05) the conclusion is one of:

- "not determined: the data are consistent with both perfect and minimal
  repair" -- neither is rejected, and the data cannot say what repairs do;
- "consistent with minimal repair; perfect repair rejected", or the other
  way round;
- both rejected, and where the estimate lies: "between perfect and minimal
  repair" (``0 < q < 1``) or "worse than minimal repair" (``q > 1``).

Each test has one degree of freedom. Where the value tested is on the edge
of the parameter's range -- ``q = 0`` (``q`` cannot be negative), and both
``rho = 0`` and ``rho = 1`` for ``ARA`` and ``ARI`` -- the statistic is a
50:50 mixture of chi-squared(0) and chi-squared(1) when the hypothesis
holds, so the p-value is half the chi-squared(1) tail (Self and Liang,
1987). ``ARA``'s ``rho = 1`` is perfect repair; ``ARI`` has no repair as
good as new, and its ``rho = 1`` (each repair removes all the intensity, the
most an ARI repair can) is tested in its place as "maximal repair". The G1
process has no minimal repair, so it is tested against perfect repair (its
``q = 0``, inside the range) only. The refits are made the first time the
model is printed or ``repair_test()`` is called, and kept on the model.

A fit can also put the restoration parameter on the edge of its range: a
``q`` driven to 0, an ARA or ARI ``rho`` to 1 or 0. It then has no standard
error, since the likelihood is not regular there, and its interval
(``param_cb``, and the printed table) is the profile-likelihood one: the
values the same likelihood-ratio test does not reject, the model refitted at
each. It runs from the edge to where twice the drop in the log-likelihood
reaches the chi-squared(1) quantile, and a one-sided bound towards the edge
is the edge itself. The other parameters' intervals are then the Wald
intervals of the model held on the edge, as the printout notes.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(trucks.q, 2) == 2.63
    lo_q, hi_q = trucks.summary().loc["q", ["lower 95%", "upper 95%"]]
    assert round(lo_q, 2) == 0.09 and abs(hi_q - 74.5) < 0.1, (lo_q, hi_q)
    assert round(test.minimal.p_value, 2) == 0.53
    assert f"{test.perfect.p_value:.1g}" == "2e-09"
    assert test.conclusion == "consistent with minimal repair; perfect repair rejected"
    assert "consistent with minimal repair; perfect repair rejected" in " ".join(repr(trucks).split())

G1 Renewal Process with SurPyval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

G1 Modelling can easily be done with SurPyval:

.. jupyter-execute::

    from surpyval import Exponential
    from surpyval.recurrent import GeneralizedOneRenewal
    import numpy as np
    x = np.array([3, 6, 11, 5, 16, 9, 19, 22, 37, 23, 31, 45]).cumsum()

    model = GeneralizedOneRenewal.fit(x, dist=Exponential)
    model


This data is from Kaminskiy and Krivtsov's paper introducing the G1
Renewal Process [1]_ and shows the inter-arrival times, and not the total
time to each event. We therefore need to take the cumulative sum of all the
times before passing it to the ``fit`` method (the cumulative times are also
available as ``surpyval.datasets.load_g1_kaminskiy_krivtsov()``). These are
the results the paper reports: :math:`q \approx 0.232` and a mean time to the first
failure of :math:`1/0.2092 \approx 4.78`. The inter-arrival times grow over
the life of the system, and the positive restoration factor says each repair
leaves the system better than new: the expected time to the next failure grows
by about 23% with every repair.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(model.q, 3) == 0.232, model.q
    assert round(model.model.params[0], 4) == 0.2092, model.model.params
    _g1_exponential_q = model.q

Surpyval allows you to use any non-negative lifetime distribution in SurPyval as
the underlying distribution. Let's use the same data with a Weibull G1 Renewal
Process.


.. jupyter-execute::

    from surpyval import Weibull
    from surpyval.recurrent import GeneralizedOneRenewal, NonParametricCounting
    import numpy as np
    x = np.array([3, 6, 11, 5, 16, 9, 19, 22, 37, 23, 31, 45]).cumsum()

    model = GeneralizedOneRenewal.fit(x, dist=Weibull)
    model

We can see that the restoration factor is quite similar. What is interesting is
that the underlying Weibull distribution has a shape parameter greater than 1.
This indicates that the underlying distribution is not exponential. The
expected number of events by a time has no closed form, but it can be
calculated numerically where ``q >= 0``, for any lifetime distribution, and so
can the probability of each number of events:

.. jupyter-execute::

    print("expected events by 50, 100, 227:", model.mcf([50, 100, 227]).round(3))
    print("P(10, 11, 12, 13 events by 227) :", model.count(227).pmf([10, 11, 12, 13]).round(3))
    model.count([50, 100, 227])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model.mcf([50, 100, 227]), [5.307, 7.953, 11.552], atol=2e-3)
    assert np.allclose(model.count(227).pmf([11, 12]), [0.465, 0.483], atol=2e-3)

``model.count`` is the distribution of the number of events of a *new* unit in
its first ``duration``, at the fitted parameters; an array gives several
periods, each its own from new. (The ``count`` of a Bayesian fit is over the
*next* ``duration`` of the fitted units, from where each is now, with the
uncertainty in the parameters.) ``model.mcf(x, items=..., random_state=...)`` (or ``method="simulation"``)
estimates the first by simulation instead. We can also create a non-parametric
model from a simulation. Let's do this and compare it to the data MCF.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(model.q - _g1_exponential_q) < 0.03, model.q
    assert model.model.params[1] > 1

.. jupyter-execute::

    np_model = model.time_terminated_simulation(250, 1000, random_state=1)
    np_model.plot()
    NonParametricCounting.fit(x).plot()


In this code we created a ``NonParametricCounting`` model using the G1 Models
``time_terminated_simulation`` method. This method takes two arguments, the
first is the time to run the simulation to while the second is the number of
simulations to run. The more simulations you run the more accurate the model
will be. The method returns a ``NonParametricCounting`` model that can be
used to plot the results. We then also add the raw data to the plot for
comparison.

The image above shows that the blue line (the model from the simulation) is in
very good agreement to the data. This is a good indication that the underlying
distribution is Weibull and that the repair effectiveness has been correctly
estimated.

Will the expected number of events be infinite?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``q < 0`` each gap is shorter than the one before by a constant factor, so
infinitely many fit in a finite time and the expected number of events is
infinite (:doc:`Recurrent Event Analysis` says exactly when), however small the
chance of that many. ``mcf`` then gives ``inf``, with a warning that says how
likely it is. (A simulation is the one method that cannot say so: it has to cut
each history short once its gaps are tiny, so its average is finite, and
depends on where.) Everything else about the count is finite and is still
calculated: ``count(x)`` gives the probability of each number, the median and
limits, ``infinite``, the probability of infinitely many, and ``finite_mean``,
the expected number without them, which is what ``plot`` draws. The
limits of a ``forecast`` hold in the same way.

Each unit's failures climb to an asymptote of its own. If the first life is 10
and each gap is 20% shorter than the one before, the gaps are 10, 8, 6.4 and so
on, which add up to 10 / 0.2 = 50 and no more. With a life that
varies, the average asymptote is the average life over ``-q``, and
``model.asymptote(p)`` is the time by which a share ``p`` of units have reached
theirs. It answers for every repair model, and is ``inf`` where there is none:

.. jupyter-execute::

    from surpyval.recurrent import GeneralizedOneRenewal, GeneralizedRenewal

    worse = GeneralizedOneRenewal.from_params([10, 2], -0.2)
    print("average", round(worse.model.mean() / 0.2, 1))
    print("90% of units", worse.asymptote([0.05, 0.95]).round(1))
    # Kijima II with q above 1 has no formula; it is calculated
    second = GeneralizedRenewal.from_params([10, 2], 1.5, "ii")
    print("median, Kijima II", round(second.asymptote(), 1))

The expected number over all units is infinite well before that: some units reach
their asymptote early, and it takes only a few. ``model.infinite_from`` is the
time from which it is: 0 here, as a Weibull life can be arbitrarily short.

Whether the data really say ``q < 0`` is what ``infinite_count_test`` answers:

.. jupyter-execute::

    x = np.array([1, 2, 3, 4, 4.5, 5, 5.5, 5.7, 6])
    shrinking = GeneralizedOneRenewal.fit(x, dist=Weibull)
    result = shrinking.infinite_count_test(horizon=8, random_state=1)
    result

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert result.verdict == "shrinking"
    assert round(result.pile_up_mean, 1) == 7.4
    assert round(result.pile_up_probability, 2) == 0.88
    assert result.p_shrinking < 1e-3 and result.gap_trend.p_shrinking < 5e-3

It gives the one-sided likelihood-ratio tests of ``q`` from the fit, and a
second test that assumes no lifetime distribution: if ``q = 0``, a unit's gaps
could have come in any order, so the trend in them is compared with that in
every other order. The first is approximate (with one unit of ten gaps it
rejects 7% to 9% of the time at a 5% level); the second holds its level, for
units watched to a fixed time as well, but has less power. Both reject
here. The model's events pile up at about 7.4 on average, so by time 8, two
units after the last failure, it is 88% certain to have had infinitely many.

That is a statement about the fitted model carried forward: real data always
has a finite number of events. Read a "shrinking" verdict as "this trend cannot
go on", and do not predict near the pile-up time. The probabilities from
``count`` are the thing to use before it:

.. jupyter-execute::

    shrinking.count([4, 6])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _by = shrinking.count([4, 6])
    assert np.all(np.isinf(_by.mean)) and np.all(np.isfinite(_by.finite_mean))
    assert 0 < _by.infinite[0] < 1e-9 and 0.003 < _by.infinite[1] < 0.007

A Kijima II ``GeneralizedRenewal`` with ``q > 1`` can run away in the same way:
each repair multiplies the age, and under a hazard that keeps rising (wear-out)
the gaps shrink without end. Its ``mcf``, ``count`` and ``forecast`` do the
same.

Arithmetic Reduction Models (ARA / ARI) with SurPyval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``ARA`` (Arithmetic Reduction of Age) and ``ARI`` (Arithmetic Reduction of
Intensity) models make the *memory* of a repair explicit through an integer
``m``: how many prior failures an intervention acts on (``m=1`` by default;
``numpy.inf`` for the whole history). ``ARA`` reduces a virtual age; ``ARI``
reduces the intensity directly. Both are fitted with the same API as the
other renewal models, plus the ``m`` argument, and both report a repair
efficiency ``rho`` between 0 (as-bad-as-old) and 1 (as-good-as-new).

To see whether the fit can recover a known answer, we build an ARA model with
known parameters using ``from_params`` — Weibull lifetimes with
:math:`\alpha = 10` and :math:`\beta = 3`, repair efficiency
:math:`\rho = 0.5` and memory :math:`m = 2` — and simulate eight systems
watched for 40 hours:

.. jupyter-execute::

    from surpyval import Weibull
    from surpyval.recurrent import ARA
    import numpy as np

    ara_true = ARA.from_params([10.0, 3.0], 0.5, m=2, dist=Weibull)
    sim = ara_true.time_terminated_simulation_data(40, items=8, random_state=3)
    x, i, c = sim.x, sim.i, sim.c
    print("simulated failures:", int((c == 0).sum()))

    model = ARA.fit(x, i, c, dist=Weibull, m=2)
    model

The ``Repair Efficiency`` :math:`\rho` reported here plays the role of
:math:`1 - q`: a value near 1 is close to as-good-as-new, a value near 0 is
as-bad-as-old. The estimates are reasonably close to the values we simulated
from (:math:`\rho = 0.5`, :math:`\alpha = 10`, :math:`\beta = 3`), given
about 80 failures.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _est = np.r_[model.rho, model.model.params]
    assert np.all(np.abs(_est / [0.5, 10, 3] - 1) < 0.15), _est
    assert 75 <= (c == 0).sum() <= 85                   # about 80 failures

The memory ``m`` is not estimated: it is a choice. A practical way to make it
is to fit several values and compare their AIC. ``m=1`` is the Kijima-I model
(with :math:`q = 1 - \rho`) and ``m=np.inf`` the Kijima-II model, so this also
compares the two Kijima types:

.. jupyter-execute::

    ara_aic = {}
    for m in (1, 2, np.inf):
        fit = ARA.fit(x, i, c, m=m)
        ara_aic[m] = fit.aic()
        print(f"m = {m}:  rho = {fit.rho:.3f}   AIC = {fit.aic():.2f}")

The true memory, ``m=2``, has the lowest AIC.

The expected number of failures is calculated, whatever the memory. It can be
simulated instead, with ``method="simulation"`` (or by giving ``items`` or
``random_state``), which is a check on the calculation. As an option,
``method="corrected"`` simulates the same systems and takes out most
of the noise: a system's number of failures less the cumulative intensity it
was exposed to is 0 on average, so that difference, known for every simulated
system, tells how far its count is off by luck. The calculation, and ten
estimates of each kind from 500 systems each:

.. jupyter-execute::

    seeds = range(10)
    plain = [ara_true.mcf(20, items=500, random_state=s) for s in seeds]
    corrected = [ara_true.mcf(20, items=500, random_state=s, method="corrected") for s in seeds]
    print(f"calculated: {ara_true.mcf(20):.3f}")
    print(f"simulated: mean {np.mean(plain):.3f}, spread {np.std(plain, ddof=1):.3f}")
    print(f"corrected: mean {np.mean(corrected):.3f}, spread {np.std(corrected, ddof=1):.3f}")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert min(ara_aic, key=ara_aic.get) == 2, ara_aic
    assert abs(np.mean(corrected) - ara_true.mcf(20)) < 0.02

``ARI`` fits the same way but with an intensity (counting process) baseline —
``CrowAMSAA`` (the default), ``Duane`` or ``CoxLewis`` — in place of a lifetime
distribution. It is passed as ``baseline=`` (``dist=`` before v0.22), and a
lifetime distribution there, ``ARI.fit(x, i, baseline=Weibull)``, raises an error
saying so and naming ``ARA`` and ``GeneralizedRenewal`` (a Weibull hazard as
the baseline intensity is the power law, ``baseline=CrowAMSAA``); the other
fitters likewise refuse an intensity model as their lifetime distribution. Here we simulate from an ARI model with a deteriorating
power-law baseline (:math:`\beta = 2.5`) and fit it back:

.. jupyter-execute::

    from surpyval.recurrent import ARI, CrowAMSAA

    ari_true = ARI.from_params([10.0, 2.5], 0.6, m=1, baseline=CrowAMSAA)
    sim_ari = ari_true.time_terminated_simulation_data(40, items=10, random_state=7)

    ari = ARI.fit(sim_ari.x, sim_ari.i, sim_ari.c, baseline=CrowAMSAA, m=1)
    ari

The baseline parameters are recovered well (we simulated from
:math:`\alpha = 10`, :math:`\beta = 2.5`). The repair efficiency, which we set
to 0.6, is estimated less precisely; the standard errors in the next section
quantify how precisely.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(np.abs(ari.model.params / [10, 2.5] - 1) < 0.1)
    assert abs(ari.rho - 0.6) > abs(ari.model.params[1] / 2.5 - 1)

Under a baseline that falls with time (:math:`\beta < 1` here), the repairs can
take off all of the intensity. It is then 0 from there on: the unit fails no
more, in the fit as in the simulations and predictions.

Checking a renewal model
~~~~~~~~~~~~~~~~~~~~~~~~~~

The renewal models carry the same likelihood inference as the intensity
models. The parameter list starts with the repair parameter (``q`` or
``rho``) followed by the lifetime (or baseline) parameters -- the order of
``params`` and ``parameter_names`` too -- and the interval on ``rho`` is
computed on the logit scale so it stays inside (0, 1):

.. jupyter-execute::

    print("parameters :", ari.parameter_names, ari.params.round(3))
    print("std errors :", ari.standard_errors().round(3))
    print("rho 95% CI :", ari.param_cb("rho").round(3))

The interval on ``rho`` is wide but contains the true 0.6.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lo, _hi = ari.param_cb("rho")
    assert _lo < 0.6 < _hi and _hi - _lo > 0.5

The renewal and virtual-age models also carry the same diagnostics as the
intensity models. Because they have no marginal cumulative intensity, the
residuals come from the *conditional* intensity — the cumulative hazard
accumulated over each interval given the model's virtual age — but under a
well-specified model they are still an i.i.d. Exp(1) sample:

.. jupyter-execute::

    from surpyval import Weibull
    from surpyval.recurrent import GeneralizedRenewal
    import numpy as np

    x = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2.2, 5, 7.5, 9, 12])
    i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3])

    model = GeneralizedRenewal.fit(x, i, dist=Weibull, kijima="i")
    print("residual mean :", round(model.residuals().mean(), 3))
    print("martingale    :", model.residuals(kind="martingale").round(3))
    print("trend         :", model.trend_test().trend)

    gof = model.cramer_von_mises(n_boot=20, random_state=1)
    print("CvM p-value   :", round(gof.p_value, 3))

The Cramér–von Mises bootstrap refits the (multi-start) imperfect-repair model
once per replicate, so it is noticeably slower than the residual checks; keep
``n_boot`` modest while exploring (with 20 replicates the p-value can only be
a multiple of 1/21, a coarse answer). Note also that this fit put ``q`` at
zero — each repair is as good as new — so the model is an ordinary Weibull
renewal process. The residuals average exactly one, but that is no evidence
of a good fit: every gap here ends in a failure (there are no censoring
rows), and for complete data the Weibull maximum-likelihood equations force
the cumulative hazards of the gaps to sum to their number. Their *pattern*
(a Q-Q plot against Exp(1), a drift with time) is what carries information.
With a p-value of about 0.1 the goodness-of-fit test gives no strong evidence
against the model, and the trend test finds no trend (its statistic leans,
unconvincingly, towards a decreasing rate).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert model.q < 1e-9 and np.isclose(model.residuals().mean(), 1)
    assert np.isclose(gof.p_value * 21, round(gof.p_value * 21))
    assert round(gof.p_value, 1) == 0.1, gof.p_value
    assert model.trend_test().trend == "none"
    assert model.trend_test().direction == "decreasing"

Predicting with a renewal model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a renewal model, ``mcf`` gives the expected number of events for a new
item, calculated (see `Arithmetic Reduction Models (ARA / ARI) with
SurPyval`_). A prediction interval for the count comes from
``count(duration).interval()``. The same can be had from a simulation: simulate
many new items and read off the spread of their counts.
Using the ARA model fitted above, both ways:

.. jupyter-execute::

    ara = ARA.fit(sim.x, sim.i, sim.c, m=2)

    print("expected failures by t=20, 40:", ara.mcf([20, 40]).round(2))
    print("90% interval for the number by t=40:", ara.count(40).interval(0.1))

    runs = ara.time_terminated_simulation_data(40, items=2000, random_state=2)
    counts = np.bincount(runs.i[runs.c == 0].astype(int), minlength=2001)[1:]
    print("90% of new systems have between", np.percentile(counts, 5),
          "and", np.percentile(counts, 95), "failures by t=40")

The maintenance questions are about the items in service, though, each with
its own history. ``unit_states`` gives each fitted item's state at the end of
its history: the time now, its failures so far, the time since the last, and
what its repairs have left it with -- its virtual age now (for ``ARI``, the
intensity reduction in force; for the G1 process, the time since the last
failure on the lifetime's axis and the factor its next gap is scaled by):

.. jupyter-execute::

    print(ara.unit_states().round(2))

From there, ``next_failure_sf(x)`` is each item's chance of running a further
``x`` without a failure (for the virtual-age models, the lifetime's
conditional survival from its virtual age) and ``next_failure_hf(x)`` its
intensity then. :func:`surpyval.forecast` starts each item from its own state:
``per_unit`` is each item's expected number of failures, calculated. The
interval carries the uncertainty of the fitted parameters: it is read off
10,000 simulated futures of each item, shared among 1000 sets of parameters
drawn from the fit (``random_state`` seeds them). With ``uncertainty=None``
the parameters are taken as known, and the probability of each number of
failures is calculated, so the interval is that of the sum over the fleet,
with nothing simulated:

.. jupyter-execute::

    print("P(no failure in the next 5):", ara.next_failure_sf(5.0).round(3))

    ahead = surv.forecast(ara, horizon=[5, 10], random_state=1)
    print(ahead)
    print("expected failures in the next 10, each item:",
          ahead.per_unit[:, -1].round(2))
    known = surv.forecast(ara, horizon=[5, 10], uncertainty=None)
    print("in the next 10, parameters taken as known:", known.lower[-1], "to",
          known.upper[-1])

Those chances take the fitted parameters as known. ``next_failure_sf_cb`` gives
their confidence bounds, which carry what is not known of the lifetime and of
the repairs, each item's virtual age being worked out again at every value of
them. ``method="lr"`` (the likelihood ratio) is the one to use where the
restoration parameter is estimated on the edge of its range, where it has no
standard error and the default Wald bound is ``nan``, with a warning; the
bootstraps of ``param_cb`` are there too:

.. jupyter-execute::

    print("90% bounds:")
    print(ara.next_failure_sf_cb(5.0, alpha_ci=0.1, method="lr").round(3))

Give ``age`` instead for units that have run that long with no failure yet
(new units, or units overhauled to as good as new), and ``limit`` for a time
past which failures are not counted. The default takes a few seconds for tens
of items and about half a minute for 500; ``items=1000, draws=100`` gives a
rougher interval of the same kind in a fraction of that. The calculation with
``uncertainty=None`` takes about 0.1 to 2 seconds an item, and
``uncertainty=None, items=10000`` takes its variance and interval from that
many simulated futures of each item instead, which is quicker for a large fleet
(and is what happens where an item is expected to have more than 50 failures).
An item that entered observation late (``tl``) is as new at its entry (see
above), and its times, and so its state, count from there.
Under a model whose expected number can be infinite (see above) the forecast's
``expected`` is ``inf`` too, its interval is still that of the count, and
``infinite`` and ``finite_expected`` give the chance of infinitely many
failures and the expected number without them. By default that chance carries
the uncertainty of the fit as well: it is the share of the futures, at
parameters drawn from the fit, in which the failures pile up, so it can be
above 0 where the fitted model itself has no asymptote.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _states = ara.unit_states()
    assert list(_states.index) == list(ara.data.item_ids)
    assert np.allclose(ahead.probability[:, 0], 1 - ara.next_failure_sf(5.0))
    assert np.allclose(ahead.expected, ahead.per_unit.sum(axis=0))
    assert np.all(ahead.lower <= ahead.expected)
    assert np.all(ahead.expected <= ahead.upper)
    assert ahead.uncertainty == "fit"
    assert np.allclose(ahead.expected, known.expected)
    assert np.all(ahead.variance > known.variance)
    assert known.simulations is None
    _drawn = surv.forecast(ara, horizon=[5, 10], items=20000, random_state=3,
                           uncertainty=None)
    assert np.allclose(known.variance, _drawn.variance, rtol=0.05)
    assert np.all(np.abs(known.upper - _drawn.upper) <= 1)

When the items are part of a larger simulation of your own -- repairs that
take time, shared crews, planned maintenance, other components -- step them
forward one failure at a time with the fitted model itself rather than
re-deriving its repair rule. ``next_failure_random`` draws each unit's time to
its next failure from its state (``next_failure_qf`` is the same time at a
given probability, the inverse of ``next_failure_sf``), and ``advance`` gives
the state after that failure and its repair (``failed=False`` for a unit that
has only run on). ``states`` gives the states to start from: the fitted
items, units of a given ``age``, or units with known ``failures``. Time out of
service is simply not added to a unit's clock.

.. jupyter-execute::

    states = ara.states()
    rng = np.random.default_rng(4)
    for _ in range(3):
        gap = ara.next_failure_random(1, states=states, random_state=rng)[:, 0]
        # ... your own events between failures go here ...
        states = ara.advance(states, gap)
    print("failures so far:", states.failure_count)
    print("virtual age now:", states.age.round(2))

The intensity models (``HPP``, ``CrowAMSAA`` and the others) have the same ``next_failure_sf``, ``next_failure_hf``, ``next_failure_qf`` and
``next_failure_random``. Each of their events is a minimal repair, so a
unit's state is its age alone, and the next age is the age plus the draw.

To carry a fit's parameter uncertainty into such a simulation, draw the
parameters from ``covariance()`` (in the order of ``covariance_names``) and
rebuild the model at each draw with ``with_params``:

.. jupyter-execute::

    draws = rng.multivariate_normal(ara.params, ara.covariance(), size=200)
    draws = draws[(draws[:, 0] >= 0) & (draws[:, 0] <= 1)]
    sf = [ara.with_params(d).next_failure_sf(5.0, age=[0.0])[0] for d in draws]
    print(ara.covariance_names, "P(new unit runs 5):", np.percentile(sf, [5, 50, 95]).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _x = ara.next_failure_qf([0.1, 0.9])
    assert np.allclose(np.diag(ara.next_failure_sf(_x[:, 0])), 0.9)
    assert np.allclose(ara.with_params(ara._estimates()).next_failure_sf(
        5.0, age=[0.0]), ara.next_failure_sf(5.0, age=[0.0]))

Gapped (multi-window) observation
---------------------------------

Sometimes an item is only observed over a few disjoint windows, with gaps in
between during which failures may occur but are not recorded — a vehicle seen
only while it is in the depot, for instance. Passing a ``windows`` mapping to an
intensity model tells SurPyval each item's observation windows; every event you
pass is then an observed failure (``c=0``), and the windows supply the
end-of-window censoring automatically.

.. jupyter-execute::

    from surpyval.recurrent import CrowAMSAA
    import numpy as np

    # one item, observed on [0, 12] and [20, 40] with an unobserved gap
    x = np.array([3, 7, 10, 25, 33, 38])
    i = np.array([1, 1, 1, 1, 1, 1])

    model = CrowAMSAA.fit(x, i, windows={1: [(0, 12), (20, 40)]})
    model.params

Because Poisson event counts over disjoint windows are independent, each window
is fitted as its own observation period; the intensity likelihood and the
non-parametric MCF at-risk set both account for the gaps with no extra work. The
``HPP`` and ``NonParametricCounting`` accept the same ``windows`` argument. In
the MCF an item simply drops out of the risk set while it is unobserved:

.. jupyter-execute::

    from surpyval.recurrent import NonParametricCounting

    x = [3, 7, 10, 25, 33, 5, 14, 22, 35]
    i = [1, 1, 1, 1, 1, 2, 2, 2, 2]
    windows = {1: [(0, 12), (20, 40)], 2: [(0, 40)]}

    mcf = NonParametricCounting.fit(x, i, windows=windows)
    print("time    :", mcf.x)
    print("at risk :", mcf.r)

Item 1 is not at risk at 14, so only one item is counted there. The
virtual-age / renewal models reject gapped data, since the virtual age at the
start of a later window depends on the unobserved failures during the gap.
Every item must appear in ``windows``, windows must not overlap (they may
touch), and every event must fall inside one of its item's windows;
``windows`` cannot be combined with ``tl``/``tr`` (or ``t``), covariates or
event marks. Because each window is handled as its own observation period,
the diagnostics see windows rather than items: ``residuals(kind="martingale")``
returns one value per window, and ``trend_test`` tests each window as its
own observation period (each counts as a system in ``n_systems``):

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert mcf.r[mcf.x == 14][0] == 1

.. jupyter-execute::

    gapped = CrowAMSAA.fit([3, 7, 10, 25, 33, 38], [1] * 6,
                           windows={1: [(0, 12), (20, 40)]})
    print("martingale residuals, one per window:",
          gapped.residuals(kind="martingale").round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert len(gapped.residuals(kind="martingale")) == 2

Competing risks: marked recurrent events
-----------------------------------------

When events come in several mutually exclusive types, attach a **mark** ``e`` to
each event (use ``None`` for censoring rows). As for the univariate
competing-risks models, a mark may be any hashable value -- a string, an
integer, a tuple such as ``("pump", 2)``, or a mix of these -- and the causes
are listed in a fixed order (a mix of strings and integers by type name, then
by text).
The non-parametric ``CauseSpecificMCF`` gives one mean cumulative function per
cause, sharing the at-risk set across causes:

.. jupyter-execute::

    from surpyval.recurrent import CauseSpecificMCF

    x = [3, 1, 5, 2, 4, 6]
    i = [1, 1, 1, 2, 2, 2]
    c = [0, 0, 1, 0, 0, 1]
    e = ["A", "B", None, "A", "A", None]   # None marks the censoring rows

    model = CauseSpecificMCF.fit(x, i, c, e=e)
    ax = model.plot()

Each cause's curve is an ordinary ``NonParametricCounting`` estimate, available
as ``model.models[cause]``; ``mcf`` and ``mcf_cb`` take the cause as their
``event`` argument (``mcf_cb`` passes any other keyword, such as ``alpha_ci`` or
``bound``, on to that estimate). The data may carry delayed entry (``tl``),
which shrinks the shared risk set, but, as for the overall MCF, not right
truncation (``tr``) or counts of events.
When every event carries a cause, the causes' MCFs add up to the overall MCF;
an event row whose mark is missing counts towards no cause:

.. jupyter-execute::

    print("causes          :", model.event_types)
    print("MCF of A at 4.5 :", model.mcf(4.5, "A"))
    print("MCF of B at 4.5 :", model.mcf(4.5, "B"))
    print("overall at 4.5  :", NonParametricCounting.fit(x, i, c).mcf(4.5))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model.mcf(4.5, "A") + model.mcf(4.5, "B"),
                       NonParametricCounting.fit(x, i, c).mcf(4.5))

(When the event times are not known, only counts at inspections, use
``CauseSpecificPanelCountMCF``: see `Counts at inspections (panel counts)`_.)

(When the items also differ in covariates -- an environment, a duty, an
overhaul state -- and a covariate may drive one failure mode and not
another, see "Several failure modes, each with its own covariate effects" in
:doc:`Recurrent Event Regression Modelling with SurPyval`:
``CauseSpecificProportionalIntensity`` gives every mode its own baseline and
its own coefficients.)

For a parametric picture, ``CauseSpecificNHPP`` fits one intensity model per
cause (``CrowAMSAA`` by default; ``HPP``, ``Duane`` and ``CoxLewis`` can be
passed as ``dist``; ``how`` and ``init`` are passed on to every cause's fit).
A marked Poisson process decomposes into independent thinned Poisson
processes, so each cause is fitted to its own events over the full
observation window — other-cause events are ignored, exactly like a censored
period. Each item's window runs from its ``tl`` (or zero) to its censoring
row, or without one to its last event. The rows must be exact
events or right-censoring rows.

A parametric fit needs more than a handful of events per cause, so let's build
a more realistic data set: five pumps watched for 40 months, suffering seal
failures at a roughly constant rate and bearing failures that become more
frequent as the pumps wear. We simulate each cause from a Crow-AMSAA process
(seal :math:`\beta = 1`, bearing :math:`\beta = 2.5`), mark the events, and add
one censoring row per pump at 40:

.. jupyter-execute::

    import numpy as np
    from surpyval.recurrent import CrowAMSAA, CauseSpecificMCF, CauseSpecificNHPP

    T = 40.0
    seal = CrowAMSAA.from_params([6.0, 1.0]).time_terminated_simulation_data(
        T, items=5, random_state=15
    )
    bearing = CrowAMSAA.from_params([15.0, 2.5]).time_terminated_simulation_data(
        T, items=5, random_state=115
    )
    s_obs, b_obs = seal.c == 0, bearing.c == 0

    x = np.concatenate([seal.x[s_obs], bearing.x[b_obs], np.full(5, T)])
    i = np.concatenate([seal.i[s_obs], bearing.i[b_obs], np.arange(1, 6)])
    c = np.concatenate([np.zeros(s_obs.sum() + b_obs.sum()), np.ones(5)])
    e = ["seal"] * int(s_obs.sum()) + ["bearing"] * int(b_obs.sum()) + [None] * 5

    pumps = CauseSpecificNHPP.fit(x, i, c, e=e)
    for cause in pumps.event_types:
        print(f"{cause:8s} params (alpha, beta): {pumps.models[cause].params.round(2)}")
    print("expected failures per pump by 40, each cause:",
          [round(float(pumps.cif(T, k)), 1) for k in pumps.event_types])
    print("expected failures per pump by 40, in total  :",
          round(float(pumps.total_cif(T)), 1))

The per-cause shapes tell the maintenance story: seal failures show no trend
(``beta`` near 1), bearing failures a strong wear-out trend (``beta`` above 2)
— a single model of all failures together would have blurred the two. The
cause-specific MCF of the same data is the non-parametric check:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(pumps.models["seal"].params[1], 1) == 1.0
    assert pumps.models["bearing"].params[1] > 2

.. jupyter-execute::

    pump_mcf = CauseSpecificMCF.fit(x, i, c, e=e)
    ax = pump_mcf.plot()

The dashed steps are each cause's pointwise confidence bounds
(``alpha_ci`` sets the level, ``plot_bounds=False`` hides them). They use
the same variance as those of ``NonParametricCounting.fit`` (see
:doc:`Recurrent Event Analysis`), computed from that cause's events, so they
allow for pumps differing in how often they suffer a cause.

Each ``pumps.models[cause]`` is an ordinary fitted recurrence model, so it
carries the full ``cif`` / ``iif``, inference and diagnostic behaviour shown
above; ``pumps.cif(x, event)``, ``pumps.iif(x, event)`` and
``pumps.mcf(x, event)`` are shortcuts, ``total_cif`` sums the causes for the
overall expected count, and ``pumps.plot()`` draws every cause's fitted
cumulative intensity on one axes. For example, a confidence interval on the
shape of the bearing failures:

.. jupyter-execute::

    bearing_fit = pumps.models["bearing"]
    print("beta 95% CI:", bearing_fit.param_cb("beta").round(2))

The whole interval lies well above 1, so the bearings' wear-out is not a
fluke of this sample.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert bearing_fit.param_cb("beta")[0] > 1.5

Each failure mode's intensity, with bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A failure mode's **intensity** is how often that kind of failure is
happening on one item at a given age: failures per month, say. Its
reciprocal is the mode's **MTBF** at that age, the average time between
failures of that kind if the item stayed as it is then. The **cumulative
intensity** is the running total: how many failures of that kind one item is
expected to have had by that age. All three are estimates from a finite
record, so each comes with **confidence bounds**: the range of values the
data cannot rule out.

``cif_cb``, ``iif_cb``, ``mtbf`` and ``mtbf_cb`` are the single-process
methods of the same names, with the mode as ``event`` (they are the mode's
own model's bounds, ``pumps.models[event].cif_cb`` and so on, and take the
same ``alpha_ci``, ``bound`` and, for the last two, ``method``). Where is
each mode at the end of the 40 months?

.. jupyter-execute::

    for mode in pumps.event_types:
        rate = float(pumps.iif(T, mode))
        lo, hi = pumps.iif_cb(T, mode)
        m_lo, m_hi = pumps.mtbf_cb(T, mode)
        print(f"{mode:8s} {rate:.3f} failures a month (95%: {lo:.3f} to {hi:.3f});"
              f" MTBF {float(pumps.mtbf(T, mode)):.1f} months ({m_lo:.1f} to {m_hi:.1f})")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(pumps.iif_cb(T, "seal"), pumps.models["seal"].iif_cb(T))
    assert np.allclose(pumps.mtbf_cb(T, "bearing"),
                       pumps.models["bearing"].mtbf_cb(T))

All modes together
~~~~~~~~~~~~~~~~~~

The owner of a pump mostly cares how often it stops, whatever the reason.
Because the modes are independent, their intensities simply add:
``total_cif``, ``total_iif`` and ``total_mtbf`` are the expected number of
failures of any kind, the rate of failures of any kind and the MTBF of the
pump as a whole. Their bounds, ``total_cif_cb``, ``total_iif_cb`` and
``total_mtbf_cb``, add the modes' uncertainties in the same way (the
variance of a sum of independent estimates is the sum of their variances)
and are then formed on the log scale, as the single-process bounds are, so
they cannot go below zero:

.. jupyter-execute::

    print("failures of any kind per pump by 40 months:",
          round(float(pumps.total_cif(T)), 2), pumps.total_cif_cb(T).round(2))
    print("failures of any kind per pump-month at 40 :",
          round(float(pumps.total_iif(T)), 3), pumps.total_iif_cb(T).round(3))
    print("MTBF of a pump at 40 months               :",
          round(float(pumps.total_mtbf(T)), 2), pumps.total_mtbf_cb(T).round(2))

In symbols, with :math:`\hat\Lambda_k(t)` the fitted cumulative intensity of
mode :math:`k` and :math:`\mathrm{se}_k(t)` its standard error (the delta
method, from that mode's parameter covariance), the total is
:math:`\hat\Lambda(t) = \sum_k \hat\Lambda_k(t)`, its standard error is
:math:`\mathrm{se}(t) = \sqrt{\sum_k \mathrm{se}_k(t)^2}`, and the bounds are
:math:`\hat\Lambda(t) \exp(\pm z \, \mathrm{se}(t) / \hat\Lambda(t))`. The
intensity is treated the same way, and the bounds on the MTBF are the
reciprocals of the bounds on the intensity. A model with a single mode has
the total's bounds equal to that mode's.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(pumps.total_iif(T),
                      sum(pumps.iif(T, k) for k in pumps.event_types))
    _lo, _hi = pumps.total_cif_cb(T)
    assert _lo < pumps.total_cif(T) < _hi

Growth per mode: better, level or worse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

"Reliability growth" asks whether failures are becoming rarer (the item is
getting better), arriving at a steady rate (staying level) or becoming more
frequent (getting worse). Asked of all failures together, the answer can
hide what matters: one mode wearing out behind another that is steady.
``growth()`` asks it of each mode, in one table with a row per mode, so the
owner can see which modes need attention and which are under control:

.. jupyter-execute::

    table = pumps.growth()
    print(table.T.to_string(float_format=lambda v: f"{v:.3g}"))

Reading down a column:

- ``parameter`` is the parameter of the intensity model that carries the
  trend, ``estimate`` its fitted value and ``lower 95%`` / ``upper 95%`` its
  confidence interval (``param_cb``). For Crow-AMSAA it is ``beta``: below 1
  the intensity is falling, at 1 it is constant, above 1 it is rising.
  (``alpha`` plays that part for ``Duane``, with the same reading, and
  ``beta`` for ``CoxLewis``, where the dividing value is 0.)
- ``no trend`` is that dividing value, and ``p_value`` tests whether the data
  are consistent with it. A small p-value says the trend is real; a large
  one says only that these data cannot tell the mode's intensity from a
  constant one, which with few failures is not proof that it is constant.
- ``trend`` is the conclusion at the level ``alpha_ci``: ``"increasing"``
  (failures becoming more frequent: getting worse), ``"decreasing"`` (getting
  better) or ``"none"`` (no trend shown), the words of the trend tests.
- ``iif`` and ``mtbf`` are the mode's intensity and MTBF at the end of
  observation, with their bounds, and ``share`` is the mode's share of the
  total intensity then: the fraction of the failures happening now that are
  of this kind.

Here the seal failures show no trend and the bearing failures an increasing
one, and by 40 months the bearings cause most of the failures: the fix to
look for is in the bearings. ``growth(x=...)`` reads the intensities, MTBFs
and shares at another time, and ``alpha_ci`` sets the level of the bounds
and of ``trend``.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert table.loc["seal", "trend"] == "none"
    assert table.loc["bearing", "trend"] == "increasing"
    assert table.loc["bearing", "share"] > 0.5
    assert np.isclose(table["share"].sum(), 1.0)

The test is a Wald test on the scale of the parameter's interval (the log
of a positive parameter): :math:`z = \log(\hat\beta / 1) /
\mathrm{se}(\log\hat\beta)` for Crow-AMSAA, with a two-sided p-value from
the normal distribution, so ``trend`` is ``"none"`` exactly when the
interval contains the ``no trend`` value. A homogeneous Poisson process
(``dist=HPP``) has a constant intensity by construction and no parameter to
test, so ``growth()`` refuses it and says to refit with ``CrowAMSAA``,
``Duane`` or ``CoxLewis``.

Forecasts: how many failures to expect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A forecast answers a planning question: how many failures of each kind will
the pumps have over the next year, and how many spares and call-outs is it
sensible to plan for? The **expected** number is the model's average: the
cumulative intensity gained over the window by each pump, added over the
pumps. The number that actually happens is a whole number that varies by
chance around that average even if the model is exactly right, so the
forecast also gives a **prediction interval**: a range that the actual count
falls in with the stated probability.

That is a different thing from a confidence bound. A confidence bound is
about the *average* (how well the data pin down the expected number); a
prediction interval is about the *outcome* (what will be seen). More data
narrow a confidence bound towards nothing, but never a prediction interval:
chance remains.

``forecast`` is :func:`surpyval.forecast` for this model, with the same
arguments and the same ``Forecast`` result (see "Expected counts and
prediction intervals" above): ``event`` picks a mode, and without it the
forecast is of failures of any kind. With ``age`` left out the units are the
fitted pumps, each from the end of its own observation. The next 6 and 12
months:

.. jupyter-execute::

    print(pumps.forecast(horizon=[6, 12], alpha_ci=0.1))
    for mode in pumps.event_types:
        f = pumps.forecast(horizon=[6, 12], alpha_ci=0.1, event=mode)
        print(f"{mode:8s} next 12 months: expect {f.expected[-1]:.1f},"
              f" 90% prediction interval {f.lower[-1]:.0f} to {f.upper[-1]:.0f}")

The modes' expected counts add up to the total's. Given its intensity the
count of each mode is Poisson, and because the modes are independent so is
the total, with the sum of their means. As for a single process the interval
carries the uncertainty of the fitted parameters too, each mode's fitted
apart (``uncertainty=None`` takes them as exact, and gives the Poisson
interval, too narrow with little data); ``total_cif_cb`` shows how uncertain
the expected number itself is. ``surpyval.forecast(pumps, ...)``
is the same forecast of all modes, and ``age``, ``n`` and ``limit`` describe
other units (a new pump is ``age=0``).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    import surpyval as surv

    _all = pumps.forecast(horizon=[6, 12], alpha_ci=0.1)
    _each = [pumps.forecast(horizon=[6, 12], event=k) for k in pumps.event_types]
    assert np.allclose(_all.expected, sum(f.expected for f in _each))
    assert np.allclose(surv.forecast(pumps, horizon=[6, 12]).expected,
                       _all.expected)
    assert np.allclose(
        _all.expected, 5 * (pumps.total_cif(T + np.array([6, 12])) - pumps.total_cif(T))
    )

The fitted parameters, and a saved model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``summary()`` is the single-process table (estimate, standard error and
Wald interval of each parameter), stacked over the modes:

.. jupyter-execute::

    print(pumps.summary().round(3))

A model saved with ``to_dict`` or ``to_json`` keeps each mode's parameters
and their covariance and the end of observation, so the restored model gives
the same bounds, the same ``growth()`` table and ``summary()``, and the same
forecasts for the ages it is given. It keeps no data, so what needs the data
is refused, as on a restored single-process model: a forecast with ``age``
left out, Crow's exact bounds (``method="exact"``), ``plot`` and the
likelihood (``aic()``).

.. jupyter-execute::

    restored = CauseSpecificNHPP.from_dict(pumps.to_dict())
    print(restored.total_iif_cb(T).round(3))
    print(restored.forecast(age=[40.0] * 5, horizon=12, alpha_ci=0.1))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(restored.total_iif_cb(T), pumps.total_iif_cb(T))
    assert restored.growth().equals(pumps.growth())

Both classes also have a ``fit_from_df`` method that reads the columns of a
``pandas`` DataFrame (``x_col``, ``e_col`` and optionally ``i_col``,
``c_col``, ``n_col``, ``tl_col``, ``tr_col``), as every recurrent fitter
does (with ``e_col`` for the causes).

Saving and loading a fitted model
---------------------------------

Every fitted recurrence model can be serialised to a plain dictionary or a
JSON file and rebuilt later. The intensity model is stateless, so only its name
and the fitted parameters are stored (for the nonparametric MCF, the step
arrays); the reloaded model reproduces every prediction exactly. This works for
the parametric intensity fits (``CrowAMSAA`` / ``Duane`` / ``CoxLewis`` /
``HPP``), the nonparametric MCF, the proportional-intensity regression, the two
cause-specific containers, and the renewal / imperfect-repair models
(``RenewalModel`` — generalized renewal, G1 renewal, ARA, ARI).

``surpyval.from_dict`` (and ``surpyval.from_json``) restore any SurPyval model
without you needing to know which class wrote it:

.. jupyter-execute::

    import numpy as np
    import surpyval
    from surpyval.recurrent import CrowAMSAA

    events = np.sort(np.random.default_rng(0).uniform(0, 1000, 40))
    fitted = CrowAMSAA.fit(events)

    blob = fitted.to_dict()                    # -> dict
    restored = surpyval.from_dict(blob)        # <- dict
    t = np.array([100.0, 500.0, 900.0])
    print("match:", np.allclose(fitted.cif(t), restored.cif(t)))

A saved Poisson-process fit keeps its parameter covariance as well, so the
restored model gives the same standard errors, ``summary()`` and Wald bounds
as the fit, as the cause-specific models do. It keeps no data: the
likelihood (``aic()``), the diagnostics, ``plot`` and Crow's exact bounds
(``method="exact"``) need a refit, and say so.

.. jupyter-execute::

    print(fitted.cif_cb(t).round(2))
    print(restored.cif_cb(t).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(fitted.cif_cb(t), restored.cif_cb(t))
    assert np.allclose(fitted.standard_errors(), restored.standard_errors())

The renewal models store their family, lifetime distribution, repair parameter
and memory or Kijima type, and rebuild their simulator on loading, so the same
seed gives the same simulated MCF:

.. jupyter-execute::

    restored_ara = surpyval.from_dict(ara.to_dict())
    print(restored_ara.mcf([20, 40], random_state=1).round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(restored_ara.mcf([20, 40], random_state=1),
                       ara.mcf([20, 40], random_state=1))

They keep the fit's parameter covariance too, so the restored model gives the
same ``covariance()``, ``standard_errors()`` and Wald ``param_cb``, and the
same ``summary()`` where the repair parameter is inside its range. Where it is
on the edge of its range (perfect or minimal repair), its
interval is a profile-likelihood one, which needs the data: the restored model
refuses it, and ``summary()``, and says so.

.. jupyter-execute::

    print(restored_ara.param_cb("alpha").round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(restored_ara.param_cb("alpha"), ara.param_cb("alpha"))

Use ``to_json`` / ``from_json`` for a file directly. The data and the
log-likelihood are not serialised, so what needs them -- the likelihood and
the information criteria, profile-likelihood intervals, diagnostics, the
repair test and ``plot`` -- needs a re-fit. What needs only the estimates and
their covariance works on a reloaded model: the Wald bounds of the
Poisson-process, renewal and proportional-intensity models, a non-parametric
MCF's Wald ``mcf_cb`` (it keeps its variance; its bootstrap refits the
data, and needs a re-fit), and a ``CauseSpecificNHPP``'s Wald
bounds, ``growth()`` and ``summary()``.

References
----------

.. [1] Kaminskiy, M.P. and Krivtsov, V.V., 2010. G1-renewal process as repairable system model. Reliability: Theory & Applications, 1(3) (issue 18). arXiv:1006.3718.

Multi-State Models
==================

.. note::

    Every example on this page is executed when the documentation is built, so
    the outputs shown are produced by the installed version of surpyval.

What a multi-state model is
---------------------------

Ordinary survival analysis follows each unit from one state ("alive",
"working") until a single event moves it into another ("dead", "failed").
Many histories have more than two states. A patient can fall ill, recover,
fall ill again and die; a pump can run, run degraded, be repaired and fail;
a borrower can pay, fall behind, catch up or default. A *multi-state model*
describes such a history as moves between a fixed set of *states*. A move
straight from one state into another is a *transition*; a state with no way
out (death, scrapped, default) is *absorbing*.

The questions it answers are the ones people ask about such histories:

- How likely is a unit to be in each state at a given time? These are the
  *state occupation probabilities*. In an illness-death model, they say
  what share of patients are healthy, ill and dead five years on.
- Starting from one state at time :math:`s`, how likely is a unit to be in
  each state at a later time :math:`t`? These are the *transition
  probabilities* :math:`P(s, t)`, a matrix with a row for each starting
  state. "Given that a pump is degraded today, how likely is it to have
  failed within a year?" is one of its elements.
- How do covariates change the hazard of each transition, and so the
  probabilities?

Competing risks are the simplest multi-state model (one starting state and
an absorbing state for each cause), and ordinary survival is simpler still
(two states, one transition). With a single transient state SurPyval's
multi-state estimate is exactly the competing-risks cumulative incidence of
:doc:`Competing Risks SurPyval Modelling`; with one transition, exactly one
minus the Kaplan-Meier estimate.

When to use one
---------------

Use a multi-state model when units pass through intermediate states that
matter: a disease stage, a degraded mode, a repair, a relapse. Ignoring the
intermediate state either loses information (fitting only the time to the
final state) or biases the answer (treating the move into the intermediate
state as censoring, which it is not).

The estimates on this page assume the process is *Markov*: where a unit goes
next, and how soon, depends on the state it is in and the time (on the
model's clock), not on how long it has been in that state or how it got
there. The state occupation probabilities from the starting distribution
remain valid estimates without that assumption (Datta and Satten, 2001),
but the transition probabilities from a later time :math:`s` need it. If
the time spent in the current state drives the hazard (a "clock-reset" or
semi-Markov process), these estimates do not describe it.

How the data are laid out
-------------------------

Each row is a *spell*: the time a unit spent in one state. A spell has

- ``state``: the state the unit was in;
- ``tl``: when the spell began (the unit's entry into the state, or into
  the study);
- ``x``: when it ended;
- ``e``: the state the unit moved into at ``x``, or missing (``None``)
  where the spell ended because observation stopped (censoring);
- optionally ``i``, the unit (``i_col`` for a DataFrame), and ``n``, a
  count of identical units.

A unit's spells follow one another: the second starts where the first
ended. A unit can also enter part-way through, in any state (delayed entry,
or left truncation): it counts as at risk only from its ``tl``.

This "long" form is the one R's ``survival`` package uses for multi-state
data. R's ``mstate`` uses a "stacked" form instead, with one row for every
transition a spell could have ended in; ``surpyval.multistate.to_stacked``
and ``from_stacked`` convert between the two.

.. _multistate-from-data:

From a SurpyvalData
-------------------

The spells can also be held in a :class:`~surpyval.SurpyvalData`, the
package's one container for data: ``s`` is the state during each row (the
spell), ``e`` the state moved into at ``x`` (blank where the unit was still
in ``s`` when last seen), ``i`` the unit and ``tl`` the entry. Every
multi-state model fits it directly, ``fit(data, transitions=...)``, with
the same result as from the arrays; the other data arguments are then left
out, and the regressions take the data's covariates ``Z`` with their
names. Five patients in an illness-death model:

.. jupyter-execute::

    import surpyval as sp
    from surpyval.multistate import MultiState, TransitionMatrix

    data = sp.SurpyvalData(
        x=[2, 6, 3, 8, 4, 7, 9],
        s=["healthy", "ill", "healthy", "ill", "healthy", "healthy",
           "healthy"],
        e=["ill", "dead", "ill", None, "dead", None, None],
        i=[1, 1, 2, 2, 3, 4, 5],
        tl=[0, 2, 0, 3, 0, 0, 0],
        unit="months",
    )
    model = MultiState.fit(data, transitions=TransitionMatrix.illness_death())
    model.occupancy(5, "ill")

Two in five patients are ill at 5 months. ``SurpyvalData.from_dataframe``
builds the same data from a table (``s_col``, ``e_col``, ``i_col``,
``tl_col``).

Data without ``s`` is the case of one starting state: every row starts
from it, so competing-risks data (the cause in ``e``) fits as it is. The
starting state is the one state of ``transitions`` that nothing moves
into, or ``"event-free"`` (the name ``TransitionMatrix.competing_risks``
gives it) where no ``transitions`` are given; where the transitions have
several such states, give ``s``. A row that failed with no state entered
(a masked cause), data with no ``e``, and data without ``s`` whose units
have several rows (stretches of a unit's life, or repeated events) are
refused, saying what fits them.

The terminal flag ``a`` of a ``SurpyvalData`` is not needed here: a
terminal event is the same idea as entering an absorbing state, which the
transitions already say, so the fits ignore it.

A row with ``c = 2`` is a move known only to lie between two times (see
:ref:`multistate-interval-moves`): ``ParametricMultiState`` and
``ParametricMultiStateRegression`` read its ``[xl, xr]`` as the two
columns of their ``x``, with the same fit as from the arrays; the
non-parametric and Cox models refuse it. A left-censored row (``c =
-1``, a move into ``e`` at some time before ``x``) is read by the same
two as a move between the start of its spell and ``x`` (see
:ref:`multistate-left-censored`), and refused by the others. Right
truncation (``tr``) is taken by the same two, with ``reached=`` (see
:ref:`multistate-right-truncated`). The models take neither weights nor
measurements (``m``); data holding either is refused, saying what to
do. A ``SurpyvalData`` whose
``time_varying_covariates`` hold each unit's path (keyed by its ``i``) is
taken by ``ParametricMultiStateRegression`` (see
:ref:`multistate-time-varying`) and refused by the others. ``s`` is also another name for ``state`` in
``fit``, and ``s_col`` for ``state_col`` in ``fit_from_df``.
The panel models below take arrays of visits, not a ``SurpyvalData``:
their ``s`` is the state seen at a visit, not the state during a row, so
``fit(data)`` is refused, saying so.

How the estimate works, in words
--------------------------------

At each time a transition is seen, the Aalen-Johansen estimate counts how
many units were in each state just before, and how many of them made each
move. The share of the units in state :math:`g` that moved to :math:`h`,
:math:`d_{gh} / r_g`, is the estimated chance of that move at that time.
Chaining these chances from :math:`s` to :math:`t` (multiplying the
matrices of them) gives the transition probabilities:

.. math::
    P(s, t) = \prod_{s < t_j \le t} \left(I + dA(t_j)\right),

where :math:`dA(t_j)` holds the shares :math:`d_{gh} / r_g` off the diagonal
and minus their row sums on it. Censored units simply stop counting in
:math:`r` after they leave, as in the Kaplan-Meier estimate.

The uncertainty comes in three versions, all standard: the Greenwood-type
and Aalen-type variances R's ``mstate`` computes, which build up the
variance of :math:`P` step by step from the variance of each step's shares,
and the infinitesimal jackknife (R ``survival``'s ``survfit``), which adds
up how much each unit moves the estimate. They agree closely on data of a
reasonable size.

A worked example: progression of MGUS
-------------------------------------

The MGUS data (Kyle et al., 2002; R's ``survival::mgus2``) follow 1,384
patients with monoclonal gammopathy of undetermined significance, a
condition that can progress to a plasma-cell malignancy (PCM). Patients
die with or without progressing: an illness-death model with the states
``mgus``, ``pcm`` and ``death``. Times are in months.

.. jupyter-execute::

    import numpy as np
    import surpyval as surv
    from surpyval.datasets import load_mgus2
    from surpyval.multistate import (
        MultiState,
        MultiStateProportionalHazards,
        TransitionMatrix,
    )

    spells = load_mgus2(spells=True)
    spells.head()

The patient with ``id`` 1 died at 30 months without progressing, so has one
spell. A patient who progressed has two: one in ``mgus`` ending in ``pcm``,
and one in ``pcm`` ending in ``death`` or censored.

First the states and the moves between them:

.. jupyter-execute::

    tm = TransitionMatrix.illness_death(("mgus", "pcm", "death"))
    tm

Then the Aalen-Johansen estimate:

.. jupyter-execute::

    model = MultiState.fit_from_df(
        spells, "x", "e", "state", tl_col="tl", i_col="id", transitions=tm
    )
    model

The share of patients in each state 10 and 20 years (120 and 240 months)
after diagnosis:

.. jupyter-execute::

    for state in model.states:
        print(state, model.occupancy([120, 240], state).round(3))

About 1% of patients are alive with PCM at any time: progression is rare
and PCM is quickly fatal, while most deaths come without progression. The
occupation probabilities over time, stacked so that they add up to 1:

.. jupyter-execute::

    ax = model.plot()

Bounds on the probability of being alive with PCM, with each variance:

.. jupyter-execute::

    for variance in ("greenwood", "aalen", "robust"):
        print(variance, model.cb(240, "pcm", variance=variance).round(4))

The transition probabilities from a later time answer questions about
patients who have already reached a state. For a patient alive with PCM at
five years (60 months), the chance of being dead by ten years:

.. jupyter-execute::

    model.occupancy(120, "death", s=60, from_state="pcm").round(3)

Covariates: a Cox model for each transition
-------------------------------------------

``MultiStateProportionalHazards`` fits a proportional-hazards model to each
transition: each transition has its own baseline hazard and, by default,
its own coefficients. It is fitted as one Cox model, stratified by
transition, to the stacked data, which is how R's ``mstate`` does it. Here,
the effect of sex and of age (in decades from 70) on each transition:

.. jupyter-execute::

    spells["age70"] = (spells["age"] - 70) / 10
    cox = MultiStateProportionalHazards.fit_from_df(
        spells, "x", ["age70", "male"], "e", "state", tl_col="tl",
        i_col="id", transitions=tm,
    )
    cox.summary()[["coef", "exp(coef)", "se(coef)", "p"]].round(3)

Each decade of age raises the hazard of dying without PCM by about 90% and
of dying with it by about 50%, but the hazard of progressing by only about
14%, an effect within its uncertainty; men die sooner without PCM. Where an effect is thought to be the
same on every transition, ``shared`` gives it one coefficient:

.. jupyter-execute::

    shared = MultiStateProportionalHazards.fit_from_df(
        spells, "x", ["age70", "male"], "e", "state", tl_col="tl",
        i_col="id", transitions=tm, shared=["male"],
    )
    shared.parameter_names

The predictions combine the transitions for one covariate row. For a man of
75 and a woman of 65 at diagnosis, the probability of being alive with PCM
and of being dead ten years on, with bounds that include the uncertainty of
the coefficients:

.. jupyter-execute::

    for z in ([0.5, 1.0], [-0.5, 0.0]):
        print(
            z,
            cox.occupancy(120, z, "pcm", from_state="mgus").round(4),
            cox.occupancy(120, z, "death", from_state="mgus").round(3),
            cox.cb(120, z, "death", from_state="mgus").round(3),
        )

The older man is less likely to be alive with PCM, because he is far more
likely to have died first: the occupation probabilities show the
transitions acting together, which their hazards alone do not.

Where few units are left at risk the predicted hazards of leaving a state
can add up to more than 1 at one time, and the predicted probabilities can
then leave [0, 1]; the model warns when a prediction reaches such a time.

Effects shared by some transitions, and proportional baselines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An effect can also be shared by *some* transitions only. Here sex is
thought to act the same way on the two ways of dying (with or without
PCM), but not necessarily on progression: ``shared`` takes a dictionary
from the covariate to the transitions that share its coefficient, each a
``(from, to)`` pair (or its name, ``"mgus -> death"``). The other
transitions keep their own coefficient.

.. jupyter-execute::

    into_death = [("mgus", "death"), ("pcm", "death")]
    grouped = MultiStateProportionalHazards.fit_from_df(
        spells, "x", ["age70", "male"], "e", "state", tl_col="tl",
        i_col="id", transitions=tm, shared={"male": into_death},
    )
    grouped.summary()[["coef", "se(coef)", "p"]].round(3)

A covariate can have several such groups (a list of lists of
transitions). Sharing is a constraint, so it is worth checking against
the model without it: twice the difference in log partial likelihood is
a likelihood-ratio statistic, here on one degree of freedom.

.. jupyter-execute::

    2 * (cox.log_likelihood - grouped.log_likelihood)

At about 2.2 (a p-value of about 0.14) the data do not argue against one
effect of sex on both ways of dying.

Two transitions can also be thought to have the *same shape* of hazard
over time, one a constant multiple of the other. For death with and
without PCM, for example, PCM may simply multiply the hazard of dying.
``proportional_baselines`` gives the transitions listed one baseline
hazard, the first transition's, and estimates the log of each other's
ratio to it as one more coefficient. Its exponential is the ratio of the
two hazards for units with the same covariates:

.. jupyter-execute::

    prop = MultiStateProportionalHazards.fit_from_df(
        spells, "x", ["age70", "male"], "e", "state", tl_col="tl",
        i_col="id", transitions=tm, shared={"male": into_death},
        proportional_baselines=into_death,
    )
    prop.summary()[["coef", "exp(coef)", "se(coef)"]].round(3).tail(1)

The hazard of dying is about five and a half times as high with PCM as
without it, at the same time since diagnosis, age and sex. Pooling the two baselines
borrows strength from the larger transition (there are far more deaths
without PCM), which helps where one transition has few events; the
price is the assumption, which a plot of the two cumulative baseline
hazards (``cumulative_hazard`` at zero covariates; their ratio should be
roughly constant in the separate model) can check.

This is R ``mstate``'s general design (Putter, Fiocco and Geskus, 2007):
one Cox model of the stacked data with a stratum for each transition, or
for each group with proportional baselines (with the indicator of each
transition but the first as a covariate), and each covariate expanded
into a column for each transition or group of transitions. The
predictions and their standard errors account for the covariance of the
shared coefficients across the transitions, as ``msfit`` and
``probtrans`` do. One difference from ``mstate``: two transitions that
share a baseline have the covariance :math:`\phi_h \phi_g \,
\widehat{\mathrm{var}}\, d\hat{\Lambda}_0` of their predicted
increments (:math:`\phi` each one's relative risk), whereas ``msfit``
uses :math:`\phi_h^2` (``h`` the lower-numbered transition), which
depends on the order the transitions are listed in. The estimates are the
same; the standard errors of the predictions differ (by about 7% to 13%
in the checks below).

Parametric models: a distribution for each transition
-----------------------------------------------------

The Aalen-Johansen estimate and the Cox models make no assumption about
the shape of each transition's hazard over time, and so they stop at the
last observed time and move in steps. A *parametric* multi-state model
instead gives each transition a distribution (a Weibull, say) on the
time since the start, fitted to the spells that could have ended in it.
Choose it when you need to

- **extrapolate**: predict past the last observation (the share of
  patients dead at 50 years, the share of pumps failed over a design
  life longer than the trial), as far as the distributions can be
  trusted there;
- **draw smooth curves**, which do not jump at each observed event, or
  summarise each transition in a few numbers (a shape and a scale);
- work with **few events**, where a step estimate is ragged.

The price is the assumption: each transition's hazard must follow its
distribution. Compare the fit with the Aalen-Johansen estimate where the
data are, as below, and with other distributions (``dist`` takes one for
every transition or a dictionary with one for each).

Each transition is fitted on its own: its events are the spells that
ended in it; the spells in the same state that ended in another
transition, or were censored, are censored; and a spell that began at
``tl`` (an entry into the state, or a late entry into the study) is left
truncated there. That is the maximum-likelihood fit of the whole model,
because its likelihood is a product of one factor per transition.

The probabilities then come from the *Kolmogorov forward equations*, which
say how :math:`P(s, t)` changes as :math:`t` moves on:
:math:`\partial P(s, t) / \partial t = P(s, t)\,Q(t)`, where
:math:`Q(t)` holds the transition hazards. SurPyval solves them by
chaining many short steps, each the exact answer for hazards that are
nearly constant over it (the matrix exponential, with a fourth-order
correction for hazards that change), on a grid that is refined until each
row of :math:`P(s, t)` is accurate to about :math:`10^{-8}`. With
exponential transitions (constant hazards) the answer is the matrix
exponential :math:`\exp\{Q\,(t - s)\}` exactly.

.. jupyter-execute::

    from surpyval.multistate import ParametricMultiState

    weibull = ParametricMultiState.fit_from_df(
        spells, "x", "e", "state", tl_col="tl", i_col="id", transitions=tm
    )
    weibull

The Weibull and Aalen-Johansen occupation probabilities agree where the
data are, and the Weibull model goes on past the last observation
(about 35 years):

.. jupyter-execute::

    times = [120, 240, 360]
    for state in weibull.states:
        print(
            state,
            weibull.occupancy(times, state).round(3),
            model.occupancy(times, state).round(3),
        )
    print("death at 50 years:", weibull.occupancy(600, "death").round(3))

Bounds come from the delta method over every transition's parameters
(their covariance is block diagonal, since each transition is fitted on
its own), on the log(-log) scale by default so that they stay in (0, 1):

.. jupyter-execute::

    weibull.cb([120, 240], "pcm")

In a simulation study of illness-death and progressive models with
constant and Weibull hazards (1000 replicates of each design at 100, 300
and 1000 units; ``scripts/studies/multistate_occupancy`` in the
repository), these bounds held their level at 300 and 1000 units for every
state, including one occupied 1% to 5% of the time: 95% bounds covered
93.3% to 97.2% cell by cell, 95.0% on average. At 100 units, where the
hazard out of the rare state rested on some 10 to 35 observed moves, the
bounds that involve the rare state were two to four points short (as low
as 91.2% for 95% and 86.0% for 90%), the band lying below the truth more
often than above it; ``bound_type="plain"`` was further short (85.0%).
With few moves between two states, read the bounds as somewhat
optimistic.

The bounds on one transition's parameter are ``param_cb``, by its name in
``parameter_names``: a Wald bound, the profile likelihood ratio, or a
bootstrap of the subjects. Whether the hazard of leaving a state rises or
falls with time, for instance, is whether a Weibull's ``beta`` is above or
below 1:

.. jupyter-execute::

    for move in ("mgus -> pcm", "mgus -> death", "pcm -> death"):
        print(move, weibull.param_cb(f"{move}: beta", method="lr").round(2))

Where every move's time is known these are the bounds of the transition's
own times. In a fit to moves in windows or to states seen at visits, where
the transitions are fitted together, they are over the likelihood of all of
them. A regression's coefficients have the same bounds.

``ParametricMultiStateRegression`` puts a parametric regression on each
transition (``WeibullPH`` by default; any of the proportional-hazards,
accelerated-failure-time and other parametric regressions, one for every
transition or one each), and predicts for given covariates:

.. jupyter-execute::

    from surpyval.multistate import ParametricMultiStateRegression

    reg = ParametricMultiStateRegression.fit_from_df(
        spells, "x", ["age70", "male"], "e", "state", tl_col="tl",
        i_col="id", transitions=tm,
    )
    for z in ([0.5, 1.0], [-0.5, 0.0]):
        print(z, reg.occupancy(120, z, "death").round(3),
              reg.cb(120, z, "death").round(3))

Expected length of stay
~~~~~~~~~~~~~~~~~~~~~~~

How long, on average, does a unit spend in each state over a period?
That is the area under its occupation probability curve,
:math:`L_b(s, t) = \int_s^t P(\text{in } b \text{ at } u)\, du`, the
multi-state version of the restricted mean survival time; over all the
states it adds up to :math:`t - s`. ``length_of_stay`` gives it, and
``length_of_stay_cb`` bounds it (the delta method on the logit of the
fraction of the time spent in the state, so the bounds stay between 0 and
:math:`t - s`):

.. jupyter-execute::

    for state in weibull.states:
        print(state, weibull.length_of_stay(240, state).round(1))
    weibull.length_of_stay_cb(240, "pcm").round(2)

Over the first 20 years an average patient spends about 9 of them with
MGUS and only a few months with myeloma.

With an additive hazards transition (``WeibullAH``) the model can fail to be
a distribution for some covariates and times: where a hazard is negative, or
a probability would be below 0 or above 1. Predictions there are ``nan``, with
one warning, as a single additive hazards model's are, and so is a length of
stay over such a time. Along a covariate path (below) such a prediction is
refused.

Semi-Markov models: the clock restarts in each state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The models above run every hazard on the time since the start (the
clock goes forward: a Markov model). Often the time that matters is the
time spent in the current state instead: the time since a repair, since
a relapse, since a machine was moved to standby. With ``clock="reset"``
each transition's hazard is a function of the time since the unit
entered its 'from' state (a semi-Markov model). Each transition is then
fitted on the times spent in the state, ``x - tl``, with no truncation;
``tl`` must therefore be the time the unit entered the state.

.. jupyter-execute::

    reset = ParametricMultiState.fit_from_df(
        spells, "x", "e", "state", tl_col="tl", i_col="id",
        transitions=tm, clock="reset",
    )
    reset.models[("pcm", "death")]

Here every patient starts with MGUS at diagnosis, so the transitions out
of it are the same on both clocks; only the hazard of death after
myeloma changes, which now falls with the time since the myeloma was
found (a shape below 1).

Where a unit is at time :math:`t` now depends on when it made each
earlier move, so the probabilities are no longer the solution of the
forward equations. SurPyval solves the *renewal equations* instead: the
rate at which units enter a state is the sum, over the states they come
from, of the rate they entered those states times the chance of leaving
for this one after the time since. It counts the entries into each state
on a fine grid (evenly spread within each cell), by convolution, and
halves the grid until the probabilities settle (to about
:math:`10^{-6}`). It is exact in the limit, deterministic, and works
with recovery (a cycle in the transitions) as well as without; R's
``flexsurv`` answers the same question by simulating paths.

.. jupyter-execute::

    for state in reset.states:
        print(state, reset.occupancy([120, 240], state).round(4),
              reset.cb(240, state).round(4))
    print("time with myeloma by 20 years:",
          reset.length_of_stay(240, "pcm").round(2))

``transition_probabilities(x, s)`` gives, row by row, the probabilities
for a unit that *entered* each state at ``s``; since the hazards depend
only on the time in the state, they depend only on ``x - s``. A
prediction from a later ``s`` needs ``from_state``: units under
observation at ``s`` have been in their states for different times.

A Cox model on the reset clock
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``MultiStateProportionalHazards`` takes ``clock="reset"`` too: a Cox
model of each transition on the time spent in its state, with no shape
chosen for the hazards. For the MGUS patients only the model of death
after myeloma changes, as before:

.. jupyter-execute::

    cox_reset = MultiStateProportionalHazards.fit_from_df(
        spells, "x", ["age70", "male"], "e", "state", tl_col="tl",
        i_col="id", transitions=tm, clock="reset",
    )
    cox_reset.summary()[["coef", "exp(coef)", "se(coef)", "p"]].round(3)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _a, _b = cox.params, cox_reset.params
    assert np.allclose(_a[[0, 1, 3, 4]], _b[[0, 1, 3, 4]], atol=1e-8), (_a, _b)
    assert abs(_a[2] - _b[2]) > 0.01 and abs(_a[5] - _b[5]) > 0.01, (_a, _b)

A Cox model's baseline hazards are steps: each jumps at the lengths of
the stays its moves ended. The time a unit spends in a state is then
one of those lengths, and the time it enters a later state is a sum of
them. So the probability of being in a state at a time is a finite sum
over the times the state can have been entered at, and SurPyval adds it
up exactly, with or without a way back; R's ``mstate`` simulates paths
for it (``mssample``). The Aalen-Johansen variance holds only for a
Markov model, and no variance estimator of such a sum is offered (Spitoni,
Verduijn and Putter 2012 derive its limit and propose resampling for its
bands), so the bounds are by the bootstrap: the model is refitted to
resamples of the units and the bound is read from the refits'
probabilities (``method="bootstrap"``; the default Wald bound is refused
on this clock, saying so). For the man of 75, ten years on:

.. jupyter-execute::

    man75 = [0.5, 1.0]
    print(cox_reset.occupancy(120, man75, "pcm", from_state="mgus").round(4))
    print(cox_reset.occupancy(120, man75, "death", from_state="mgus").round(3))
    print(cox_reset.cb(
        120, man75, "death", from_state="mgus", method="bootstrap",
        n_boot=100, random_state=1,
    ).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p = cox_reset.occupancy(120, man75, "death", from_state="mgus")
    _f = cox.occupancy(120, man75, "death", from_state="mgus")
    assert abs(_p - _f) < 0.005, (_p, _f)
    _w = cox.cb(120, man75, "death", from_state="mgus")
    _c = cox_reset.cb(
        120, man75, "death", from_state="mgus", method="bootstrap",
        n_boot=100, random_state=1,
    )
    assert np.all(np.abs(_w - _c) < 0.02), (_w, _c)

The probability of having died is within half a point of the forward
clock's, and its bootstrap bound within two points of that model's Wald
bound: the two clocks differ here only in the short time after myeloma.
The bootstrap is offered on the forward clock as well.

The sums rest on the lengths of the stays being recorded to a common
resolution (whole days, a tenth of a month), as recorded data are: the
times a state is entered at then fall on its multiples. The resolution
is found from the lengths themselves, whatever their unit (days given
as years are on the same grid). Stays of one recorded length are also
made equal before the fit: the difference of two recorded times carries
their rounding in its last digits, which would break ties, so lengths
within about :math:`10^{-8}` of their mean size of one another are
taken as one, as R's ``timefix`` does. Times with no common resolution,
such as simulated ones, are taken as they are; the number of entry
times then grows with every move, and a prediction that would hold more
than ten million of them refuses, saying to record the times on a grid.
A model with a way back needs that in practice: off a grid its entry
times multiply at every move.

Rows that carry on a stay
^^^^^^^^^^^^^^^^^^^^^^^^^

On the reset clock each row is, by default, a stay of its own: its
clock starts at its ``tl``. That is right when a unit is renewed in its
state: a machine censored at a preventive replacement and back in
service as good as new at the same moment, under the same ``i``, starts
a new stay. A stay you have split into rows yourself (at a change of
covariates, say) is different: the later rows carry on the stay, and
their clock must run on. Mark them with ``carry_on`` (a True or False
per row, ``carry_on_col`` for a DataFrame): a marked row is fitted on
the time since the stay began, left truncated at the time already spent
in the state. A marked row must be the same unit's next row, in the same
state, starting exactly (as stored) where the row before ended
censored, so times rounded on the way through a file are refused; anything
else is refused, saying which rows. On the forward clock the marks
change nothing, as each row's ``tl`` already says when it starts. (See
also :doc:`Conventions`.)

.. _multistate-time-varying:

Covariates that change during a stay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A covariate can change while a unit is in a state: a treatment started
part-way through an illness, a machine moved to a heavier duty between
repairs. ``ParametricMultiStateRegression`` takes each unit's covariate
path, once, in ``time_varying_covariates``: a dict ``{unit:
StepSchedule}`` (or a :class:`~surpyval.CovariatePath` for a covariate
that changes continuously), one for each unit in ``i``, on the clock's
time since the start. The fit splits every spell at its unit's changes
into rows with the covariates fixed, each ending censored but the last,
each entering where the one before ended; the path's columns follow those
of ``Z`` as ``time_varying_0``, ``time_varying_1``, ... The fit is
exactly the fit to the stays split by hand (and marked with
``carry_on``).

In words, the hazard of each move at a time is the one for the
covariates at that time, so the chance of staying in a state is the
product of the chances of staying through each stretch of fixed
covariates. For a spell split at the changes into stretches
:math:`(a_k, b_k]` with covariates :math:`z_k`, ending in a move at
:math:`x` (``d = 1``) or censored (``d = 0``), its factor for a move out
of the state is

.. math::
    \exp\Bigl\{-\sum_k \bigl[H(b_k \mid z_k) - H(a_k \mid z_k)\bigr]
    \Bigr\}\, h(x \mid z_K)^{d},

with the times since the start on the forward clock, and on the reset
clock the times since the unit entered the state: a split does not
restart the time in the state. A ``CovariatePath`` is cut into steps
(each holding the path's value at its middle), halved until no estimate
moves by more than 1% of its standard error; ``model.path_steps`` says
what that took.

.. code-block:: python

    from surpyval import StepSchedule

    # unit "a" starts treatment at 3, unit "b" never does
    paths = {
        "a": StepSchedule.from_changepoints([0, 3], [0.0, 1.0]),
        "b": StepSchedule.constant([0.0]),
    }
    model = ParametricMultiStateRegression.fit(
        x, Z, e, state, tl=tl, i=i, transitions=tm,
        time_varying_covariates=paths,
    )
    # the chance of being dead at 8 for a unit treated from 3
    model.occupancy(8, StepSchedule(edges=[0, 3, np.inf],
                                    Z=[[1, 0.0], [1, 1.0]]), "dead")

Predictions on the forward clock take a covariate path in place of a
row of covariates (``occupancy``, ``transition_probabilities``,
``length_of_stay``, ``cb``, ``cumulative_hazard``): the path gives every
covariate of the model, from the start of the prediction on.

Three things are refused rather than approximated, each saying what to
do instead:

- An accelerated failure time regression for a transition. A change of
  covariates there rescales the time already spent, so a stay's chance
  is not the product over its stretches. Proportional hazards, additive
  hazards and proportional odds regressions are taken.
- Predictions along a path on the reset clock. The semi-Markov solution
  needs each state's hazards as functions of the time in it alone; along
  a path they depend on when the state was entered too.
- Data with interval-censored moves (``x`` as ``[xl, xr]``) together
  with time-varying covariates: the move's unknown time would fall among
  the covariate changes.

The path is taken to be *external*: known in advance and not driven by
the unit's own moves (a planned dose, a duty schedule). A covariate that
the process itself changes (a measurement that worsens as the disease
progresses) is not external, and the predicted probabilities along it
are then not the chances they appear to be.

.. _multistate-interval-moves:

Moves known only to lie between two times
-----------------------------------------

Sometimes a move is not seen when it happens but is found at an
inspection: a pump last seen working at one inspection is found degraded
at the next; a patient well at one visit is ill at the next. The move
happened at some unknown time between the two looks. Give such a spell's
``x`` as two times, ``[xl, xr]``: the last time the unit was seen in its
state and the first time it was seen in the next (``xl = xr`` for a
spell whose end is known, and for a censored one). The spell that the
move began starts somewhere in that interval; give its ``tl`` as either
end of it (the time the unit was first seen there, say), and the unit
``i``, which ties the two together.

.. jupyter-execute::

    from surpyval import Exponential

    inspected = ParametricMultiState.fit(
        x=[[2, 4], [7, 7], [3, 3], [1, 2], [6, 6]],
        e=["degraded", "failed", "failed", "degraded", None],
        state=["working", "degraded", "working", "working", "degraded"],
        tl=[0, 4, 0, 0, 2],
        i=[1, 1, 2, 3, 3],
        transitions=[
            ("working", "degraded"), ("working", "failed"),
            ("degraded", "failed"),
        ],
        dist=Exponential,
    )
    inspected.params.round(4)

Unit 1 was found degraded at 4 after working at 2, and failed at 7;
unit 3 was found degraded at 2 and was still degraded at 6.

The same spells in a :class:`~surpyval.SurpyvalData` mark each such move
with ``c = 2`` (and ``x`` as ``[xl, xr]``, or the ends in ``xl`` and
``xr``); the fit is the same:

.. jupyter-execute::

    import surpyval as sp

    data = sp.SurpyvalData(
        x=[[2, 4], [7, 7], [3, 3], [1, 2], [6, 6]],
        c=[2, 0, 0, 2, 1],
        e=["degraded", "failed", "failed", "degraded", None],
        s=["working", "degraded", "working", "working", "degraded"],
        tl=[0, 4, 0, 0, 2],
        i=[1, 1, 2, 3, 3],
    )
    ParametricMultiState.fit(
        data,
        transitions=[
            ("working", "degraded"), ("working", "failed"),
            ("degraded", "failed"),
        ],
        dist=Exponential,
    ).params.round(4)

The likelihood then averages over the unknown time of the move: the
chance of staying in the old state until then, times the rate of the
move then, times the chance of what was seen of the unit afterwards had
it entered the new state then, added up over every time in the interval.
That ties the transitions together (the moves out of the old state
share the integral, and so do the old and new states' hazards), so they
are no longer fitted one at a time but all at once, from their one-at-a-
time fits to the middles of the intervals, and the covariance is the
inverse of the whole likelihood's curvature, with terms between
transitions. A move that is the only way out of its state, into a state
that is never left, ties nothing: the average is the chance of still being
in the old state at ``xl`` less that at ``xr``, and the transition is
fitted on its own, as a distribution to interval-censored data.

On the clock reset the next spell's hazard runs from the
unknown entry, so its density is averaged over the interval too (and
over the next interval, where that move was found at an inspection as
well). The integrals use tanh-sinh quadrature, which stays accurate
where a hazard is infinite at the start of an interval (a Weibull with a
shape below 1). Where a hazard is steep, the interval is cut into smaller
ones until the quadrature gives the chance of leaving the state in each
that the cumulative hazard does.

A joint likelihood can lack a maximum as any other can, and ``maximum``
says so of the joint likelihood itself, not of the fits that start its
search:

- Where no unit with one value of a covariate made a move, that move's
  coefficient runs off to minus infinity. A transition fitted on its own is
  refused then, as its regression refuses such data, with its name. One
  tied to others is fitted, warns "No finite maximum" and names the
  transition and the coefficient.
- Where a single time is consistent with everything seen of a transition,
  or its intervals only meet at one, a distribution gathered ever more
  tightly around that time explains it ever better. A transition fitted on
  its own then gets what its distribution's own fit says: a refusal, or
  "no finite maximum". One tied to others is refused if the move was made
  at that time by a unit whose move was timed exactly, which proves that
  there is no maximum. Otherwise what the units did before and after the
  move may yet decide between the times, and the fit is ``"unverified"``,
  with a warning that names the transition. Its estimates may be right,
  but nothing proves it; a distribution with one parameter
  (``Exponential``) does not gather anywhere.
- Where a transition's moves were all made by the first look and those
  still in the state were looked at later, the likelihood can rise as its
  hazard flattens, to a chance of moving at once and never after. Such a
  fit is ``"unverified"`` or has "no finite maximum" too.

An additive hazards transition (``WeibullAH``) can have a negative hazard
for some covariates. As in a single additive hazards model, the fit keeps it
from that where a unit was seen: at each inspection every hazard out of the
state the unit was in, and at the end of an interval that of the move made.
Where a unit's window opens (its ``tl``, or 0) nothing was seen, and only the
cumulative hazard, of all the moves out of the state together, is kept from
below 0. A Weibull hazard of shape above 1 starts from 0, so with a protective
covariate the hazard is negative at first, and the chance of having stayed is
above 1 inside an interval from 0. The chance of what was seen is still
between 0 and 1. The fit then says, in one warning, for which transitions and
until when; a proportional hazards model has no such limit. A fit that ends
where a hazard is 0 at an inspection says that it is on the boundary, and its
``maximum`` is ``"unverified"``.

The model takes each move to be direct: in the interval the unit went
from one state to the next with nothing in between. Where it might have
passed through another state unseen (fallen ill and recovered between
visits), the data are panel data, below. With a single transition the
fit is the univariate interval-censored fit (``Weibull.fit`` with ``c =
2``), and as an interval narrows to a point the fit becomes the one with
the move's time known; both are tested. With constant hazards and no way
back, the model's likelihood is R ``msm``'s for the same visits with
exactly timed deaths (``obstype = 2``), and the fit agrees with msm's
to :math:`10^{-6}` (``scripts/reference/reference_r_multistate_interval.R``);
simulated inspections recover Weibull hazards, and their bounds cover at
their nominal level (``surpyval/tests/calibration/test_coverage_multistate_interval.py``).

.. _multistate-left-censored:

Moves found after the fact: left censoring
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sometimes all that is known is that a move had happened by a time: a
unit first looked at is found already failed, a patient is first seen
already ill, with no earlier look that saw it in its old state. The
move is *left censored*: at some time between the start of the spell
(its ``tl``, or 0) and the look. Give it as ``x = [-inf, xr]`` (or, in a
``SurpyvalData``, ``c = -1`` with the state found in ``e``):
``ParametricMultiState`` and ``ParametricMultiStateRegression`` read it
as a move in the interval from the spell's start to ``xr``, on either
clock, and integrate over its time as above. With two states it is the
univariate left-censored observation: ``Weibull.fit`` with ``c = -1``
(divided by :math:`S(t_l)` where the spell starts late), checked to
:math:`10^{-8}` in the log-likelihood on both clocks.

.. _multistate-right-truncated:

Units seen only because they reached a state: right truncation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some data hold only the units that reached a state by a cut-off: a
register of deaths up to a date, the returned units of a fleet, patients
found through a diagnosis. Units that had not got there by then are
missing altogether, so the ones seen are those that moved early, and a
fit that ignores this overstates every hazard on the way. Give each
unit's cut-off in ``tr`` (on each of its rows, ``inf`` for a unit not
truncated) and the state it had to reach in ``reached`` (by default the
one absorbing state). Each truncated unit's likelihood is then divided
by its chance of reaching that state by its cut-off from where its first
spell starts:

.. math::
    \frac{L(\text{history})}{P(\text{enter } r \text{ by } \tau \mid
    g_0 \text{ at } t_0)},

the chance on the right being the occupation probability of :math:`r`
in the model with every way out of :math:`r` removed (so a unit that got
there stays), from the product integral of the forward equations. Every
transition is then fitted at once, as with interval-censored moves.
With two states it is the univariate right-truncated fit
(``Weibull.fit(x, tl=tl, tr=tr)``, :math:`f(x) / (F(\tau) - F(t_l))`),
checked to :math:`10^{-8}`, with and without covariates.

In a simulated register (an illness-death model with Weibull hazards,
1,200 units healthy at 0 with cut-offs uniform on 2 to 12 years, the 488
dead by their cut-off kept) the fit with ``tr`` recovered all six
parameters within one standard error of the truth; the fit that ignores
the truncation put the scales of healthy to ill, healthy to dead and ill
to dead at 4.6, 9.8 and 6.0 (truth 6, 25 and 8), 9 to 18 standard
errors off (seed 710; ``scripts/studies/multistate_truncation_register.py``).

Two things follow from the sampling. Where every unit is truncated, a
move that would have kept a unit from reaching the state in time may not
show in the data at all: patients found through a diagnosis of illness
show no deaths before illness, yet the hazard of that death lowers each
patient's chance of being found. A transition with no moves is then
refused, saying so; units that were not truncated (``tr = inf``) and
were followed in its 'from' state are what show such moves. And the
truncated units carry little information on the level of a hazard (only
through the timing of their moves), so a hazard can run to 0 where
nothing else pins it: the fit then warns that it has no finite maximum,
and that transition's standard errors are ``nan``; the other
transitions' standard errors are then taken with that hazard held where
it ran to (the inverse of the curvature in their parameters alone), as
the warning says. Near this limit, before a hazard runs all the way to
0, Wald bounds (``cb``, the standard errors) can mislead even where the
fit reports a maximum: with few events, all of them truncated, an
estimate can sit far from the truth with a small standard error, as the
univariate right-truncated fit does on the same data, because the
curvature at the estimate does not describe a likelihood that flattens
towards the limit. Use likelihood-ratio bounds where the model offers
them, and treat a hazard that the truncated units alone inform with
caution.

Right truncation is taken on the forward clock only (the reset clock's
chance of reaching the state would need the renewal equations solved
inside the likelihood), with a unit's covariates the same on each of its
rows, and not with time-varying covariates; each is refused, saying
what to do.

States seen only at visits (panel data)
---------------------------------------

Often nobody sees a unit change state. A patient's condition is graded at
clinic visits, a component is found worn at an inspection, a survey asks
each wave who is employed. All that is known is the state at each visit,
so a move happened at some unknown time between two visits, and a unit
may even pass through a state between visits that is never seen (ill and
recovered again). Spells cannot be written down, and the models above do
not apply.

``PanelMultiState`` fits the standard model for such *panel data*
(Kalbfleisch and Lawless 1985, and R's ``msm``): a Markov chain in
continuous time with a constant *transition intensity* for each allowed
move, the rate of that move while a unit is in its 'from' state. Over a
gap of length :math:`t` the probability of going from state :math:`r` to
state :math:`s`, by any route, is element :math:`(r, s)` of the matrix
exponential :math:`P(t) = \exp(Q t)`, :math:`Q` the matrix of
intensities. Each unit contributes the probability of the states it was
seen in, given its first, multiplied over the gaps between its visits;
the intensities that make the data most likely are the estimates. The
mean stay in a state is one over the total rate of leaving it.

The data are one row per visit: the time (``x``), the state seen
(``s``) and the unit (``i``). Three kinds of row go beyond a plain
visit:

- a move into an absorbing state timed exactly (a death, a scrapping):
  name the state in ``exact_entry``, and the row means "in some other
  state just before, entered this one at this time";
- a visit that saw only a set of states ("alive, condition not
  recorded"): give it a code and say what the code means in
  ``censored``, ``{"alive": ["healthy", "ill"]}``;
- a move seen as it happened, the unit having stayed in its previous
  state until then: ``obstype="exact"`` on that row.

Unlike the spell models, the allowed transitions must be given: they
cannot be read off the visits.

.. jupyter-execute::

    import numpy as np
    from scipy.linalg import expm
    from surpyval.multistate import PanelMultiState

    rng = np.random.default_rng(7)
    states = ["healthy", "ill", "dead"]
    Q = np.array([[-0.35, 0.3, 0.05], [0.2, -0.45, 0.25], [0, 0, 0]])
    x, s, i = [], [], []
    for unit in range(150):
        state, t = 0, 0.0
        for visit in np.arange(0.0, 6.0, 1.0):
            if visit > 0:
                p = expm(Q * 1.0)[state]
                state = rng.choice(3, p=p / p.sum())
            x.append(visit)
            s.append(states[state])
            i.append(unit)
            if state == 2:
                break

    panel = PanelMultiState.fit(
        x, s, i, transitions=[("healthy", "ill"), ("healthy", "dead"),
                              ("ill", "healthy"), ("ill", "dead")],
    )
    panel

The fitted intensities, with Wald bounds on the log scale, the
probabilities of each state later on for a unit healthy now (with
delta-method bounds), and the mean stays:

.. jupyter-execute::

    print(panel.summary()[["estimate", "lower", "upper"]].round(3))
    print(panel.transition_probabilities(2.0).round(3))
    print(panel.occupancy(2.0, "dead", from_state="healthy").round(3),
          panel.cb(2.0, "dead", from_state="healthy").round(3))
    print(round(panel.mean_sojourn("healthy"), 2),
          panel.sojourn_cb("healthy").round(2))

``PanelMultiStateRegression`` puts covariates on the log intensities,
each transition with its own coefficients or one ``shared`` by every
transition; a row's covariates hold over the gap that starts at it, so
they may change from visit to visit. The coefficients are log intensity
ratios, and ``summary`` shows the ratios with their bounds. ``pci``
(a list of times) lets every intensity change at those times, each later
period multiplying each transition's intensity by its own factor.

The model assumes the future depends only on the current state (Markov)
and, apart from ``pci`` and covariates, that the intensities stay the
same over time. The standard errors come from the observed information
(the exact gradient of the likelihood, differenced once), and the bounds
on probabilities from the delta method through the exact derivatives of
the matrix exponential.

Visits that record the wrong state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A visit does not always see the true state. A screening test misses a
disease or raises a false alarm, an inspector grades a worn part as
sound, a survey answer is wrong. Treated as the truth, every misreading
looks like a move there and back again, so the fitted intensities
between the confused states come out too high.

``misclassification`` says which states a visit can confuse: a list of
pairs (true state, recorded state). The model is then a *hidden Markov
model* (R ``msm``'s ``ematrix``): the true state moves as before, and a
visit of a unit truly in state :math:`r` records state :math:`o` with the
*misclassification probability* :math:`e_{ro}`, which is estimated with
the intensities; the probability of a correct reading is what a state's
wrong readings leave. The likelihood of a unit's rows is the sum, over
every sequence of true states at its visits, of the probability of the
sequence and of its readings (computed by the forward algorithm, not
by listing the sequences).

The model is no longer conditional on a unit's first state, since that
is not known either, so it needs the probability of each state at the
first visit, ``initial_probabilities``. By default every unit is taken
to be in the first state (a cohort followed from a defined start, as
``msm`` assumes); give the probabilities as a dict or one value per
state, or estimate them with ``"estimate"``.

Here 600 units of the model above start healthy (70%) or ill (30%); a
healthy unit is recorded as ill at one visit in ten, and an ill one as
healthy at one in five:

.. jupyter-execute::

    import pandas as pd

    rng = np.random.default_rng(11)
    E = np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.0], [0.0, 0.0, 1.0]])
    xm, sm, im, truth = [], [], [], []
    for unit in range(600):
        state = rng.choice(2, p=[0.7, 0.3])
        for visit in np.arange(0.0, 6.0, 1.0):
            if visit > 0:
                p = expm(Q * 1.0)[state]
                state = rng.choice(3, p=p / p.sum())
            xm.append(visit)
            sm.append(states[rng.choice(3, p=E[state])])
            im.append(unit)
            truth.append(states[state])
            if state == 2:
                break

    transitions = [("healthy", "ill"), ("healthy", "dead"),
                   ("ill", "healthy"), ("ill", "dead")]
    naive = PanelMultiState.fit(xm, sm, im, transitions=transitions)
    hidden = PanelMultiState.fit(
        xm, sm, im, transitions=transitions,
        misclassification=[("healthy", "ill"), ("ill", "healthy")],
        initial_probabilities="estimate",
    )
    hidden

The fit that takes the readings as the truth puts the two intensities
between "healthy" and "ill" at 0.49 and 0.57, where the truth is 0.3 and
0.2; with ``misclassification`` they are 0.30 and 0.23:

.. jupyter-execute::

    pd.DataFrame(
        {"truth": [0.3, 0.05, 0.2, 0.25],
         "readings as truth": naive.params,
         "with misclassification": hidden.params[:4]},
        index=naive.parameter_names,
    ).round(3)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert hidden.maximum == "not proven", hidden.maximum
    assert round(naive.params[0], 2) == 0.49, naive.params
    assert round(naive.params[2], 2) == 0.57, naive.params
    assert round(hidden.params[0], 2) == 0.30, hidden.params
    assert round(hidden.params[2], 2) == 0.23, hidden.params

The misclassification probabilities and the initial probabilities are
parameters like the intensities, with standard errors and Wald bounds
(``param_cb``; on the logit scale, so they stay between 0 and 1).
``misclassification_matrix`` gives the whole matrix, each row a true
state and each column what is recorded, and
``misclassification_matrix_se`` its standard errors:

.. jupyter-execute::

    print(hidden.summary()[["estimate", "lower", "upper"]].round(3))
    print(hidden.misclassification_matrix().round(3))
    print(hidden.initial_probabilities.round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _s = hidden.summary()
    for _name, _value in (
        ("healthy recorded as ill: probability", 0.1),
        ("ill recorded as healthy: probability", 0.2),
        ("ill: initial probability", 0.3),
    ):
        assert _s.loc[_name, "lower"] < _value < _s.loc[_name, "upper"], (
            _name, _s.loc[_name],
        )
        assert 0 < _s.loc[_name, "lower"] and _s.loc[_name, "upper"] < 1

``viterbi`` gives the most likely sequence of true states behind each
unit's rows, given everything recorded for it: where it differs from
the reading, the reading was probably wrong. The first unit was recorded
as healthy at its fourth visit, between an "ill" reading and its death;
the path takes that for a misreading. Over all the visits the path is
the true state at 89.2%, and the readings at 88.1%:

.. jupyter-execute::

    path = hidden.viterbi()
    print(path[path.i == 0])
    print(round(np.mean(np.array(sm) == np.array(truth)), 3),
          round(np.mean(path.state == np.array(truth)), 3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert path.s[3] == "healthy" and path.state[3] == "ill", path[:5]
    assert path.s[2] == "ill" and path.s[4] == "dead", path[:5]
    _read = np.mean(np.array(sm) == np.array(truth))
    _found = np.mean(path.state == np.array(truth))
    assert (round(_found, 3), round(_read, 3)) == (0.892, 0.881), (
        _found, _read,
    )

The predictions are of the true state: ``occupancy``, ``cb``,
``transition_probabilities`` and ``sojourn_cb`` work as before, and a
prediction without ``from_state`` starts from the initial
probabilities (when those are estimated, its bounds carry their
uncertainty too).

How the rows are read with ``misclassification``:

- a state's own label is a reading, which may be wrong;
- a code of ``censored`` states the true state: one of the states it
  lists. A code that lists a single state marks a visit whose state is
  known for certain (a diagnosis confirmed by a second test, the state
  at the start of the study): ``censored={"healthy for sure":
  ["healthy"]}``;
- an ``exact_entry`` row (a death at a known time) is the truth, and a
  state named there cannot be in ``misclassification``;
- ``obstype="exact"`` (a move seen when it happened) is refused: a
  reading that may be wrong cannot time a move.

A dict in place of the list holds a probability at a value known from
elsewhere, such as a test's published error rate, and estimates the
rest: ``misclassification={("healthy", "ill"): 0.1, ("ill", "healthy"):
None}``. A held probability is not a parameter; it shows in
``misclassification_matrix`` with a standard error of 0.

Some cautions. The data must be able to tell a misreading from a move:
that needs several visits a unit, close enough together that a
there-and-back between two of them is unlikely, and enough units (a few
hundred here). On small data, or with no misreadings to find, the best
value of a probability can be 0. The fit gives it as 0, the end of its
range, and says so in a warning and in the printed model. It has no Wald
bound (``nan``), and the other parameters' standard errors take it as
known; its likelihood-ratio bound (``method="lr"``) runs from 0. An
intensity estimated at 0 is reported in the same way. (One that covariates
or ``pci`` periods act on is not: only an effect that grows without end
takes it to 0, and the fit warns "No finite maximum".) The
likelihood of a hidden Markov model can have more than one maximum;
``maximum`` verifies that the fit is one, and the search starts each
probability at 0.1. A probability's bounds differ from ``msm``'s for a
true state with more than one wrong reading: SurPyval's are the delta
method on the probability's logit (checked against a Hessian taken in
the probabilities themselves). And the path ``viterbi`` gives can
differ from ``msm``'s for a unit that died at a known time: ``msm``
1.7.1 scores the death there as a snapshot, SurPyval as the likelihood
does, by the density of the move.

``PanelMultiStateRegression`` takes the same two arguments, and
covariates can act on the misclassification probabilities as well as on
the intensities (``msm``'s ``misccovariates``): a second kind of test, or
another reader, that misreads more often. Each pair's probability then
follows a multinomial logit against a correct reading,

.. math::

    \log\frac{e_{ro}(z)}{e_{rr}(z)} =
    \log\frac{e_{ro}(0)}{e_{rr}(0)} + \gamma_{ro}^T z,

:math:`z` being the covariates at the visit the reading was taken at
(those of an intensity hold over the gap that starts at a visit).
Two arguments say what acts on what, by column name or number:

- ``misclassification_covariates`` is a dict ``{(true, recorded):
  covariates}`` over the pairs of ``misclassification``, each pair with
  coefficients of its own; or covariates alone, which act on every
  estimated pair;
- ``intensity_covariates`` names the covariates that act on the
  intensities. By default every column of ``Z`` does, one named in
  ``misclassification_covariates`` or ``initial_covariates`` included;
  ``[]`` is none.

Here the ill of the data above are read again, at each visit by one of
two tests: the first misses the illness one time in five, as before, and
the second one time in two. The test says nothing of how units move, so
it is kept off the intensities:

.. jupyter-execute::

    from surpyval.multistate import PanelMultiStateRegression

    reader = np.random.default_rng(12)
    second = reader.integers(0, 2, len(xm))
    miss = reader.uniform(size=len(xm)) < np.where(second, 0.5, 0.2)
    ill = np.array(truth) == "ill"
    reread = np.where(ill, np.where(miss, "healthy", "ill"), sm)

    by_test = PanelMultiStateRegression.fit(
        xm, pd.DataFrame({"second test": second}), reread, im,
        transitions=transitions,
        misclassification=[("healthy", "ill"), ("ill", "healthy")],
        initial_probabilities="estimate",
        misclassification_covariates={("ill", "healthy"): "second test"},
        intensity_covariates=[],
    )
    print(by_test.summary()[["estimate", "lower", "upper", "ratio"]].round(3))
    print(by_test.misclassification_matrix([1]).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert by_test.maximum == "not proven", by_test.maximum
    _s = by_test.summary().loc["ill recorded as healthy: second test"]
    assert _s["lower"] < np.log(4) < _s["upper"], _s

The coefficient is a log odds ratio, here of a missed illness against a
found one, second test against first (the truth is
:math:`\log 4 = 1.39`); ``ratio`` is the odds ratio. The probabilities in
the summary are those at :math:`z = 0`, and ``misclassification_matrix``
takes the covariates it is wanted at. For a bound on a probability at
another :math:`z`, fit with that row subtracted from ``Z``. Give a
covariate only to pairs with readings enough to tell its values apart:
where no reading was wrong at one of them, the coefficient runs off, and the
fit warns "No finite maximum". Data that prove it beforehand are refused
with a ``NoFiniteMaximumError``, as where one test never recorded the wrong
state at all. (``maximum`` is ``"not proven"`` for a fit that passes every
check: nothing shows that no other values fit better.) Where two states can each be read as
the other, the model has a mirror image in which most readings are wrong
and the states change places; with a covariate on one of the two pairs
only, the mirror image is not the same model and can fit better. The
search starts from few misreadings and reports the maximum near there.

Covariates can act on the initial probabilities too (``msm``'s
``initcovariates``), where those are estimated:
``initial_covariates={"ill": "age"}``, or covariates alone for every
state. It is a multinomial logit again, against the first state a unit in
the data could start in, at the covariates of each unit's first visit. A
prediction without ``from_state`` then starts from the probabilities at
the covariates it is asked for, which ``initial_state_probabilities``
gives.

Not built: hidden Markov models whose outcome is a measurement rather
than a state (``msm``'s ``hmodel``: a marker with noise in each state).

Intensities that change with time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A constant intensity says the chance of a move in the next month is the
same however long the unit has been running, or in its state. Wear,
ageing and recovery rarely work like that. ``ParametricPanelMultiState``
takes the same visits and fits a distribution's hazard to each
transition instead (a Weibull by default, so each move has a scale and
a shape: a shape above 1 is a rate that rises, below 1 one that falls).
Two time scales are offered:

- ``clock="forward"`` (the default): each rate depends on the time
  since the start, such as age or hours since new (a *non-homogeneous*
  Markov model). The chance of going from one state to another between
  two visits, by any route, is still an element of a matrix
  :math:`P(t_{j-1}, t_j)`, now the solution of the Kolmogorov forward
  equations with rates that change along the way, found by the product
  integration ``ParametricMultiState`` uses.
- ``clock="reset"``: each rate depends on the time since the unit
  entered its current state (a *semi-Markov* model: a repaired item
  starting afresh, a disease stage with its own course). The time of
  entering a state is itself not seen, so the likelihood averages over
  it, and over the entry into every state the unit may have passed
  through between two visits unseen. Each unit is taken to have entered
  its first state at its first visit. In a progressive model (no going
  back to a state once left) those routes can be listed and every one
  is counted. With a way back (recovery) a unit could make any number
  of moves between two visits, so the routes of at most ``max_moves``
  moves (default 3) are counted; see below.

The fitted model is a ``ParametricMultiState``: the same occupation
probabilities, bounds and lengths of stay. With exponential
distributions either clock gives ``PanelMultiState``'s fit. Here the
data above were simulated with constant intensities: each fitted shape
is within two standard errors of 1, and the AIC barely moves (by less
than one, for four more parameters), so they give no reason to leave
the constant model:

.. jupyter-execute::

    from surpyval import Weibull
    from surpyval.multistate import ParametricPanelMultiState

    weibull = ParametricPanelMultiState.fit(
        x, s, i, transitions=[("healthy", "ill"), ("healthy", "dead"),
                              ("ill", "healthy"), ("ill", "dead")],
        dist=Weibull,
    )
    for name, value, se in zip(weibull.parameter_names, weibull.params,
                               weibull.standard_errors()):
        print(f"{name:24s} {value:8.3f} ({se:.3f})")
    print(round(panel.aic(), 1), round(weibull.aic(), 1))

Every transition is fitted at once (the moves share each gap's
probability), by BFGS on the log of each positive parameter, starting
from the constant-intensity fit; the covariance is the inverse of the
whole likelihood's numerical Hessian. On the forward clock the grid of
the product integral is fixed for the search (every visit time, and the
points between that the accuracy needs, chosen again at the estimate)
so that the likelihood is smooth in the parameters. Where units go back
and forth between two states faster than they are visited, the visits do
not tell how fast: the hazards then grow without end, and the likelihood
rises less and less. The search is stopped there, and so is the grid,
after far more steps and points than data that settle the hazards need.
The fit's ``maximum`` is then ``"unverified"`` or ``"no finite maximum"``,
with a warning that says what was left. (``"not proven"`` says that the fit
passed every check, not that no other is likelier: of 92 such fits to simulated
visits, 3 had a likelier one that a search from other shapes found, by 0.1, 2.1
and 4.1 in log-likelihood.) With exponential
distributions it matches ``PanelMultiState`` and R ``msm`` to
:math:`10^{-7}`; with Weibull hazards on the forward clock it matches R
``nhm`` (Titman 2011); on the reset clock it is checked against
adaptive quadrature and, where no state can be passed unseen, against
``ParametricMultiState`` with the moves interval censored. Simulated
visits recover the Weibull shapes, with bounds at their nominal
coverage (``surpyval/tests/calibration/test_coverage_multistate_panel_parametric.py``).

Few units, or a belief: a Bayesian fit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With few units, or a move seen only once or twice, the confidence bounds
above are rough (a fit warns below 15 observed moves). Where something is
known beforehand, ``ParametricPanelMultiState.fit_bayes`` (and the
regression's) combines it with the visits and gives credible intervals:
``occupancy_cri``, ``length_of_stay_cri`` and ``param_cri``. Each
transition's distribution needs a prior on each of its parameters, one
set for every transition or a set each:

.. code-block:: python

    import surpyval as sp

    model = ParametricPanelMultiState.fit_bayes(
        x, s, i, transitions=tm,
        priors={"alpha": sp.prior.between(1, 50),
                "beta": sp.prior.between(0.5, 4)})
    model.occupancy_cri(2.0, "ill")

See "States seen only at visits" in :doc:`Bayesian Fitting with SurPyval`,
which says why the priors are needed and when a fit is refused.

A way back on the reset clock
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With recovery, a unit seen healthy at two visits may have stayed
healthy, or fallen ill and recovered, or done that twice, and so on: on
the reset clock each of those routes enters a state at an unknown time,
and each needs its own integral. ``ParametricPanelMultiState`` (and the
regression) count the routes of at most ``max_moves`` moves in each gap
between visits (default 3) and leave out the rest. What is left out is
worked out at the estimate, gap by gap: the chance, given what was seen
before the gap, of more moves in it than are counted. That is how far
the gap's factor of the likelihood can be short. The largest is
``model.truncation_error`` and every gap's is in
``model.truncation_errors``; a warning names the worst gap when any is
above ``truncation_tol`` (default :math:`10^{-8}`). Raise ``max_moves``
until the warning goes, or until the estimates stop moving.

How many moves are needed depends on how many happen in a gap: about
the rate of leaving a state times the time between visits. With rates
of 0.2 to 0.45 a unit of time and visits a unit apart, bound 3 leaves
out up to about :math:`2 \times 10^{-4}` of a gap and the intensities
are within about 1% of the Markov fit's; each extra move cuts what is
left out about tenfold. Every extra move nests one more integral, so the
fit slows quickly as the bound rises. On 40 simulated units seen at 0 to
5, with constant rates of 0.05 to 0.3 (fitted with exponential
distributions, so the Markov fit is the exact answer):

.. list-table::
   :header-rows: 1

   * - ``max_moves``
     - largest share left out of a gap
     - log-likelihood short by
     - intensities off by up to
     - time to fit
   * - 1
     - 0.029
     - 5.6
     - 77%
     - 2 s
   * - 2
     - 0.0024
     - 0.38
     - 8.5%
     - 75 s
   * - 3
     - 0.0002
     - 0.030
     - 1.0%
     - 3 min

A Weibull fit (eight parameters) of 60 such units at bound 3 had not
finished after 40 minutes. For
rare moves or visits close together the default bound is ample; where
visits are far apart compared with the time a unit stays in a state,
the forward clock (``clock="forward"``, which takes cycles exactly) or
``PanelMultiState`` is the practical choice.

With exponential hazards the reset clock is the Markov model, so the
truncated fit approaches ``PanelMultiState``'s as ``max_moves`` rises
(checked in the tests, along with the exact chance of each number of
moves from one block matrix exponential, and adaptive quadrature for a
Weibull unit that falls ill and recovers between two visits).

Covariates with intensities that change with time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ParametricPanelMultiStateRegression`` is the same model with covariates:
a parametric regression for each transition (``WeibullPH`` by default, so
each move has a Weibull baseline and its own coefficients; any of the
package's parametric regressions can be given, ``WeibullAFT`` say). The
covariates are given per visit, as for ``PanelMultiStateRegression``: the
values recorded at a visit hold until the unit's next visit, so a
treatment started at a visit counts from then on.

In words: between two visits the unit's rates of moving are those of a
unit with that gap's covariates, so the chance of going from the state
seen at one visit to the state seen at the next is the same product
integral as above, worked out for that gap's covariates. On the forward
clock each distinct row of covariates gets its own grid (two rows that
differ in any covariate are two grids, so a covariate with many values,
such as a measurement taken at every visit, makes many grids and a slower
fit; see :ref:`multistate-coarsen`). On the reset clock the unit is
carried over its unknown entry times as before, each gap's hazards taken
at that gap's covariates.

With ``ExponentialPH`` regressions the model is
``PanelMultiStateRegression``'s, on either clock:

.. jupyter-execute::

    import numpy as np
    from surpyval import ExponentialPH
    from surpyval.multistate import (
        PanelMultiStateRegression, ParametricPanelMultiStateRegression,
    )

    z = (np.asarray(i) % 2).astype(float)  # a covariate per unit
    tm = [("healthy", "ill"), ("healthy", "dead"), ("ill", "healthy"),
          ("ill", "dead")]
    markov = PanelMultiStateRegression.fit(x, z, s, i, transitions=tm)
    ph = ParametricPanelMultiStateRegression.fit(
        x, z, s, i, transitions=tm, model=ExponentialPH,
    )
    print(markov.betas.ravel().round(4))
    print(ph.betas.ravel().round(4))
    print(round(markov.log_likelihood, 6), round(ph.log_likelihood, 6))

.. _multistate-coarsen:

Grouping a covariate measured at every visit
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A covariate measured afresh at every visit (a blood pressure, a vibration
level) has a different value in almost every gap, and on the forward
clock every distinct row of covariates is a product integral of its own.
``coarsen`` groups such a covariate's values before the fit, so that only
a few distinct rows are left. **It is an approximation**: the model is
then fitted to the grouped values, not the measured ones. It is off by
default.

``coarsen=k`` cuts every covariate with more than ``k`` distinct values
into ``k`` bins of about equal counts (at its quantiles, as
``pandas.qcut``) and replaces each value by the mean of the values in its
bin; a covariate with at most ``k`` values (an indicator) is left alone.
A function is applied to every covariate instead (``coarsen=np.round``,
or ``lambda z: z.round(1)``), and a dict coarsens only the covariates it
names (``coarsen={"w": 10}``). The fit is exactly the fit to the
covariates grouped that way by hand, and ``model.coarsened`` gives each
grouped covariate's number of distinct values before and after. The
model holds and saves (``to_dict``) the grouped covariates; its
predictions take the covariate values you give them, measured or not.
At least 2 bins are needed (one would make the covariate a constant):

.. code-block:: python

    model = ParametricPanelMultiStateRegression.fit(
        x, Z, s, i, transitions=tm, coarsen={"w": 10},
    )
    model.coarsened  # {'w': (740, 10)}

How much it changes the answer depends on the data. On a simulated
illness-death model (100 units seen every unit of time for 5 to 10
units, Weibull proportional hazards, a covariate fixed for each unit and
one, ``w``, uniform on (0, 2) and drawn at every visit: 785 visits and
740 distinct values of ``w``; ``visits_covariates(100, 5, ...,
continuous=True)`` in ``surpyval/tests/multistate/_inspected.py``, with
the parameters of ``test_parametric_panel_regression.py``) the full fit
took about 230 s on one core of the machine it was run on. With
``coarsen`` it took about 15 s (5 bins), 25 s (10), 38 s (20) and 58 s
(40).
The coefficient of ``w`` on healthy to ill, 0.639 (standard error 0.184)
in the full fit, was 0.664, 0.658, 0.657 and 0.652, moving by 0.14 to
0.07 of its standard error; the chance of being ill at time 5 with
``w = 1`` (0.5453) moved by at most 0.0005. The coefficient of ``w`` on
ill to dead, the least well estimated, moved most: 0.284 in the full
fit, 0.231 with 5 bins and 0.280 with 40. Check the effect on your own
data by fitting with two numbers of bins: if the answers you need do not
move between them, the grouping is fine enough.

The fit is joint, as above, with each coefficient searched in its
covariate's units (a covariate in thousands is searched as well as one in
ones). A covariate that cannot be told from the others over the gaps (or
from a constant) is reported, with ``nan`` for its coefficient, as in the
other regressions.

.. _multistate-counts:

States recorded on every count (discrete time)
----------------------------------------------

Sometimes the clock is a whole count: cycles, starts, months at which a
loan is in one status or another, inspections that every unit attends. If
the state is known on *every* count, ``DiscreteTimeMultiState`` fits the
chance that a unit in one state moves into another on the next count,
against covariates and the count:

.. jupyter-execute::

    import numpy as np
    from surpyval.multistate import DiscreteTimeMultiState

    # Pumps inspected every month. Each row is a stay: the months it began
    # and ended at, the state moved into (None: still there at the last
    # inspection), and whether the pump runs hot.
    rng = np.random.default_rng(4)
    rows = []
    for i in range(120):
        hot, state, since = i % 2, "working", 0
        move = {
            "working": {"degraded": 0.08 * 1.8**hot, "failed": 0.02},
            "degraded": {"working": 0.20, "failed": 0.10 * 1.5**hot},
        }
        for month in range(1, 25):
            u = rng.random()
            for to, p in move[state].items():
                if u < p:
                    rows.append((i, since, month, state, to, hot))
                    state, since = to, month
                    break
                u -= p
            if state == "failed":
                break
        else:
            if since < 24:
                rows.append((i, since, 24, state, None, hot))
    i, tl, x, state, e, hot = zip(*rows)
    months = DiscreteTimeMultiState.fit(
        x, np.array(hot)[:, None], e, state, tl, i, baseline="constant"
    )
    print(months)

The rows are those of the other models on this page, except that ``x`` and
``tl`` are whole numbers: a row is at risk on the counts ``tl + 1`` to
``x``. The likelihood is a product of one trial per unit and count, and
splits by the state the unit is in into one regression for each state left:
the model of ``DiscreteTimeCompetingRisks``, with the states entered as the
causes (:doc:`Discrete-Time Hazard Regression` says what its links and
baselines mean). ``months.models["degraded"]`` is one of them. With
``link="cloglog"`` a coefficient is a log hazard ratio; with ``"logit"``, a
log odds ratio against staying.

The rest follows from the moves:

.. jupyter-execute::

    # where a pump is after 12 and 24 months, cool and hot
    for z in (0, 1):
        print(months.transition_probabilities([12, 24], [z])[:, -1].round(3))
    print(months.states)
    # months spent degraded in the first 24, with a bound
    print(months.length_of_stay(24, [1], "degraded").round(2),
          months.length_of_stay_cb(24, [1], "degraded").round(2))
    # the chance of ever having been degraded, by month 12 and in the end
    print(months.probability_of_reaching(12, [1], "degraded").round(3),
          months.probability_of_reaching(np.inf, [1], "degraded").round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    P = months.transition_probabilities([12, 24], [1])
    assert np.allclose(P.sum(axis=-1), 1)
    assert months.states[-1] == "working"

``occupancy`` is the chance of being in a state on a count,
``length_of_stay`` the expected number of counts spent in it (the sum of
its occupation probabilities, so a unit that moves on count 5 spent counts
0 to 4 in the state it left), and ``probability_of_reaching`` the chance of
having been in a state at all by a count, which for a state with a way out
is more than the chance of being in it then. With a constant baseline it
takes ``x=np.inf``, the chance of ever reaching the state. As in the other
models, ``from_state`` starts every unit in one state; without it the units
start as those at risk at the start did, and the bounds take those shares
as known. ``random`` draws paths, in the form ``fit`` takes.

**The baselines.** ``"free"``, the default, has a parameter for each move
and count: without covariates it *is* the Aalen-Johansen estimate of
``MultiState``. It says nothing past the last count seen, and nothing of a
count on which no unit was at risk of leaving a state. Such a count is
read as one of no moves, as the Aalen-Johansen estimate reads it; a
prediction that a unit could be in that state on that count warns, and has
``nan`` for its bounds. ``"constant"`` and ``"log"`` (a line in the log of
the count) have no such holes.

**The clock, and what is Markov.** With ``clock="forward"`` (the default)
the chance of a move depends on the state, the covariates and the count
since the start: a Markov chain, whatever the baseline. With
``clock="reset"`` it depends on the counts since the unit *entered the
state*: a semi-Markov chain, which is not Markov in the state alone, since
the next move also depends on how long the unit has been there. Its
predictions are exact (they follow the state and the counts spent in it
together), but they start from the entry into a state: they refuse a later
``s``, and ``P(0, 9)`` is not ``P(0, 4) P(4, 9)``. A constant baseline has
no memory, so the two clocks then give the same model. On the reset clock
each row is read as a new stay; mark one that goes on from the row before
with ``carry_on``.

**Bounds.** ``cb`` (on occupancy), ``length_of_stay_cb``,
``probability_of_reaching_cb`` and ``param_cb`` each take
``method="wald"`` (the delta method through the product of the matrices),
``"lr"`` (the lowest and highest value over the parameters, of every
transition together, that the likelihood ratio does not reject), and
``"bootstrap"`` or ``"bca"`` (units drawn with all their stays):

.. jupyter-execute::

    for method in ("wald", "lr"):
        print(months.cb([12, 24], [1], "failed", method=method).round(3))

**What it refuses.**

- *States seen only at some counts* (panel data): a unit seen working in
  March and failed in June, with nothing between. Where the rows of a unit
  show a move that no row records, or ``x`` has two columns, the fit
  refuses, naming ``PanelMultiState``, the model for such data in
  continuous time. A panel written as if each move fell on the visit that
  found it cannot be told from a full record, and gives wrong chances.
- *A transition given and never seen.* Its chance is estimated as 0, on the
  edge of the model, where there is no standard error: leave it out of
  ``transitions``. A state that units were seen in and never seen to leave
  then has no way out, which is what the predictions assume.
- *Separation.* If a move never happens at some level of a covariate its
  coefficient runs to infinity; the fit refuses, naming the state and the
  move, though the other transitions are well estimated.

A covariate that does not vary among the units in one state has no estimate
there (``nan``, with a warning) and keeps those of the other states.

It has no effects shared between transitions, no predictions along a
covariate path (a stay can be cut into rows with their own covariates in
the *fit*), no misclassified states, no weights and no Bayesian fit.

How it was checked
------------------

The estimates and every variance agree with R to rounding: the
occupation probabilities and their jackknife standard errors with
``survival``'s ``survfit`` (from the start, and from a later time, with
delayed entry and tied times); the transition probabilities and their
Greenwood-type and Aalen-type standard errors with ``mstate``'s
``probtrans``; and the Cox models' coefficients and predictions, with their
standard errors, with ``mstate``'s ``msfit`` and ``probtrans`` (Breslow's
and Efron's ties, transition-specific effects, effects shared by every
transition or by some, and proportional baselines; for the last, with
``msfit``'s covariance of two transitions sharing a baseline, as above,
and its log partial likelihood). The same was checked, outside the test
suite, on ``mstate``'s own ``ebmt3`` data (an illness-death model of
transplant patients, with transition-specific, partly shared and
proportional-baseline models): the coefficients and log partial
likelihood agree to about :math:`10^{-10}`, the probabilities to
:math:`10^{-12}`, and the standard errors to :math:`10^{-11}` (with
``msfit``'s covariance term; 7% with the one above). With one
transient state the estimate is SurPyval's competing-risks cumulative
incidence, and with one transition its Kaplan-Meier estimate with
Greenwood's variance. Simulated Markov models are recovered within their
bounds. The script that produced R's numbers is
``scripts/reference/reference_r_multistate.R``.

Each state's part of the likelihood of ``DiscreteTimeMultiState`` has one peak
at most, so ``maximum`` is ``"verified"`` where every part is proven to be at
its own, and a move whose coefficients would run off is refused by name.

``DiscreteTimeMultiState`` was checked without R: against ``MultiState``
(free baseline, no covariates: the probabilities, and the standard errors
with Greenwood's variance, to rounding) and ``DiscreteTimeCompetingRisks``
(one state left), against a likelihood written out count by count, sums
over every path of a short history, a constrained maximisation by another
optimiser for the likelihood-ratio bounds, the bootstrap for the standard
errors, and paths simulated from known chances
(``surpyval/tests/multistate/test_discrete_time_multistate.py``).

The parametric models were checked against R's ``flexsurv`` (fitting
each transition with ``flexsurvreg`` and solving the forward equations
with ``pmatrix.fs``), on the same data: the fits reach the same maximum,
and with flexsurv's parameters the transition probabilities agree to
about :math:`10^{-11}`. The forward equations were also checked against
a closed form (Weibull hazards of different shapes, one infinite at 0),
and with one transient state the occupation probabilities equal
``ParametricCompetingRisks``' cumulative incidences. The delta-method
standard errors match the spread of the probabilities over simulated
parameters, and simulated Markov models are recovered within their
bounds. The script is
``scripts/reference/reference_r_multistate_parametric.R``.

The semi-Markov models were checked against a closed form (an
illness-death model with Weibull hazards of the time in each state, one
infinite at 0, where the probabilities and lengths of stay are
one-dimensional integrals) to :math:`10^{-6}`; with exponential hazards
(where the clock does not matter) against the forward equations, with
recovery; against a seeded simulation of paths with recovery; and
against R's ``flexsurv``: the clock-reset fits reach flexsurv's maximum,
and with flexsurv's parameters the probabilities agree with its
simulation (``pmatrix.simfs``, a million paths) within its Monte Carlo
error, as do the lengths of stay (``totlos.simfs``). The clock-forward
lengths of stay agree with ``totlos.fs`` to about :math:`10^{-8}` of the
time. The delta-method standard errors match the spread over simulated
parameters, and a calibration study checks the coverage of the bounds.
The script is ``scripts/reference/reference_r_multistate_semimarkov.R``.

The panel-data models were checked against R's ``msm`` 1.9 on a
simulated four-state model with exactly timed deaths and visits that saw
only "alive": the log-likelihoods agree to :math:`10^{-12}` and the
intensities, standard errors, bounds, transition probabilities, mean
stays and intensity ratios (with covariates that change between visits,
an effect shared by every transition, and piecewise-constant intensities)
to about :math:`10^{-6}`. With every move seen when it happens the
estimates are the numbers of moves over the time at risk, and with two
states the fit is the exponential fit to interval-censored lifetimes.
Simulated panel data show the bounds on the intensities, the occupation
probabilities and the mean stays covering at their nominal level. The
script is ``scripts/reference/reference_r_multistate_panel.R``.

Misclassified states were checked against ``msm`` 1.7.1's hidden Markov
models (``ematrix``) on a simulated four-state model with the
transitions and the misclassification structure of its ``cav`` example,
exactly timed deaths, visits that saw only "alive" and first visits
known for certain: the log-likelihoods agree to :math:`10^{-12}` and the
intensities, the misclassification probabilities, their standard errors
and bounds, the transition probabilities and the mean stays to about
:math:`10^{-6}`, with a probability held at a value and with covariates
on the intensities too. On ``cav`` itself, which is not copied here, the
same agreement was found locally. Two things differ from ``msm`` on
purpose, as said above: the bounds of a probability of a true state with
several wrong readings, and the most likely path of a unit that died at
a known time. ``msm``'s own estimate of the initial probabilities is
not a reference (its search does not reach the maximum on these data);
SurPyval's is checked against ``msm``'s likelihood at given
probabilities. The likelihood and the most likely path also agree with
a sum over every path of true states on a small example, and simulated
data recover the truth. The script is
``scripts/reference/reference_r_multistate_panel_misclassification.R``.
A calibration study (500 simulated units, 400 replicates) shows the
bounds on the intensities, the misclassification probabilities, the
initial probability, the occupation probabilities and the mean stay
covering at their nominal level
(``surpyval/tests/calibration/test_coverage_multistate_panel_misclassification.py``).

The parametric panel regression was checked on a simulated
illness-death model with Weibull proportional hazards, one covariate
fixed for each unit and one drawn at every visit
(``scripts/reference/reference_r_multistate_panel_regression.R``):
with exponential hazards against R ``msm`` with covariates (the
log-likelihood to :math:`10^{-14}`, the intensities and coefficients to
about :math:`10^{-6}`), and with Weibull hazards against R ``nhm``, whose
likelihood SurPyval's equals at nhm's estimates to :math:`10^{-9}`. Each
gap's factor is checked against an ODE solver with the gap's covariates,
and on the reset clock a stay spanning three rows of covariates against
adaptive quadrature. Simulated visits recover the coefficients, with
bounds at their nominal coverage
(``surpyval/tests/calibration/test_coverage_multistate_panel_regression.py``).

What is not here yet
--------------------

The non-parametric and Cox spell models refuse interval-censored and
left-censored changes of state and right truncation (the parametric ones
take them; right truncation on the forward clock only); for states seen only
at visits use ``PanelMultiState``. Its hidden Markov model is for
misclassified states: an outcome that is a measurement in each state
(``msm``'s ``hmodel``), a move seen when it happened (``obstype="exact"``) and
the probabilities of each state at each visit beside the most likely
path are not built.
On the clock reset with a way back, ``ParametricPanelMultiState`` and
``ParametricPanelMultiStateRegression`` count at most ``max_moves`` moves
between two visits, and the nested integrals make large bounds slow; no
phase-type approximation is offered. The clock reset is offered for the
parametric spell models and the Cox model per transition, not for the
Aalen-Johansen estimate, which is Markov by construction (for a
non-Markov process its occupation probabilities are still consistent,
Datta and Satten, 2001, but its transition probabilities from a later
time are not). The Cox model has no expected length of stay, and on the reset clock it takes
each row as a stay from its start (no ``carry_on``). On the forward clock
the Cox model takes a covariate that changes over a stay as the stay cut
into rows at the changes, and has no argument for it nor predictions along a
covariate path; ``ParametricMultiStateRegression`` has both (the path on the
forward clock only), and the panel models neither.

References
----------

Aalen, O. O. and Johansen, S. (1978), "An empirical transition matrix for
non-homogeneous Markov chains based on censored observations",
*Scandinavian Journal of Statistics*, 5(3), 141-150.

Andersen, P. K. and Keiding, N. (2002), "Multi-state models for event
history analysis", *Statistical Methods in Medical Research*, 11(2), 91-115.

Blanes, S., Casas, F., Oteo, J. A. and Ros, J. (2009), "The Magnus
expansion and some of its applications", *Physics Reports*, 470(5-6),
151-238.

Datta, S. and Satten, G. A. (2001), "Validity of the Aalen-Johansen
estimators of stage occupation probabilities and Nelson-Aalen estimators of
integrated transition hazards for non-Markov models", *Statistics &
Probability Letters*, 55(4), 403-411.

de Wreede, L. C., Fiocco, M. and Putter, H. (2010), "The mstate package for
estimation and prediction in non- and semi-parametric multi-state and
competing risks models", *Computer Methods and Programs in Biomedicine*,
99(3), 261-274.

Jackson, C. H. (2011), "Multi-state models for panel data: the msm
package for R", *Journal of Statistical Software*, 38(8), 1-29.

Jackson, C. H. (2016), "flexsurv: a platform for parametric survival
modeling in R", *Journal of Statistical Software*, 70(8), 1-33.

Kalbfleisch, J. D. and Lawless, J. F. (1985), "The analysis of panel
data under a Markov assumption", *Journal of the American Statistical
Association*, 80(392), 863-871.

Kyle, R. A., Therneau, T. M., Rajkumar, S. V., et al. (2002), "A long-term
study of prognosis in monoclonal gammopathy of undetermined
significance", *New England Journal of Medicine*, 346(8), 564-569.

Putter, H., Fiocco, M. and Geskus, R. B. (2007), "Tutorial in
biostatistics: competing risks and multi-state models", *Statistics in
Medicine*, 26(11), 2389-2430.

Titman, A. C. (2011), "Flexible nonhomogeneous Markov models for panel
observed data", *Biometrics*, 67(3), 780-787.

API
---

Import these from ``surpyval.multistate`` (``MultiState``,
``MultiStateProportionalHazards``, ``DiscreteTimeMultiState``,
``ParametricMultiState``, ``ParametricMultiStateRegression``,
``PanelMultiState``,
``PanelMultiStateRegression``, ``ParametricPanelMultiState``,
``ParametricPanelMultiStateRegression`` and ``TransitionMatrix`` are also
at
the top level, ``surpyval.MultiState`` and so on).

.. autoclass:: surpyval.multistate.TransitionMatrix
   :members:

.. autoclass:: surpyval.multistate.MultiState
   :members:

.. autoclass:: surpyval.multistate.MultiStateProportionalHazards
   :members:

.. autoclass:: surpyval.multistate.DiscreteTimeMultiState
   :members:

.. autoclass:: surpyval.multistate.ParametricMultiState
   :members:

.. autoclass:: surpyval.multistate.ParametricMultiStateRegression
   :members:

.. autoclass:: surpyval.multistate.PanelMultiState
   :members:

.. autoclass:: surpyval.multistate.PanelMultiStateRegression
   :members:

.. autoclass:: surpyval.multistate.ParametricPanelMultiState
   :members:

.. autoclass:: surpyval.multistate.ParametricPanelMultiStateRegression
   :members:

.. autofunction:: surpyval.multistate.to_stacked

.. autofunction:: surpyval.multistate.from_stacked

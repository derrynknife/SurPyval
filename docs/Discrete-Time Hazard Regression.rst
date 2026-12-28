Discrete-Time Hazard Regression
===============================

Some lives are counted, not timed: the landing on which a tyre or a brake
failed, the cycle on which a crack was found, the shot on which a die
cracked, the start on which a pump would not run, or the inspection block
(the first 1,000 cycles, the second, ...) in which a fault was seen. The
life is then a whole number, 1, 2, 3, ..., and the natural question is
the chance of failing on the next count. ``surv.DiscreteTimeRegression``
fits how that chance depends on covariates.

In plain words
--------------

**A hazard per count, which the covariates move.** The hazard at count
``k`` is the probability of failing on that count having survived the
ones before. The covariates move it through a link: the complementary
log-log (``link="cloglog"``, the default), the logit or the probit.

**The default is grouped proportional hazards.** Under the cloglog link a
coefficient is a log hazard ratio: a unit's chance of surviving a count is
the baseline's raised to the power :math:`e^{\beta' z}`, as
``hr=`` does to a discrete distribution, and as the proportional hazards
model of the continuous life underneath gives when it is seen only in
whole counts (Prentice and Gloeckler 1978). Under the logit link a
coefficient is a log odds ratio of failing on a count.

**The baseline: free, constant or smooth.** ``baseline="free"`` (the
default) gives each count its own hazard, as the Kaplan-Meier estimate
does: without covariates the fit *is* the Kaplan-Meier estimate. A count
on which nothing failed has a hazard of 0, and past the last count at
which anything was at risk the curve holds. ``baseline="constant"`` gives
every count one hazard (a geometric life with covariates), and
``baseline="log"`` a hazard that moves as a power of the count, as a
Weibull's does.

**Censoring and late entry as usual.** ``c=1`` marks a unit that survived
count ``x`` and was then lost to view; ``tl`` is a unit's count already
survived when it came under observation. Left- and interval-censored
counts are refused, naming :doc:`Interval-Censored Cox Regression` for the
grouped proportional hazards model and the discrete distributions
(``DiscreteWeibull``, ``Geometric``), which take them.

**Every kind of bound.** ``cb`` bounds ``sf``, ``ff``, ``Hf`` and ``hf``
at any count and covariates by the delta method (``"wald"``, the default),
the profile likelihood (``"lr"``) or the case bootstrap
(``"bootstrap"``, or ``"bca"`` for its bias-corrected and accelerated
interval); ``param_cb`` bounds each parameter the same ways.

**A fit that is the best one, or none.** The likelihood of these models has
one peak at most. ``model.maximum`` is ``"verified"`` where the fit is proven
to be at it, and ``model.maximum_gap`` is the most that it can be short by.
Where a covariate separates the units, such as a level at which nothing
failed, there is no peak: the coefficient would run to infinity. The fit
then refuses the data with a ``NoFiniteMaximumError`` that names the
covariate.

The model
---------

Unit :math:`i` has covariates :math:`z_i` and, at count :math:`k`, the
hazard

.. math::

    h(k \mid z_i) = P(T = k \mid T \ge k, z_i) = g^{-1}(\alpha_k + \beta' z_i),

with :math:`\alpha_k` free, constant or :math:`\alpha + \gamma \log k`.
Its survival is :math:`S(k \mid z) = \prod_{j \le k} (1 - h(j \mid z))`.
A unit seen from count :math:`t_i + 1` to count :math:`x_i` contributes
one Bernoulli trial per count, failing only at :math:`x_i` if it failed
there, so the likelihood is a binomial regression on these
"person-period" rows (Allison 1982; Tutz and Schmid 2016), fitted by the
same engine as :doc:`On-Demand Failure Regression`. It gives what R's

.. code-block:: r

    glm(y ~ factor(k) - 1 + z1 + z2, family = binomial(link),
        data = discSurv::dataLong(...))

gives on the same rows: the coefficients, ``vcov`` (the inverse Fisher
information), the log-likelihood and AIC, which the reference tests check
for each link and baseline. The bounds on ``sf``, ``ff`` and ``Hf`` are
bounds on :math:`\log H(k \mid z)` carried through each; the
likelihood-ratio one is the lowest and the highest :math:`\log H` over the
coefficients whose log-likelihood is within half the critical value of its
maximum. They are a convex set, as the log-likelihood is concave, and each end
is climbed to along its edge.

Under each of the three links the log-likelihood is a concave function of the
coefficients. So its slope and its curvature at the fit, with a limit on how
fast the curvature can change nearby, say how high it can be anywhere: that is
the proof behind ``"verified"``, and it takes no longer with a free baseline
of hundreds of counts. (A count on which nothing failed is at the end of its
range already, a hazard of exactly 0.) Data are refused only where a direction
of the coefficients that never lowers the likelihood is found and checked on
every row in exact arithmetic.

The lives can also be given as one ``SurpyvalData``,
``DiscreteTimeRegression.fit(data)``.

An example
----------

Eighty test pieces were cycled and inspected every 1,000 cycles; the data
are the block in which a crack was found (or the last block a piece came
through intact), whether the piece was coated, and its load (centred and
scaled). Every fifth piece joined the test after one or two blocks
elsewhere.

.. jupyter-execute::

    import numpy as np
    import pandas as pd
    import surpyval as surv

    pieces = pd.DataFrame({
        "block": [2, 3, 3, 1, 4, 4, 5, 1, 5, 1, 4, 3, 1, 1, 2, 1, 3, 3, 2, 4,
            5, 3, 5, 4, 3, 6, 2, 5, 4, 7, 5, 5, 3, 3, 6, 3, 1, 5, 3, 1, 7, 3,
            2, 1, 5, 1, 7, 2, 4, 2, 3, 5, 6, 1, 8, 5, 3, 3, 3, 3, 4, 2, 3, 4,
            5, 3, 7, 1, 6, 4, 6, 2, 4, 4, 8, 3, 6, 3, 5, 2],
        "c": [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
            0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0,
            0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0],
        "entered": [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
            2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0,
            0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
        "coated": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
            1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
            1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
            1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "load": [-0.74, 0.9, -0.84, -0.22, 0.57, 0.64, -0.48, -0.02, 0.31,
            0.41, -0.05, -0.23, -0.86, -0.08, -0.48, -0.97, -0.43, 0.66,
            -0.1, -0.51, -0.06, -0.45, 0.4, 0.49, 0.48, 0.64, 0.14, -0.33,
            0.88, 0.95, 0.14, -0.56, 0.54, 0.11, -0.53, 0.33, -0.87, 0.69,
            -0.22, -0.66, 0.05, -0.44, -0.47, 0.36, -0.9, 0.9, 0.95, 0.87,
            -0.82, -0.21, -0.54, 0.59, 0.53, -0.03, -0.27, -0.43, 0.93, 0.81,
            -0.42, -0.8, -0.26, 0.45, 0.67, -0.96, -0.3, -0.72, 0.94, -0.93,
            0.23, -0.73, 0.88, -0.6, 0.29, -0.93, 0.91, -0.96, -0.52, -0.13,
            0.82, -0.57],
    })
    model = surv.DiscreteTimeRegression.fit_from_df(
        pieces, x_col="block", c_col="c", tl_col="entered",
        Z_cols=["coated", "load"],
    )
    model

A coated piece's hazard of cracking in a block is 2.9 times an uncoated
one's at the same load, with a 95% likelihood-ratio interval of 1.7 to
5.3: the coating, here, does harm.

.. jupyter-execute::

    print(np.exp(model.beta))
    print(np.exp(model.param_cb("coated", method="lr")))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(np.exp(model.beta), [2.9154, 0.4588], atol=1e-4)
    lr = np.exp(model.param_cb("coated", method="lr"))
    assert np.allclose(lr, [1.6541, 5.2644], atol=1e-4), lr

At a load of 0.5, an uncoated piece comes through four blocks with
probability 0.75 and a coated one 0.43.

.. jupyter-execute::

    loaded = pd.DataFrame({"coated": [0, 1], "load": [0.5, 0.5]})
    print(model.sf(4, loaded))
    print(model.cb(4, loaded, method="lr"))
    print(model.cb(4, loaded, method="bootstrap", n_boot=200,
                   random_state=1))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model.sf(4, loaded), [0.7491, 0.4308], atol=1e-4)
    lr = model.cb(4, loaded, method="lr")
    assert np.allclose(lr, [[0.5997, 0.8609], [0.2561, 0.6107]], atol=1e-4)

The baselines and links can be compared by their AIC. Here the free
baseline and the log one fit about equally well, and a constant hazard
(a geometric life) worse: the hazard rises with the blocks.

.. jupyter-execute::

    for baseline in ("free", "constant", "log"):
        fit = surv.DiscreteTimeRegression.fit_from_df(
            pieces, x_col="block", c_col="c", tl_col="entered",
            Z_cols=["coated", "load"], baseline=baseline,
        )
        print(baseline, round(fit.aic(), 2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    aics = [
        surv.DiscreteTimeRegression.fit_from_df(
            pieces, x_col="block", c_col="c", tl_col="entered",
            Z_cols=["coated", "load"], baseline=baseline,
        ).aic()
        for baseline in ("free", "constant", "log")
    ]
    assert np.allclose(aics, [256.72, 264.39, 257.84], atol=0.01), aics

Covariates that change from count to count
------------------------------------------

A covariate need not stay the same over a unit's life: a landing is wet or
dry, a tool is reground, a customer moves to another tariff. The unit then
has one row for each stretch with the same covariates, ``(xl, xr]``, as in
the other ``fit_tvc`` methods of the package (see the time-varying
covariates of :doc:`Regression Modelling with SurPyval`), and
``DiscreteTimeRegression.fit_tvc`` gives each count the covariates in
force on it.

The row that applies on count :math:`k` is the one with
:math:`xl < k \le xr`. A covariate that changes at count 4 keeps its old
value on count 4 and has the new one from count 5; a change recorded
between two counts, at 4.5, acts from count 5 too. If the new value was
already in force on count 4, the change is at 3.

Here landing gear seals fail in landings, and some aircraft move to a base
with a rough runway part of the way through:

.. jupyter-execute::

    rng = np.random.default_rng(12)
    rows = []
    for seal in range(150):
        moves = rng.integers(3, 25)       # landings made before the move
        watched = rng.integers(15, 40)
        for k in range(1, watched + 1):
            rough = int(k > moves)
            h = 1 - np.exp(-np.exp(-4.0 + 1.0 * rough))
            failed = rng.uniform() < h
            if failed or k == watched:
                break
        c = 0 if failed else 1
        if k > moves:
            rows += [(seal, 0, moves, 1, 0), (seal, moves, k, c, 1)]
        else:
            rows += [(seal, 0, k, c, 0)]
    seals = pd.DataFrame(rows, columns=["seal", "from", "to", "c", "rough"])
    print(seals.head(4))

    moved = surv.DiscreteTimeRegression.fit_tvc_from_df(
        seals, i_col="seal", xl_col="from", xr_col="to", c_col="c",
        Z_cols="rough", baseline="constant",
    )
    print(moved.summary().round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    lo, hi = moved.param_cb("rough")
    assert lo < 1.0 < hi, (lo, hi)

``sf_tvc``, ``Hf_tvc`` and ``cb_tvc`` predict along a path of covariates: a
``StepSchedule`` or ``CovariatePath``, or rows with ``xl``. Survival to a count is the product of :math:`1 - h` over the
counts, each at its own covariates, and ``given`` conditions on the counts
survived so far:

.. jupyter-execute::

    path = surv.StepSchedule.from_changepoints([0, 10], [0, 1])
    print(moved.sf_tvc([5, 10, 15, 20], path).round(3))
    print(moved.sf_tvc([15, 20], path, given=10).round(3))
    print(moved.cb_tvc(20, path, method="lr").round(3))

The path has to be known in advance and not driven by the unit's own state
(an *external* covariate) for this to be a probability; the fit itself does
not need that. The bootstrap draws units with all their rows, not rows, so
``n`` is the number of units with the same history and must be the same on
each of a unit's rows.

Several causes of failure
-------------------------

A landing can end a tyre's life by wear or by a cut, and the two need not
answer to the covariates alike. ``DiscreteTimeCompetingRisks`` gives each
cause :math:`j` a hazard on each count, :math:`h_j(k \mid z)`, the
probability of failing from it on count :math:`k` having survived every
cause until then. With :math:`\eta_j = \alpha_{jk} + \beta_j' z`:

- ``link="logit"`` is the baseline-category (multinomial) logit,

  .. math::

      h_j = \frac{e^{\eta_j}}{1 + \sum_l e^{\eta_l}},

  whose coefficients are logs of the factors on the odds of failing from
  :math:`j` against surviving the count;
- ``link="cloglog"`` (the default) is grouped proportional hazards,

  .. math::

      h_j = \frac{e^{\eta_j}}{\Lambda} \left(1 - e^{-\Lambda}\right),
      \qquad \Lambda = \sum_l e^{\eta_l},

  which a continuous life with proportional cause-specific hazards gives
  when it is seen in whole counts and the causes' hazards keep one ratio
  to each other within a count. Its coefficients are log cause-specific
  hazard ratios.

Each cause has its own baseline, free, constant or log. The likelihood is
a product of multinomial trials, one per count at risk, and all the
causes' parameters are in each: they are estimated together, with one
covariance. A binomial regression per cause, the other causes' failures
taken as survivals, is a different and wrong likelihood, whose hazards can
add up to more than 1. (The probit is refused for that reason.)

.. jupyter-execute::

    rng = np.random.default_rng(31)
    rows = []
    for tyre in range(200):
        wet = int(rng.integers(0, 2))     # flies from a wet base
        for k in range(1, 13):
            rate = np.exp([-3.2 - 0.5 * wet, -3.6 + 1.0 * wet])
            if rng.uniform() < 1 - np.exp(-rate.sum()):
                wear = rng.uniform() < rate[0] / rate.sum()
                cause = "wear" if wear else "cut"
                break
        else:
            cause = None                  # still on after 12 landings
        rows.append((k, cause, wet))
    tyres = pd.DataFrame(rows, columns=["landings", "cause", "wet"])
    print(tyres.groupby(["wet", "cause"], dropna=False).size())

    causes = surv.DiscreteTimeCompetingRisks.fit_from_df(
        tyres, x_col="landings", e_col="cause", Z_cols="wet",
        baseline="constant",
    )
    print(causes.summary().round(3))

``cif(x, Z, event)`` is the probability of having failed from a cause by
count ``x``, with the other cause at work,
:math:`\sum_{k \le x} S(k - 1 \mid z) h_j(k \mid z)`, and the causes'
incidences and the survival add up to 1:

.. jupyter-execute::

    print(causes.cif(10, [[0], [1]], "cut").round(3))
    print(causes.cb(10, [[0], [1]], "cut", method="lr").round(3))
    print(causes.probability_of_cause([[0], [1]], "cut").round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    z = [[0], [1]]
    total = causes.sf(10, z) + sum(causes.cif(10, z, e) for e in causes.causes)
    assert np.allclose(total, 1.0), total
    lo, hi = causes.param_cb("cut: wet")
    assert lo < 1.0 < hi, (lo, hi)

An incidence is not monotone in the parameters: whatever raises the hazard
of wear leaves fewer tyres to be cut. A coefficient of a cause therefore
says how its hazard moves, and ``cif`` what comes of it. The bounds
(``cb``, ``param_cb``) are of the same four kinds as the single-cause
model's, on the incidence and the hazard of a cause and on the survival of
all, and ``iif_cb`` has them on the chance of failing from a cause on one
count, ``iif``. ``fit_tvc`` takes covariates that change from count to count, with the
cause on the row that ends at the failure, and ``cif_tvc``, ``sf_tvc`` and
``cb_tvc`` predict along a path.

With one cause the model is ``DiscreteTimeRegression``; without covariates
and with the free baseline it is the Aalen-Johansen estimate of
``CompetingRisks``. A cause with no failure at some level of a covariate
has no finite estimate, and the fit refuses, naming the covariate and the
cause. On a count
where every tyre at risk failed, and from more than one cause, the total
hazard is 1 whatever the covariates, and the free baseline keeps only the
difference between the causes there (``"wear - cut: alpha_12"``).

What it does not do
-------------------

- Left- and interval-censored counts, and right truncation, are refused:
  their likelihood is not a product of Bernoulli trials.
- ``DiscreteTimeRegression`` takes one cause of failure. Several are
  fitted by ``DiscreteTimeCompetingRisks`` (above), which has the cloglog
  and logit links and not the probit, has no joint model of the causes'
  *net* lives (a cause's survival with the others removed, which such data
  do not identify), and takes the cause of every failure as known.
- Units that go from state to state, and back, are fitted by
  ``DiscreteTimeMultiState``, one such model for each state left
  (:ref:`multistate-counts`).
- Along a path of covariates there is no quantile, mean or draw, and no
  bound on the hazard of a count, which is that of its own covariates
  (``cb(k, z, on="hf")``).
- The discrete Weibull with covariates (a hazard ratio on its
  :math:`q^{k^\beta}`) is not a binomial regression: it is
  ``PH(DiscreteWeibull)``, which also takes left- and interval-censored
  and truncated counts (:doc:`Regression Modelling with SurPyval`).
- Data with separation (a covariate level with no failure) are refused; a
  penalised (Firth) fit, which would give them a finite answer, is not built
  here, as it is for failures on demand (:ref:`firth-on-demand`).
- A covariate that is one number among all the units at risk on each count
  cannot be told from a free baseline. Its coefficient is ``nan``, with a
  warning; a constant or log baseline can estimate it.
- ``DiscreteTimeCompetingRisks.fit`` takes a ``SurpyvalData`` of lives with
  their causes, and not one whose covariates change over time: give those to
  ``fit_tvc`` as rows.

References
----------

Prentice, R. L. and Gloeckler, L. A. (1978), "Regression analysis of
grouped survival data with application to breast cancer data",
*Biometrics* 34, 57-67.

Allison, P. D. (1982), "Discrete-time methods for the analysis of event
histories", *Sociological Methodology* 13, 61-98.

Tutz, G. and Schmid, M. (2016), *Modeling Discrete Time-to-Event Data*,
Springer.

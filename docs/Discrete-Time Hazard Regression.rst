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
likelihood-ratio one maximises the likelihood with :math:`\log H` held, by
sequential quadratic programming.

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

What it does not do
-------------------

- Left- and interval-censored counts, and right truncation, are refused:
  their likelihood is not a product of Bernoulli trials.
- Covariates that change from count to count (natural on person-period
  rows) are not taken yet: each unit has one row of covariates.
- The discrete Weibull with covariates (a hazard ratio on its
  :math:`q^{k^\beta}`) is not a binomial regression: it is
  ``PH(DiscreteWeibull)``, which also takes left- and interval-censored
  and truncated counts (:doc:`Regression Modelling with SurPyval`).
- With separation (a covariate level with no failure) the fit refuses; a
  penalised (Firth) fit is not built.

References
----------

Prentice, R. L. and Gloeckler, L. A. (1978), "Regression analysis of
grouped survival data with application to breast cancer data",
*Biometrics* 34, 57-67.

Allison, P. D. (1982), "Discrete-time methods for the analysis of event
histories", *Sociological Methodology* 13, 61-98.

Tutz, G. and Schmid, M. (2016), *Modeling Discrete Time-to-Event Data*,
Springer.

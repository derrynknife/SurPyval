On-Demand Failure Regression
============================

Some items are not used for a length of time but called on: a relief
valve lifts, a pump starts, a breaker opens, a squib fires, a dose is
given. Each call is a *demand*, and each demand either works or fails.
The data are counts: in each group of demands made under one set of
conditions, how many failed. ``surv.BinomialRegression`` fits how the
probability of failing on a demand depends on those conditions.

In plain words
--------------

**One probability per demand, which the conditions move.** A valve may be
more likely to stick when it is hot, when it is old, or if it is one
design rather than another. The model gives every demand a probability of
failing, ``p``, that depends on the covariates through a link: on the
log-odds scale (``link="logit"``, the default), the normal scale
(``"probit"``) or the log of the cumulative hazard per demand
(``"cloglog"``). The failures in a group are then binomial: so many
demands, each failing with that group's probability.

**Without covariates it is the plain fraction.** With no covariates the
fitted probability is the failures over the demands, as
:data:`surpyval.Binomial` and :data:`surpyval.Bernoulli` give it. For
counts from several sources that differ in ways no covariate captures,
:doc:`Pooling Rates Across Sources` (``kind="probability"``) is the
two-stage estimate instead.

**Rare failures need care.** With no failure at all, or with a covariate
level that has none, the best estimate of a probability is 0 and the fit
has no maximum. It refuses then, and says what to use: the exact
(Clopper-Pearson) bound of ``Bernoulli``, merging the level with others, or
``firth=True``, whose estimates are finite whatever the failures
(`Failures that a covariate separates`_).

**Every kind of bound.** ``cb`` bounds the probability of a failure on a
demand, the probability that a number of demands all work
(``on="reliability"``) or the linear predictor, by the delta method
(``"wald"``, the default), the profile likelihood (``"lr"``, the one to
use with few failures) or the parametric bootstrap (``"parametric_bootstrap"``);
``param_cb`` bounds each coefficient the same three ways.

The model
---------

Row :math:`i` has :math:`y_i` failures out of :math:`m_i` demands and
covariates :math:`z_i`, and

.. math::

    y_i \sim \text{Binomial}(m_i, p_i), \qquad
    g(p_i) = \beta_0 + \beta' z_i,

with :math:`g` the logit :math:`\log(p / (1 - p))`, the probit
:math:`\Phi^{-1}(p)` or the complementary log-log :math:`\log(-\log(1 -
p))`. It is the generalised linear model of binomial data (McCullagh and
Nelder 1989, chapter 4), fitted by Fisher scoring, and gives what R's

.. code-block:: r

    glm(cbind(failures, demands - failures) ~ ., family = binomial(link))

gives: the coefficients, ``vcov`` (the inverse Fisher information), the
log-likelihood with its binomial constant, AIC, and the deviances. The
reference tests check every one against R for each link. BIC takes the
demands as its sample size, where R takes the rows: the rows change when
the same demands are grouped differently.

Under the cloglog link a coefficient is a log hazard ratio per demand:
:math:`1 - p = \exp(-e^{\beta_0 + \beta' z})`, so a unit change of a
covariate multiplies the cumulative hazard of a demand by
:math:`e^\beta`.

An example
----------

Relief valves of two types were demanded at several temperatures and
ages, and the failures to lift were counted:

.. jupyter-execute::

    import pandas as pd
    import surpyval as surv

    valves = pd.DataFrame({
        "temp": [20, 25, 30, 35, 40, 45, 20, 25, 30, 35, 40, 45],
        "age": [1, 3, 5, 2, 4, 6, 2, 4, 1, 5, 3, 6],
        "type": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        "failures": [1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5],
        "demands": [120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115],
    })
    model = surv.BinomialRegression.fit_from_df(
        valves, Z_cols=["temp", "age", "type"]
    )
    model

Each degree raises the odds of a failure by about 6.7% (a coefficient of
0.0644 on the log-odds), with a 95% likelihood-ratio interval of 0.5% to
13.7%. The age and the type are not clearly different from no effect.

.. jupyter-execute::

    import numpy as np

    print(np.exp(model.params[1]))
    print(np.exp(model.param_cb("temp", method="lr")))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(model.params[1], 4) == 0.0644, model.params
    lr = np.exp(model.param_cb("temp", method="lr"))
    assert np.allclose(lr, [1.0054, 1.1372], atol=1e-4), lr

At 50 degrees, outside the data, a two-year-old valve of the first type
fails 7.0% of demands, and one of the second type 4.2%:

.. jupyter-execute::

    hot = pd.DataFrame({"temp": [50, 50], "age": [2, 2], "type": [0, 1]})
    print(model.failure_probability(hot))
    print(model.cb(hot, method="lr"))
    print(model.cb(hot, method="parametric_bootstrap", random_state=1))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    p = model.failure_probability(hot)
    assert np.allclose(p, [0.0704, 0.0418], atol=1e-4), p
    lr = model.cb(hot, method="lr")
    assert np.allclose(lr[1], [0.0099, 0.1486], atol=1e-4), lr

The likelihood-ratio interval of the second type runs from 1.0% to 14.9%:
an extrapolation from 34 failures is not known well. The chance that a
valve of that type works on all of a year's twelve demands at that
temperature is, at the 95% lower bound, 0.21:

.. jupyter-execute::

    model.cb(hot, demands=12, on="reliability", bound="lower", method="lr")

.. jupyter-execute::
    :hide-code:
    :hide-output:

    low = model.cb(hot, demands=12, on="reliability", bound="lower",
                   method="lr")
    assert round(low[1], 2) == 0.21, low

The links can be compared by their AIC; here they fit almost equally
well, as they do whenever the probabilities are small, where the three
links are nearly the same curve:

.. jupyter-execute::

    for link in ("logit", "probit", "cloglog"):
        fit = surv.BinomialRegression.fit_from_df(
            valves, Z_cols=["temp", "age", "type"], link=link
        )
        print(link, round(fit.aic(), 2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    aics = [
        surv.BinomialRegression.fit_from_df(
            valves, Z_cols=["temp", "age", "type"], link=link
        ).aic()
        for link in ("logit", "probit", "cloglog")
    ]
    assert np.allclose(aics, [41.47, 41.21, 41.50], atol=0.01), aics

.. _firth-on-demand:

Failures that a covariate separates
-----------------------------------

A squib of a new lot never failed in 20 firings, and one of the old lot
failed 4 times in 20. The likelihood keeps rising as the new lot's
probability goes to 0, so it has no maximum, and the fit refuses.
``firth=True`` fits by Firth's penalised likelihood instead (Firth 1993;
Heinze and Schemper 2002):

.. math::

    \ell^*(\beta) = \ell(\beta) + \tfrac{1}{2} \log |I(\beta)|,

with :math:`I` the Fisher information. The penalty is the log of Jeffreys'
prior. It falls without limit as a coefficient runs off, so the estimates are
finite whatever the failures, and it is small beside the likelihood of much
data.

.. jupyter-execute::

    lots = pd.DataFrame({
        "new": [0, 1], "failures": [4, 0], "demands": [20, 20],
    })
    squibs = surv.BinomialRegression.fit_from_df(
        lots, Z_cols=["new"], firth=True
    )
    squibs

.. jupyter-execute::

    print(squibs.failure_probability([0, 1]))
    print(squibs.cb([0, 1], method="lr"))
    print(np.exp(squibs.param_cb("new", method="lr")))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(squibs.failure_probability([0, 1]), [4.5 / 21, 0.5 / 21])
    odds = np.exp(squibs.param_cb("new", method="lr"))
    assert odds[1] < 1, odds

For groups like these, with a coefficient each, the logit fit adds a half to
the failures and a half to the successes of each group, so the new lot's
estimate is 0.5 in 21. The bounds say that its odds of failing are lower than
the old lot's, by how much being hardly known.

- **Use** ``method="lr"`` **for the bounds.** After a Firth fit they are the
  profile of the penalised likelihood. Wald's are symmetric about the
  estimate, which is far from the truth where a covariate separates the
  failures. For two groups of 10 and 12 demands, and of 30 and 20, summed
  over every possible outcome, the nominal 95% ``lr`` bounds on the logit
  coefficient held the truth 94% to 99.9% of the time, and those on the
  first group's failure probability 91% to 98%. Wald's 95% bounds on
  a failure probability of 0.02 with 10 demands held it 82% of the time, and
  the ``lr`` bounds 98%.
- **Every link takes it.** Under the logit link the penalty also removes the
  first-order bias of the maximum-likelihood estimates, and the fit is that
  of R's ``logistf``. Under the probit and cloglog links it is Jeffreys'
  prior, which keeps the estimates finite (Kosmidis and Firth 2021) but does
  not remove that bias.
- **It is not maximum likelihood,** and the printout says so. It pulls every
  probability a little towards the middle: towards 1/2 under the logit link.
  ``aic`` and ``bic`` are refused, as the likelihood is not at its maximum.
- The penalised likelihood can have more than one maximum. The fit looks for
  the highest from several starts, and cannot prove that it is:
  ``model.maximum`` is ``"not proven"``. (A separate, direct search found
  none higher on 4,500 samples drawn from the model, nor on 3,749 contrived
  to fit badly.)

What it does not do
-------------------

- A probability of failing that grows with the time since the item was
  last tested, :math:`q(t) = q_0 + (1 - q_0)(1 - e^{-\lambda t})`, is not
  a link of a linear predictor, and is not fitted here.
- Data with separation (a covariate level with no failures) are refused
  without ``firth=True`` (`Failures that a covariate separates`_). There is
  no ridge or lasso penalty.
- Lives counted in demands or cycles with covariates share this
  likelihood, on rows of one unit and count: see
  :doc:`Discrete-Time Hazard Regression`.

References
----------

McCullagh, P. and Nelder, J. A. (1989), *Generalized Linear Models*, 2nd
edition, Chapman and Hall, chapter 4.

Albert, A. and Anderson, J. A. (1984), "On the existence of maximum
likelihood estimates in logistic regression models", *Biometrika* 71,
1-10.

Firth, D. (1993), "Bias reduction of maximum likelihood estimates",
*Biometrika* 80, 27-38.

Heinze, G. and Schemper, M. (2002), "A solution to the problem of separation
in logistic regression", *Statistics in Medicine* 21, 2409-2419.

Kosmidis, I. and Firth, D. (2021), "Jeffreys-prior penalty, finiteness and
shrinkage in binomial-response generalized linear models", *Biometrika* 108,
71-82.

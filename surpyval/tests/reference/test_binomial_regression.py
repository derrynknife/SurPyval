"""Binomial regression (``BinomialRegression``) against R's ``glm``.

The values below were printed by
``scripts/reference/reference_r_binomial_regression.R`` (R 4.3.3, stats
only) and are kept inline with the data, which are the test's literals:

- Bliss (1935), beetles killed by carbon disulphide by log dose, one
  covariate;
- valves' failures on demand by temperature, age and type, three
  covariates, a row with no failures.

For each, under the logit, probit and cloglog links,
``glm(cbind(failures, demands - failures) ~ ., family = binomial(link))``
at ``epsilon = 1e-14``: the coefficients, ``vcov`` (the inverse Fisher
information), ``logLik``, ``AIC``, the deviance and null deviance, the
probability at a new row, and the 95% likelihood-ratio bounds on the
second coefficient and on that probability, found by ``uniroot`` on
refits with the target held by an offset (MASS's ``confint.glm``
interpolates a spline, which is accurate to about 1e-4 only). R's BIC
takes the rows as its sample size; SurPyval's takes the demands, so it is
checked by its formula.

Every value is a double from R's own arithmetic, the same on every
platform to well inside the tolerances.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import surpyval as sp

BLISS = pd.DataFrame(
    {
        "dose": [
            1.6907,
            1.7242,
            1.7552,
            1.7842,
            1.8113,
            1.8369,
            1.8610,
            1.8839,
        ],
        "failures": [6, 13, 18, 28, 52, 53, 61, 60],
        "demands": [59, 60, 62, 56, 63, 59, 62, 60],
    }
)
VALVES = pd.DataFrame(
    {
        "temp": [20, 25, 30, 35, 40, 45, 20, 25, 30, 35, 40, 45],
        "age": [1, 3, 5, 2, 4, 6, 2, 4, 1, 5, 3, 6],
        "type": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        "failures": [1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5],
        "demands": [120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115],
    }
)
DATA = {
    "bliss": (BLISS, ["dose"], {"dose": [1.8]}),
    "valves": (
        VALVES,
        ["temp", "age", "type"],
        {"temp": [50], "age": [2], "type": [1]},
    ),
}

R_VALUES = {
    ("bliss", "logit"): {
        "coef": [-60.717454561635414, 34.270325734146979],
        "vcov": [
            26.839771266166853,
            -15.082151006139512,
            -15.082151006139512,
            8.4805597909309878,
        ],
        "loglik": -18.715134657255902,
        "aic": 41.430269314511804,
        "deviance": 11.232231097419346,
        "null_deviance": 284.20244948083143,
        "p_new": 0.72494640528550547,
        "coef_lr": [28.853907077776899, 40.300527215605186],
        "p_lr": [0.66673163326158236, 0.77964027800468683],
    },
    ("bliss", "probit"): {
        "coef": [-34.935258915740036, 19.727934220109667],
        "vcov": [
            7.0114683690543513,
            -3.9365436820533914,
            -3.9365436820533914,
            2.211867972609479,
        ],
        "loglik": -18.158898165047002,
        "aic": 40.317796330094005,
        "deviance": 10.11975811300152,
        "null_deviance": 284.20244948083143,
        "p_new": 0.71736202096189472,
        "coef_lr": [16.914807635667845, 22.739735604352244],
        "p_lr": [0.66271769491259735, 0.76940734691972423],
    },
    ("bliss", "cloglog"): {
        "coef": [-39.572310606067575, 22.04116982071881],
        "vcov": [
            10.499366655446376,
            -5.8286514928329769,
            -5.8286514928329769,
            3.2376791050680032,
        ],
        "loglik": -14.822238475058505,
        "aic": 33.64447695011701,
        "deviance": 3.4464387330245168,
        "null_deviance": 284.20244948083143,
        "p_new": 0.66950262434194507,
        "coef_lr": [18.69024520181101, 25.722461329973758],
        "p_lr": [0.61167291608580676, 0.7252370801491268],
    },
    ("valves", "logit"): {
        "coef": [
            -6.0066442015640833,
            0.064449474359132272,
            0.10169970389687587,
            -0.55152597294499417,
        ],
        "vcov": [
            0.74985721678153894,
            -0.021985740910746076,
            0.025267251491897087,
            -0.035889929145366858,
            -0.021985740910746076,
            0.00096665474762859202,
            -0.0031358093528860201,
            -0.00070308607180933583,
            0.025267251491897087,
            -0.0031358093528860201,
            0.020785020665789793,
            0.002724851546207377,
            -0.035889929145366858,
            -0.00070308607180933583,
            0.002724851546207377,
            0.12966936445798569,
        ],
        "loglik": -16.73586020892715,
        "aic": 41.4717204178543,
        "deviance": 2.1586599032881981,
        "null_deviance": 19.054932325547746,
        "p_new": 0.041794518569202375,
        "coef_lr": [0.0054198373843270019, 0.12854501801961357],
        "p_lr": [0.0099324737287433268, 0.14859361000613103],
    },
    ("valves", "probit"): {
        "coef": [
            -2.9540225152649491,
            0.027761578148252471,
            0.043226865717532377,
            -0.23873938352856572,
        ],
        "vcov": [
            0.12358729389859732,
            -0.0036623301567691,
            0.0038923495676453806,
            -0.006383627176520682,
            -0.0036623301567691,
            0.00016322124512471072,
            -0.00051754075963898511,
            -0.00015693805694182744,
            0.0038923495676453806,
            -0.00051754075963898511,
            0.0035234343957000493,
            0.00053519122837032761,
            -0.006383627176520682,
            -0.00015693805694182744,
            0.00053519122837032761,
            0.023537098087581948,
        ],
        "loglik": -16.606789638134,
        "aic": 41.213579276268,
        "deviance": 1.9005187617019219,
        "null_deviance": 19.054932325547746,
        "p_new": 0.04287740325123706,
        "coef_lr": [0.0031488484875283559, 0.053590350040618587],
        "p_lr": [0.010304306646158057, 0.12607485773648494],
    },
    ("valves", "cloglog"): {
        "coef": [
            -5.9818983312692948,
            0.063343930702222911,
            0.099703272696386736,
            -0.54066759594195535,
        ],
        "vcov": [
            0.73075376524560443,
            -0.021423335384048878,
            0.025120135701717037,
            -0.035917107479437542,
            -0.021423335384048878,
            0.00094205788528714789,
            -0.0030739857885724994,
            -0.00063404217000851315,
            0.025120135701717037,
            -0.0030739857885724994,
            0.020268992099238339,
            0.0026798700273739126,
            -0.035917107479437542,
            -0.00063404217000851315,
            0.0026798700273739126,
            0.12504703054291341,
        ],
        "loglik": -16.748890986587707,
        "aic": 41.497781973175414,
        "deviance": 2.1847214586093795,
        "null_deviance": 19.054932325547746,
        "p_new": 0.041702845068076616,
        "coef_lr": [0.0051420287875939595, 0.12673618232662087],
        "p_lr": [0.009915650466619675, 0.15422823538449462],
    },
}

CASES = sorted(R_VALUES)


@pytest.fixture(scope="module", params=CASES, ids=lambda c: "-".join(c))
def case(request):
    name, link = request.param
    df, cols, new = DATA[name]
    model = sp.BinomialRegression.fit_from_df(df, Z_cols=cols, link=link)
    return model, pd.DataFrame(new), R_VALUES[request.param]


def test_estimates(case):
    model, _, ref = case
    assert_allclose(model.params, ref["coef"], rtol=1e-9)
    k = len(ref["coef"])
    assert_allclose(
        model.covariance(), np.reshape(ref["vcov"], (k, k)), rtol=1e-7
    )


def test_likelihood_and_deviances(case):
    model, _, ref = case
    assert_allclose(model.log_likelihood, ref["loglik"], rtol=1e-11)
    assert_allclose(model.aic(), ref["aic"], rtol=1e-11)
    assert_allclose(model.deviance, ref["deviance"], rtol=1e-9)
    assert_allclose(model.null_deviance, ref["null_deviance"], rtol=1e-9)
    k = len(ref["coef"])
    demands = model.demands.sum()
    assert_allclose(
        model.bic(), k * np.log(demands) - 2 * ref["loglik"], rtol=1e-11
    )


def test_prediction(case):
    model, new, ref = case
    assert_allclose(model.failure_probability(new), [ref["p_new"]], rtol=1e-9)


def test_likelihood_ratio_bounds(case):
    model, new, ref = case
    assert_allclose(model.param_cb(1, method="lr"), ref["coef_lr"], rtol=1e-8)
    assert_allclose(model.cb(new, method="lr")[0], ref["p_lr"], rtol=1e-8)

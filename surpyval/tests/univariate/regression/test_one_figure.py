"""A parametric regression that passes the checks where its search stopped is
within 1e-6 in log-likelihood of the maximum there, whatever the number of
rows: the figure a proven maximum is within. (It was 1e-3, and 1e-7 a row
where that is more.)"""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy.optimize import OptimizeResult

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as skeleton
from surpyval.univariate.regression.accelerated_life import (
    Power,
    parameter_substitution,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN

FAMILIES = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "Normal",
    "Logistic",
    "Gumbel",
    "Exponential",
    "Gompertz",
    "InverseGaussian",
    "BirnbaumSaunders",
]


def _ordinary(family, kind, rows):
    """An ordinary data set: covariates of size one, censored rows, and for
    some entry times."""
    rng = np.random.default_rng(
        [2025, 12, 25, rows, FAMILIES.index(family), len(kind), ord(kind[0])]
    )
    Z = rng.normal(size=(rows, 2))
    Z[:, 0] = rng.random(rows) < 0.4
    beta = np.array([0.5, -0.3])
    if kind == "AH":
        Z, beta = np.abs(Z), np.array([0.01, 0.005])
    if kind == "AL":
        Z, beta = rng.choice([1.0, 2.0, 3.0], (rows, 1)), np.array([0.4])
    ages = 10.0 * rng.weibull(1.5, rows) * np.exp(-Z @ beta) + 1e-3
    ends = rng.uniform(5.0, 30.0, rows)
    x = np.minimum(ages, ends)
    given = {"c": (ends < ages).astype(int)}
    if rng.random() < 0.3 and kind != "AL":
        given["tl"] = np.where(rng.random(rows) < 0.5, 0.0, 0.5 * x)
    return x, Z, given


def _fit(family, kind, rows):
    x, Z, given = _ordinary(family, kind, rows)
    law = getattr(sp, family)
    fitter = (
        sp.AcceleratedLife(law, Power)
        if kind == "AL"
        else getattr(sp, kind)(law)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(x, Z, **given)


def _cases():
    for rows, kinds in ((30, ["PH", "AFT", "PO", "AH", "AL"]), (3000, ["PH"])):
        for kind in kinds:
            for family in FAMILIES:
                if kind != "AL" or family not in (
                    "LogLogistic",
                    "Gompertz",
                    "InverseGaussian",
                    "BirnbaumSaunders",
                ):
                    yield family, kind, rows


@pytest.mark.parametrize("family, kind, rows", _cases())
def test_ordinary_fits_keep_their_word(family, kind, rows, monkeypatch):
    left = []
    finished = skeleton.finished

    def watched(fun, res, derivatives, n_obs, *args, **kwargs):
        found = finished(fun, res, derivatives, n_obs, *args, **kwargs)
        moving = list(range(np.size(res.x)))
        one_sided = args[2] if len(args) > 2 else ()
        left.append(
            skeleton.newton_gain(found[0].x, found[1], moving, one_sided)
        )
        return found

    monkeypatch.setattr(skeleton, "finished", watched)
    monkeypatch.setattr(parameter_substitution, "finished", watched)
    now = _fit(family, kind, rows)
    if now.maximum in ("verified", "not proven") and left:
        assert left[-1] <= PROVEN_WITHIN
    # What was said of it with the figure that there was
    monkeypatch.setattr(skeleton, "gain_tol", lambda f: skeleton.FINISH_FROM)
    before = _fit(family, kind, rows)
    assert now.maximum == before.maximum
    np.testing.assert_array_equal(now.params, before.params)


def _flat(short):
    """A likelihood flat in one of two parameters, ``short`` below its
    maximum at 0 in it."""

    def f(p):
        return 1e-6 * (p[0] - 100.0) ** 2 + (p[1] - 1.0) ** 2

    return f, np.array([100.0 - np.sqrt(short / 1e-6), 1.0])


@pytest.mark.parametrize("rows", [100.0, 1e6])
def test_the_figure_is_the_same_for_any_number_of_rows(rows):
    # A million rows had 0.1 allowed
    for short, passes in ((0.9e-6, True), (1.1e-6, False), (1e-3, False)):
        f, x = _flat(short)
        at = skeleton.search_derivatives(f, x)
        assert skeleton.is_verified(x, at, rows) is passes


def test_an_answer_a_little_short_is_finished_before_it_is_judged():
    f, x = _flat(0.9e-3)
    res = OptimizeResult(x=x, fun=float(f(x)))
    verdict = skeleton.judge_search(f, res, [])
    assert verdict.maximum == "not proven"
    assert verdict.res.fun < 1e-9 and verdict.res.x[0] == pytest.approx(100)


def test_one_that_newtons_method_cannot_finish_is_not_verified(monkeypatch):
    f, x = _flat(0.9e-3)
    res = OptimizeResult(x=x, fun=float(f(x)))
    monkeypatch.setattr(skeleton, "FINISH_STEPS", 0)
    monkeypatch.setattr(skeleton, "_polish", lambda f, r, d, *a: (r, d, True))
    assert skeleton.judge_search(f, res, []).maximum == "unverified"


def test_the_rounding_of_a_very_large_sample_is_allowed_for():
    assert skeleton.gain_tol(-1e3) == skeleton.gain_tol(5e7) == PROVEN_WITHIN
    assert skeleton.gain_tol(1e9) == skeleton.rounding_of(1e9) > 1e-5

    # (the flat likelihood on top of one of size 1e9)
    def f(p):
        return 1e9 + 1e-6 * (p[0] - 100.0) ** 2 + anp.sum((p[1:] - 1.0) ** 2)

    x = np.array([100.0 - np.sqrt(0.9e-5 / 1e-6), 1.0])
    res = OptimizeResult(x=x, fun=float(f(x)))
    verdict = skeleton.judge_search(f, res, [], n_obs=1e9)
    assert verdict.maximum == "not proven" and verdict.res.x[0] == x[0]

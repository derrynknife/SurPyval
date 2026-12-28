"""Likelihood-ratio bounds of an ExpoWeibull and a GeneralizedGamma from the
ceiling over every shape (``_shape_bounds``;
``docs/proofs/quick_shapes.rst``)."""

import functools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _shape_bounds as own
from surpyval.univariate.parametric._likelihood_ratio import (
    LikelihoodRatioMixin,
)

CRIT = 3.841458820694124
BOTH = (True, True)
FAMILIES = ["ExpoWeibull", "GeneralizedGamma"]


def _kinds():
    """Rows of every kind."""
    x = [2.1, 3.4, 4.0, 4.6, 5.2, 5.9, 6.3, 7.7, 8.8, 11.0, 3.0, 9.0, [4, 6]]
    c = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 2]
    n = [5, 5, 10, 5, 5, 5, 5, 5, 5, 5, 5, 15, 10]
    return {"x": x, "c": c, "n": n}


@functools.lru_cache
def fitted(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**_kinds())
        found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    return model, found


def deviance(model, params):
    best = model._lr_searches()._lr_reference_nll()
    at = model.dist._neg_ll_func(model.surv_data, *params, 0.0, 0.0, 1.0)
    return 2 * (float(at) - best)


@pytest.fixture
def searched(monkeypatch):
    """The searches alone."""

    def nothing(self, kind, at, alpha_ci, bound):
        return np.zeros(0), np.ones(np.size(at), dtype=bool)

    monkeypatch.setattr(LikelihoodRatioMixin, "_lr_solved", nothing)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_ends_are_those_of_the_searches(name, searched):
    """An independent way to the same ends."""
    x = _kinds()["x"][:10]
    model = getattr(sp, name).fit(x, n=[5] * 10)
    found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf = model.cb([6.0], on="sf", method="lr")
    ends = np.column_stack(found.band(np.array([6.0]), None, "sf", CRIT, BOTH))
    np.testing.assert_allclose(ends, sf, rtol=1e-7)


@pytest.mark.parametrize("name", FAMILIES)
def test_no_allowed_member_is_outside(name):
    """Members drawn at random, by the family's own functions."""
    model, found = fitted(name)
    t = np.array([3.0, 5.0, 10.0])
    low, high = found.band(t, None, "sf", CRIT, BOTH)
    assert np.all(np.isfinite(low) & np.isfinite(high))
    rng = np.random.default_rng(20261228)
    hat = np.asarray(model.params, dtype=float)
    inside, least, most = 0, np.ones(3), np.zeros(3)
    for _ in range(4000):
        move = rng.normal(size=3) * rng.choice([0.1, 0.3, 1.0])
        if name == "ExpoWeibull":
            params = hat * np.exp(move)
        else:
            params = hat + move * [0.4, 0.3, 1.0]
        with np.errstate(all="ignore"):
            if not (params[1] > 0 and deviance(model, params) <= CRIT):
                continue
            sf = model.dist.sf(t, *params)
        inside += 1
        least, most = np.minimum(least, sf), np.maximum(most, sf)
    assert inside > 100
    assert np.all(least >= low - 1e-9) and np.all(most <= high + 1e-9)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_functions_and_the_quantiles_agree(name):
    model, found = fitted(name)
    t = np.array([4.0])
    sf = found.band(t, None, "sf", CRIT, BOTH)
    ff = found.band(t, None, "ff", CRIT, BOTH)
    Hf = found.band(t, None, "Hf", CRIT, BOTH)
    for i in (0, 1):
        np.testing.assert_allclose(sf[i], 1 - ff[1 - i], rtol=1e-9)
        np.testing.assert_allclose(sf[i], np.exp(-Hf[1 - i]), rtol=1e-9)
        # The end of the quantile is the age at which the function's is 1 - p
        at = found.quantiles(1 - sf[i], None, CRIT, BOTH)[i]
        np.testing.assert_allclose(at, t, rtol=1e-6)


#: The sample is `draw(213)` of `research/quick_bounds/study.py`, whose
#: referee has the end 376.5483 (the search stopped at 347.78, in silence)
AGES = """179.1182794759963 -660.4578185067827 58.72640811215798
-391.21813378565207 -82.34722067088799 70.52422052034376 186.27851540488152
-53.07744319987161 -354.5384335081691 -30.383993404612696 363.22918240793473
638.4596446207997 87.67218974294754 287.253233606631 -122.18513935683009
43.843581507397474 -276.6777825682878 118.49408592868659 11.09004375234798
-177.8732145026891 -60.79846714367377 110.40713701319088 -217.80245087498147
-788.9155692491829 -103.10745512753813 215.2864204048534 379.2231296691734
-37.41245121375426 -279.5064448656796 -20.352016641245374 -309.08161644787066
580.3414587652561 -112.66478530396037 -175.1868858193621 27.795716590252773
280.1655567059184 -242.86024316478174 -64.65965392387231 -159.31166893812022
-54.256665782694505 -39.6404364075406 66.13319764971234 337.42312451400477
352.48721927820264 -131.69454595311996 -166.65437075569307 -88.25179266667514
-275.8829221472473 -319.94722014122306 -562.6905136704596 170.06426645244844
434.70046448020815 272.09930640047054 -372.15285866715743 36.89974299200567
-105.44262598198122 66.16225744822943 -66.57027414364703 -422.2039722353481
45.42357864627318"""


def test_an_end_that_is_a_limit_law():
    """The furthest of the region is a power law cut off, which no member
    is."""
    signed = np.array(AGES.split(), dtype=float)
    model = sp.GeneralizedGamma.fit(np.abs(signed), c=(signed > 0).astype(int))
    low, high = model.quantile_cb([0.5], method="lr")[0]
    assert high == pytest.approx(376.5483, abs=1e-4)
    # The law of the end: F = (x / b)^r up to the last failure b
    b = np.max(-signed)
    r = np.log(0.5) / np.log(high / b)
    failed, running = -signed[signed < 0], signed[signed > 0]
    ll = np.sum(np.log(r) + r * np.log(failed / b) - np.log(failed))
    ll += np.sum(np.log1p(-((running / b) ** r)))
    assert 2 * (-ll - model.neg_ll()) == pytest.approx(CRIT, abs=1e-6)


def test_a_place_that_is_not_the_end_is_not_shown():
    """Neither one inside the region nor one on its edge beside the end."""
    _, found = fitted("GeneralizedGamma")
    region, level = found.region, found._level(CRIT)
    y = found._ages(np.array([5.0]))
    of_hat = float(region._psi(True, region.hat[None], y)[0][0])
    with np.errstate(all="ignore"):
        start = region._start(True, level, y)
        end = region._newton(True, level, start, y)
        for at_level in (level + 0.1 * CRIT, level + 1e-4 * CRIT):
            other = region._newton(True, at_level, start, y)
            assert np.isfinite(other.psi[0]) and other.psi[0] < end.psi[0]
            region.left = 5_000
            shown, _ = region._furthest(
                True, level, other, float(y[0]), of_hat, None
            )
            assert not shown
        region.left = 5_000
        assert region._furthest(True, level, end, float(y[0]), of_hat, None)[0]


@pytest.mark.parametrize("name", FAMILIES)
def test_a_ceiling_over_some_shapes(name):
    """It is asked of those alone, and no member of them is above it."""
    _, found = fitted(name)
    region = found.region
    family, rows, hat = region.family, region.data.rows, region.hat
    for part in ((hat[0] + 1.0, np.inf), (-np.inf, hat[0] - 1.0)):
        near = part[0] if np.isfinite(part[0]) else part[1]
        shapes = near + np.sign(near - hat[0]) * np.linspace(0, 3, 40)
        with np.errstate(all="ignore"):
            one = np.ones(40)
            top = own.climb(
                family.law, rows, shapes, one * hat[1], one * hat[2]
            )
            best = float(np.nanmax(top.value))
            assert best < region.value - 1e-3
            start = (shapes[0], float(top.rho[0]), float(top.a[0]))
            over = family.ceiling(
                rows, start, best + 1e-4, 1e-4, 5_000, between=part
            )
            under = family.ceiling(
                rows, start, best - 1e-4, 1e-4, 5_000, between=part
            )
        assert over.highest is not None and over.highest >= best - 1e-9
        assert under.highest is None


@pytest.mark.parametrize(
    "more",
    [
        {"tl": 1.0},
        {"fixed": {"mu": 1.0}},
        {"lfp": True},
        {"offset": True},
    ],
)
def test_what_the_theorems_do_not_cover_is_left(more):
    x = _kinds()["x"][:10]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GeneralizedGamma.fit(x, **more)
    searches = getattr(model._lr_searches(), "_lr_full_neg_ll", None)
    assert own.for_model(model, searches) is None


def test_another_likelihood_is_left():
    model, _ = fitted("ExpoWeibull")
    assert own.for_model(model, lambda p: model.neg_ll() + 1e-3) is None

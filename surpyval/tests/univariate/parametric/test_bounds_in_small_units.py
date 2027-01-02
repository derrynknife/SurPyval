"""Likelihood-ratio bounds do not depend on the unit of time (#2535).

The searches hold a bound to parts of itself, and to parts of 1 where it is
below 1. For a family on the whole line, or whose support ends are
parameters, a quantile, the mean and a parameter that is a time are searched
for on their own scale, so on ages about 1e-6 a search could stop far short:
an 80% bound on the median below was [5.280, 5.591] in units of 1e-6, for
[5.105, 5.864]. They are worked out in a larger unit there: where
every age is below 1."""

import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import surpyval as sp
from surpyval.univariate.parametric._likelihood_ratio import (
    said_in_the_callers_unit,
)
from surpyval.univariate.parametric.parametric import Parametric

BETA = [3.5, 6.6, 3.8, 5.8, 7.0, 5.5, 7.4, 6.0, 5.0, 3.6, 5.9, 3.8, 5.4, 7.7]
BETA += [4.9, 4.8, 3.0, 5.6, 7.2, 7.0, 5.0, 5.8, 6.2, 4.7, 6.4, 7.4, 4.8, 8.6]
BETA += [5.3, 4.9, 4.2, 4.8]
X = np.array([6.9, 8.4, 5.1, 4.8, 6.6, 6.7, 2.8, 2.7, 7.1, 7.7, 7.6, 5.4])
C = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _bounds(model, names=()):
    out = [
        _quiet(model.quantile_cb, [0.1, 0.5], method="lr"),
        _quiet(model.mean_cb, method="lr"),
    ]
    out += [_quiet(model.param_cb, name, method="lr") for name in names]
    return [np.ravel(each) for each in out]


FITS = {
    "Beta4": lambda u: sp.Beta4.fit(
        X * u, c=C, fixed={"a": 2 * u, "b": 9 * u}
    ),
    "Normal": lambda u: sp.Normal.fit(X * u, tr=12 * u),
    "Logistic": lambda u: sp.Logistic.fit(X * u, c=C, tl=1.5 * u),
    "Gumbel": lambda u: sp.Gumbel.fit(X * u, c=C, tl=1.5 * u),
}


@pytest.mark.parametrize("unit", [1e-3, 1e-6])
@pytest.mark.parametrize("name", list(FITS))
def test_the_same_in_a_small_unit(name, unit):
    times = [] if name == "Beta4" else ["mu"]
    usual = _bounds(_quiet(FITS[name], 1.0), times)
    small = _bounds(_quiet(FITS[name], unit), times)
    for a, b in zip(usual, small, strict=True):
        assert_allclose(b / unit, a, rtol=1e-9)


def test_a_beta4_with_neither_end_given():
    model = _quiet(sp.Beta4.fit, np.array(BETA) * 1e-6)
    found = _quiet(model.quantile_cb, 0.5, method="lr", alpha_ci=0.2)
    # as on the same ages in a unit of 1
    assert_allclose(
        np.ravel(found) / 1e-6, [5.10545535, 5.86352429], rtol=1e-8
    )


def test_ages_in_a_usual_unit_are_searched_as_they_are():
    model = _quiet(FITS["Normal"], 1.0)
    assert model._lr_in_a_larger_unit("qf") is None
    larger, unit = _quiet(FITS["Normal"], 1e-6)._lr_in_a_larger_unit("qf")
    # a power of two, so that the ages keep their digits
    assert np.log2(unit) == np.floor(np.log2(unit))
    ages = np.asarray(larger.surv_data.x)
    assert 1 <= ages.max() < 2 and np.all(ages * unit == np.sort(X * 1e-6))
    assert_allclose(larger.params * unit / 1e-6, model.params, rtol=1e-6)
    # ages above 0 are searched for in logs, which have no unit
    assert sp.Weibull.fit(X * 1e-6)._lr_in_a_larger_unit("qf") is None


def test_an_offset():
    x = np.round(3 + 5 * np.random.default_rng(11).weibull(1.8, 40), 2)
    usual, small = (
        _quiet(sp.LogNormal.fit, x * u, offset=True) for u in (1.0, 2.0**-20)
    )
    for a, b in zip(_bounds(usual, ["gamma"]), _bounds(small, ["gamma"])):
        assert_allclose(b * 2.0**20, a, rtol=1e-7)


@pytest.mark.parametrize("on", ["df", "hf"])
def test_a_rate(on):
    # the bound on the density at 5 is its highest over the region, inside it
    usual, small = (sp.Rayleigh.fit(X * u, c=C) for u in (1.0, 2.0**-20))
    a = _quiet(usual.cb, np.array([3.0, 5.0, 8.0]), on=on, method="lr")
    t = np.array([3.0, 5.0, 8.0]) * 2.0**-20
    b = _quiet(small.cb, t, on=on, method="lr")
    assert_allclose(b * 2.0**-20, a, rtol=1e-9)


@pytest.mark.parametrize("name", list(FITS))
def test_at_the_line_both_ways_agree(name, monkeypatch):
    # The line is the largest age at 1; a hair to each side of it.
    names = [] if name == "Beta4" else ["mu"]
    for u in (0.999 / X.max(), 1.001 / X.max()):
        model = _quiet(FITS[name], u)
        assert (model._lr_in_a_larger_unit("qf") is None) == (u * X.max() > 1)
        found = _bounds(model, names)
        with monkeypatch.context() as patch:
            patch.setattr(type(model), "_lr_in_a_larger_unit", lambda *a: None)
            as_it_is = _bounds(_quiet(FITS[name], u), names)
        for a, b in zip(found, as_it_is):
            assert_allclose(a, b, atol=1e-6 * np.ptp(b[:2]), rtol=0)
            if u * X.max() > 1:
                assert np.array_equal(a, b)


_NUMBER = r"(?<![\w#])[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"


def _told(ask, *args, **kwargs):
    """The texts of the warnings of a bound, each at the line that asked."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ask(*args, method="lr", **kwargs)
    assert {each.filename for each in caught} <= {__file__}
    return [str(each.message) for each in caught]


def _same_but_for_the_unit(small, usual, unit):
    """The same words; and a number is the usual one, or that in ``unit``."""
    assert usual and len(small) == len(usual)
    scaled = 0
    for one, other in zip(small, usual, strict=True):
        assert re.sub(_NUMBER, "#", one) == re.sub(_NUMBER, "#", other)
        pairs = zip(re.findall(_NUMBER, one), re.findall(_NUMBER, other))
        for a, b in ((float(a), float(b)) for a, b in pairs):
            if a != b:
                # (of values written in six digits, or a crossing far out)
                assert a == pytest.approx(b * unit, rel=1e-3)
                scaled += 1
    return scaled


def _edge(u):
    # the data of test_beta4_no_maximum.py, at an ordinary size
    x = np.random.default_rng(0).beta(1.5, 3, 50)
    return sp.Beta4.fit((8 * x + 2) * u)


@pytest.mark.parametrize("name", ["a", "b"])
def test_a_warning_says_its_numbers_in_the_callers_unit(name):
    # An end of the interval is the extreme observation, and the other is
    # said to be passed by the region: both in numbers (#2535)
    unit = 2.0**-20
    usual, small = _quiet(_edge, 1.0), _quiet(_edge, unit)
    texts = _told(small.param_cb, name)
    assert _same_but_for_the_unit(texts, _told(usual.param_cb, name), unit) > 1
    x = np.asarray(small.surv_data.x)
    extreme = x.min() if name == "a" else x.max()
    assert any(f"observation, {extreme:.6g}:" in text for text in texts)


def test_a_warning_of_a_walk_says_where_in_the_callers_unit():
    unit = 2.0**-20
    usual, small = (
        _quiet(sp.Beta4.fit, np.array(BETA) * u, fixed={"a": 2 * u})
        for u in (1.0, unit)
    )
    texts = [
        _told(each.param_cb, "b", alpha_ci=0.1) for each in (small, usual)
    ]
    said = [
        float(re.search(r"at b = (\S+), but", text[0]).group(1))
        for text in texts
    ]
    # (where that walk loses its way depends on the ages' last digits)
    assert said[0] / unit == pytest.approx(said[1], rel=0.2)


class _Model:
    """What ``said_in_the_callers_unit`` reads of a model."""

    dist = sp.InverseGaussian
    _lr_unit = Parametric._lr_unit
    _lr_in_the_callers_unit = Parametric._lr_in_the_callers_unit


@pytest.mark.parametrize(
    "dist, name, value, want",
    [
        (sp.Normal, "mu", 3.0, 0.75),
        (sp.Weibull, "gamma", 3.0, 0.75),
        (sp.Weibull, "beta", 3.0, 3.0),
        (sp.Normal, "lfp_p", 0.5, 0.5),
        (sp.Exponential, "failure_rate", 3.0, 12.0),
        (sp.LogNormal, "mu", 3.0, 3.0 + np.log(0.25)),
    ],
)
def test_each_role_has_its_way_back(dist, name, value, want):
    model = _Model()
    model.dist = dist
    assert model._lr_in_the_callers_unit(name, value) == value
    model._lr_said_in = 0.25
    assert model._lr_in_the_callers_unit(name, value) == want


def test_what_a_walk_kept_is_said_and_then_as_it_was():
    model = _Model()
    model.dist, model._lr_said_in = sp.Normal, 0.25
    key, other = ("k",), ("other",)
    searches = SimpleNamespace(
        model=model,
        _lr_open={key: (8.0, 1.5), other: (4.0, 1.0)},
        _lr_rejected={key: (8.0, 3.5, True)},
        _lr_far_stop={key: ("sigma", 16.0, "far")},
    )
    before = {k: v for k, v in vars(searches).items()}
    with said_in_the_callers_unit(searches, "mu", key, np.inf) as value:
        assert value == np.inf
        assert searches._lr_open == {key: (2.0, 1.5), other: (4.0, 1.0)}
        assert searches._lr_rejected[key] == (2.0, 3.5, True)
        assert searches._lr_far_stop[key] == ("sigma", 4.0, "far")
    assert all(getattr(searches, k) is v for k, v in before.items())
    # A side that was reached is checked where it is, in the larger unit
    with said_in_the_callers_unit(searches, "mu", ("none",), 8.0) as value:
        assert value == 8.0


def test_a_second_range_is_said_in_the_callers_unit():
    texts = []
    for unit in (1.0, 0.25):
        model = sp.Rayleigh.fit(X)
        model._lr_said_in = unit
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for kind, at in (("df", [3.0]), ("sf", [3.0]), ("mean", None)):
                end = (0, 0.25, 0.5)
                model._warn_second_range([end], (kind, at), 0.05, "two-sided")
        texts.append([str(each.message) for each in caught])
    (rate, share, mean), (rate_4, share_4, mean_4) = texts
    assert "on df at 3 " in rate and "from 0.25 to 0.5," in rate
    assert "on df at 0.75 " in rate_4 and "from 1 to 2," in rate_4
    assert "bound_check(0.75, on='df'" in rate_4
    assert "on sf at 0.75 " in share_4 and "from 0.25 to 0.5," in share_4
    assert "from 0.25 to 0.5," in mean
    assert "from 0.0625 to 0.125," in mean_4


def test_the_side_and_a_one_sided_bound():
    usual, small = (_quiet(FITS["Logistic"], u) for u in (1.0, 1e-6))
    for side in ("lower", "upper"):
        a, b = (
            _quiet(m.quantile_cb, 0.1, method="lr", bound=side)
            for m in (usual, small)
        )
        assert_allclose(np.asarray(b) / 1e-6, a, rtol=1e-9)


class _Steeper(type(sp.Logistic)):  # type: ignore[misc]
    """A law of the user's own: a Logistic twice as steep."""

    def sf(self, x, mu, sigma):
        return super().sf(x, mu, sigma / 2)

    def ff(self, x, mu, sigma):
        return super().ff(x, mu, sigma / 2)

    def df(self, x, mu, sigma):
        return super().df(x, mu, sigma / 2)

    def hf(self, x, mu, sigma):
        return super().hf(x, mu, sigma / 2)

    def Hf(self, x, mu, sigma):
        return super().Hf(x, mu, sigma / 2)

    def qf(self, p, mu, sigma):
        return super().qf(p, mu, sigma / 2)

    def log_sf(self, x, mu, sigma):
        return super().log_sf(x, mu, sigma / 2)

    def log_ff(self, x, mu, sigma):
        return super().log_ff(x, mu, sigma / 2)

    def log_df(self, x, mu, sigma):
        return super().log_df(x, mu, sigma / 2)


@pytest.mark.parametrize("name", ["Mine", "Logistic"])
def test_a_law_of_the_users_own_is_itself(name):
    # It is not rebuilt by its name, as the model on another clock is: that
    # name is unknown, or is another law's.
    law, u = _Steeper(name), 2.0**-10
    model = _quiet(law.fit, X * u, c=C)
    assert model._lr_in_a_larger_unit("qf") is None
    usual = _quiet(law.fit, X, c=C)
    names = ["mu", "sigma"]
    for a, b in zip(_bounds(usual, names), _bounds(model, names), strict=True):
        assert_allclose(b / u, a, rtol=1e-3)
    ours = sp.Logistic.fit(X, c=C)
    assert_allclose(usual.params, ours.params * [1, 2], rtol=1e-4)


@pytest.mark.parametrize("name", ["Normal", "Uniform"])
def test_a_residual_life_and_a_restricted_mean(name):
    fit, u = getattr(sp, name).fit, 2.0**-40
    usual, small = _quiet(fit, X), _quiet(fit, X * u)
    for ask in ("mrl_cb", "rmst_cb"):
        a = _quiet(getattr(usual, ask), 5.0, method="lr")
        b = _quiet(getattr(small, ask), 5.0 * u, method="lr")
        assert_allclose(np.ravel(b) / u, np.ravel(a), rtol=1e-7)


def test_a_share_set_by_hand_is_taken():
    small = _quiet(sp.Normal.fit, X * 2.0**-20, c=C, lfp=True)
    first = small._lr_in_a_larger_unit("qf")[0]
    small.lfp_p = 0.5
    assert first.lfp_p != 0.5
    assert small._lr_in_a_larger_unit("qf")[0].lfp_p == 0.5


@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_a_survival_with_a_spread_that_is_held(on):
    # one parameter is left, and the bound is walked along it
    t, u = np.array([3.0, 5.0, 8.0]), 1e-7
    usual, small = (
        _quiet(sp.Normal.fit, X * v, c=C, tr=12 * v, fixed={"sigma": 2.5 * v})
        for v in (1.0, u)
    )
    a = _quiet(usual.cb, t, on=on, method="lr")
    assert_allclose(_quiet(small.cb, t * u, on=on, method="lr"), a, rtol=1e-9)


@pytest.mark.parametrize("lfp", [False, True])
def test_the_ages_a_warning_names_are_the_callers(lfp, monkeypatch):
    # ... of a band whose searches do not settle, and of one not found
    unit = 2.0**-20
    fit = sp.Normal.fit(X * unit, tr=None if lfp else 12 * unit, lfp=lfp)
    larger, its_unit = fit._lr_in_a_larger_unit("sf")
    searches = larger._lr_extended() or larger._lr_searches()
    monkeypatch.setattr(
        type(searches), "_lr_still_unsettled", lambda *args: [0, 2]
    )
    t = np.array([8.0, 5.0, 3.0]) * unit
    texts = _told(fit.cb, t, on="sf")
    named = t[[2, 0]].tolist()
    assert any(f"bound at t = {named} at alpha" in text for text in texts)
    assert searches._lr_said_times(t / its_unit) == t.tolist()

"""Likelihood-ratio bounds do not depend on the unit of time (#2535).

The searches hold a bound to parts of itself, and to parts of 1 where it is
below 1. For a family on the whole line, or whose support ends are
parameters, a quantile, the mean and a parameter that is a time are searched
for on their own scale, so on ages about 1e-6 a search could stop far short:
an 80% bound on the median below was [5.280, 5.591] in units of 1e-6, for
[5.105, 5.864]. They are worked out in a larger unit there: where
every age is below 1."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import surpyval as sp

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


def test_a_warning_says_the_unit_of_the_value_it_gives():
    model = _quiet(sp.Beta4.fit, np.array(BETA) * 1e-6, fixed={"a": 2e-6})
    with pytest.warns(
        RuntimeWarning, match="multiply a value of 'b'"
    ) as caught:
        model.param_cb("b", method="lr", alpha_ci=0.1)
    # (and each names the line that asked)
    assert {each.filename for each in caught} == {__file__}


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

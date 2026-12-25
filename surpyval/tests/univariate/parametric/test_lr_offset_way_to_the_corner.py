"""Likelihood-ratio bounds of an offset model whose region ends before the
corner where the likelihood is unbounded (#2043).

With the offset next to the first failure a Weibull, Gamma or LogLogistic
shape below 1 makes the likelihood infinite. A level whose region gets there
allows every shape and scale. Whether it does was read from the offset's
profile, and too low in two ways, both in silence: at the last double before
the first failure, where the profile still rises, and at a first low hump of
it, next to the time the lives entered. ``alpha`` and ``beta`` then had the
bounds 0 and infinity, and a function none.

The ends are held here to a likelihood of the test's own.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp


def _weibull(n, start, size, shape):
    """The ``n`` middle quantiles of a Weibull, to one decimal."""
    u = (np.arange(n) + 0.5) / n
    return np.round(start + size * (-np.log1p(-u)) ** (1 / shape), 1)


def _plain():
    return dict(x=_weibull(150, 900, 60, 1.2))


def _entered_late():
    x = _weibull(120, 100, 60, 1.4)
    return dict(x=x[x > 119.0], tl=119.0)


def _fit(data, family="Weibull"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, family).fit(offset=True, **data)
    assert model.maximum == "verified"
    return model


def _neg_ll(data, offset, alpha, beta):
    x, tl = data["x"], data.get("tl", -np.inf)
    if not offset < x.min():
        return np.inf
    z = (x - offset) / alpha
    entry = (max(tl - offset, 0.0) / alpha) ** beta
    if entry > 1e10:
        return np.inf  # (its digits are lost in the difference)
    log_f = np.log(beta / alpha) + (beta - 1) * np.log(z) - z**beta
    return -(log_f + entry).sum()


def _profile(data, model, name, value):
    """The least deviance with ``name`` held at ``value``: over the gap to the
    first failure and the other parameter, from many starts."""
    first, held = data["x"].min(), {"alpha": 0, "beta": 1}[name]

    def nll(u):
        core = np.exp([u[1], u[1]])
        core[held] = value
        with np.errstate(all="ignore"):
            out = _neg_ll(data, first - np.exp(u[0]), *core)
        return out if np.isfinite(out) else 1e10

    other = np.log(model.params[1 - held])
    found = [
        minimize(
            nll,
            [gap, other + by],
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000},
        ).fun
        for gap in (-12.0, -6.0, -2.0, 0.0, 2.0, 4.0, 6.0)
        for by in (-0.4, 0.0, 0.4, 1.2)
    ]
    return 2 * (min(found) - model.neg_ll())


def test_the_height_of_the_way_is_that_through_an_exponential():
    # A shape of 1 with the offset on the first failure: the rate is one over
    # the mean time since. The last double before it reads 5.217
    for family in ("Weibull", "Gamma"):
        data = _plain()
        model = _fit(data, family)
        since = data["x"] - data["x"].min()
        exponential = since.size * (np.log(since.mean()) + 1)
        height, at = model._lr_extended()._lr_offset_pass()
        assert height == pytest.approx(
            2 * (exponential - model.neg_ll()), abs=1e-5
        )
        assert at == pytest.approx(data["x"].min(), abs=1e-9)


@pytest.mark.parametrize("name", ["alpha", "beta"])
@pytest.mark.parametrize(
    "sample, alpha_ci", [(_plain, 0.02), (_entered_late, 0.1)]
)
def test_the_region_that_ends_before_the_corner_has_its_ends(
    sample, alpha_ci, name
):
    data = sample()
    model = _fit(data)
    crit = chi2.ppf(1 - alpha_ci, 1)
    ends = model.param_cb(name, alpha_ci=alpha_ci, method="lr")
    estimate = model.params[["alpha", "beta"].index(name)]
    assert 0 < ends[0] < estimate < ends[1]
    for end, out in zip(ends, (-1, 1)):
        if not np.isfinite(end):
            # (open: the values far out are allowed as well)
            assert _profile(data, model, name, 1e3 * estimate) < crit
            continue
        # Within 0.1%, on both sides
        assert _profile(data, model, name, end * (1 - 1e-3 * out)) < crit
        assert _profile(data, model, name, end * (1 + 1e-3 * out)) > crit
        assert _profile(data, model, name, end * (1 + 0.1 * out)) > crit


def test_one_side_at_99_per_cent_and_a_function():
    data = _plain()
    model = _fit(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # As reported: 0, with no warning
        low = model.param_cb(
            "alpha", alpha_ci=0.01, bound="lower", method="lr"
        )
        both = model.param_cb("alpha", alpha_ci=0.02, method="lr")
    assert low == pytest.approx(both[0], rel=1e-9)
    assert 0 < low < model.params[0]
    # A function's bound was nan, for a region that was said to get there
    median = np.ravel(model.quantile_cb(0.5, alpha_ci=0.02, method="lr"))
    assert median[0] < model.qf(0.5) < median[1]
    assert np.isfinite(median).all()


def test_a_level_past_the_way_still_reaches_the_corner():
    model = _fit(_entered_late())
    searches = model._lr_extended()
    height = searches._lr_offset_pass()[0]
    assert height == pytest.approx(3.134, abs=2e-3)
    assert searches._lr_corner(1.01 * height)
    assert not searches._lr_corner(0.99 * height)
    found = model.param_cb("alpha", alpha_ci=0.05, method="lr")
    assert found.tolist() == [0.0, np.inf]


def test_a_level_below_the_first_hump_stops_there():
    # The estimate's own piece of the region: what is past the hump is not
    # joined to it (a hump of 0.312 near an offset of 118.89)
    searches = _fit(_entered_late())._lr_extended()
    with searches._at_level(0.2):
        assert searches._lr_offset_cap == pytest.approx(118.89, abs=0.05)
    with searches._at_level(1.0):
        assert searches._lr_offset_cap == pytest.approx(119.5, abs=1e-6)

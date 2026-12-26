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
from scipy.stats import chi2, gamma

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
    assert model.maximum == "local maximum"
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


#: Lives past 0.17 whose fit has a shape below 1 already: from there it is
#: downhill to the corner, but for a rise of 0.70
PAST_THE_CORNER = [
    *[0.182, 0.1933, 0.1937, 0.2032, 0.2153, 0.231, 0.2327, 0.2338, 0.2405],
    *[0.253, 0.2548, 0.2559, 0.271, 0.2829, 0.2942, 0.2959, 0.3041, 0.3266],
    *[0.3415, 0.352, 0.3851, 0.3859, 0.389, 0.3951, 0.4483, 0.4576, 0.482],
    *[0.4981, 0.4991, 0.518, 0.5242, 0.5272, 0.5398, 0.5554, 0.5578, 0.5672],
    *[0.5749, 0.593, 0.606, 0.6216, 0.6237, 0.6308, 0.6359, 0.6467, 0.7236],
    *[0.7593, 0.8596, 0.8704, 0.8754, 0.9085, 0.9198, 0.9708, 1.0328, 1.0367],
    *[1.0551, 1.0817, 1.0836, 1.1106, 1.1223, 1.1253, 1.1516, 1.1582, 1.204],
    *[1.2269, 1.2421, 1.3339, 1.3412, 1.3712, 1.422, 1.548, 1.6292, 1.7049],
    *[1.7141, 1.812, 1.836, 1.8379, 2.0796, 2.2174, 2.2355, 2.2395, 2.3406],
    *[2.3733, 2.3843, 2.4687, 2.571, 2.6885, 2.699, 3.0885, 3.2628],
]


def _gamma_deviance(model, offset):
    """The least deviance of a Gamma of the lives past 0.17 at ``offset``."""
    x = np.array(PAST_THE_CORNER) - offset
    entry = max(0.17 - offset, 0.0)

    def nll(u):
        shape, rate = np.exp(u)
        log_f = gamma.logpdf(x, shape, scale=1 / rate)
        return -(log_f - gamma.logsf(entry, shape, scale=1 / rate)).sum()

    found = [
        minimize(nll, np.log([shape, 1.0]), method="Nelder-Mead").fun
        for shape in (0.5, 1.0, 1.5)
    ]
    return 2 * (min(found) - model.neg_ll())


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_a_fit_that_is_downhill_to_the_corner(alpha_ci):
    # Every search near the first failure is refused, as better than the fit,
    # and that was read as a wall no level gets over
    model = _fit(dict(x=PAST_THE_CORNER, tl=0.17), "Gamma")
    way = [_gamma_deviance(model, g) for g in np.linspace(0.14, 0.18, 9)]
    crit = chi2.ppf(1 - alpha_ci, 1)
    assert max(way) < 0.71 < crit and way[-1] < 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # (it was 0.17329 at 99%, and 0.17323 at 80% in 0.34)
        ends = model.param_cb("gamma", alpha_ci=alpha_ci, method="lr")
    assert ends[1] == 0.182
    # Its upper bound was 0.5817 at 80%, in silence, and there is none
    with pytest.warns(RuntimeWarning, match="the likelihood is unbounded"):
        found = model.cb([0.9], on="sf", alpha_ci=alpha_ci, method="lr")
    assert np.isnan(found).all()


def test_a_shape_below_1_with_no_rise_on_the_way():
    # Every offset past the fit's is a better one, so every level's region
    # goes there
    x = _weibull(100, 100, 60, 0.9)
    data = dict(x=x[x > 105.0], tl=105.0)
    model = _fit(data)
    alpha, beta = model.params
    way = [_neg_ll(data, g, alpha, beta) for g in (104.9, 105.1, 105.19)]
    assert beta < 1 and max(way) < model.neg_ll() + 0.01
    searches = model._lr_extended()
    assert searches._lr_offset_pass()[0] == 0.0
    assert all(searches._lr_corner(chi2.ppf(q, 1)) for q in (0.8, 0.99))

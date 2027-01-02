"""The likelihood-ratio bounds on the shape of ``PromotionTime(Weibull)``
with late entry, beside the profile worked out directly.

The likelihood is level where theta and alpha grow together, and the search
over the two runs far out along it. The walk to a bound stopped there, and
the bound was given as infinite, or 0, for one that is finite."""

import sys
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio import precision
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.univariate.parametric.fitters.promotion_time_profile import (
    shape_profile,
)

needs_mpmath = pytest.mark.skipif(
    not precision.available(),
    reason="mpmath is not installed (pip install surpyval[precision])",
)

SAMPLES = {
    "five": (
        [0.84, 6.01, 5.31, 1.66, 7.04],
        [0.1, 0.0, 1.5, 1.3, 1.1],
    ),
    "eight": (
        [5.06, 0.73, 6.33, 2.52, 3.17, 0.35, 8.8, 4.1],
        [2.2, 0.1, 0.0, 1.9, 0.4, 0.0, 3.6, 0.0],
    ),
    # The fit is all but a Weibull (theta and alpha without end), and near
    # the upper end a member with a theta near 1 is likelier: the walk kept
    # to the first and gave 1.616 or 1.704, by the processor
    "seven": (
        [3.16, 0.23, 3.14, 6.88, 4.92, 2.59, 14.91],
        [2.11, 0.0, 2.09, 0.0, 0.0, 0.0, 0.0],
    ),
    # No late entry: the walk stopped far out, and the lower end was 0
    "six": ([2.2, 3.0, 4.7, 6.0, 8.0, 21.6], [0.0] * 6),
}


def _by_the_walk_alone(monkeypatch):
    """The ends as the walk finds them, not checked against the profile
    worked out by itself."""
    kind = type(sp.PromotionTime(sp.Weibull))
    monkeypatch.setattr(kind, "_lr_profile_by_itself", lambda *_: None)


def _least(beta, x, tl):
    """The least negative log-likelihood at a shape ``beta``: with ``z =
    alpha ** -beta`` and ``L = theta z``, the hazard is ``L beta x ** (beta -
    1) exp(-z x ** beta)``, and the best ``L`` is the failures over what
    their hazards sum to per unit of it, which leaves ``z`` to search."""
    n, a, b = x.size, tl**beta, x**beta

    def at(log_z):
        z = np.exp(log_z)
        total = np.sum(np.exp(-z * a) * -np.expm1(-z * (b - a)) / z)
        rest = np.log(beta) + (beta - 1) * np.log(x) - z * b
        return float(-(n * np.log(n / total) - n + np.sum(rest)))

    # (from as good as the plain Weibull, z = 0, on)
    grid = -beta * np.mean(np.log(x)) + np.linspace(-20, 4, 97)
    values = [at(v) for v in grid]
    k = int(np.argmin(values))
    around = (grid[max(k - 1, 0)], grid[min(k + 1, 96)])
    found = minimize_scalar(
        at, bounds=around, method="bounded", options={"xatol": 1e-10}
    )
    return min(found.fun, values[k])


def _bounds(x, tl, level):
    """The ends of the likelihood-ratio interval on ``beta``."""

    def profile(log_beta):
        return _least(np.exp(log_beta), x, tl)

    grid = np.linspace(np.log(0.05), np.log(30), 130)
    values = np.array([profile(v) for v in grid])
    k = int(np.argmin(values))
    top = minimize_scalar(
        profile,
        bounds=(grid[k - 1], grid[k + 1]),
        method="bounded",
        options={"xatol": 1e-8},
    ).fun
    most = top + chi2.ppf(level, 1) / 2
    ends = []
    for step in (-1, 1):
        j = k
        while values[j] <= most:
            j += step
        end = brentq(lambda v: profile(v) - most, grid[j - step], grid[j])
        ends.append(np.exp(end))
    return ends


@needs_mpmath
@pytest.mark.parametrize("name", SAMPLES)
def test_both_ends_are_those_of_the_profile(name):
    x, tl = (np.array(v) for v in SAMPLES[name])
    model = sp.PromotionTime(sp.Weibull).fit(x, tl=tl)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("beta", alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(got, _bounds(x, tl, 0.9), rtol=1e-3)


@pytest.mark.parametrize("name", SAMPLES)
@pytest.mark.parametrize("running", [False, True])
def test_the_profile_worked_out_by_itself(name, running):
    """At its own parameters the likelihood is the package's, and no scale
    and theta near them, or far out, are more likely."""
    x, tl = (np.array(v) for v in SAMPLES[name])
    law = sp.PromotionTime(sp.Weibull)
    n = np.arange(x.size) % 3 + 1
    c = (np.arange(x.size) == x.argmax()).astype(int) * running
    data = sp.SurpyvalData(x, c=c, n=n, tl=tl)
    at = shape_profile(law, data)

    def neg_ll(*params):
        return float(law._neg_ll_func(data, *params, 0.0, 0.0, 1.0))

    for shape in (0.3, 0.8, 1.6, 4.0):
        least, params = at(shape)
        assert params[1] == shape
        if np.isfinite(params[0]):
            assert neg_ll(*params) == pytest.approx(least, abs=1e-8)
            alpha, _, theta = params
            for up in (0.9, 0.999, 1.001, 1.1):
                assert neg_ll(alpha * up, shape, theta) > least
                assert neg_ll(alpha, shape, theta * up) > least
        # (the hazard that it tends to, with theta alpha ** -shape held)
        failed = c == 0
        rate = n[failed].sum() / np.sum(n * (x**shape - tl**shape))
        for alpha in (10.0 * x.max() * 10 ** (1 / shape), 1e4 ** (1 / shape)):
            assert neg_ll(alpha, shape, rate * alpha**shape) >= least - 1e-8


def test_the_profile_by_itself_of_units_that_all_enter_late():
    """Watched for a short time at a great age, the hazard there is e^(-Q y)
    with a y near 1 for all, which is 0 in a double at the best Q. (The
    references are worked out at 60 digits.)"""
    x = 1000 + np.array([0.12, 0.3, 0.41, 0.77, 1.3, 2.2, 4.9, 9.0])
    tl = np.full(x.size, 1000.0)
    law = sp.PromotionTime(sp.Weibull)
    at = shape_profile(law, sp.SurpyvalData(x, tl=tl))
    known = {
        1e-3: 14.688952633,
        1.0: 14.690323443,
        30.0: 14.741431430,
        250.0: 16.039466506,
    }
    for shape, least in known.items():
        assert at(shape)[0] == pytest.approx(least, abs=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = law.fit(x, tl=tl)
        end = model.param_cb("beta", alpha_ci=0.1, bound="upper", method="lr")
        deviance = 2.0 * (at(end[0])[0] - model.neg_ll())
    assert deviance == pytest.approx(chi2.ppf(0.8, 1), rel=1e-3)


def test_the_profile_by_itself_of_ages_far_apart():
    """To the power of the shape these are up to 127 orders of magnitude
    apart. (The reference is worked out at 700 digits.)"""
    x = np.array([6.1e-4, 8.7e-4, 2.5e-3, 0.9979, 0.9982, 0.9991, 1.0])
    tl = np.array([0.0, 0.0, 0.0, 0.9976, 0.9976, 0.9976, 0.9976])
    data = sp.SurpyvalData(x, c=[0, 1, 0, 0, 0, 0, 0], tl=tl)
    at = shape_profile(sp.PromotionTime(sp.Weibull), data)
    assert at(39.0)[0] == pytest.approx(46.659663249, abs=1e-8)


def test_no_profile_by_itself_for_other_rows_and_laws():
    law, x = sp.PromotionTime(sp.Weibull), [1.0, 2.0, 3.0, 4.0]
    assert shape_profile(law, sp.SurpyvalData(x)) is not None
    assert shape_profile(law, sp.SurpyvalData(x, c=[0, 0, 0, -1])) is None
    assert shape_profile(law, sp.SurpyvalData(x, tr=[9.0] * 4)) is None
    gamma = sp.PromotionTime(sp.Gamma)
    assert shape_profile(gamma, sp.SurpyvalData(x)) is None


@needs_mpmath
@pytest.mark.parametrize(
    "name, params",
    [
        ("Weibull", [10.0, 2.0]),
        ("Gamma", [2.0, 0.3]),
    ],
)
def test_the_functions_at_50_digits_are_its_own(name, params):
    law = sp.PromotionTime(getattr(sp, name))
    params = [*params, 0.7]
    for x in (0.5, 3.0, 40.0):
        for function in ("log_df", "log_sf", "log_ff"):
            exact = getattr(law, "_mp_" + function)(x, *params)
            plain = getattr(law, function)(np.array([x]), *params)[0]
            assert float(exact) == pytest.approx(plain, rel=1e-12)


@needs_mpmath
@pytest.mark.parametrize("offset", [False, True])
def test_they_are_used_with_late_entry_only(offset):
    x = np.array([2.1, 3.4, 4.0, 5.2, 6.6, 7.1, 9.8, 30.0, 30.0, 30.0])
    c = (x == 30).astype(int)
    law = sp.PromotionTime(sp.Weibull)
    for tl, late in ((x / 3, True), (0.0, False), (None, False)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = law.fit(x, c=c, tl=tl, offset=offset)
        searches = model._lr_searches()
        searches = searches._lr_extended() or searches
        assert (searches._lr_problem().mp_neg_ll() is not None) == late


def test_without_mpmath_it_is_fitted_and_the_open_end_said(monkeypatch):
    monkeypatch.setitem(sys.modules, "mpmath", None)
    _by_the_walk_alone(monkeypatch)
    x, tl = SAMPLES["five"]
    model = sp.PromotionTime(sp.Weibull).fit(x, tl=tl)
    with pytest.warns(RuntimeWarning, match="Install mpmath"):
        got = model.param_cb("beta", alpha_ci=0.05, bound="upper", method="lr")
    assert got[0] == np.inf


@needs_mpmath
def test_a_side_in_no_more_looks_than_it_may(monkeypatch):
    """The upper end of alpha is infinite either way. The walk with the
    likelihood at 50 digits takes some 41,000 looks far from the estimate on
    the way there. Past the most it may take, the end and what is said of it
    are those of the walk without."""
    x = [14.03, 6.33, 10.25, 5.13, 5.4]
    tl = [1.17, 0.0, 0.0, 0.0, 0.0]
    law = sp.PromotionTime(sp.Weibull)
    _by_the_walk_alone(monkeypatch)
    far = [0]
    look = LikelihoodRatioSearches._lr_raw_neg_ll

    def counted(self, theta):
        far[0] += precision.is_far(theta, self.params)
        return look(self, theta)

    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_raw_neg_ll", counted)

    def ask(name, bound):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model = law.fit(x, tl=tl)
            said.clear()
            far[0] = 0
            end = model.param_cb(
                name, alpha_ci=0.05, bound=bound, method="lr"
            )[0]
        return end, [str(w.message) for w in said], far[0]

    kind = type(law)
    most = kind._LR_FAR_LOOKS[0]
    end, said, looks = ask("alpha", "upper")
    lower = ask("beta", "lower")[0]
    assert lower > 0
    with monkeypatch.context() as patch:
        patch.setattr(kind, "_lr_at_50_digits", lambda self, data: False)
        without, said_without, looks_without = ask("alpha", "upper")
        lower_without, said_of_lower, _ = ask("beta", "lower")
    assert end == without == np.inf
    assert said == said_without != []
    assert looks_without < looks <= most + 1 + looks_without
    # An end that the walk finds is found as without in too few looks at the
    # 50 digits
    assert lower_without == 0
    monkeypatch.setattr(kind, "_LR_FAR_LOOKS", (10**9, 10))
    assert ask("beta", "lower")[:2] == (0, said_of_lower)


@needs_mpmath
def test_an_end_does_not_depend_on_the_level_asked_first(monkeypatch):
    """The points a walk solved at one level are kept for the others. Taken
    from there they were not counted, and with few looks an end was 0 when
    asked alone and 0.8042 after another level."""
    x = [7.68, 16.72, 5.55, 6.07, 10.11, 2.12, 6.99, 2.04]
    tl = [0.0, 0.0, 2.64, 1.23, 0.3, 0.0, 0.0, 0.54]
    law = sp.PromotionTime(sp.Weibull)
    _by_the_walk_alone(monkeypatch)
    monkeypatch.setattr(type(law), "_LR_FAR_LOOKS", (1_500, 1_500))

    def ask(levels):
        found = {}
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model = law.fit(x, tl=tl)
            for level in levels:
                said.clear()
                end = model.param_cb(
                    "beta", alpha_ci=level, bound="lower", method="lr"
                )[0]
                found[level] = end, [str(w.message) for w in said]
        return found

    alone = {**ask([0.025]), **ask([0.005])}
    assert ask([0.025, 0.005]) == alone
    assert ask([0.005, 0.025]) == alone


def test_a_survival_goes_on_to_the_members_with_a_ceiling():
    """The fit of ``seven`` is all but a Weibull, and the members that reach
    the upper end of the survival at 1 have a theta of about 7. The search
    for it was held to the shapes up to 1.616, where a walk from the fit had
    ended, and gave 0.9535 (#2507). No member whose survival is the end is
    likelier than the level allows, and one is as likely."""
    x, tl = (np.array(v) for v in SAMPLES["seven"])
    model = sp.PromotionTime(sp.Weibull).fit(x, tl=tl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lower, upper = model.cb(1.0, on="sf", alpha_ci=0.1, method="lr")

    def least(sf):
        """The least deviance of the members with a survival of ``sf`` at 1:
        their theta is that over the share that fails by then."""

        def deviance(u):
            z, beta = np.exp(u)
            theta = np.log(sf) / np.expm1(-z)
            since = -np.expm1(-z * (x**beta - tl**beta))
            H = theta * np.exp(-z * tl**beta) * since
            log_h = np.log(theta * z * beta) + (beta - 1) * np.log(x)
            return 2 * (np.sum(H + z * x**beta - log_h) - model.neg_ll())

        with np.errstate(all="ignore"):
            return min(
                minimize(deviance, [log_z, log_beta], method="Nelder-Mead").fun
                for log_z in (-15.0, -6.0, -4.0, -2.0)
                for log_beta in (-0.2, 0.5)
            )

    crit = chi2.ppf(0.9, 1)
    assert least(upper) == pytest.approx(crit, abs=1e-3)
    assert least(lower) == pytest.approx(crit, abs=1e-3)
    assert least(upper + 2e-3) > crit
    assert upper == pytest.approx(0.9541, abs=2e-4)


@pytest.mark.parametrize("seed", [1, 2])
def test_a_survivals_bounds_do_not_turn_on_the_last_digits(seed):
    """Where the fit's theta has run off the likelihood is level about it, and
    the bounds of ages a few roundings away were nan (the search at the
    estimate, whose answer is known, ended at its limit of steps) or short,
    0.9521 (the probes of the edges found the extreme next to a Weibull, and
    the walks' own points, at a theta of 2.5, were not searched from)."""
    x, tl = (np.array(v, dtype=float) for v in SAMPLES["seven"])
    rng = np.random.default_rng(seed)
    size = 10.0 ** rng.integers(-16, -11)
    x = x * (1 + size * rng.normal(size=x.size))
    tl = tl * (1 + size * rng.normal(size=x.size))
    model = quietly(sp.PromotionTime(sp.Weibull).fit, x, tl=tl)
    got = no_warnings(model.cb, 1.0, on="sf", alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(got, [0.50629257, 0.95411080], rtol=1e-7)

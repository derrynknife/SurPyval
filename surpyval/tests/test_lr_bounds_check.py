"""The logic of ``scripts/lr_bounds_check.py``, the weekly check of the
likelihood-ratio bounds on random data: its reference against closed
forms, and that a wrong bound is found and counted where it belongs."""

import dataclasses
import datetime
import importlib.util
import itertools
import math
import multiprocessing
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import exp1
from scipy.stats import chi2, gumbel_r

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lr_bounds_check.py"
C95 = float(chi2.ppf(0.95, 1))

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the script ships with the repository only"
)


@pytest.fixture(scope="module")
def lr():
    spec = importlib.util.spec_from_file_location("lr_bounds_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # (registered first: its dataclasses look their module up by name)
    sys.modules["lr_bounds_check"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("lr_bounds_check", None)


@pytest.fixture
def one_level(lr, monkeypatch):
    """95%, two-sided, alone."""
    monkeypatch.setattr(lr, "ALPHAS", (0.05,))
    monkeypatch.setattr(lr, "SIDES", ("two-sided",))


def index_of(lr, model, kind):
    return lr.COMBINATIONS.index((model, kind))


def test_the_reference_is_a_lognormals_closed_form(lr):
    # Complete data: n log(1 + (xbar - mu)^2 / s^2) = c, and
    # n (log(sigma^2 / s^2) + s^2 / sigma^2 - 1) = c.
    case = lr.draw_case(5, index_of(lr, "LogNormal", "complete"))
    y = np.log(case.lo)
    n, mu, s = len(y), y.mean(), y.std()
    reference = lr.Reference(lr.Likelihood(case), {"mu": mu, "sigma": s})
    half = s * math.sqrt(math.expm1(C95 / n))

    def deviance(sigma):
        return n * (2 * math.log(sigma / s) + (s / sigma) ** 2 - 1) - C95

    for side in (-1, 1):
        end = reference.end(("param", "mu"), C95, side)
        assert end.value == pytest.approx(mu + side * half, rel=1e-7)
        end = reference.end(("param", "sigma"), C95, side)
        known = brentq(deviance, *sorted((s, s * 10.0**side)), xtol=1e-14)
        assert end.value == pytest.approx(known, rel=1e-7)


@pytest.mark.parametrize("model", ["Weibull", "Weibull offset", "WeibullPH"])
def test_lamberts_w_and_bisection_give_the_same_slices(lr, model):
    case = lr.draw_case(3, index_of(lr, model, "truncated"))
    like = lr.Likelihood(case)
    assert like.closed
    rng = np.random.default_rng(1)
    g = rng.normal(0.0, 0.3, (20, len(like.names) - 1))
    closed, searched = like.slices(g), lr.SearchedSlices(like, g)
    np.testing.assert_allclose(closed.top, searched.top, rtol=1e-9)
    level = float(np.median(closed.top)) - 1.0
    for a, b in zip(closed.ends(level), searched.ends(level), strict=True):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7)


def test_an_offset_that_runs_off_leaves_the_region_open(lr):
    # The 95% region of these 33 units runs along a ridge to an offset of
    # minus infinity, as the scale and the shape grow with it.
    case = lr.draw_case(1, index_of(lr, "Weibull offset", "complete"))
    model = lr.fit(case)
    reference = lr.Reference(lr.Likelihood(case), lr.estimates(case, model))
    for target, side in ((("param", "beta"), 1), (("param", "gamma"), -1)):
        end = reference.end(target, C95, side)
        assert end.open
        at = model.beta if target[1] == "beta" else model.gamma
        assert lr.is_right(side * math.inf, end, at, side)
        assert not lr.is_right(at + side, end, at, side)
    assert not reference.end(("param", "beta"), C95, -1).open


def test_the_end_of_a_narrow_tip(lr):
    # The region of these 25 units narrows to a point at the offset's lower
    # end: the profile there, by another minimiser, is the critical value.
    case = lr.draw_case(202653, index_of(lr, "Weibull offset", "truncated"))
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, lr.fit(case)))
    c = float(chi2.ppf(0.9, 1))
    for name, side in (("gamma", -1), ("beta", 1)):
        end = reference.end(("param", name), c, side)
        free, other = like.held(
            ("param", name), like.scaled(("param", name), end.q)[0]
        )

        def deviance(u, free=free, other=other, end=end):
            q = end.q + 0.1 * np.array([u[0], u[0], u[1]])
            q[1 - free] = other(q[free])
            return 2 * (reference.best - like(q)[0])

        best = minimize(deviance, [0, 0], method="Nelder-Mead", tol=1e-9)
        assert best.fun == pytest.approx(c, abs=1e-5)


def test_a_truncated_lognormal_that_tends_to_a_power_law(lr):
    # Along mu = -k sigma^2 the density past the entry times tends to a
    # power law's, whose deviance on these 29 units is within 95%: no end.
    case = lr.draw_case(202652, index_of(lr, "LogNormal", "truncated"))
    model = lr.fit(case)
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, model))
    failed = case.c == 0
    k = failed.sum() / np.log(case.lo / case.tl).sum()
    power = (np.log(k) - np.log(case.lo[failed])).sum()
    power -= k * np.log(case.lo / case.tl).sum()
    assert 2 * (reference.best - power) < C95
    for name, side in (("sigma", 1), ("mu", -1)):
        assert reference.end(("param", name), C95, side).open
    assert not reference.end(("param", "sigma"), C95, -1).open


def test_an_expoweibull_whose_power_runs_off_leaves_the_region_open(lr):
    # The 95% region of these 46 units runs along a ridge to an infinite
    # mu, sf's upper end growing ever slower: 0.43681 where the scan stops
    # and 0.43802 at mu = exp(110), where the deviance is 3.84146. A climb
    # stopped just before the limit, and called 0.43802 wrong.
    case = lr.draw_case(202652, 83)
    assert (case.model, case.kind) == ("ExpoWeibull", "one time")
    reference = lr.Reference(
        lr.Likelihood(case), lr.estimates(case, lr.fit(case))
    )
    end = reference.end(("sf", case.time), C95, 1)
    # (0.4368086: the best of 2,401 slices along the scan's limit)
    assert end.open and 0.4368086 < end.value < 0.4380
    far = np.array([106.63183556, -3.59580282])
    like = reference.like
    _, high = like.slices(far[None]).ends(reference.best - C95 / 2)
    beyond = like.natural(
        ("sf", case.time),
        like.scaled(("sf", case.time), np.append(far, high))[0],
    )
    assert beyond == pytest.approx(0.43802257, abs=1e-7)
    assert lr.is_right(beyond, end, 0.36, 1)


def test_the_end_of_an_expoweibulls_curved_ridge(lr):
    # The 99% lower end on alpha is far along a ridge at an angle to the
    # scan's grid, where a climb stalled 0.1% short of it. The profile
    # there, by another minimiser, is the critical value.
    case = lr.draw_case(202652, 85)
    assert (case.model, case.kind) == ("ExpoWeibull", "interval")
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, lr.fit(case)))
    c = float(chi2.ppf(0.99, 1))
    end = reference.end(("param", "alpha"), c, -1)
    assert not end.open

    def deviance(g):
        q = np.append(g, math.log(end.value))
        return 2 * (reference.best - like(q)[0])

    best = minimize(deviance, end.q[:2], method="BFGS")
    assert best.fun == pytest.approx(c, abs=1e-4)


def test_a_fit_that_runs_off_is_judged_from_the_familys_limit(lr):
    # The likelihood of these 29 lives rises, ever slower, to the Frechet's
    # as mu runs off: 0.0984 above the fit. Measured from the fit or the
    # best member the scan reached, a right bound was called 1% short.
    case = lr.draw_case(202653, 127)
    assert (case.model, case.kind) == ("ExpoWeibull", "random")
    model = lr.fit(case)
    like = lr.Likelihood(case)
    y, c = np.log(case.lo), case.c

    def loss(p):
        k = np.exp(p[1])
        gumbel = gumbel_r(p[0], 1 / k)
        exact, censored = y[c == 0], y[c == 1]
        out = gumbel.logpdf(exact) - exact
        return -out.sum() - gumbel.logsf(censored).sum()

    best = minimize(loss, [y.mean(), 0.0], method="BFGS")
    limit = like.greatest_limit()
    assert limit == pytest.approx(-best.fun, abs=1e-6)
    assert limit > -model.neg_ll() + 0.09
    reference = lr.Reference(like, lr.estimates(case, model))
    assert reference.best == limit
    # the end that is 1.6424 (80%) below the limit, held there on the limit
    level, target = float(chi2.ppf(0.8, 1)), ("quantile", 0.0771)
    low = -np.log(-np.log(0.0771))
    held = minimize(
        lambda k: loss([np.log(1.2617043) - low * np.exp(-k[0]), k[0]]),
        best.x[1:],
        method="BFGS",
    )
    assert 2 * (held.fun - best.fun) == pytest.approx(level, abs=1e-4)
    end = reference.end(target, level, -1)
    assert lr.is_right(1.2617043, end, 1.5, -1)


def test_a_second_piece_counts_where_its_values_overlap(lr):
    # The region of these 15 complete lives (#2091) has a second piece, by
    # the power law x = b u^(1 / c) that the family tends to as beta grows.
    # Its values of the quantile overlap the first piece's, so the end is
    # the power law's own: b at the last life, and c from its likelihood.
    x = np.array([0.174, 1.213, 1.447, 1.477, 2.158, 3.753, 4.05, 4.095])
    x = np.append(x, [5.482, 7.322, 7.392, 9.968, 12.694, 13.84, 20.352])
    n, zero = len(x), np.zeros(len(x))
    case = lr.Case(
        "ExpoWeibull", "complete", x, x, zero, zero - np.inf, None, 5.0, 0.1
    )
    model = lr.fit(case)
    reference = lr.Reference(lr.Likelihood(case), lr.estimates(case, model))
    c, target = float(chi2.ppf(0.8, 1)), ("quantile", 0.1)
    assert reference._end(target, c, -1).value == pytest.approx(
        0.207955, rel=1e-4
    )
    (piece,) = reference._pieces()

    def drop(index, b):
        power = n * np.log(index / b) + (index - 1) * np.log(x / b).sum()
        return 2 * (reference.best - power)

    def lowest(b):
        # (the smaller index at the critical value: the lower quantile)
        best = n / -np.log(x / b).sum()
        index = brentq(lambda k: drop(k, b) - c, best / 5, best)
        return b * 0.1 ** (1 / index)

    end = reference.end(target, c, -1)
    assert end.open
    assert end.value == pytest.approx(lowest(x.max()), rel=2e-3)
    assert lowest(x.max()) == pytest.approx(0.130499, rel=1e-4)
    # A parameter's do not: beta runs off on the second piece alone.
    end = reference.end(("param", "beta"), c, 1)
    assert not end.open and end.value < math.exp(piece.hat[1]) / 100


def test_an_offset_models_ends_are_in_its_region(lr):
    # 18 truncated lives whose region reaches the limits of the scan, where
    # some points have no slice: gamma's end was taken at one, 17% too far.
    # The quantile's stopped 0.5% short in a narrow tip: at 23.366606 the
    # drop, by another minimiser, is the critical 0.70833.
    case = lr.draw_case(202652, 122)
    assert (case.model, case.kind) == ("Weibull offset", "truncated")
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, lr.fit(case)))
    c = float(chi2.ppf(0.6, 1))
    for target in (("param", "gamma"), ("quantile", case.p)):
        end = reference.end(target, c, -1)
        assert 2 * (reference.best - like(end.q)[0]) <= c + 1e-6
    assert lr.is_right(23.366606, end, 46.017, -1)


def test_a_truncated_gamma_whose_shape_may_be_0(lr):
    # The likelihood of these 20 lives is level from the fit's shape, 1e-5,
    # down to 0 (the density past each entry is then exp(-r x) / x over
    # E1(r tl)), so 0 is the end. A climb stopped at 5e-8, and called it so.
    case = lr.draw_case(202701, 121)
    assert (case.model, case.kind) == ("Gamma", "truncated")
    reference = lr.Reference(
        lr.Likelihood(case), lr.estimates(case, lr.fit(case))
    )
    x, c, tl = case.lo, case.c, case.tl

    def loss(log_rate):
        r = np.exp(log_rate)
        exact = (-np.log(x) - r * x)[c == 0].sum()
        return np.log(exp1(r * tl)).sum() - (
            exact + np.log(exp1(r * x))[c == 1].sum()
        )

    zero = minimize_scalar(loss, bounds=(-8, 0), method="bounded")
    assert zero.fun == pytest.approx(-reference.best, abs=1e-4)
    for target in (("param", "alpha"), ("sf", case.time)):
        end = reference.end(target, float(chi2.ppf(0.8, 1)), -1)
        assert end.open and lr.is_right(0.0, end, 1e-5, -1)


def test_a_truncated_regression_whose_shape_may_be_0(lr):
    # The 95% region of these 13 units runs down to a shape of 0, where the
    # AFT coefficient has no limit. On a grid over that one the ends on the
    # PH coefficient came out at 1.139 and -1.669, short of 1.219 and -1.677.
    x = [395.4, 461.6, 544.9, 124.9, 296.4, 575.4, 575.4, 349.7, 339.6]
    x = np.array([*x, 385.3, 575.4, 575.4, 575.4])
    c = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1])
    z = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1.0])
    tl = [153.9, 263.9, 185.6, 123.6, 201.2, 269.9, 116.0, 304.5, 168.3]
    tl = np.array([*tl, 145.6, 313.0, 288.6, 74.4])
    case = lr.Case("WeibullPH", "truncated", x, x, c, tl, z, 545.0, 0.1)
    failed = c == 0

    def loss(shape, coef):
        # (with the scale at its best, and a finite limit at a shape of 0)
        w = np.exp(coef * z + shape * np.log(tl))
        total = (w * np.expm1(shape * np.log(x / tl)) / shape).sum()
        out = np.log(failed.sum() / total) + (shape - 1) * np.log(x)
        return -(out + coef * z)[failed].sum()

    def best(coef):
        found = minimize_scalar(
            loss, bounds=(1e-9, 10), args=(coef,), method="bounded"
        )
        return found.fun

    model = lr.fit(case)
    least = minimize_scalar(best, bounds=(-3, 3), method="bounded")
    assert least.fun - loss(1e-9, least.x) > -C95 / 2  # (a shape of 0 is in)
    reference = lr.Reference(lr.Likelihood(case), lr.estimates(case, model))
    for side in (-1, 1):
        end = reference.end(("param", "coef_0"), C95, side)
        known = brentq(
            lambda v: 2 * (best(v) - least.fun) - C95,
            least.x,
            least.x + 9 * side,
        )
        assert end.value == pytest.approx(known, abs=1e-4)
        assert not end.open


def test_an_end_beyond_a_kink_of_an_offset_model(lr):
    # Where the offset passes the lower end of an interval the likelihood
    # has a kink, and the search stalled on it, at 88.2 for 83.05: a right
    # bound was called wrong, and one at 88.2 would have passed.
    case = lr.draw_case(910003, 28)
    assert (case.model, case.kind) == ("Weibull offset", "interval")
    like = lr.Likelihood(case)
    assert like.kinked
    reference = lr.Reference(like, lr.estimates(case, lr.fit(case)))
    c = float(chi2.ppf(0.98, 1))
    end = reference.end(("quantile", case.p), c, -1)
    assert lr.is_right(83.0527, end, 200.0, -1)
    assert not lr.is_right(88.2, end, 200.0, -1)
    # The point is in the region, by a likelihood written out here.
    gap, shape, place = end.q
    offset, far = like.m - math.exp(gap), math.exp(gap) + like.w
    beta = math.exp(shape) * far
    alpha = far * math.exp(place * like.w / far)

    def hazard(t):
        return (np.maximum(t - offset, 0.0) / alpha) ** beta

    quantile = offset + alpha * (-math.log1p(-case.p)) ** (1 / beta)
    assert quantile == pytest.approx(end.value, rel=1e-9)
    known = case.c == 2
    start, stop = hazard(case.lo), hazard(case.hi)
    inside = np.log(np.exp(-start[known]) - np.exp(-stop[known])).sum()
    inside -= start[~known].sum()
    assert 2 * (reference.best - inside) <= c + 1e-6


def test_every_piece_that_joins_counts_whatever_their_order(lr):
    class Piece:
        top = 0.0

        def __init__(self, low, high):
            self.ends = {-1: low, 1: high}

        def _end(self, target, c, side):
            return lr.End(self.ends[side], None)

    reference = object.__new__(lr.Reference)
    reference.best = 0.0
    reference._end = Piece(0.0, 1.0)._end
    others = [Piece(-3.0, 0.5), Piece(0.8, 2.0), Piece(1.9, 3.0)]
    apart = Piece(5.0, 6.0)
    for order in itertools.permutations([*others, apart]):
        reference._pieces = lambda order=order: list(order)
        assert reference.end(("sf", 1.0), C95, 1).value == 3.0
        assert reference.end(("sf", 1.0), C95, -1).value == -3.0


def planted(lr, target, k, share, warn=None):
    """SurPyval's bounds, with one end moved by ``share`` of itself."""

    def ask(case, model, asked, alpha, side):
        out = lr.surpyval_bound(case, model, asked, alpha, side).copy()
        if asked == target:
            out[k] *= 1 + share
            if warn:
                warnings.warn(warn, RuntimeWarning, stacklevel=1)
        return out

    return ask


@pytest.mark.parametrize(
    "model, kind",
    [("Weibull", "one time"), ("Gamma", "interval"), ("WeibullPH", "random")],
)
@pytest.mark.parametrize("share", [-0.002, 0.002], ids=["short", "past"])
def test_a_planted_wrong_bound_is_found(lr, one_level, model, kind, share):
    case = lr.draw_case(2, index_of(lr, model, kind))
    target = case.targets()[-1]
    result = lr.check(case, planted(lr, target, 1, share))
    assert not result.trouble and not result.skipped
    (finding,) = result.findings
    assert finding.verdict == "silent"
    assert (finding.target, finding.side) == (target, "upper")
    assert finding.off == pytest.approx(share, abs=1e-5)
    assert result.right == result.ends - 1
    assert lr.is_red([result])


def test_a_wrong_bound_that_warned_is_not_red(lr, one_level):
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))
    target = ("param", "beta")
    text = "The likelihood-ratio upper bound on 'beta' is not confirmed"
    for k, verdict in ((1, "warned"), (0, "silent")):
        ask = planted(lr, target, k, 0.01 * (-1) ** k, text)
        result = lr.check(case, ask)
        assert [f.verdict for f in result.findings] == [verdict]
        assert lr.is_red([result]) == (verdict == "silent")


def test_an_end_past_an_open_one_is_counted_apart(lr, one_level, monkeypatch):
    # The offset of these 33 units has no lower end at 95%.
    case = lr.draw_case(1, index_of(lr, "Weibull offset", "complete"))
    monkeypatch.setattr(lr.Case, "targets", lambda self: [("param", "gamma")])
    result = lr.check(case)
    assert (result.right, result.ends, result.unchecked) == (2, 2, 1)


def test_numpys_warning_is_no_word_on_the_bound(lr, one_level):
    # An overflow inside the search counted a wrong bound as warned of.
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))
    asked = planted(lr, ("param", "beta"), 1, -0.01)

    def ask(*call):
        np.exp(np.array([1e4]))
        return asked(*call)

    with pytest.warns(RuntimeWarning, match="overflow encountered"):
        np.exp(np.array([1e4]))
    result = lr.check(case, ask)
    assert [f.verdict for f in result.findings] == ["silent"]
    assert lr.is_red([result])


@pytest.mark.parametrize("kind", ["complete", "interval"])
def test_the_expoweibull_likelihood_is_surpyvals(lr, kind):
    from surpyval import ExpoWeibull

    case = lr.draw_case(11, index_of(lr, "ExpoWeibull", kind))
    like = lr.Likelihood(case)
    model = lr.fit(case)
    q = like.coordinates(lr.estimates(case, model))
    assert like(q)[0] == pytest.approx(-model.neg_ll(), rel=1e-12)
    x = np.array([0.5, 3.0, 30.0])
    for params in ((0.3, 0.7, 0.02), (5.0, 2.0, 40.0), (30.0, 9.0, 0.5)):
        at = dict(zip(like.names, params, strict=True))
        q = like.coordinates(at)
        exact = ExpoWeibull.from_params(params)
        np.testing.assert_allclose(
            like.hazard(q[None], x, 0.0)[0], exact.Hf(x), rtol=1e-9
        )
        for target, value in (
            (("sf", 3.0), exact.sf(3.0)),
            (("quantile", 0.03), exact.qf(0.03)),
            *((("param", name), at[name]) for name in like.names),
        ):
            got = like.natural(target, like.scaled(target, q)[0])
            assert got == pytest.approx(float(value), rel=1e-9)
        # (a power, on no scale through 0: 0.1% of it is what counts)
        assert not like.signed(("param", "mu"))


def test_an_expoweibulls_planted_wrong_bound_is_found(
    lr, one_level, monkeypatch
):
    case = lr.draw_case(6, index_of(lr, "ExpoWeibull", "complete"))
    monkeypatch.setattr(lr.Case, "targets", lambda self: [("param", "mu")])
    result = lr.check(case, planted(lr, ("param", "mu"), 0, -0.002))
    assert not result.trouble and not result.skipped
    (finding,) = result.findings
    assert (finding.verdict, finding.side) == ("silent", "lower")
    assert finding.off == pytest.approx(-0.002, abs=1e-5)
    assert result.right == 1


def test_nan_and_errors(lr, one_level):
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))

    def ask(case, model, target, alpha, side):
        if target[0] == "sf":
            raise ZeroDivisionError("planted")
        if target[0] == "quantile":
            warnings.warn(
                "The likelihood-ratio bound could not be found", stacklevel=1
            )
        return np.full(2, math.nan)

    result = lr.check(case, ask)
    verdicts = [f.verdict for f in result.findings]
    assert verdicts == ["silent"] * 4 + ["no number"] * 2
    assert len(result.trouble) == 1 and "planted" in result.trouble[0]


def test_the_refusal_of_an_unbounded_likelihood_is_no_number(
    lr, one_level, monkeypatch
):
    # The fit of these 16 truncated lives has a shape of 0.997: the
    # likelihood has no maximum, and SurPyval refuses every bound.
    x = [4.77, 9.68, 8.25, 7.27, 5.38, 8.04, 12.67, 5.62, 3.9, 4.64, 4.36]
    x = np.array([*x, 3.8437, 4.1, 5.82, 6.46, 4.38])
    tl = [3.738, 3.702, 3.729, 3.715, 3.755, 3.708, 3.730, 3.736, 3.723]
    tl = np.array([*tl, 3.746, 3.639, 3.675, 3.649, 3.756, 3.702, 3.667])
    case = lr.Case(
        "Weibull offset", "truncated", x, x, np.zeros(16), tl, None, 5.0, 0.1
    )
    shape = lr.estimates(case, lr.fit(case))["beta"]
    assert shape < 1
    monkeypatch.setattr(lr.Case, "targets", lambda self: [("param", "beta")])
    result = lr.check(case)
    assert [f.verdict for f in result.findings] == ["no number"] * 2
    assert "unbounded" in result.findings[0].said[0]
    assert not lr.is_red([result])
    assert result.ends == 2 and not result.trouble
    # Any other error is trouble, and so is that refusal where it is wrong:
    # with a shape above 1, or for another model.
    like = lr.Likelihood(case)
    text = "the likelihood of this offset fit is unbounded as the offset ..."

    def right(error, model="Weibull offset", beta=0.9):
        asked = dataclasses.replace(case, model=model)
        return lr.refused_as_unbounded(asked, {"beta": beta}, like, error)

    assert right(ValueError(text))
    assert not right(RuntimeError(text))
    assert not right(ValueError("this offset fit is not the maximum"))
    assert not right(ValueError(text), beta=1.1)
    assert not right(ValueError(text), model="Weibull")


def test_a_bound_with_an_end_missing_names_its_call(lr, one_level):
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))

    def ask(case, model, target, alpha, side):
        got = lr.surpyval_bound(case, model, target, alpha, side)
        return got[:1] if target == ("param", "beta") else got

    result = lr.check(case, ask)
    (trouble,) = result.trouble
    assert "param_cb('beta'" in trouble and "1 ends for 2" in trouble
    assert lr.is_red([result])


def test_a_data_set_that_gave_no_result_is_red(lr, monkeypatch, capsys):
    # Its process died, or it is in a call that nothing can stop: the pool
    # waits for it until the time limit.
    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def terminate(self):
            pass

        def imap_unordered(self, run, jobs):
            self.came = [job for job in jobs if job[1] != 1]
            return self

        def next(self, timeout):
            if not self.came:
                raise multiprocessing.TimeoutError
            return lr.Result(*self.came.pop(), "Gamma", "complete")

    monkeypatch.setattr(
        lr.multiprocessing, "get_context", lambda _: SimpleNamespace(Pool=Pool)
    )
    assert lr.main(["--seed", "7", "--sets", "1"]) == 0
    assert "No result" not in capsys.readouterr().out
    assert lr.main(["--seed", "7", "--sets", "3"]) == 1
    assert "No result for data sets 1**" in capsys.readouterr().out


def test_a_call_that_catches_everything_is_stopped(lr, one_level, monkeypatch):
    # As the searches do: an error inside them does not end them. (The
    # limit is far above the other calls' time, 0.2 s: a busy machine
    # took one of them past 1 s)
    monkeypatch.setattr(lr, "CALL_LIMIT", 10)
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))

    def ask(case, model, target, alpha, side):
        while target == late:
            try:
                sum(range(1000))
            except Exception:
                pass
        return lr.surpyval_bound(case, model, target, alpha, side)

    late = ("param", "beta")
    result = lr.check(case, ask)
    assert len(result.trouble) == 1
    assert "did not finish" in result.trouble[0]
    assert result.right == result.ends - 2 == 6
    assert lr.is_red([result])
    # After as many as GIVE_UP, the others are left, and it says so.
    monkeypatch.setattr(lr, "GIVE_UP", 1)
    result = lr.check(case, ask)
    assert (len(result.trouble), result.left) == (1, 2)
    assert result.right == result.ends - 2 == 2
    assert "2 more calls on 1 data sets were not made" in lr.summary(
        2, [result], 1
    )


def test_the_known_limits_are_no_wider_than_written(lr):
    def known(model, kind, got, end=100.0, going=False, name="alpha", side=1):
        case = lr.draw_case(1, index_of(lr, model, kind))
        word = "upper" if side > 0 else "lower"
        target = ("sf", 2.0) if name == "sf" else ("param", name)
        f = lr.Finding("silent", target, 0.05, word, word, got, end)
        like = lr.Likelihood(case)
        region = lr.End(end, None, going, like.signed(target))
        return lr.known_limit(case, f, side, region, 50.0)

    assert not known("Weibull offset", "random", 99.85)
    assert not known("Weibull", "random", 99.85)
    # With an offset, any short end of truncated data, but none past it.
    assert known("Weibull offset", "truncated", 60.0)
    assert not known("Weibull offset", "truncated", 100.15)
    # Without one, only a tiny or huge number where the region has no end,
    # for a value that is above 0.
    assert not known("Weibull", "truncated", 60.0)
    low = {"end": 1e-9, "going": True, "side": -1}
    assert known("Weibull", "truncated", 0.49, **low)
    assert not known("Weibull", "truncated", 0.51, **low)
    assert not known("Weibull", "truncated", 0.49, **{**low, "going": False})
    assert not known("Weibull", "random", 0.49, **low)
    assert not known("Gumbel", "truncated", 0.49, name="mu", **low)
    assert not known("Weibull", "truncated", 0.01, name="sf", **low)
    high = {"end": 1e9, "going": True}
    assert known("Weibull", "truncated", 5001.0, **high)
    assert not known("Weibull", "truncated", 4999.0, **high)


def test_a_seed_draws_the_same_data_and_the_printed_code_fits_it(lr):
    import surpyval

    assert lr.seed_of(datetime.date(2026, 12, 22)) == 202652
    assert lr.seed_of(datetime.date(2027, 1, 1)) == 202653
    for index in range(len(lr.COMBINATIONS)):
        case, again = lr.draw_case(9, index), lr.draw_case(9, index)
        np.testing.assert_array_equal(case.lo, again.lo)
        assert 10 <= len(case.c) <= 200
        assert (case.lo >= case.tl).all()
    for model, kind in (("WeibullPH", "truncated"), ("Weibull lfp", "random")):
        case = lr.draw_case(9, index_of(lr, model, kind))
        names = {"surpyval": surpyval}
        exec(lr.data_text(case), names)
        fitted = lr.estimates(case, lr.fit(case))
        assert lr.estimates(case, names["model"]) == fitted


def test_the_summary_counts_and_lists_every_wrong_bound(lr):
    result = lr.Result(7, 3, "Gamma", "complete", ends=48, right=46)
    for verdict in ("silent", "warned"):
        result.findings.append(
            lr.Finding(verdict, ("sf", 2.0), 0.01, "lower", "lower", 0.11, 0.1)
        )
    assert "past where the scan stopped" not in lr.summary(7, [result], 2)
    result.unchecked = 5
    text = lr.summary(7, [result], 2)
    assert "\n5 of the right ends are past where the scan stopped" in text
    assert "| **All** | 1 | 48 | 46 | 1 | 1 | 0 | 0 | 0 | 0 |" in text
    assert text.count("sf(2), 99% lower, lower end | 0.11 | 0.1 | +10%") == 2
    assert "Stopped at its time limit, 2 planned" in text

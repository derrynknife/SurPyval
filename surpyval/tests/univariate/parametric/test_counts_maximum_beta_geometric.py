"""The proof that a BetaGeometric fit is the maximum over every ``a`` and
``b`` (``_beta_geometric_maximum``), each of its steps against a reference of
its own, and the whole against a separate search."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import betaln

import surpyval as sp
from surpyval.univariate.parametric import _beta_geometric_maximum as bgm
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

KINDS = {
    "exact": [0],
    "right": [0, 0, 0, 1],
    "left and right": [0, 0, 0, 1, -1],
    "any": [0, 0, 1, -1, 2],
    "inspected": [1, -1],
    "intervals": [2, 2, 1],
}


def sample(rng, kinds, size, late=False):
    """``(entry, passed, by, n)`` for the rows of a sample, and the same as
    data."""
    q = rng.beta(*np.exp(rng.uniform(-0.7, 2.0, 2)), size)
    k = np.minimum(rng.geometric(q), 30)
    t = rng.integers(0, 4, size) if late else np.zeros(size, int)
    k = k + t
    c = rng.choice(kinds, size)
    wide = np.where(c == 2, rng.integers(1, 6, size), 0)
    n = rng.integers(1, 4, size)
    passed = np.where(c == 0, k - 1, np.where(c == -1, t, k))
    by = np.where(c == 1, np.inf, k + wide)
    x = np.column_stack([k, k + wide])
    entry = {"tl": t} if late else {}
    return (t, passed, by, n), sp.SurpyvalData(x, c, n, **entry)


def by_beta(rows, log_a, log_b):
    """The log-likelihood from beta functions."""
    a, b = np.exp(log_a), np.exp(log_b)
    t, passed, by, n = rows
    ended = np.isfinite(by)

    def log_sf(k):
        return betaln(a, b + k) - betaln(a, b)

    with np.errstate(all="ignore"):
        gone = log_sf(np.where(ended, by, 0.0)) - log_sf(passed)
        chance = np.where(ended, -np.expm1(gone), 1.0)
        out = float(n @ (log_sf(passed) - log_sf(t) + np.log(chance)))
    return out if np.isfinite(out) else -np.inf


def highest(rows):
    """The highest log-likelihood that a grid and a search from its three
    best points find."""
    grid = [
        (by_beta(rows, u, v), u, v)
        for u in np.linspace(-6, 7, 27)
        for v in np.linspace(-6, 7, 27)
    ]
    best = sorted(grid, reverse=True)[:3]
    found = best[0][0]
    for _, u, v in best:
        res = minimize(
            lambda w: -by_beta(rows, *w),
            [u, v],
            method="Nelder-Mead",
            options=dict(xatol=1e-8, fatol=1e-11, maxiter=800),
        )
        # (far out the beta functions lose their digits)
        if np.max(res.x) < 9:
            found = max(found, -res.fun)
    return found


def quiet_fit(data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return sp.BetaGeometric.fit(data, **options)
        except NoFiniteMaximumError:
            return None


def rises_from_the_geometric(data):
    packed = bgm._rows(data)
    if packed is None:
        return False
    profile = packed.profile(np.append(0.0, np.geomspace(1e-3, 1e3, 60)))
    return np.max(profile[1:]) > profile[0] + 1e-6


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("kinds", KINDS)
def test_a_proven_fit_is_the_best_a_search_finds(kinds, late):
    rng = np.random.default_rng([20281, list(KINDS).index(kinds), late])
    proven = 0
    for size in (4, 5, 6, 8, 12, 25, 40) * 2:
        rows, data = sample(rng, KINDS[kinds], size, late)
        if not rises_from_the_geometric(data):
            # (nothing to prove, and such a fit takes seconds)
            continue
        model = quiet_fit(data)
        if model is None or model.maximum != "verified":
            continue
        proven += 1
        assert model.maximum_gap <= PROVEN_WITHIN
        at = by_beta(rows, *np.log(model.params))
        assert -model.neg_ll() == pytest.approx(at, abs=1e-7)
        assert highest(rows) <= at + PROVEN_WITHIN
    assert proven >= 2


def on_a_ridge():
    """40 rows of intervals and late entries on which ``a = 70.7`` and ``b =
    291.3``: along ``a / (a + b)`` the likelihood is nearly level."""
    rng = np.random.default_rng([20281, list(KINDS).index("intervals"), True])
    for size in (4, 5, 6, 8, 12, 25, 40) * 2:
        rows, data = sample(rng, KINDS["intervals"], size, True)
    return rows, data


def test_a_maximum_on_a_ridge_is_not_crawled_to(monkeypatch):
    """Newton's method took 1,000 steps along the ridge, 50 s. The search
    from the best place at each ``a + b`` is there at once."""
    from surpyval.univariate.parametric.fitters import mle

    ran = []
    run = mle._run_rung

    def counted(fun, method, *args, **kwargs):
        ran.append(method)
        return run(fun, method, *args, **kwargs)

    monkeypatch.setattr(mle, "_run_rung", counted)
    rows, data = on_a_ridge()
    model = quiet_fit(data)
    assert "Newton-CG" not in ran
    assert model.maximum == "verified"
    # (what the 1,000 steps came to, by the same number of digits)
    assert model.params == pytest.approx([70.7394, 291.2544], abs=1e-3)
    at = by_beta(rows, *np.log(model.params))
    assert highest(rows) <= at + 1e-9


def test_a_search_from_the_ridge_is_not_taken_unless_it_is_the_best(
    monkeypatch,
):
    """Not where an earlier search did better, nor where it ends at no
    maximum: the fit then goes on as it did without it."""
    from surpyval.univariate.parametric.fitters import mle

    seen = {}
    search = mle._from_a_ridge

    def tried(model, judge, derivatives, best):
        found = search(model, judge, derivatives, best)
        top = float(found.fun)
        for name, at in (("below", top - 1e-6), ("beside", top - 1e-13)):
            seen[name] = search(model, judge, derivatives, at)
        with monkeypatch.context() as patch:
            # (all but a Geometric: the likelihood is level there)
            patch.setattr(
                type(model.dist),
                "_start_on_a_ridge",
                lambda *_: np.array([2e9, 8e9]),
            )
            seen["far"] = search(model, judge, derivatives, np.inf)
        return found

    monkeypatch.setattr(mle, "_from_a_ridge", tried)
    model = quiet_fit(on_a_ridge()[1])
    assert model.maximum == "verified"
    assert seen["below"] is None and seen["far"] is None
    assert seen["beside"] is not None


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("kinds", KINDS)
def test_the_most_likely_place_is_next_to_the_top(kinds, late):
    rng = np.random.default_rng([31, list(KINDS).index(kinds), late])
    seen = 0
    for _ in range(12):
        rows, data = sample(rng, KINDS[kinds], 30, late)
        found = bgm.most_likely(data)
        if found is None:
            continue
        seen += 1
        at = by_beta(rows, *np.log(found))
        assert highest(rows) <= at + 1e-7
    assert seen >= 2


def test_there_is_no_place_to_search_from_where_there_is_no_peak():
    # as even as a Geometric, or more; and windows, which are not covered
    assert bgm.most_likely(sp.SurpyvalData([4, 5, 6])) is None
    windows = sp.SurpyvalData([1, 1, 1, 2, 5, 14], tr=20)
    assert bgm.most_likely(windows) is None


def _exact(rows, theta, pi):
    """The log-likelihood at the working precision of mpmath."""
    a = mp.mpf(pi) / theta
    b = (1 - mp.mpf(pi)) / theta

    def log_sf(k):
        return sum(mp.log((b + j) / (a + b + j)) for j in range(int(k)))

    total = mp.mpf(0)
    for t, passed, by, n in zip(*rows):
        part = log_sf(passed) - log_sf(t)
        if np.isfinite(by):
            part += mp.log(-mp.expm1(log_sf(by) - log_sf(passed)))
        total += int(n) * part
    return total


def test_the_log_likelihood_is_within_the_rounding_allowed_for():
    rng = np.random.default_rng(20283)
    with mp.workdps(50):
        for i in range(60):
            rows, data = sample(rng, KINDS["any"], 6, bool(i % 2))
            packed = bgm._rows(data)
            if packed is None:
                continue
            theta = float(np.exp(rng.uniform(-9, 9)))
            pi = 1.0 / (1.0 + float(np.exp(rng.uniform(-12, 18))))
            value, slope, _, off = packed.at(np.array([theta]), np.array([pi]))
            exact = _exact(rows, theta, pi)
            assert abs(float(value[0] - exact)) <= off[0]
            h = mp.mpf(10) ** -20 * min(pi, 1 - pi)
            ahead = _exact(rows, theta, mp.mpf(pi) + h)
            behind = _exact(rows, theta, mp.mpf(pi) - h)
            rise = float((ahead - behind) / (2 * h))
            assert slope[0] == pytest.approx(rise, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("theta", [0.0, 0.05, 1.0, 40.0])
def test_every_row_is_concave_in_the_mean_chance(theta):
    rng = np.random.default_rng([20284, int(10 * theta)])
    pi = np.linspace(0.005, 0.995, 199)
    for i in range(25):
        _, data = sample(rng, KINDS["any"], 3, bool(i % 2))
        packed = bgm._rows(data)
        if packed is None:
            continue
        value, _, second, _ = packed.at(np.full(pi.size, theta), pi)
        assert np.all(second <= 0)
        assert np.all(np.diff(value, 2) <= 1e-10)


@pytest.mark.parametrize("in_theta", [True, False])
def test_no_range_bends_down_faster_than_the_bound(in_theta):
    rng = np.random.default_rng([20285, in_theta])
    closest = np.inf
    with mp.workdps(60):
        for i in range(60):
            rows, data = sample(rng, KINDS["any"], 5, bool(i % 2))
            packed = bgm._rows(data)
            if packed is None:
                continue
            x0 = float(np.exp(rng.uniform(-4, -0.1)))
            x1 = float(min(x0 * np.exp(rng.uniform(0, 0.5)), 1.0))
            ends = np.array([x0, x1])
            x = float(rng.uniform(x0, x1))
            if in_theta:
                K = packed.bend_in_theta(ends[:1], ends[1:])[0]
                low, high = packed._chances_over(ends[:1], ends[1:])
                theta = x
            else:
                K = packed.bend_in_phi(ends[:1], ends[1:])[0]
                low, high = packed._chances_over(1 / ends[1:], 1 / ends[:1])
                theta = 1 / x
            assert np.isfinite(packed.profile(np.array([theta]))[0])
            assert low[0] <= packed.found[theta] <= high[0]
            pi = float(rng.uniform(low[0], high[0]))
            h = mp.mpf(10) ** -12

            def at(v):
                return _exact(rows, v if in_theta else 1 / v, pi)

            x = mp.mpf(x)
            second = float((at(x + h) - 2 * at(x) + at(x - h)) / h**2)
            assert second >= -K - 1e-9 * abs(K) - 1e-9
            closest = min(closest, (K + second) / abs(K))
    # (and is not so far above it as to be of no use)
    assert closest < 0.5


@pytest.mark.parametrize("kinds", KINDS)
def test_next_to_one_or_never_the_likelihood_is_too_low(kinds):
    rng = np.random.default_rng([20286, list(KINDS).index(kinds)])
    pi = np.concatenate([np.geomspace(1e-6, 0.4, 30), np.linspace(0.4, 1)])
    for i in range(10):
        _, data = sample(rng, KINDS[kinds], 6, bool(i % 2))
        packed = bgm._rows(data)
        if packed is None:
            continue
        level = float(np.max(packed.profile(np.geomspace(0.01, 100, 40))))
        phi = packed.least_phi(level)
        if phi is None:
            continue
        for at in phi * np.array([1.0, 0.6, 0.05]):
            value = packed.at(np.full(79, 1.0 / at), pi[:79])[0]
            assert np.max(value) <= level + 1e-9


def test_a_fit_that_is_short_is_not_proven():
    data = sp.SurpyvalData([1, 1, 1, 2, 5, 14], c=[0, 0, 0, 0, 0, 1])
    a, b = sp.BetaGeometric.fit(data).params
    assert bgm.shortfall(data, [a, b]) <= PROVEN_WITHIN
    assert bgm.shortfall(data, [1.02 * a, b]) is None
    assert bgm.shortfall(data, [np.nan, b]) is None


def test_no_unit_sure_to_pass_the_first_trial():
    """``b`` can then be best at 0, where there is no member."""
    data = sp.SurpyvalData([1, 1, 4, 5, 9], tl=[0, 0, 2, 2, 2])
    assert bgm.shortfall(data, [1.0, 1.0]) is None


def test_the_fits_that_follow_from_it():
    k = [1, 1, 1, 2, 5, 14, 3, 1]
    plain = sp.BetaGeometric.fit(k)
    zeros = sp.BetaGeometric.fit([0, 0, *k], zi=True)
    assert zeros.maximum == plain.maximum == "verified"
    assert zeros.params == pytest.approx(plain.params, rel=1e-3)
    weighted = quiet_fit(sp.SurpyvalData(k, w=[2, 1, 1, 0.5, 1, 1, 3, 1]))
    assert weighted.maximum == "verified"
    ended = sp.BetaGeometric.fit(k, tr=20)
    held = sp.BetaGeometric.fit(k, fixed={"a": 2.0})
    assert ended.maximum == "verified"  # (``_beta_geometric_windows``)
    assert held.maximum == "not proven"

"""The proof that a Hypoexponential fit with two stages is the maximum over
every pair of rates (``_hypoexponential_maximum``), each of its steps against
a reference of its own, and the whole against a separate search."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _hypoexponential_maximum as hym
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

KINDS = {
    "exact": [0],
    "right": [0, 0, 0, 1],
    "any": [0, 0, 1, -1, 2],
    "inspected": [1, -1],
    "intervals": [2, 2, 1],
}


def sample(rng, kinds, size):
    """``(start, end, n)`` for the rows of a sample, and the same as data."""
    means = np.exp(rng.uniform(-2.0, 2.0, 2))
    x = rng.exponential(means[0], size) + rng.exponential(means[1], size)
    c = rng.choice(kinds, size)
    wide = np.where(c == 2, x * rng.uniform(0.1, 1.0, size), 0.0)
    n = rng.integers(1, 4, size)
    start = np.where(c == -1, 0.0, x)
    end = np.where(c == 1, np.inf, x + wide)
    return (start, end, n), sp.SurpyvalData(
        np.column_stack([x, x + wide]), c, n
    )


def by_fractions(rows, log_slow, log_fast):
    """The log-likelihood from partial fractions (rates apart)."""
    a, b = np.exp(np.sort([log_slow, log_fast]))
    b = max(b, a * (1 + 1e-7))

    def alive(x):
        x = np.where(np.isinf(x), 0.0, x)
        return (b * np.exp(-a * x) - a * np.exp(-b * x)) / (b - a)

    start, end, n = rows
    exact = start == end
    chance = np.where(
        exact,
        a * b * np.exp(-a * start) * -np.expm1(-(b - a) * start) / (b - a),
        alive(start) - np.where(np.isinf(end), 0.0, alive(end)),
    )
    with np.errstate(all="ignore"):
        out = float(n @ np.log(chance))
    return out if np.isfinite(out) else -np.inf


def highest(rows):
    """The highest log-likelihood that a grid and a search from its three
    best points find."""
    ages = np.concatenate(rows[:2])
    middle = -np.log(np.mean(ages[np.isfinite(ages) & (ages > 0)]))
    grid = [
        (by_fractions(rows, u, u + d), u, u + d)
        for u in middle + np.linspace(-3, 4, 22)
        for d in np.linspace(0.01, 6, 16)
    ]
    best = sorted(grid, reverse=True)[:3]
    found = best[0][0]
    for _, u, v in best:
        res = minimize(
            lambda w: -by_fractions(rows, *w),
            [u, v],
            method="Nelder-Mead",
            options=dict(xatol=1e-8, fatol=1e-11, maxiter=800),
        )
        if abs(res.x[0] - res.x[1]) > 1e-3:
            # (nearer together the fractions lose their digits)
            found = max(found, -res.fun)
    return found


def quiet_fit(data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return sp.Hypoexponential.fit(data, stages=2, **options)
        except NoFiniteMaximumError:
            return None


@pytest.mark.parametrize("kinds", KINDS)
def test_a_proven_fit_is_the_best_a_search_finds(kinds):
    rng = np.random.default_rng([20291, list(KINDS).index(kinds)])
    proven = 0
    for size in (3, 4, 5, 6, 8, 12, 25, 40) * 2:
        rows, data = sample(rng, KINDS[kinds], size)
        model = quiet_fit(data)
        if kinds in ("exact", "right") and np.any(np.isfinite(rows[1])):
            # (one failure is enough for a maximum)
            assert model.maximum == "verified"
        packed = hym._rows(data)
        if packed is None:
            assert model is None or model.maximum != "verified"
            continue
        best = highest(rows)
        if best < packed.exponential()[0] + 1e-5:
            # (the Exponential is the best there is)
            continue
        assert model.maximum == "verified"
        proven += 1
        assert model.maximum_gap <= PROVEN_WITHIN
        at = -model.neg_ll()
        apart = np.log(model.params)
        if abs(apart[0] - apart[1]) > 1e-3:
            assert at == pytest.approx(by_fractions(rows, *apart), abs=1e-7)
        assert best <= at + PROVEN_WITHIN
    assert proven


def _exact(rows, c, s):
    """The log-likelihood at the working precision of mpmath."""
    mu, c = mp.exp(mp.mpf(s)), mp.mpf(c)

    def alive(x):
        z = mu * mp.mpf(x)
        return mp.exp(-z) * (mp.cosh(c * z) + mp.sinh(c * z) / c)

    total = mp.mpf(0)
    for start, end, n in zip(*rows):
        z = mu * mp.mpf(start)
        if start == end:
            chance = mu * (1 - c**2) * mp.exp(-z) * mp.sinh(c * z) / c
        else:
            chance = alive(start) - (0 if np.isinf(end) else alive(end))
        total += int(n) * mp.log(chance)
    return total


def test_the_log_likelihood_is_within_the_rounding_allowed_for():
    rng = np.random.default_rng(20293)
    with mp.workdps(50):
        for _ in range(60):
            rows, data = sample(rng, KINDS["any"], 6)
            packed = hym._rows(data)
            if packed is None:
                continue
            c = 1.0 - float(np.exp(rng.uniform(-12, 0)))
            s = packed.first + float(rng.normal(0, 1.5))
            value, slope, second, off = packed.at(np.array([c]), np.array([s]))
            exact = _exact(rows, c, s)
            assert abs(float(value[0] - exact)) <= off[0]
            h = mp.mpf(10) ** -15
            ahead, behind = (_exact(rows, c, mp.mpf(s) + d) for d in (h, -h))
            rise = float((ahead - behind) / (2 * h))
            bend = float((ahead - 2 * exact + behind) / h**2)
            assert slope[0] == pytest.approx(rise, rel=1e-6, abs=1e-6)
            assert second[0] == pytest.approx(bend, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("c", [0.0, 0.3, 0.95, 1 - 1e-9])
def test_every_row_is_concave_in_the_log_rate(c):
    rng = np.random.default_rng([20294, int(100 * c)])
    for _ in range(25):
        _, data = sample(rng, KINDS["any"], 3)
        packed = hym._rows(data)
        if packed is None:
            continue
        s = packed.first + np.linspace(-3, 3, 121)
        value, _, second, off = packed.at(np.full(s.size, c), s)
        assert np.all(second <= 1e-9)
        assert np.all(np.diff(value, 2) <= 1e-10 + 4 * np.max(off))


def test_no_range_bends_down_faster_than_the_bound():
    rng = np.random.default_rng(20295)
    closest = np.inf
    with mp.workdps(60):
        for _ in range(80):
            rows, data = sample(rng, KINDS["any"], 5)
            packed = hym._rows(data)
            if packed is None:
                continue
            c0 = float(rng.uniform(0.01, 0.97))
            c1 = c0 + (1 - c0) * float(rng.uniform(0, 0.3))
            K = packed.bend(np.array([c0]), np.array([c1]))[0]
            c, s = rng.uniform(c0, c1), packed.first + rng.normal(0, 1.5)
            h = mp.mpf(10) ** -12
            ahead, at, behind = (
                _exact(rows, mp.mpf(c) + d, s) for d in (h, 0, -h)
            )
            second = float((ahead - 2 * at + behind) / h**2)
            assert second >= -K * (1 + 1e-9)
            closest = min(closest, (K + second) / K)
    assert closest < 0.5


def test_no_law_passes_the_exponential_by_more_than_the_ratio_allows():
    rng = np.random.default_rng(20296)
    for _ in range(30):
        rows, data = sample(rng, KINDS["any"], 6)
        packed = hym._rows(data)
        if packed is None:
            continue
        best = packed.exponential()[0]
        plain = max(
            by_fractions(rows, u, 30.0)
            for u in packed.first + np.linspace(-3, 2, 401)
        )
        assert plain <= best <= plain + 0.01 * np.sum(rows[2])
        ratio = np.geomspace(1e-6, 0.9, 40)
        c = (1 - ratio) / (1 + ratio)
        slack = -np.sum(rows[2]) * np.log1p(-ratio)
        assert np.all(packed.profile(c) <= best + slack + 1e-6)


def test_a_fit_with_a_maximum_is_not_refused():
    """One interval and three running units: two different ages at most,
    which a count of them took for too few."""
    x, c = [[2.2, 4.3], [1.5, 1.5], [3.8, 3.8], [1.2, 1.2]], [2, 1, 1, 1]
    assert sp.Hypoexponential.fit(x, c, stages=2).maximum == "verified"


def test_a_fit_that_runs_to_an_exponential_says_so():
    x, c = [1.0, 1.0, 2.0, 3.0, 6.0, 9.0], [-1, -1, 1, 1, -1, 1]
    with pytest.warns(UserWarning, match="an Exponential with failure_rate"):
        model = sp.Hypoexponential.fit(x, c, stages=2)
    assert model.maximum == "no finite maximum"


def test_equal_rates_and_a_fit_that_is_short():
    x = [2.0, 2.2, 2.6, 3.0, 3.1]
    model = sp.Hypoexponential.fit(x, stages=2)
    assert model.maximum == "verified"
    assert model.params == pytest.approx([2 / np.mean(x)] * 2, rel=1e-3)
    data = sp.SurpyvalData(x)
    assert hym.shortfall(data, 1.01 * model.params) is None
    assert hym.shortfall(data, [1.0, np.inf]) is None


def test_the_fits_that_follow_from_it_and_those_that_do_not():
    x = [0.5, 1, 3, 4, 7, 9, 15]
    zeros = sp.Hypoexponential.fit([0, 0, *x], stages=2, zi=True)
    assert zeros.maximum == "verified"
    assert sp.Hypoexponential.fit(x, stages=3).maximum == "not proven"
    late = sp.Hypoexponential.fit(x, stages=2, tl=0.3)
    assert late.maximum == "not proven"


#: Three stages stop below the best two
_BELOW_TWO = [3.132, 3.491, 1.394, 4.695, 1.547, 3.488, 0.139]


@pytest.mark.parametrize("zeros", [0, 2])
def test_three_stages_are_held_to_two_with_zeros_too(zeros):
    x, zi = [0] * zeros + _BELOW_TWO, bool(zeros)
    two = sp.Hypoexponential.fit(x, stages=2, zi=zi)
    with pytest.warns(UserWarning, match="Hypoexponential with 2 stages"):
        three = sp.Hypoexponential.fit(x, stages=3, zi=zi)
    assert three.neg_ll() > two.neg_ll()
    assert three.maximum == "no finite maximum"
    assert three.maximum_exists is None


def test_a_fit_above_two_stages_that_are_not_proven_proves_nothing(
    monkeypatch,
):
    x, c = [3.0, 4.0, 5.0, 8.0], [0, 0, 0, 1]
    assert sp.Hypoexponential.fit(x, c, stages=3).maximum_exists is True
    from surpyval.univariate.parametric import _chord_ceiling

    monkeypatch.setattr(_chord_ceiling, "ceiling", lambda *a, **k: None)
    three = sp.Hypoexponential.fit(x, c, stages=3)
    assert three.maximum_exists is None


def test_rates_far_apart_are_not_proven():
    """The limit that ``_hypoexponential_maximum`` names, and next to it."""
    g = np.array([0.05, 0.3, 1.0, 2.0])
    said = []
    for ratio in (300, 3000):
        e = 1 / ratio
        S = np.append(1, (np.exp(-g) - e * np.exp(-g / e)) / (1 - e))
        n = np.round(1e4 * np.append(-np.diff(S), S[-1])).astype(int)
        low = np.append(0, g)
        ends = np.column_stack([low, np.append(low[1:], 2.0)])
        model = sp.Hypoexponential.fit(ends, [2, 2, 2, 2, 1], n, stages=2)
        said.append(model.maximum)
    assert said == ["verified", "not proven"]


@pytest.mark.parametrize("seed", [619, 697, 822])
def test_a_verified_fit_has_nothing_left_to_gain(seed):
    """The search stopped 1.3e-6, 6.8e-7 and 1.9e-7 short on these; Newton's
    method takes it the rest of the way."""
    rng = np.random.default_rng([20285, seed])
    size = int(rng.integers(4, 60))
    x = rng.exponential(1, size)
    x = x + rng.exponential(np.exp(rng.uniform(0, 3)), size)
    c = (rng.random(size) < 0.3).astype(int)
    n = rng.integers(1, 40, size)
    model = sp.Hypoexponential.fit(x, c, n, stages=2)
    assert model.maximum == "verified"

    def neg_ll(log_rates):
        slow, fast = np.sort(np.exp(log_rates))
        gone = np.exp(-(fast - slow) * x) * (slow / fast) ** c
        log = np.log1p(-gone) - np.log1p(-slow / fast) - slow * x
        return -float(n @ (log + np.where(c == 0, np.log(slow), 0.0)))

    at = np.log(model.params)
    assert neg_ll(at) == pytest.approx(model.neg_ll(), rel=1e-12)
    best = minimize(
        neg_ll,
        at,
        method="Nelder-Mead",
        options=dict(
            xatol=1e-9,
            fatol=1e-13,
            maxiter=2000,
            initial_simplex=[at, at + [1e-3, 0], at + [0, 1e-2]],
        ),
    )
    assert best.fun >= model.neg_ll() - 1e-9


def test_equal_rates_can_be_a_lower_peak():
    """Theorem 12 of ``docs/proofs/counts.rst``: seven failures at 1 and eleven
    at 11."""
    data = sp.SurpyvalData([1, 11], n=[7, 11])
    mean = 128 / 18
    equal = 36 * np.log(2 / mean) + 11 * np.log(11) - 36
    one_stage = -18 * np.log(mean) - 18
    rows = hym._rows(data)
    near = rows.profile(np.array([0.0, 0.05, 0.1]))
    assert near[0] == pytest.approx(equal, abs=1e-9)
    assert near[0] > near[1] > near[2]
    model = sp.Hypoexponential.fit(data, stages=2)
    assert model.maximum == "verified"
    assert -model.neg_ll() > one_stage > equal + 1.9


def test_putting_the_stages_in_order_keeps_the_proof():
    """The rates are ordered once the fit is proven, which is no change of the
    law; another rate is."""
    model = sp.Hypoexponential.fit([5, 8], stages=2)
    assert model.maximum == "verified"
    assert model.maximum_check().status == "proven"
    model.params = np.array(model.params) * [1.0, 1.5]
    assert model.maximum_check().status != "proven"


@pytest.mark.parametrize("seed", range(4))
def test_the_check_agrees_with_every_verified_fit(seed):
    x = np.random.default_rng([20291, seed]).gamma(1.5, 2.0, 8)
    model = sp.Hypoexponential.fit(x, stages=2)
    assert model.maximum == "verified"
    assert model.maximum_check().status == "proven"

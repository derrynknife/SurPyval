"""Normal and LogNormal fits to failures and running units with late
starts, proven to be the maximum (``fitters.one_peak``).

Every claim is checked in 50 digits: the profile of the log-likelihood over
the shape rises just before the fit and falls just after it, a second search
finds nothing above the claimed ceiling, and there is no claim on data
without a maximum.
"""

import contextlib

import numpy as np
import pytest

from surpyval import LogNormal, Normal, SurpyvalData
from surpyval.univariate.parametric.fitters import one_peak
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.univariate.parametric.fitters.one_peak import prove_one_peak

mp = pytest.importorskip("mpmath")

#: Such a fit is solved directly, or by a search, and each has the proof
WAYS = {"direct": contextlib.nullcontext, "searched": by_a_search}


@pytest.fixture(params=WAYS)
def way(request):
    with WAYS[request.param]():
        yield request.param


def _made(model, way):
    assert (model.optimizer == "direct") == (way == "direct")
    return model


def _watched(seed, n, offset=0.0, scale=1.0):
    """``n`` units of which some start late and some still run, by the
    logs of their ages: ``(y, c, start)``."""
    r = np.random.default_rng(seed)
    life, end = r.normal(0, 1, 4 * n), r.normal(0.5, 1, 4 * n)
    start = np.where(r.random(4 * n) < 0.7, r.normal(-0.7, 1, 4 * n), -np.inf)
    seen = np.minimum(life, end)
    kept = np.flatnonzero(seen > start)[:n]
    c = (end < life)[kept].astype(int)
    c[:2] = 0, 1
    return offset + scale * seen[kept], c, offset + scale * start[kept]


def _slope(b, c0, rows):
    """The log-likelihood at ``z = b y + c0``, its slope and its second
    derivative."""
    value, slope, second = mp.mpf(0), mp.zeros(2, 1), mp.zeros(2, 2)

    def add(v, first, curve, sign=1):
        for i, a in enumerate((v, 1)):
            slope[i] += sign * first * a
            for k, d in enumerate((v, 1)):
                second[i, k] += sign * curve * a * d

    def survival(z):
        s = mp.erfc(z / mp.sqrt(2)) / 2
        h = mp.npdf(z) / s
        return mp.log(s), -h, -h * (h - z)

    for y, failed, start in rows:
        z = b * y + c0
        if failed:
            value += mp.log(b) - z**2 / 2
            slope[0] += 1 / b
            second[0, 0] -= 1 / b**2
            add(y, -z, -1)
        else:
            s, first, curve = survival(z)
            value += s
            add(y, first, curve)
        if start is not None:
            s, first, curve = survival(b * start + c0)
            value -= s
            add(start, first, curve, -1)
    return value, slope, second


def _best_c(b, c0, rows):
    """The best ``c0`` for ``b``, on which the profile is."""
    for _ in range(60):
        _, slope, second = _slope(b, c0, rows)
        step = -slope[1] / second[1, 1]
        c0 += step
        if abs(step) < mp.mpf(10) ** -35 * (1 + abs(c0)):
            return c0
    raise AssertionError("the search for c did not end")


def _in_full(y, c, start, logs):
    exact = (lambda v: mp.log(mp.mpf(float(v)))) if logs else mp.mpf
    return [
        (
            exact(float(v)),
            ci == 0,
            None if t in (0.0, -np.inf) and (logs or t < 0) else exact(t),
        )
        for v, ci, t in zip(y, c, start.tolist())
    ]


def _is_the_maximum(model, rows, scale=1.0):
    """The profile rises a thousandth of ``b`` before the fit and falls a
    thousandth after it, so that the maximum is between, and the
    log-likelihood there is not above the fit's by more than claimed (times
    ``scale``: a weighted fit's claim is of its weights scaled to add up to
    the units)."""
    assert model.maximum == "verified"
    assert 0 < model.maximum_gap <= 1e-6
    mu, sigma = (mp.mpf(float(p)) for p in model.params)
    b, c0 = 1 / sigma, -mu / sigma
    fitted = _slope(b, c0, rows)[0]
    ends = [b * mp.mpf("0.999"), b * mp.mpf("1.001")]
    slopes = [_slope(at, _best_c(at, c0, rows), rows)[1][0] for at in ends]
    assert slopes[0] > 0 > slopes[1]
    for _ in range(90):
        middle = (ends[0] + ends[1]) / 2
        there = _best_c(middle, c0, rows)
        value, slope, _ = _slope(middle, there, rows)
        ends[0 if slope[0] > 0 else 1] = middle
    assert 0 <= value - fitted <= scale * model.maximum_gap


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("dist", [Normal, LogNormal], ids=lambda d: d.name)
def test_a_fit_with_late_starts_is_proven(dist, seed, way):
    logs = dist is LogNormal
    y, c, start = _watched(
        seed, 12, offset=(0.0, 40.0)[seed % 2], scale=(1.0, 0.03)[seed % 2]
    )
    if logs:
        y, start = np.exp(y), np.exp(start)
    model = _made(dist.fit(y, c, tl=start), way)
    with mp.workdps(50):
        _is_the_maximum(model, _in_full(y, c, start, logs))


@pytest.mark.filterwarnings("ignore:.*effective sample size")
@pytest.mark.parametrize("given", ["n", "w"])
def test_counts_and_weights_are_the_likelihoods(given, way):
    """The proof read the counts and not the weights, and took a weighted
    fit to the maximum of the unweighted likelihood."""
    y, c, start = _watched(1, 12)
    times = np.random.default_rng(1).integers(1, 5, y.size)
    model = Normal.fit(y, c, tl=start, **{given: times})
    # (weights that differ are searched for)
    _made(model, way if given == "n" else "searched")
    rows = np.repeat(np.arange(y.size), times)
    scale = times.mean() if given == "w" else 1.0
    with mp.workdps(50):
        in_full = _in_full(y[rows], c[rows], start[rows], False)
        _is_the_maximum(model, in_full, scale)


def test_without_the_proof_the_fit_is_only_checked(monkeypatch):
    y, c, start = _watched(0, 12)
    # (a fit solved directly has the proof in it)
    monkeypatch.setattr(
        "surpyval.univariate.parametric.fitters.mle._without_a_search",
        lambda *_: None,
    )
    proven = Normal.fit(y, c, tl=start)
    assert proven.maximum == "verified" and proven.optimizer != "direct"
    monkeypatch.setattr(
        "surpyval.univariate.parametric.fitters.mle.prove_one_peak",
        lambda *_: None,
    )
    # (the ceiling over every mean and spread proves it on its own)
    again = Normal.fit(y, c, tl=start)
    assert again.maximum == "verified" and again.maximum_gap <= 1e-6
    monkeypatch.setattr(
        "surpyval.univariate.parametric.fitters.mle._ceiling_on_the_curve",
        lambda *_: None,
    )
    checked = Normal.fit(y, c, tl=start)
    assert (checked.maximum, checked.maximum_gap) == ("not proven", None)
    np.testing.assert_allclose(proven.params, checked.params, rtol=1e-6)


def _best_mu(y, c, start, sigma):
    """The best mu for a ``sigma``, by bisection: the log-likelihood is
    concave in it."""

    def slope(mu):
        z, z0 = (y - mu) / sigma, (start - mu) / sigma
        return float(
            np.sum(np.where(c == 0, z, one_peak._hazard(z)))
            - np.sum(one_peak._hazard(z0))
        )

    low, high = y.min() - 60 * sigma, y.max() + 60 * sigma
    for _ in range(200):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if slope(mid) > 0 else (low, mid)
    return 0.5 * (low + high)


def test_there_is_no_proof_without_a_maximum():
    """Every unit starts late and the failures' mean age is below the middle
    of the time watched: the flatter the law, the better it fits, and none
    is the best. A proof anywhere along the best fits for each sigma would
    be false."""
    r = np.random.default_rng(20261225)
    tried = 0
    while tried < 40:
        n = int(r.integers(3, 15))
        start = r.uniform(0, 5, n)
        y = start + r.exponential(1.0, n)
        c = (r.random(n) < 0.5).astype(int)
        c[0] = 0
        middle = np.sum(y**2 - start**2) / (2 * np.sum(y - start))
        if not y[c == 0].mean() < middle - 1e-3:
            continue
        tried += 1
        data = SurpyvalData(y, c=c, tl=start)
        for sigma in np.geomspace(0.05, 5e4, 25):
            at = [_best_mu(y, c, start, sigma), sigma]
            assert prove_one_peak(Normal, data, at) is None


def test_nothing_is_proven_of_a_law_flat_over_the_ages():
    """Where the ages span less than a thousandth of sigma the slope is
    rounding."""
    y, c, start = _watched(0, 12)
    data = SurpyvalData(y, c=c, tl=start)
    span = max(y.max(), start.max()) - min(y.min(), start[start > -9].min())
    assert prove_one_peak(Normal, data, [0.0, 1.01 * span * 1e3]) is None


@pytest.mark.parametrize(
    "change",
    [
        {"c": [0, 0, 0, 1, -1]},  # found failed
        {"tr": [30, 30, 30, 30, 30]},  # a window that ends
        {"c": [1, 1, 1, 1, 1]},  # no failure
    ],
    ids=["found failed", "window ends", "no failure"],
)
def test_other_data_are_not_covered(change):
    options = {"c": [0, 0, 0, 1, 1], "tl": [1, 2, 0, 3, 2], **change}
    data = SurpyvalData([5, 7, 8, 9, 12], **options)
    assert prove_one_peak(LogNormal, data, [2.0, 0.4]) is None


def test_other_models_are_not_covered():
    x, c, tl = [5, 7, 8, 9, 12], [0, 0, 0, 1, 1], [1, 2, 0, 3, 2]
    for options in ({"fixed": {"sigma": 0.4}}, {"lfp": True}):
        model = LogNormal.fit(x, c, tl=tl, **options)
        assert model.maximum != "verified"
        assert model.maximum_gap is None


def test_the_third_derivative_is_below_its_bound():
    """That of the normal's log survival, minus the hazard's second: ``h
    (g^2 + h g - 1)`` with ``g = h - z``. ``h`` rises and ``g`` falls, so
    each cell's ends bound it; beyond 20 it is less than ``h g^2``, and
    below -12 than ``h (h - z)^2``, both next to nothing."""
    with mp.workdps(30):
        edges = [mp.mpf(k) / 200 for k in range(-2400, 4001)]
        h = [mp.npdf(z) / (mp.erfc(z / mp.sqrt(2)) / 2) for z in edges]
        g = [a - z for a, z in zip(h, edges)]
        top = max(
            high * (slack**2 + high * slack - 1)
            for high, slack in zip(h[1:], g)
        )
        assert top < one_peak._BEND
        assert h[-1] * g[-1] ** 2 < 0.06 and h[0] * g[0] ** 2 < 1e-27


def _on_the_curve(v):
    """``x``, ``M``, ``N``, ``e`` and ``K`` of the module, at ``v``."""
    h = mp.npdf(v) / (mp.erfc(v / mp.sqrt(2)) / 2)
    M = 1 / (h - v)
    N = M**2 - v * M - 1
    return v + M, M, N, M**2 * (1 - N) / (1 + N), M * (1 + N)


def test_the_mix_is_between_its_two_bounds():
    """The inequality that the one peak rests on, ``0 < D < tau^2 / M``,
    and what its proof uses of the curve."""
    with mp.workdps(60):
        curve = [_on_the_curve(mp.mpf(k) / 4) for k in range(-60, 121)]
        for _, _, N, e, _ in curve:
            assert N / 2 < e < N < 1 and e > N**2
        for x0, _, N0, e0, K0 in curve[::4]:
            for x, M, N, _, K in curve:
                tau = x - x0
                if tau == 0:
                    continue
                D = K - K0 - (2 * N0 - e0) * tau
                D += -2 * tau * (N - N0) + tau**2 * N / M
                assert 0 < D < tau**2 / M


def test_the_second_derivative_of_the_profile_is_that_of_the_module():
    """At a zero of the slope: the failures' ``-q`` less the integral of
    ``h (t^2 - q)`` over the time watched, against differences of the
    profile, in 40 digits."""
    y, c, start = _watched(3, 6)
    start = np.maximum(start, -3.0)
    model = Normal.fit(y, c, tl=start)
    with mp.workdps(40):
        rows = _in_full(y, c, start, False)
        mu, sigma = (mp.mpf(float(p)) for p in model.params)
        t = mp.matrix([1 / sigma, -mu / sigma])
        for _ in range(8):
            _, slope, second = _slope(t[0], t[1], rows)
            t -= mp.lu_solve(second, slope)
        _, _, second = _slope(t[0], t[1], rows)
        # Along the best c for each b, in the unit of z
        lean = -second[0, 1] / second[1, 1]
        whole = second[0, 0] + lean * second[0, 1]
        # (dz = v - a per unit of the log of b)
        a = -(lean * t[0] - t[1])

        def hazard(v):
            return mp.npdf(v) / (mp.erfc(v / mp.sqrt(2)) / 2)

        def q_and_t(v):
            h = hazard(v)
            g = h - v
            return 1 - (v - a) ** 2 * (h * g - 1), 1 + (v - a) * g

        def taken(v):
            q, t_ = q_and_t(v)
            return hazard(v) * (t_**2 - q)

        parts = mp.mpf(0)
        for age, failed, first in rows:
            end = t[0] * age + t[1]
            if failed:
                parts -= q_and_t(end)[0]
            parts -= mp.quad(taken, [t[0] * first + t[1], end])
        assert parts < 0
        assert abs(parts / (whole * t[0] ** 2) - 1) < mp.mpf(10) ** -20

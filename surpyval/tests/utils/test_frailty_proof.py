"""The ceilings of ``surpyval.utils.frailty_proof`` against what they bound:
the best log-likelihood at a variance, found by itself, and the terms of each
frailty's law against quadrature at 30 digits. Seeds were fixed first."""

import numpy as np
import pytest

from surpyval.utils.frailty_proof import (
    Gamma,
    Histories,
    InverseGaussian,
    LogNormal,
    Windows,
    _Stable,
    prove,
)

#: (trial points far out overflow, and are stepped back from)
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

LAWS = [Gamma, LogNormal, InverseGaussian]


def clusters(n, A):
    """Clusters watched for the times ``A`` under a constant rate."""
    n, A = np.asarray(n, dtype=float), np.asarray(A, dtype=float)
    G = n.size
    windows = Windows(
        np.zeros(G), A, np.ones((G, 1)), np.full(G, -1), np.arange(G)
    )
    return Histories(np.array([n.sum()]), n, windows)


def lines(rng, G, late=False):
    """Clusters under ``exp(a + b v + g z)``, ``v`` to a time of their own
    from minus infinity (or, ``late``, from one of their own), and phi."""
    end = rng.uniform(-1.0, 0.0, G)
    low = end - rng.uniform(0.5, 3.0, G) if late else np.full(G, -np.inf)
    z, u = rng.normal(size=G), rng.gamma(1.0, 1.0, G)
    b = 1.5
    mass = 6 * u * np.exp(0.3 * z) * (np.exp(b * end) - np.exp(b * low))
    n = rng.poisson(mass)
    group = np.repeat(np.arange(G), n)
    part = rng.uniform(size=group.size)
    lo, hi = np.exp(b * low[group]), np.exp(b * end[group])
    v = np.log(lo + part * (hi - lo)) / b
    S = np.array([n.sum(), v.sum(), z @ n])
    X = np.column_stack([np.ones(G), np.zeros(G), z])
    windows = Windows(low, end, X, np.ones(G, dtype=int), np.arange(G))
    return Histories(S, n, windows), np.array([np.log(6 * b), b, 0.3])


def exact(law, n, A, theta):
    """``log E[u^n exp(-u A)]`` by quadrature over ``log u``."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    n, A, t = mp.mpf(int(n)), mp.mpf(float(A)), mp.mpf(float(theta))

    def density(w):
        if law is Gamma:
            k = 1 / t
            return mp.exp(k * w - k * mp.exp(w)) * k**k / mp.gamma(k)
        if law is LogNormal:
            return mp.exp(-(w**2) / (2 * t)) / mp.sqrt(2 * mp.pi * t)
        return mp.exp(-w / 2 - (mp.cosh(w) - 1) / t) / mp.sqrt(2 * mp.pi * t)

    s = mp.sqrt(t)
    ends = [-60, -30, -12, -6, -3, -1, 0, 1, 2, 4, 8]
    ends = sorted({e * f for e in ends for f in (1, s)})
    return float(
        mp.log(
            mp.quad(lambda w: density(w) * mp.exp(n * w - A * mp.exp(w)), ends)
        )
    )


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("theta", [0.05, 0.7, 4.0])
def test_the_terms_of_a_law_are_its_integral(law, theta):
    n, A = np.array([0, 1, 4, 9]), np.array([0.3, 2.0, 2.5, 20.0])
    family = law(clusters(n, A))
    got = family.psi(A[None], np.array([[theta]]))[0]
    want = [exact(law, *pair, theta) for pair in zip(n, A)]
    np.testing.assert_allclose(got, want, atol=1e-10)


@pytest.mark.parametrize("law", [*LAWS, _Stable])
def test_the_moments_are_the_derivatives(law):
    n, A = np.array([0, 1, 4, 30]), np.array([0.3, 2.0, 2.5, 12.0])
    family = law(clusters(n, A))
    theta = np.array([[0.4]])
    u, spread = family.moments(A[None], theta)
    step = 1e-4 * A
    psi = [
        family.psi((A + k * step)[None], theta)[0] for k in (-1.0, 0.0, 1.0)
    ]
    np.testing.assert_allclose(u[0], (psi[0] - psi[2]) / (2 * step), rtol=1e-6)
    second = (psi[0] - 2 * psi[1] + psi[2]) / step**2
    np.testing.assert_allclose(spread[0], second, rtol=1e-3)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("late", [False, True])
def test_no_variance_is_above_a_ceiling(law, late):
    """Each ceiling, taken at one variance, at every other: never below the
    best log-likelihood there, and equal to it where it was taken."""
    rng = np.random.default_rng(20261226)
    at = np.r_[0.0, np.geomspace(1e-3, 60.0, 30)]
    for _ in range(12):
        h, phi = lines(rng, int(rng.integers(4, 15)), late)
        family = law(h)
        best = family.ceilings(np.tile(phi, (at.size, 1)), at)
        assert best is not None
        between = family.above(best, np.tile(at, (at.size, 1)))
        room = (best.value + best.short)[:, None] + between
        # (the higher of the two ends of each range)
        ends = np.maximum(best.value[:-1], best.value[1:])
        assert np.all(room >= ends - 1e-9)
        assert np.all(best.short <= 1.1e-6)
        # From the ceiling's own variance on, close by, it is no higher
        near = at[1:, None] * np.array([1.0, 1.0 + 1e-7])
        close = family.above(best.taken(np.arange(1, at.size)), near)
        assert np.all(close <= 1e-4)


@pytest.mark.parametrize("law", LAWS)
def test_the_ceiling_past_a_variance(law):
    rng = np.random.default_rng(7)
    theta = np.geomspace(0.5, 1e4, 12)
    for _ in range(8):
        h, phi = lines(rng, 8)
        family = law(h)
        off = family.runs_off(phi)
        assert off is not None
        best = family.ceilings(np.tile(phi, (theta.size, 1)), theta)
        far = family.far(theta)
        assert np.all(np.diff(far) < 0)
        assert np.all(best.value <= off + far + 1e-9)


@pytest.mark.parametrize("law", LAWS)
def test_the_ceiling_at_0_near_0(law):
    """Its bound is close as well as above: to the second order."""
    n, A = np.array([3.0, 0.0, 6.0, 1.0]), np.array([2.0, 1.0, 4.0, 3.0])
    family = law(clusters(n, A))
    zero = family.ceilings(np.zeros((1, 1)), np.zeros(1))
    m = A * n.sum() / A.sum()
    slope = 0.5 * float(np.sum((n - m) ** 2 - n))
    if law is LogNormal:  # (its mean is not 1)
        slope = 0.5 * float(np.sum((n - m) ** 2 - m))
    for theta in (1e-5, 1e-4):
        rise = family.above(zero, np.array([[0.0, theta]]))[0, 0]
        assert abs(rise - max(slope * theta, 0.0)) < 100 * theta**2


@pytest.mark.parametrize("law", LAWS)
def test_two_peaks_and_which_is_higher(law):
    """Three systems with 200 events each say that systems are alike, small
    ones with two events each that they are not: the likelihood has a peak at
    no spread and another at a variance above 1."""
    theta = np.r_[0.0, np.geomspace(1e-4, 20.0, 400)]
    higher = []
    for small in (6, 9):
        n = [200] * 3 + [2] * small + [0] * 30
        A = [200] * 3 + [0.15] * (30 + small)
        family = law(clusters(n, A))
        start = np.full((theta.size, 1), np.log(sum(n) / sum(A)))
        best = family.ceilings(start, theta)
        value = best.value
        assert value[1] < value[0]
        # (the other peak: higher than both sides of it)
        side = int(np.searchsorted(theta, 0.5))
        inner = side + int(np.argmax(value[side:]))
        assert 0.8 < theta[inner] < 5.0
        assert value[inner] > value[1:].min() + 1
        higher.append(bool(value[inner] > value[0]))
        at = inner if higher[-1] else 0
        lower = 0 if higher[-1] else inner
        # From the lower peak it finds the higher; there it is the proof
        told = prove(family, best.phi[lower], theta[lower])
        assert told.gap is None and told.better is not None
        told = prove(family, best.phi[at], theta[at])
        if at == 0:
            assert told.gap is not None and told.gap <= 1e-6
        else:  # (a point of the grid, not the peak itself)
            assert told.gap is not None or told.better is not None
    assert higher == [False, True]


@pytest.mark.parametrize("law", LAWS)
def test_a_point_short_of_the_maximum_is_not_proven(law):
    rng = np.random.default_rng(11)
    h, phi = lines(rng, 12)
    family = law(h)
    theta = np.geomspace(0.05, 5.0, 300)
    best = family.ceilings(np.tile(phi, (theta.size, 1)), theta)
    k = int(np.argmax(best.value))
    for off in (0.8, 1.25):
        told = prove(family, best.phi[k], off * theta[k])
        assert told.gap is None
        assert told.better is not None


def test_every_event_at_the_end_of_its_watch_is_not_proven():
    """The shape can run off with a rate for each cluster: there may be no
    maximum, and nothing is said."""
    end = np.array([-0.5, 0.0, -0.2])
    windows = Windows(
        np.full(3, -np.inf),
        end,
        np.column_stack([np.ones(3), np.zeros(3)]),
        np.ones(3, dtype=int),
        np.arange(3),
    )
    h = Histories(np.array([3.0, end.sum()]), np.ones(3), windows)
    for law in (Gamma, LogNormal):
        assert law(h).runs_off(np.array([0.5, 1.5])) is None
        assert prove(law(h), np.array([0.5, 1.5]), 0.5).gap is None


def test_the_same_exposures_at_another_variance():
    h = clusters([1, 2], [1.0, 3.0])
    A = h.at(np.zeros((1, 1))).A
    for law in LAWS:
        family = law(h)
        at = [family.psi(A, np.array([[t]])).sum() for t in (0.3, 2.0, 0.3)]
        assert at[0] == at[2] != at[1]


def test_a_likelihood_too_large_to_tell_is_not_proven():
    h = clusters([4e6, 5e6], [4e6, 5e6])
    told = prove(Gamma(h), np.zeros(1), 0.0)
    assert told.gap is None and "rounding" in told.why

"""Every bound that the proofs of the shared frailty fits use, by itself:
members taken inside the region that it is about, and none of them above it.

A fit that is right says little of a ceiling that is wrong, so nothing here is
fitted. The likelihood of a member is written out again. The data have groups
of unequal size, counts above 1 and two causes, one of them without a shape.
The seeds were fixed before the results were seen."""

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

from surpyval.univariate.regression.frailty import _cox_variance_proof as cp
from surpyval.univariate.regression.frailty import _other_variance_proof as op
from surpyval.univariate.regression.frailty import _variance_proof as vp
from surpyval.univariate.regression.frailty.cox_frailty import _CoxFrailtyEM

LAWS = ("gamma", "lognormal", "inverse_gaussian")
SEEDS = range(6)


class Case:
    """Data, and the log-likelihood of any parameters and variance."""

    def __init__(self, seed):
        self.rng = rng = np.random.default_rng([2026122603, seed])
        G = int(rng.integers(3, 7))
        g = np.repeat(np.arange(G), rng.integers(1, 6, G))
        N = g.size
        n = rng.integers(1, 4, N).astype(float)
        cause = rng.integers(-1, 2, N)
        cause[:4] = 0, 1, 0, 1
        x = np.round(10 * rng.weibull(1.5, N), 3) + 0.001
        Z = rng.normal(size=(N, 1))
        one = np.arange(1)
        params = np.array([10.0, 1.5]), np.array([0.05])
        causes = [
            vp.Cause("Weibull", params[0], np.zeros(1), one),
            vp.Cause("Exponential", params[1], np.zeros(1), one),
        ]
        layout = vp.Layout(x, cause, n, Z, g, causes)
        self.atoms, self.phi = layout.atoms, layout.to_phi()
        self.none = vp.without(self.atoms, self.phi)
        assert np.isfinite(self.none.top[0])

    def log_likelihood(self, phi, theta, law):
        A = self.atoms
        b = phi[A.shape_at]
        H = np.zeros(A.G)
        np.add.at(H, A.group, np.exp(A.Y @ phi + A.offset))
        out = phi @ A.linear + A.shape_n @ np.log(b)
        return out + sum(psi(d, h, theta, law) for d, h in zip(A.D, H))

    def members(self, centre, S, count, reach, least=1e-3):
        """Parameters up to ``reach`` standard errors from ``centre``."""
        at = self.atoms.shape_at
        out = []
        while len(out) < count:
            z = self.rng.normal(size=S.shape[1])
            size = np.exp(self.rng.uniform(np.log(least), np.log(reach)))
            phi = centre + S @ (z * size / np.linalg.norm(z))
            if np.all(phi[at] > 0):
                out.append(phi)
        return out


V = np.linspace(-1.0, 1.0, 6001)


def psi(D, H, theta, law):
    """``log E[u^D exp(-u H)]``."""
    if theta == 0:
        return -H
    k = 1 / theta
    if law == "gamma":
        out = gammaln(D + k) - gammaln(k) - D * np.log(k)
        return out - (D + k) * np.log1p(H * theta)

    def logs(v):
        if law == "lognormal":
            prior = -0.5 * k * v**2
        else:
            prior = -0.5 * v - k * (np.cosh(v) - 1)
        return D * v - H * np.exp(v) + prior

    # the peak, and a trapezoid rule as wide as 50 below it
    v = 60 * V
    v = v[np.argmax(logs(v))] + 0.05 * V
    peak = v[np.argmax(logs(v))]
    top = logs(peak)
    ends = []
    for sign in (-1, 1):
        t = 1e-4
        while logs(peak + sign * t) > top - 50:
            t *= 1.2
        ends.append(peak + sign * t)
    v = np.linspace(*ends, 2001)
    total = logsumexp(logs(v)) + np.log(v[1] - v[0])
    return total + 0.5 * np.log(k / (2 * np.pi))


@pytest.fixture(params=SEEDS)
def case(request):
    return Case(request.param)


def _solved(case, nu):
    A = case.atoms
    start = case.none.phi.copy()
    start[:, A.levels] -= np.log(nu)
    return A.solve(start, A.D[None, :] + nu)


@pytest.mark.parametrize("nu", [0.03, 1.0, 40.0])
def test_the_ceiling_at_one_variance(case, nu):
    """Lemma 3 with the gamma's numbers: from the best point, and from points
    that are not the best, where the bound has work to do."""
    A = case.atoms
    best = _solved(case, nu)
    weight = A.D[None, :] + nu
    move = np.zeros(A.d)
    move[A.levels] = np.log(nu)
    rising = float(vp._rising(A.D, np.array([nu]))[0])
    tops = [float(best.top[0])]
    for phi in case.members(best.phi[0], best.S[0], 10, 0.3):
        off = A._terms(phi[None, :], weight, 1.0, False)
        tops.append(
            float(A._certified(phi[None, :], *off, np.arange(A.d)).top[0])
        )
    assert np.isfinite(tops).sum() > 5
    top = min(tops) + rising
    for phi in [
        best.phi[0],
        *case.members(best.phi[0], best.S[0], 60, 30.0),
    ]:
        value = case.log_likelihood(phi + move, 1 / nu, "gamma")
        assert value <= top + 1e-9


@pytest.mark.parametrize("nu", [0.0, 1.0])
def test_how_far_a_point_can_be_that_is_as_good(case, nu):
    """Every point no more than ``drop`` below the middle is within
    ``_radius`` of it, and past it the function only falls."""
    A = case.atoms
    found = case.none if nu == 0 else _solved(case, nu)
    weight = np.zeros((1, A.G)) if nu == 0 else A.D[None, :] + nu

    def value(phi):
        return A._terms(phi[None, :], weight, 1.0, nu == 0)[0][0]

    centre = case.members(found.phi[0], found.S[0], 1, 0.02, 0.01)[0]
    off = A._terms(centre[None, :], weight, 1.0, nu == 0)
    off = A._certified(centre[None, :], *off, np.arange(A.d))
    length, R = float(off.length[0]), float(off.R[0])
    for drop in (1e-6, 1e-2, 1.0):
        radius = vp._radius(drop, length, R)
        for _ in range(20):
            z = case.rng.normal(size=A.d)
            z = off.S[0] @ (z / np.linalg.norm(z))
            line = [centre + radius * k * z for k in (1.0, 1.5, 3.0, 10.0)]
            line = [value(p) for p in line if np.all(p[A.shape_at] > 0)]
            if line:
                assert line[0] <= off.value[0] - drop + 1e-10
                assert np.all(np.diff(line) < 0)
    for t in (1e-3, 0.1, 1.0, 5.0):
        z = case.rng.normal(size=A.d)
        p = centre + t * off.S[0] @ (z / np.linalg.norm(z))
        if np.all(p[A.shape_at] > 0):
            least = op._fall(t, length, R)
            assert value(p) <= off.value[0] - least + 1e-10


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("most, radius", [(1e-3, 0.05), (0.05, 0.5)])
def test_the_slope_next_to_no_frailty(case, law, most, radius):
    """``F`` is at least the slope in the variance everywhere in its ball and
    up to its variance."""
    A, phi, S = case.atoms, case.none.phi[0], case.none.S[0]
    if law == "gamma":
        F = vp._Slope(A, phi, S, most).within(radius)
    else:
        F = op._slope(A, law, phi, S, most, radius).within(radius)
    h = 1e-3 * most
    for p in case.members(phi, S, 12, radius, 0.3 * radius):
        for theta in (2 * h, 0.5 * most, most - 2 * h):
            up = case.log_likelihood(p, theta + h, law)
            down = case.log_likelihood(p, theta - h, law)
            assert (up - down) / (2 * h) <= F + 1e-4


@pytest.mark.parametrize("law", LAWS)
def test_nothing_is_higher_next_to_no_frailty(case, law):
    """What is said to hold up to some variance, for all parameters."""
    A, none = case.atoms, case.none
    room = 0.5
    if law == "gamma":
        target = float(none.value[0])
        most = 0.1 * 0.5 ** np.arange(24.0)
        near = vp._near_zero(A, none, most, target, room)
    else:
        near = op._beside_none(A, law, none, room)
    assert near is not None
    theta, top = near
    for p in [none.phi[0], *case.members(none.phi[0], none.S[0], 40, 5.0)]:
        for t in (0.0, 0.1 * theta, 0.5 * theta, theta):
            assert case.log_likelihood(p, t, law) <= top + 1e-9


def test_a_variance_without_end(case):
    """``P(0)``, and where it says that the lognormal is below a number."""
    A = case.atoms
    endless = vp._endless(A, case.phi)
    if not np.isfinite(endless):
        assert op._lognormal_end(A, case.phi, 0.0) is None
        return
    found = _solved(case, 1e-3)
    with_failure = A.D > 0
    for phi in case.members(found.phi[0], found.S[0], 80, 30.0):
        H = np.bincount(A.group, np.exp(A.Y @ phi + A.offset))
        limit = phi @ A.linear + A.shape_n @ np.log(phi[A.shape_at])
        limit -= A.D[with_failure] @ np.log(H[with_failure])
        assert limit <= endless + 1e-9
    profile = op._Profile(A, "lognormal", case.none.phi[0])
    for best in float(case.none.value[0]) + np.array([-5.0, 0.0, 5.0]):
        low = op._lognormal_end(A, case.phi, best)
        for nu in low * np.array([1.0, 0.1]):
            centre = profile.solve(nu, case.none.phi[0])
            for phi in [
                centre,
                *case.members(centre, case.none.S[0], 5, 5.0),
            ]:
                value = case.log_likelihood(phi, 1 / nu, "lognormal")
                assert value <= best + 1e-9


@pytest.mark.parametrize("law", ["lognormal", "inverse_gaussian"])
@pytest.mark.parametrize("nu", [1e-4, 0.05, 1.0, 60.0])
def test_the_other_ceilings_at_one_variance(case, law, nu):
    """The planes, with the integrals behind them."""
    A = case.atoms
    profile = op._Profile(A, law, case.none.phi[0])
    top = profile.at(nu)
    centre = profile.solved[nu].copy()
    if law == "inverse_gaussian":
        centre[A.levels] -= np.log(nu)
    if not np.isfinite(top):
        assert nu < 0.01, "the ceiling is lost at a common variance"
        return
    spread = case.none.S[0]
    for phi in [centre, *case.members(centre, spread, 25, 10.0)]:
        assert case.log_likelihood(phi, 1 / nu, law) <= top + 1e-8


def test_the_chord_and_the_tangent(case):
    """Each known part with convex functions whose ends are known: never
    above the ceiling between them, for the variance and for its square."""
    rng, D = case.rng, case.atoms.D
    G = float(D.size)
    parts = [
        (vp._rising_part(D), lambda s: float(vp._rising(D, s)[0])),
        (
            cp.known_part(D),
            lambda s: float(cp.known_part(D).value(s)[0]),
        ),
        (
            vp.Known(
                lambda s: 0.5 * G * np.log(s),
                lambda s: 0.5 * G / s,
                lambda s: 0.0 * s,
            ),
            lambda s: float(0.5 * G * np.log(s[0])),
        ),
        (
            vp.Known(
                lambda s: G * np.sqrt(s),
                lambda s: 0.5 * G / np.sqrt(s),
                lambda s: 0.0 * s,
            ),
            lambda s: float(G * np.sqrt(s[0])),
        ),
    ]
    slopes, levels = rng.normal(0, 5, 6), rng.normal(0, 5, 6)

    def convex(s):
        return np.max(slopes * s + levels)

    for known, value in parts:
        for low in (0.0, 0.01, 1.0, 50.0):
            high = low * float(rng.uniform(1.01, 20)) + 0.1
            ends = np.array([low]), np.array([high])
            tops = vp.cell_tops(
                known,
                *ends,
                *(np.array([convex(end[0])]) for end in ends),
            )
            for s in np.linspace(low + 1e-6, high, 60):
                assert value(np.array([s])) + convex(s) <= tops[0] + 1e-10


# -- the Cox fit with a gamma frailty ----------------------------------------


class CoxCase:
    """Data, and the criterion's bracket written out again."""

    def __init__(self, seed, ties):
        self.rng = rng = np.random.default_rng([2026122604, seed])
        G = int(rng.integers(3, 7))
        g = np.repeat(np.arange(G), rng.integers(2, 6, G))
        N = g.size
        x = rng.integers(1, 9, N).astype(float)
        c = (rng.random(N) < 0.3).astype(int)
        c[:3] = 0
        n = rng.integers(1, 4, N).astype(float)
        Z = rng.normal(size=(N, 1))
        if seed % 2:
            # (groups that are the same)
            x, c, n, Z = (np.concatenate([a, a]) for a in (x, c, n, Z))
            g, G = np.concatenate([g, g + G]), 2 * G
            N = g.size
        Z = Z - (n @ Z) / n.sum()
        self.data = x, c, n, Z[:, 0], g, ties
        self.em = _CoxFrailtyEM(x, Z, c, n, g, G, ties)
        self.beta, neg_pl = self.em.m_step(np.zeros(1), np.zeros(N))
        self.none = -neg_pl
        self.r = self.em.D - self.em.group_hazard(self.beta, np.zeros(N))

    def partial(self, beta, omega):
        x, c, n, z, g, ties = self.data
        eta = z * beta + omega[g]
        out = 0.0
        for t in np.unique(x[c == 0]):
            dead = (x == t) & (c == 0)
            # (n units of a row are so many tied failures)
            d = int(n[dead].sum())
            out += n[dead] @ eta[dead]
            all_ = np.sum((n * np.exp(eta))[x >= t])
            tied = np.sum((n * np.exp(eta))[dead])
            for k in range(d):
                less = k / d if ties == "efron" else 0.0
                out -= np.log(all_ - less * tied)
        return out

    def bracket(self, beta, omega, nu):
        value = self.partial(beta, omega)
        return value - nu * np.sum(np.expm1(omega) - omega)


@pytest.fixture(
    params=[(s, t) for s in range(4) for t in ("efron", "breslow")]
)
def cox(request):
    return CoxCase(*request.param)


def test_the_cox_partial_likelihood_is_the_fits(cox):
    zero = np.zeros(cox.em.G)
    np.testing.assert_allclose(
        cox.partial(cox.beta[0], zero), cox.none, atol=1e-9
    )


@pytest.mark.parametrize("nu", [0.05, 1.0, 50.0])
def test_the_cox_ceiling_at_one_variance(cox, nu):
    solver = cp._Solver(cox.em)
    cox.em.cox_beta = cox.beta
    top = solver.solve(nu)[1]
    if not np.isfinite(top):
        pytest.skip("nothing is said at this variance")
    beta, log_u = solver.state[nu]
    for _ in range(200):
        size = np.exp(cox.rng.uniform(np.log(1e-3), np.log(5.0)))
        b = beta[0] + size * cox.rng.normal()
        w = log_u + size * cox.rng.normal(size=log_u.size)
        assert cox.bracket(b, w, nu) <= top + 1e-10
        # and a point that is not the best has a ceiling as good
        if size < 0.05:
            f, jac = cox.em.partial_likelihood(w[cox.em.inv])
            at = np.array([b])
            value = -f(at) - nu * float(np.sum(np.expm1(w) - w))
            off = solver.top(nu, at, w, value, jac)[1]
            assert cox.bracket(beta[0], log_u, nu) <= off + 1e-10


def test_the_cox_ceiling_without_end(cox):
    """``P(0)``: over the coefficients and any effects of the groups."""
    top = cp._free_groups(cox.em, cox.beta)
    solver = cp._Solver(cox.em)
    cox.em.cox_beta = cox.beta
    solver.solve(1e-2)
    beta, log_u = solver.state.get(1e-2, (cox.beta, np.zeros(cox.em.G)))
    for _ in range(200):
        size = np.exp(cox.rng.uniform(np.log(1e-3), np.log(5.0)))
        b = beta[0] + size * cox.rng.normal()
        w = log_u + size * cox.rng.normal(size=log_u.size)
        assert cox.partial(b, w) <= top + 1e-10


def test_the_plane_at_the_cox_fit_without_a_frailty(cox):
    """Theorem 12, and what it says of every small variance."""
    D, r = cox.em.D, cox.r
    known = cp.known_part(D)
    limit = cox.none + 0.5
    first, top = cp._beside_none(known, D, r, cox.none, limit)
    assert np.isfinite(first) and top <= limit
    for nu in first * np.array([1.0, 1.7, 10.0, 1e3]):
        C = float(known.value(np.array([nu]))[0])
        plane = cox.none + np.sum((nu + r) * np.log1p(r / nu) - r)
        for _ in range(40):
            size = np.exp(cox.rng.uniform(np.log(1e-4), 0.0))
            b = cox.beta[0] + size * cox.rng.normal()
            w = np.log1p(r / nu) + size * cox.rng.normal(size=r.size)
            value = cox.bracket(b, w, nu)
            assert value <= plane + 1e-9
            assert value + C <= top + 1e-9

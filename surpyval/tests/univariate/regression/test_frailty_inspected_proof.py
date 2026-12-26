"""The proof that a frailty fit with units inspected is the maximum
(``frailty/_inspected_variance_proof.py``): each bound by itself, with members
taken inside its region and their likelihood worked out by scipy or in closed
form, and then whole fits. The seeds were fixed before the results were seen.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammaln

import surpyval as sp
from surpyval.univariate.regression.frailty import (
    _inspected_variance_proof as iv,
)
from surpyval.univariate.regression.frailty import _on_request
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

LAWS = ("gamma", "lognormal")


class Case:
    def __init__(self, seed, shaped=True):
        self.rng = rng = np.random.default_rng([2026122612, seed])
        G = int(rng.integers(3, 6))
        inv = np.repeat(np.arange(G), rng.integers(1, 5, G))
        N = inv.size
        kind = rng.choice([0, 1, -1, 2], N, p=[0.2, 0.2, 0.2, 0.4])
        kind[:3] = 0, 1, 2
        low = np.round(10 * rng.weibull(1.5, N), 1) + 0.1
        high = low + rng.integers(1, 6, N)
        low = np.where(kind == -1, 0.0, low)
        high = np.where(kind == 0, low, np.where(kind == 1, np.inf, high))
        n = rng.integers(1, 3, N).astype(float)
        Z = rng.normal(size=(N, 1))
        self.data = iv.Data(low, high, n, Z, inv, shaped)
        self.rows = low, high, n, Z, inv
        self.shaped = shaped
        self.free = np.arange(self.data.d)
        params = [10.0, 1.5] if shaped else [0.1]
        phi = self.data.to_phi(np.array(params), np.zeros(1))
        self.none = self.data.solve(phi, None, "gamma", self.free)
        self.top = self.data.top(self.none, None, "gamma", self.free)
        assert np.isfinite(self.top[1])

    def group(self, phi, g, u):
        """A group's likelihood given its frailty, from the fit's own
        parameters."""
        low, high, n, Z, inv = self.rows
        params, beta = self.data.from_phi(phi)[0]
        out = 1.0

        def H(x, i):
            base = (
                (x / params[0]) ** params[1]
                if self.shaped
                else (x * params[0])
            )
            return base * np.exp(Z[i] @ beta)

        for i in np.flatnonzero(inv == g):
            if low[i] == high[i]:
                h = u * H(low[i], i)
                part = h * np.exp(-h) * (params[1] if self.shaped else 1.0)
            else:
                part = np.exp(-u * H(low[i], i))
                if np.isfinite(high[i]):
                    part -= np.exp(-u * H(high[i], i))
            out *= part ** n[i]
        return out

    def log_likelihood(self, phi, theta, law):
        if theta == 0:
            return sum(
                np.log(self.group(phi, g, 1.0)) for g in range(self.data.G)
            )
        return sum(
            np.log(mean(lambda u, g=g: self.group(phi, g, u), theta, law))
            for g in range(self.data.G)
        )

    def members(self, centre, S, count, reach):
        out = []
        while len(out) < count:
            z = self.rng.normal(size=S.shape[0])
            size = np.exp(self.rng.uniform(np.log(0.01), np.log(reach)))
            phi = centre + S @ (z * size / np.linalg.norm(z))
            if self.data.inside(phi):
                out.append(phi)
        return out


def mean(f, theta, law):
    """``E f(u)``, by ``quad`` over the log frailty."""
    k = 1 / theta
    if law == "gamma":
        known = k * np.log(k) - gammaln(k)

        def density(w):
            return np.exp(known + k * (w - np.exp(w)))

        ends = -min(45 / k + 12 / np.sqrt(k), 650.0), 9 / np.sqrt(k) + 2
    else:

        def density(w):
            return np.exp(-0.5 * k * w**2) * np.sqrt(k / (2 * np.pi))

        ends = -9.5 / np.sqrt(k), 9.5 / np.sqrt(k)
    cuts = np.linspace(*ends, 13)
    return sum(
        quad(
            lambda w: f(np.exp(w)) * density(w), a, b, epsabs=0, epsrel=1e-11
        )[0]
        for a, b in zip(cuts[:-1], cuts[1:])
    )


@pytest.fixture(params=[(0, True), (1, True), (2, False), (3, True)])
def case(request):
    return Case(*request.param)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("theta", [0.0, 0.02, 0.7, 6.0])
def test_the_likelihood_and_its_slopes(case, law, theta):
    data = case.data
    nu = 1 / theta if theta else None
    S = case.top[2]
    for phi in case.members(case.none, S, 3, 2.0):
        value, slope, info, _ = data.terms(phi, nu, law)
        # (a failure's age is in the likelihood of neither)
        np.testing.assert_allclose(
            value, case.log_likelihood(phi, theta, law), rtol=1e-9
        )
        h = 1e-5
        for j, step in enumerate(h * np.eye(data.d)):
            up, down = (data.terms(phi + s * step, nu, law) for s in (1, -1))
            np.testing.assert_allclose(
                (up[0] - down[0]) / (2 * h), slope[j], atol=1e-5, rtol=1e-5
            )
            np.testing.assert_allclose(
                -(up[1] - down[1]) / (2 * h), info[j], atol=1e-4, rtol=1e-4
            )


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("nu", [0.1, 1.0, 50.0])
def test_the_ceiling_at_one_variance(case, law, nu):
    data = case.data
    phi = data.solve(case.none, nu, law, case.free)
    value, top, S = data.top(phi, nu, law, case.free)
    assert np.isfinite(top) and top - value < 1e-7
    for p in [phi, *case.members(phi, S, 8, 5.0)]:
        assert case.log_likelihood(p, 1 / nu, law) <= top + 1e-8


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("theta", [1e-4, 2e-3, 0.02])
def test_the_mean_next_to_a_variance_of_0(case, law, theta):
    """Theorem 19a, at a point and over a simplex: each group's mean between
    its two bounds."""
    data, S = case.data, case.top[2]
    simplex = case.none + 0.05 * np.vstack([np.eye(data.d), -np.ones(data.d)])
    simplex = case.none + (simplex - case.none) @ S.T
    mixes = case.rng.dirichlet(np.ones(data.d + 1), 3)
    for corners, inside in (
        (case.none[None, :], case.none[None, :]),
        (simplex, mixes @ simplex),
    ):
        x, y = iv._taylor(data, law, corners, theta)
        for phi in inside:
            for t in (theta, 0.3 * theta):
                for g in range(data.G):
                    share = mean(
                        lambda u, g=g, phi=phi: case.group(phi, g, u), t, law
                    ) / case.group(phi, g, 1.0)
                    assert t * y[g] - 1e-10 <= share - 1 <= t * x[g] + 1e-10


def test_the_eighth_moment_and_the_tails():
    for theta in (0.01, 0.3, 2.0):
        by = 105 + 2380 * theta + 7308 * theta**2 + 5040 * theta**3
        found = mean(lambda u: (u - 1) ** 8, theta, "gamma")
        np.testing.assert_allclose(found, by * theta**4, rtol=1e-6)
        for r in (0.1, 0.5, 0.9):
            for law in LAWS:

                def out(u, law=law, r=r):
                    t = u - 1 if law == "gamma" else np.log(u)
                    return float(abs(t) > r)

                wide = 1 + r if law == "gamma" else 1.0
                most = 2 * np.exp(-(r**2) / (2 * theta * wide))
                assert mean(out, theta, law) <= most + 1e-4


@pytest.mark.parametrize("delta", [1e-6, 1e-2, 0.5])
def test_the_simplex_that_the_best_cannot_leave(case, delta):
    """On its faces and past them the log-likelihood without a frailty is at
    least ``delta`` lower."""
    data, phi, S = case.data, case.none, case.top[2]
    corners = iv._simplex(data, phi, S, delta)
    if corners is None:
        assert delta > 0.1
        return
    value = data.terms(phi, None, "gamma")[0]
    for k in range(data.d + 1):
        face = np.delete(corners, k, axis=0)
        for mix in case.rng.dirichlet(np.ones(data.d), 10):
            p = mix @ face
            for far in (1.0, 1.5, 4.0):
                q = phi + far * (p - phi)
                if data.inside(q):
                    there = data.terms(q, None, "gamma")[0]
                    assert there <= value - delta * (1 - 1e-6) + 1e-12


@pytest.mark.parametrize("law", LAWS)
def test_nothing_is_higher_next_to_no_frailty(case, law):
    value, top, S = case.top
    near = iv._beside_none(case.data, law, case.none, top, S, 0.2)
    assert near is not None
    theta, most = near
    for t in (0.3 * theta, theta):
        best = case.data.solve(case.none, 1 / t, law, case.free)
        for p in [best, case.none, *case.members(case.none, S, 8, 3.0)]:
            assert case.log_likelihood(p, t, law) <= most + 1e-9


@pytest.mark.parametrize("law", LAWS)
def test_a_variance_without_end(case, law):
    value = case.top[0]
    ends = [
        iv._end(case.data, law, case.none, value + more)
        for more in (-3.0, 0.0, 3.0)
    ]
    if ends[0] is None:
        assert ends[1:] == [None, None]
        return
    assert np.all(np.diff(ends) >= 0)
    for more, nu in zip((-3.0, 0.0, 3.0), ends):
        # (as far as quad goes)
        nu = max(nu, 0.02) if nu > 0.02 else nu
        if nu < 0.02:
            continue
        phi = case.data.solve(case.none, nu, law, case.free)
        for p in [phi, *case.members(phi, case.top[2], 4, 4.0)]:
            assert case.log_likelihood(p, 1 / nu, law) <= value + more


def sample(seed):
    rng = np.random.default_rng([2026122613, seed])
    G, m = int(rng.integers(3, 8)), int(rng.integers(2, 5))
    g = np.repeat(np.arange(G), m)
    theta = rng.choice([0, 0.5, 1.5])
    u = rng.gamma(1 / theta, theta, G)[g] if theta else 1.0
    k = int(rng.integers(0, 2))
    Z = rng.normal(size=(G * m, k))
    x = 10 * (rng.exponential(1, G * m) / u) ** 0.6
    low = np.floor(x / 4) * 4
    high, c = low + 4, np.full(G * m, 2)
    known = rng.random(G * m) < 0.3
    low[known] = high[known] = x[known]
    c[known] = 0
    dist = sp.Exponential if seed % 4 == 3 else sp.Weibull
    fitter = FrailtyFitter.create(dist, LAWS[seed % 2])
    return fitter, np.column_stack([low, high]), (Z if k else None), c, g


@pytest.mark.parametrize("seed", range(8))
def test_whole_fits(seed):
    """What is proven, no other variance beats; and a point a little off the
    fit is not proven, or by a gap that says how far off it is."""
    fitter, x, Z, c, g = sample(seed)
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    check = model.maximum_check()
    assert model.maximum != "verified"
    if check.status != "proven":
        assert check.status in ("exists", "not known")
        return
    assert check.gap <= PROVEN_WITHIN and check.maximum_exists is True
    data = model._fit_data
    k, p = fitter.k_dist, model.beta.size
    nat = np.r_[model.dist_params, model.beta, model.theta]
    neg_ll = fitter._neg_ll_of(nat, data, p)
    rng = np.random.default_rng([2026122614, seed])
    for _ in range(300):
        at = nat * np.exp(
            rng.normal(0, rng.choice([1e-3, 0.03, 0.3]), k + p + 1)
        )
        if rng.random() < 0.3:
            at[-1] = np.exp(rng.uniform(-5, 2))
        assert fitter._neg_ll_of(at, data, p) >= neg_ll - check.gap - 1e-7
    for off in (1e-4, 1e-2):
        at = nat.copy()
        at[0] *= 1 + off
        short = fitter._neg_ll_of(at, data, p) - neg_ll
        found = fitter._prove(at, data, in_fit=False)
        assert found.gap is None or found.gap >= short - 1e-9


def test_most_fits_are_proven():
    proven = 0
    for seed in range(100, 112):
        fitter, x, Z, c, g = sample(seed)
        model = fitter.fit(x, Z=Z, c=c, groups=g)
        proven += _on_request.prove(model).gap is not None
    assert proven >= 9

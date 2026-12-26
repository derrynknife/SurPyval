"""The proof that a shared gamma frailty fit is the maximum
(``frailty/_variance_proof.py``), against a search that shares no code with
it: the likelihood written out again, its best value worked out at each of
many variances. The seeds were fixed before the results were seen."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import gammaln

from surpyval import (
    CompetingRisksFrailty,
    Exponential,
    ExponentialFrailty,
    Weibull,
    WeibullFrailty,
    from_dict,
)
from surpyval.univariate.regression.frailty import _variance_proof as vp
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

#: The variances the separate search tries
THETAS = np.r_[0.0, np.geomspace(1e-5, 300.0, 40)]


def sample(seed, part=1):
    """A small sample of 2 to 8 groups, of any kind: with and without a
    frailty, censoring, and covariates of a unit or of a group."""
    rng = np.random.default_rng([part, seed])
    G, m = int(rng.integers(2, 9)), int(rng.integers(2, 7))
    theta = float(rng.choice([0, 0.3, 1, 4]))
    k = int(rng.integers(0, 3))
    g = np.repeat(np.arange(G), m)
    u = rng.gamma(1 / theta, theta, G) if theta else np.ones(G)
    Z = rng.normal(size=(G * m, k))
    if k and rng.random() < 0.4:
        Z[:, 0] = rng.normal(size=G)[g]
    risk = u[g] * np.exp(Z @ np.full(k, 0.5))
    x = (rng.exponential(1, G * m) / risk) ** (1 / rng.choice([0.7, 1.5, 4]))
    x = np.round(10 * x, 3) + 0.001
    end = np.quantile(x, rng.choice([0.5, 0.8, 1]))
    c = (x > end).astype(int)
    fitter = WeibullFrailty if rng.random() < 0.6 else ExponentialFrailty
    return fitter, np.minimum(x, end), (Z if k else None), c, g


def log_likelihood(v, theta, x, Z, c, g, shaped):
    """The marginal log-likelihood at ``v``: the log rate, the log shape
    where there is one, and the coefficients."""
    b = np.exp(v[1]) if shaped else 1.0
    beta = v[1 + shaped :]
    log_H = v[0] + b * np.log(x) + (0.0 if Z is None else Z @ beta)
    H = np.bincount(g, weights=np.exp(log_H))
    D = np.bincount(g, weights=(c == 0))
    out = np.sum((np.log(b) - np.log(x) + log_H)[c == 0])
    if theta == 0:
        return out - H.sum()
    k = 1 / theta
    return out + np.sum(
        gammaln(D + k)
        - gammaln(k)
        - D * np.log(k)
        - (D + k) * np.log1p(theta * H)
    )


def highest(x, Z, c, g, shaped):
    """The highest log-likelihood found at any of :data:`THETAS`."""
    size = 1 + shaped + (0 if Z is None else Z.shape[1])
    start = np.zeros(size)
    start[0] = np.log((c == 0).sum() / x.sum())
    best = -np.inf
    for theta in THETAS:

        def f(v, theta=theta):
            with np.errstate(all="ignore"):
                out = -log_likelihood(v, theta, x, Z, c, g, shaped)
            return out if np.isfinite(out) else 1e30

        res = minimize(f, start, method="BFGS")
        start = res.x
        best = max(best, -res.fun)
    return best


@pytest.mark.parametrize("seed", range(500, 530))
def test_nothing_is_higher_than_a_verified_fit(seed):
    fitter, x, Z, c, g = sample(seed)
    try:
        model = fitter.fit(x, Z=Z, c=c, groups=g)
    except NoFiniteMaximumError:
        return
    if model.maximum != "verified":
        assert model.maximum_gap is None
        return
    assert 0 < model.maximum_gap <= PROVEN_WITHIN
    top = highest(x, Z, c, g, fitter is WeibullFrailty)
    assert top <= -model._neg_ll + model.maximum_gap + 1e-9


def test_most_fits_are_proven():
    states = []
    for seed in range(500, 560):
        fitter, x, Z, c, g = sample(seed)
        try:
            states.append(fitter.fit(x, Z=Z, c=c, groups=g).maximum)
        except NoFiniteMaximumError:
            pass
    assert states.count("verified") >= 0.9 * len(states)


def test_the_higher_of_two_peaks():
    """The log-likelihood of this sample has a peak at a variance of 0.922
    and a higher one, by 0.042, without a frailty. The search starts nearer
    to the first."""
    fitter, x, Z, c, g = sample(315)
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    assert model.theta == 0 and model.maximum == "verified"
    shaped = fitter is WeibullFrailty

    def best_at(theta):
        start = np.r_[
            -model.dist_params[1] * np.log(model.dist_params[0]),
            np.log(model.dist_params[1]),
            model.beta,
        ]
        res = minimize(
            lambda v: -log_likelihood(v, theta, x, Z, c, g, shaped),
            start,
            method="BFGS",
        )
        return -res.fun

    none, dip, peak, past = (best_at(t) for t in (0.0, 0.1, 0.922, 5.0))
    assert dip < peak - 1e-3 and past < peak
    np.testing.assert_allclose(none - peak, 0.0421517, atol=1e-6)
    np.testing.assert_allclose(-model._neg_ll, none, atol=1e-8)


def layout_of(model):
    data = model._fit_data
    causes = [
        vp.Cause(
            model.dist.name,
            model.dist_params,
            model.beta,
            np.arange(model.beta.size),
        )
    ]
    died = np.where(data["c"] == 0, 0, -1)
    return vp.Layout(
        data["x"], died, data["w"], data["Z"], data["inv"], causes
    )


@pytest.mark.parametrize("seed", [501, 505, 511])
def test_the_chords_lie_above_the_profile(seed):
    """Between two solved variances the profile is below the ceiling, at a
    hundred variances in each of a few wide intervals."""
    fitter, x, Z, c, g = sample(seed)
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    layout = layout_of(model)
    atoms, phi = layout.atoms, layout.to_phi()

    def solved(nu):
        start = np.repeat(phi[None, :], nu.size, axis=0)
        start[:, atoms.levels] -= np.log(nu)[:, None]
        return atoms.solve(start, atoms.D[None, :] + nu[:, None])

    nu = np.array([0.05, 0.3, 1.0, 4.0, 30.0])
    P = solved(nu).top
    tops = vp.cell_tops(
        vp._rising_part(atoms.D), nu[:-1], nu[1:], P[:-1], P[1:]
    )
    for low, high, top in zip(nu[:-1], nu[1:], tops):
        inside = np.geomspace(low, high, 100)
        profile = solved(inside).value + vp._rising(atoms.D, inside)
        assert np.all(profile <= top + 1e-12)


@pytest.mark.parametrize("seed", [501, 502, 503, 505])
def test_a_point_off_the_maximum_is_not_proven(seed):
    fitter, x, Z, c, g = sample(seed)
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    assert model.maximum == "verified"
    layout = layout_of(model)
    phi = layout.to_phi()
    phi[0] += 0.01
    found = vp.ceiling(layout.atoms, phi, model.theta)
    assert found.gap is None


@pytest.mark.parametrize("seed", range(560, 580))
def test_the_gap_covers_how_far_a_point_is_short(seed):
    """Moved a little off the maximum a point can still be proven, but its
    gap is then as large as what it is short by, whichever variance the
    ceiling is highest at. (The intervals next to a variance of 0 were left
    out of it.)"""
    fitter, x, Z, c, g = sample(seed)
    try:
        model = fitter.fit(x, Z=Z, c=c, groups=g)
    except NoFiniteMaximumError:
        return
    if model.maximum != "verified":
        return
    layout = layout_of(model)
    atoms, phi = layout.atoms, layout.to_phi()
    rng = np.random.default_rng([4, seed])
    top = vp.ceiling(atoms, phi, model.theta)
    for size in (1e-6, 1e-5, 1e-4, 3e-4, 1e-3):
        moved = phi + size * rng.normal(size=phi.size)
        found = vp.ceiling(atoms, moved, model.theta)
        if found.gap is not None:
            assert found.gap >= top.at - found.at - 1e-11
            assert found.gap <= PROVEN_WITHIN


def test_a_saved_model_keeps_its_proof():
    fitter, x, Z, c, g = sample(501)
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    again = from_dict(model.to_dict())
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap


def test_what_is_not_proven():
    """Fits of other kinds say so."""
    fitter, x, Z, c, g = sample(501)
    for family in ("lognormal", "inverse_gaussian", "positive_stable"):
        model = FrailtyFitter.create(Weibull, family).fit(
            x, Z=Z, c=c, groups=g
        )
        assert model.maximum == "not proven" and model.maximum_gap is None


# -- failures together at the last age of every group ------------------------

TIED = dict(x=[3.0, 5, 7, 11, 20], n=[2, 2, 1, 3, 2], groups=[0, 1, 2, 3, 4])


@pytest.mark.parametrize("family", ["gamma", "lognormal", "positive_stable"])
def test_tied_failures_are_refused(family):
    fitter = FrailtyFitter.create(Weibull, family)
    with pytest.raises(NoFiniteMaximumError, match="4 groups have two or"):
        fitter.fit(**TIED)


@pytest.mark.parametrize("family", ["gamma", "lognormal", "positive_stable"])
def test_their_likelihood_grows_without_end(family):
    """Along the path of the proof it passes every value: it grows by
    ``5 ln b``, for ten failures in five groups."""
    fitter = FrailtyFitter.create(Weibull, family)
    x, n = np.array(TIED["x"]), np.array(TIED["n"], dtype=float)
    # (a unit of a group without a failure beside them)
    x, n = np.r_[x, 9.0], np.r_[n, 1.0]
    data = {
        "x": x,
        "c": np.r_[np.zeros(5), 1].astype(int),
        "w": n,
        "Z": np.zeros((6, 0)),
        "inv": np.arange(6),
    }
    values = []
    shapes = np.array([20.0, 40.0, 80.0])
    for b in shapes:
        theta = {"gamma": b, "lognormal": b**2, "positive_stable": 1 - 1 / b}
        nat = np.array([2.0, b, theta[family]])
        values.append(-fitter._neg_ll_of(nat, data, 0))
    rises = np.diff(values) / np.diff(np.log(shapes))
    assert np.all(rises > 4.0) and np.all(rises < 5.5)


def test_failures_at_one_age_keep_their_own_message():
    with pytest.raises(NoFiniteMaximumError, match="every failure is at the"):
        WeibullFrailty.fit([5, 5, 3], c=[0, 0, 1], groups=[0, 0, 1])


def test_what_is_left_of_tied_failures():
    """One group whose failures are not together, or one failure for each
    group, is not refused, nor is an Exponential baseline."""
    ExponentialFrailty.fit(**TIED)
    x, n = [3.0, 5, 7, 11, 20, 2], [2, 2, 1, 3, 2, 1]
    WeibullFrailty.fit(x, n=n, groups=[0, 1, 2, 3, 4, 4])
    assert (
        vp.tied_at_the_end(
            np.array(x), np.ones(6, bool), np.ones(6), np.arange(6)
        )
        == 0
    )


# -- several causes -----------------------------------------------------------


def causes_sample(seed):
    rng = np.random.default_rng([2, seed])
    G, m = int(rng.integers(4, 10)), int(rng.integers(3, 6))
    g = np.repeat(np.arange(G), m)
    u = rng.gamma(1.5, 1 / 1.5, G)[g]
    Z = rng.normal(size=(G * m, 1))
    lives = np.column_stack(
        [
            10 * (rng.exponential(1, G * m) / (u * np.exp(b * Z[:, 0]))) ** a
            for a, b in ((0.5, 0.6), (0.9, -0.3))
        ]
    )
    x = np.round(lives.min(axis=1), 3) + 0.001
    e = np.array(["wear", "shock"], dtype=object)[lives.argmin(axis=1)]
    end = np.quantile(x, 0.9)
    e[x > end] = None
    return np.minimum(x, end), Z, e, g


@pytest.mark.parametrize("seed", range(6))
def test_competing_risks(seed):
    x, Z, e, g = causes_sample(seed)
    model = CompetingRisksFrailty.fit(
        x, Z, e, groups=g, distribution=[Weibull, Exponential][seed % 2]
    )
    assert model.maximum == "verified"
    assert 0 < model.maximum_gap <= PROVEN_WITHIN
    assert from_dict(model.to_dict()).maximum_gap == model.maximum_gap
    # Nothing higher from other starts
    lik = model._lik
    at = model.params[: lik.size].copy()
    positive = lik.positive()
    rng = np.random.default_rng([3, seed])

    def f(v):
        w = np.array(v)
        w[positive] = np.exp(w[positive])
        with np.errstate(all="ignore"):
            out = float(lik.neg_ll(w))
        return out if np.isfinite(out) else 1e30

    at[-1] = max(at[-1], 1e-6)
    at[positive] = np.log(at[positive])
    for _ in range(4):
        res = minimize(f, at + rng.normal(size=at.size), method="BFGS")
        assert -res.fun <= -model._neg_ll + model.maximum_gap + 1e-9


def test_competing_risks_tied():
    x = [3.0, 3, 5, 5, 7]
    e = ["a", "b", "a", "a", "b"]
    with pytest.raises(NoFiniteMaximumError, match="2 groups have two or"):
        CompetingRisksFrailty.fit(x, None, e, groups=[0, 0, 1, 1, 2])


def test_late_entry_is_not_proven():
    x, Z, e, g = causes_sample(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CompetingRisksFrailty.fit(x, Z, e, groups=g, tl=x * 0.1)
    assert model.maximum != "verified" and model.maximum_gap is None


# -- late entry ---------------------------------------------------------------


def entered(seed):
    """A few groups with one failure a unit, first watched late."""
    rng = np.random.default_rng([41, seed])
    G, m = int(rng.integers(2, 6)), int(rng.integers(1, 4))
    g = np.repeat(np.arange(G), m)
    x = rng.exponential(10, G * m) * np.exp(rng.normal(0, 1.2, G))[g]
    x = np.round(x, 2) + 0.01
    tl = np.round(x * rng.random(G * m) ** rng.choice([0.2, 1]), 2)
    return x, tl, g


def test_constant_hazards_with_entry_by_units():
    """The likelihood holds nothing but the times watched, and the proof is
    that of those."""
    x, tl, g = entered(172)
    model = ExponentialFrailty.fit(x, groups=g, tl=tl, entry_selects="units")
    plain = ExponentialFrailty.fit(x - tl, groups=g)
    assert model.maximum == plain.maximum == "verified"
    np.testing.assert_allclose(model.theta, plain.theta, atol=1e-6)
    np.testing.assert_allclose(model._neg_ll, plain._neg_ll, atol=1e-9)
    # A Weibull's holds the ages too, and is not proven
    model = WeibullFrailty.fit(x, groups=g, tl=tl, entry_selects="units")
    assert model.maximum == "not proven"


def test_two_peaks_with_entry_by_groups():
    """The log-likelihood has a peak at a variance of 0.638, where the search
    stops, and one 0.411 higher without a frailty."""
    x, tl, g = entered(40)
    model = ExponentialFrailty.fit(x, groups=g, tl=tl, entry_selects="groups")
    assert model.theta == 0 and model.maximum == "not proven"
    np.testing.assert_allclose(model._neg_ll, 15.707385, atol=1e-5)
    data = model._fit_data

    def at(theta):
        """The best over the rate, from a scan of it."""
        rates = np.geomspace(1e-4, 1e3, 4000)
        return max(
            -ExponentialFrailty._neg_ll_of(np.array([r, theta]), data, 0)
            for r in rates
        )

    dip, peak, past = at(0.3), at(0.638), at(1.5)
    assert dip < peak - 1e-3 and past < peak - 1e-3
    np.testing.assert_allclose(-model._neg_ll - peak, 0.411, atol=1e-3)

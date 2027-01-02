"""The proof that a Cox fit with a gamma frailty is the maximum over the
variance (``frailty/_cox_variance_proof.py``), against the integrated
likelihood written out again and searched by scipy. The seeds were fixed
before the results were seen."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2

from surpyval import CoxFrailty, CoxMixedEffects, from_dict
from surpyval.univariate.regression.frailty import _cox_variance_proof as cp
from surpyval.univariate.regression.frailty._mixed_cox import (
    MixedCoxEngine,
    TermDesign,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

THETAS = np.geomspace(1e-4, 300.0, 25)


def sample(seed, part=11):
    """2 to 8 groups of 2 to 6 units, as ``test_frailty_maximum_proof``'s;
    a third of them with tied ages."""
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
    x = np.minimum(x, end)
    if seed % 3 == 0:
        x = np.ceil(x / np.median(x) * 4)
    ties = ["efron", "breslow"][seed % 2]
    return x, (Z if k else None), c, g, ties


def partial_likelihood(eta, x, c, ties):
    """The log partial likelihood and its slope in ``eta``."""
    out, slope = 0.0, (c == 0).astype(float)
    for t in np.unique(x[c == 0]):
        dead = (x == t) & (c == 0)
        out += eta[dead].sum()
        for step in range(int(dead.sum())):
            less = step / dead.sum() if ties == "efron" else 0.0
            weight = (x >= t) - less * dead
            with np.errstate(divide="ignore"):
                logs = np.log(weight) + eta
            total = logsumexp(logs)
            out -= total
            slope -= np.exp(logs - total)
    return out, slope


def highest(x, Z, c, g, ties):
    """The highest integrated log-likelihood found at any of ``THETAS`` or
    without a frailty."""
    p = 0 if Z is None else Z.shape[1]
    G = g.max() + 1
    D = np.bincount(g, weights=(c == 0))

    Y = np.eye(G)[g]
    if p:
        Y = np.column_stack([Z, Y])

    def none(v):
        value, slope = partial_likelihood(Y[:, :p] @ v, x, c, ties)
        return -value, -(slope @ Y[:, :p])

    best = -(
        minimize(none, np.zeros(p), jac=True).fun
        if p
        else none(np.zeros(0))[0]
    )
    start = np.zeros(p + G)
    for theta in THETAS:
        k = 1 / theta

        def f(v, k=k):
            w = v[p:]
            value, slope = partial_likelihood(Y @ v, x, c, ties)
            value -= k * np.sum(np.expm1(w) - w)
            slope = slope @ Y
            slope[p:] -= k * np.expm1(w)
            return -value, -slope

        res = minimize(f, start, method="BFGS", jac=True)
        start = res.x
        rest = (
            gammaln(D + k)
            - gammaln(k)
            + k * np.log(k)
            - (D + k) * np.log(D + k)
            + D
        )
        best = max(best, -res.fun + rest.sum())
    return best


@pytest.mark.parametrize("seed", range(400, 416))
def test_nothing_is_higher_than_a_proven_fit(seed):
    x, Z, c, g, ties = sample(seed)
    try:
        model = CoxFrailty.fit(x, Z=Z, c=c, groups=g, tie_method=ties)
    except NoFiniteMaximumError:
        return
    found = cp.prove_cox(model)
    if found.gap is None:
        assert found.reason and found.better is None
        return
    assert 0 < found.gap <= PROVEN_WITHIN
    assert highest(x, Z, c, g, ties) <= model.log_likelihood + found.gap + 1e-9


def test_most_fits_are_proven():
    states = []
    for seed in range(400, 430):
        x, Z, c, g, ties = sample(seed)
        try:
            model = CoxFrailty.fit(x, Z=Z, c=c, groups=g, tie_method=ties)
        except NoFiniteMaximumError:
            continue
        states.append(cp.prove_cox(model).gap is not None)
        if model.maximum == "verified":
            assert model.theta == 0 and states[-1]
    assert np.mean(states) >= 0.9


def test_a_peak_beside_the_one_at_no_frailty():
    """The profile of this sample falls from ``theta = 0`` and rises again
    to a peak 0.365 higher at 1.67. The search along ``log theta`` stops at
    0, which was reported."""
    x, Z, c, g, ties = sample(260)
    model = CoxFrailty.fit(x, Z=Z, c=c, groups=g, tie_method=ties)
    np.testing.assert_allclose(model.theta, 1.67267, atol=1e-4)
    rise = model.log_likelihood - model.log_likelihood_no_frailty
    np.testing.assert_allclose(rise, 0.365516, atol=1e-5)
    assert cp.prove_cox(model).gap <= PROVEN_WITHIN

    def at(theta):
        return CoxFrailty.fit(
            x, Z=Z, c=c, groups=g, tie_method=ties, theta=theta
        ).log_likelihood

    assert at(0.1) < model.log_likelihood_no_frailty < at(1.0)
    assert highest(x, Z, c, g, ties) <= model.log_likelihood + 1e-6


def test_a_frailty_is_not_missed():
    """Six pairs, no two at one age: a peak without a frailty, and one 0.368
    higher at a variance of 1.67. The fit used to return the first."""
    x = [12, 10, 5, 6, 9, 11, 2, 4, 1, 3, 8, 7]
    g = np.repeat(np.arange(6), 2)
    Z = np.array(
        [
            [-0.63, -0.47, 1.12, 0.91, 0.20, -0.03]
            + [0.30, 0.25, 0.50, -1.73, 0.84, 0.82],
            [0.68, -0.97, -1.85, -0.27, -0.77, 1.44]
            + [-2.16, -0.33, 0.21, 1.17, -0.61, 0.64],
        ]
    ).T
    model = CoxFrailty.fit(x, Z=Z, groups=g)
    none = CoxFrailty.fit(x, Z=Z, groups=g, theta=0)
    np.testing.assert_allclose(model.theta, 1.672, atol=1e-3)
    np.testing.assert_allclose(model.beta, [-0.347, -0.579], atol=1e-3)
    higher = model.log_likelihood - none.log_likelihood
    np.testing.assert_allclose(higher, 0.36826, atol=1e-5)


def test_no_frailty_is_proven_best_in_the_fit():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(30), 6)
    x, Z = rng.exponential(10, 180), rng.normal(size=(180, 1))
    model = CoxFrailty.fit(x, Z=Z, groups=g)
    assert model.theta == 0 and model.maximum == "verified"
    assert 0 < model.maximum_gap <= PROVEN_WITHIN
    again = from_dict(model.to_dict())
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap


def test_a_variance_off_the_best_is_not_proven():
    x, Z, c, g, ties = sample(260)
    model = CoxFrailty.fit(x, Z=Z, c=c, groups=g, tie_method=ties)
    model.theta *= 1.1
    model.log_likelihood -= 1e-3
    found = cp.prove_cox(model)
    assert found.gap is None and found.better is not None
    assert found.better[2] > 0


def test_the_known_part_is_concave_and_rises_to_0():
    D = np.array([0.0, 1, 3, 3, 8, 90])
    known = cp.known_part(D)
    nu = np.geomspace(1e-6, 1e6, 200)
    value, slope = known.value(nu), known.slope(nu)
    assert np.all(value < 0) and np.all(np.diff(value) > 0)
    assert np.all(np.diff(slope) < 0)
    k = nu[:, None]
    direct = np.sum(
        gammaln(D + k)
        - gammaln(k)
        + k * np.log(k)
        - (D + k) * np.log(D + k)
        + D,
        axis=1,
    )
    near = nu < 1e3
    np.testing.assert_allclose(value[near], direct[near], atol=1e-8)


# -- the other families: where the best variance is ---------------------------


def test_an_inverse_gaussian_variance_past_100_is_found():
    """Four groups of ten that fail one after another: the best variance is
    in the thousands, and was said not to exist at 100, the end of the
    search."""
    x, g = np.arange(1.0, 41.0), np.repeat(np.arange(4), 10)
    model = CoxFrailty.fit(x, groups=g, family="inverse_gaussian")
    assert model.maximum == "not proven"
    assert 1000 < model.theta < 4000

    def at(theta, family="inverse_gaussian"):
        return CoxFrailty.fit(
            x, groups=g, family=family, theta=theta
        ).log_likelihood

    assert model.log_likelihood > at(100.0) + 0.2
    # The limit of an endless variance is the positive stable's with an
    # index of 1/2, and the likelihood falls to it by the number of groups
    # for each unit of 1 / theta
    limit = at(0.5, "positive_stable")
    assert model.log_likelihood > limit + 1e-4
    slope = (at(1e6) - limit) * 1e6
    np.testing.assert_allclose(slope, 4.0, rtol=0.01)


@pytest.mark.parametrize("family", ["inverse_gaussian", "positive_stable"])
def test_the_other_families_find_the_peak_beside_none(family):
    x, Z, c, g, _ = sample(260)
    model = CoxFrailty.fit(
        x, Z=Z, c=c, groups=g, tie_method="breslow", family=family
    )
    assert model.log_likelihood > model.log_likelihood_no_frailty + 1.8


def test_a_lognormal_variance_past_100_is_found():
    """The search stopped at a standard deviation of 10 and said that there
    was no finite maximum. The likelihood turns down beyond it, slowly."""
    x, g = np.arange(1.0, 41.0), np.repeat(np.arange(4), 10)
    model = CoxFrailty.fit(x, groups=g, family="lognormal")
    assert model.maximum == "not proven"

    def at(sd):
        return CoxFrailty.fit(
            x, groups=g, family="lognormal", theta=sd**2
        ).log_likelihood

    np.testing.assert_allclose(model.theta, 856.2, rtol=1e-3)
    assert model.log_likelihood > at(10.0) + 0.4
    past = [model.log_likelihood, at(100.0), at(1000.0), at(9999.0)]
    assert np.all(np.diff(past) < -0.1)
    mixed = CoxMixedEffects.fit(x, groups=g)
    np.testing.assert_allclose(
        mixed.log_likelihood, model.log_likelihood, atol=1e-7
    )


def test_a_lognormal_peak_beside_the_one_at_no_frailty():
    """The searches from two starts both end at 0, and the peak at a variance
    near 2.2 is 0.072 higher."""
    x, Z, c, g, ties = sample(182, part=31)
    model = CoxFrailty.fit(
        x, Z=Z, c=c, groups=g, tie_method=ties, family="lognormal"
    )
    assert 2 < model.theta < 3
    rise = model.log_likelihood - model.log_likelihood_no_frailty
    assert 0.07 < rise < 0.08


def test_a_coefficient_is_bounded_where_the_variance_is_past_100():
    """The likelihood-ratio bound on a coefficient refits the variance at
    each value, and has to look for it as far as the fit does: at both ends
    the likelihood is the critical value below the fit's."""
    rng = np.random.default_rng(3)
    x, g = np.arange(1.0, 41.0), np.repeat(np.arange(4), 10)
    Z = rng.normal(size=(40, 1))
    model = CoxFrailty.fit(x, Z=Z, groups=g, family="lognormal")
    assert model.theta > 100
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ends = model.param_cb("coef_0", method="lr")
    for end in ends:
        # The coefficient held: its part of the hazard is an offset
        values = []
        for sd in np.geomspace(12, 80, 25):
            engine = _engine(x, Z[:, 0] * end, g)
            values.append(engine.ilik(np.array([sd])))
        fall = model.log_likelihood - max(values)
        np.testing.assert_allclose(fall, chi2.ppf(0.95, 1) / 2, atol=2e-3)


def _engine(x, offset, g):
    ones = np.ones((x.size, 1))
    term = TermDesign("g", np.unique(g), g, ones, ["1"], True, [], True)
    return MixedCoxEngine(
        x,
        np.zeros((x.size, 0)),
        np.zeros(x.size, dtype=int),
        np.ones(x.size),
        np.full(x.size, -np.inf),
        None,
        [term],
        "efron",
        offset,
    )


def _solves(monkeypatch, call):
    """What ``call`` returns, and how often it solved the penalised fit."""
    from surpyval.univariate.regression.frailty._mixed_cox import (
        MixedCoxEngine,
    )

    count, derivatives = [0], MixedCoxEngine.derivatives

    def counted(self, *args):
        count[0] += 1
        return derivatives(self, *args)

    with monkeypatch.context() as m:
        m.setattr(MixedCoxEngine, "derivatives", counted)
        return call(), count[0]


@pytest.mark.parametrize("mixed", [True, False])
def test_a_refit_looks_once_for_a_higher_peak(monkeypatch, mixed):
    """With no difference between the groups, most of a refit's time went to
    following the profile down from its peak at 0."""
    rng = np.random.default_rng(2)
    g, Z = np.arange(40) % 8, rng.normal(size=(40, 1))
    x = rng.exponential(size=40) * np.exp(-0.5 * Z[:, 0])
    if mixed:
        model = CoxMixedEffects.fit(x, Z, groups=g)
    else:
        model = CoxFrailty.fit(x, Z, groups=g, family="lognormal")
    refits, count = _solves(
        monkeypatch,
        lambda: model._cluster_bootstrap().refits(20, 1).fits,
    )
    assert count < 90 * len(refits)

    # and each refit is the plain fit of its resample
    from surpyval.univariate.regression.frailty import _mixed_cox

    monkeypatch.setattr(_mixed_cox, "_REFIT", _Never())
    del model.__dict__["_refit_bounds"]
    plain, more = _solves(
        monkeypatch,
        lambda: model._cluster_bootstrap().refits(20, 1).fits,
    )
    assert more > 1.5 * count
    for one, other in zip(refits, plain, strict=True):
        np.testing.assert_allclose(
            one._param_vector(), other._param_vector(), rtol=1e-6, atol=1e-9
        )


class _Never:
    """In place of ``_REFIT``: no fit is taken for a refit."""

    def get(self):
        return False

    def set(self, value):
        return None

    def reset(self, token):
        pass


def test_a_refit_finds_the_higher_peak_too():
    """The higher peak beside the one at no frailty, in a refit too."""
    from surpyval.univariate.regression.frailty._mixed_cox import a_refit

    x, Z, c, g, ties = sample(182, part=31)

    def fit():
        return CoxFrailty.fit(
            x, Z=Z, c=c, groups=g, tie_method=ties, family="lognormal"
        )

    with a_refit():
        refit = fit()
    np.testing.assert_allclose(refit.theta, fit().theta, rtol=1e-3)
    x, g = np.arange(1.0, 41.0), np.repeat(np.arange(4), 10)
    with a_refit():
        refit = CoxFrailty.fit(x, groups=g, family="lognormal")
    np.testing.assert_allclose(refit.theta, 856.2, rtol=1e-3)

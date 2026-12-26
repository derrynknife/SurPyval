"""The joint likelihood of a hazard that is very steep in an item's path, by
nodes of its own (``surpyval.univariate.joint._steep``).

``by_hand`` is the same likelihood for a straight path, worked out another way
and knowing nothing of the package's. Given an item's slope, the log of its
cumulative hazard at an age is normal, as it is linear in the item's level. So
the chance of still running is one integral over a normal and one over the
slope, neither of which minds how steep the hazard is."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp

from surpyval import WeibullJointAFT, WeibullJointPH
from surpyval.tests.univariate.joint._few_items import few_items
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint._steep import can_be_steep
from surpyval.univariate.joint.joint_ph import likelihood_parts

FACTORIES = {"PH": WeibullJointPH, "AFT": WeibullJointAFT}

# x = log H, of density e^(x - e^x) at the failure of an exponential life
X = np.arange(-34.0, 4.6, 0.25)
LOG_GUMBEL = X - np.exp(X) + np.log(0.25)
V = np.arange(-7.5, 7.51, 0.25)
LOG_NORMAL = -0.5 * V**2 + np.log(0.25 / np.sqrt(2 * np.pi))


def _expected(mean, sd, kind):
    """``log E f(x)`` over ``x ~ N(mean, sd^2)``, of ``f = exp(-e^x)``
    ("runs"), one less that ("failed") or ``e^(x - e^x)`` ("fails")."""
    if sd < 0.5:
        x = mean[:, None] + sd * V
        H = np.exp(np.minimum(x, 50.0))
        with np.errstate(divide="ignore"):
            f = {
                "runs": -H,
                "failed": np.log(-np.expm1(-H)),
                "fails": x - H,
            }[kind]
        return logsumexp(LOG_NORMAL + f, axis=1)
    z = (X - mean[:, None]) / sd
    if kind == "fails":
        f = -0.5 * z**2 - 0.5 * np.log(2 * np.pi) - np.log(sd)
    else:
        f = log_ndtr(z if kind == "runs" else -z)
    return logsumexp(LOG_GUMBEL + f, axis=1)


def _share(q):
    """``log int_0^1 e^(q u) du``."""
    size = np.where(np.abs(q) < 1e-8, 1.0, np.abs(q))
    log = np.maximum(q, 0.0) + np.log(-np.expm1(-size) / size)
    return np.where(np.abs(q) < 1e-8, 0.5 * q, log)


_ENDS = 2.0 ** -np.arange(1.0, 25.0)
_EDGES = np.unique(np.r_[np.linspace(0, 1, 129), _ENDS, 1 - _ENDS])
_GL = np.polynomial.legendre.leggauss(12)
_U = (_EDGES[:-1, None] + np.diff(_EDGES)[:, None] * (_GL[0] + 1) / 2).ravel()
_LOG_W = np.log((np.diff(_EDGES)[:, None] * _GL[1] / 2).ravel())


def _weibull_share(beta, q):
    """``log int_0^1 beta u^(beta - 1) e^(q u) du``."""
    f = np.log(beta) + (beta - 1) * np.log(_U) + q[:, None] * _U
    return logsumexp(_LOG_W + f, axis=1)


def by_hand(records, theta, survival, centre, slopes=801):
    """Each item's log-likelihood. ``records``: ``(ages, readings, z, lo,
    hi)``, failed in ``(lo, hi]``, at ``lo`` where that is ``hi``, and still
    running then where ``hi`` is infinite."""
    grid = np.linspace(-7.0, 7.0, slopes)
    log_w = -0.5 * grid**2 + np.log((grid[1] - grid[0]) / np.sqrt(2 * np.pi))
    beta, zeta = theta["beta"], float(np.ravel(theta["zeta"])[0])
    D = theta["L"] @ theta["L"].T
    out = []
    for ages, readings, z, lo, hi in records:
        mean = theta["mu"] + theta["Delta"] @ z
        H = np.c_[np.ones(len(ages)), ages]
        cov = H @ D @ H.T + theta["sigma"] ** 2 * np.eye(len(ages))
        left = readings - H @ mean
        total = -0.5 * (
            left @ np.linalg.solve(cov, left)
            + np.linalg.slogdet(cov)[1]
            + len(ages) * np.log(2 * np.pi)
        )
        gain = D @ H.T @ np.linalg.inv(cov)
        own, S = mean + gain @ left, D - gain @ H @ D
        slope = own[1] + np.sqrt(S[1, 1]) * grid
        level = own[0] + S[0, 1] / np.sqrt(S[1, 1]) * grid
        spread = np.sqrt(S[0, 0] - S[0, 1] ** 2 / S[1, 1])
        lin = z @ theta["gamma"] + zeta * (level - centre)

        def log_H(age):
            q = zeta * slope * age
            if survival == "AFT":
                used = lin + np.log(age) + _share(q) - theta["log_alpha"]
                return beta * used, beta * abs(zeta) * spread
            of_age = beta * (np.log(age) - theta["log_alpha"])
            return lin + of_age + _weibull_share(beta, q), abs(zeta) * spread

        if lo == hi:
            # (the hazard over the cumulative hazard: not of the level)
            q = zeta * slope * lo
            share = _share if survival == "AFT" else None
            inner = _weibull_share(beta, q) if share is None else share(q)
            rate = np.log(beta / lo) + q - inner
            terms = rate + _expected(*log_H(lo), "fails")
        elif np.isinf(hi):
            terms = _expected(*log_H(lo), "runs")
        elif lo == 0:
            terms = _expected(*log_H(hi), "failed")
        else:
            first = _expected(*log_H(lo), "runs")
            last = _expected(*log_H(hi), "runs")
            some = first > last
            lost = np.where(some, last, -1.0) - np.where(some, first, 0.0)
            terms = np.where(some, first + np.log(-np.expm1(lost)), -np.inf)
        out.append(total + logsumexp(log_w + terms))
    return np.array(out)


@pytest.fixture(scope="module")
def items():
    """Items of every kind (failed, running, found failed, failed between two
    looks), and the model and arrays that the package's likelihood takes."""
    data = few_items(1)
    x, c, Z = data["x"], data["c"].copy(), data["Z"]
    c[:4] = 0, 1, -1, 2
    lo, hi = x.copy(), x.copy()
    hi[3] = x[3] + 0.4
    given = dict(data, x=np.c_[lo, hi], c=c)
    ends = {0: (x, x), 1: (x, np.full(len(x), np.inf)), -1: (0 * x, x)}
    ends[2] = (lo, hi)
    records = [
        (
            np.array(list(m)),
            np.array(list(m.values())),
            Z[i],
            ends[c[i]][0][i],
            ends[c[i]][1][i],
        )
        for i, m in enumerate(data["markers"])
    ]
    parts = {}
    for survival, factory in FACTORIES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = factory.fit(**given)
        parts[survival] = (*likelihood_parts(model, **given)[:2], model)
    return records, parts


def _theta(survival, K, p):
    """Parameters of a hazard ``K`` times as steep as an ordinary one, and of
    paths that the readings leave open enough for these lifetimes."""
    accelerated = survival == "AFT"
    return {
        "mu": np.array([1.0, 0.5]),
        "Delta": np.full((2, p), 0.05),
        "L": np.array([[0.6, 0.0], [0.05, 0.25]]),
        "sigma": 0.7,
        "log_alpha": 1.5,
        "beta": 2.0 * K,
        "gamma": np.full(p, 0.1 if accelerated else 0.2 * K),
        "zeta": np.array([0.4 if accelerated else 1.5 * K]),
    }


def _each(model, arrays, theta):
    """The items' log-likelihoods by the package, and its nodes."""
    with np.errstate(all="ignore"):
        placed, _ = lk.place(
            model.layout.pack(theta), model, arrays, (None, None)
        )
        at = model.split(placed.finer)
        return lk._log_likelihoods(theta, at, arrays, placed), placed


def _about(records, fit):
    """``records`` with their covariates about the means, as inside."""
    return [(*r[:2], r[2] - fit._zbar, *r[3:]) for r in records]


# (a log-likelihood is judged to 1e-3, ``_ends.OFF``: an item is to be right
# to a tenth of that, and at the steepest to that)
@pytest.mark.parametrize("K, within", [(1, 1e-4), (100, 1e-4), (4000, 1e-3)])
@pytest.mark.parametrize("survival", ["PH", "AFT"])
def test_it_is_the_likelihood_worked_out_by_hand(items, survival, K, within):
    records, parts = items
    model, arrays, fit = parts[survival]
    theta = _theta(survival, K, model.layout.p)
    own = by_hand(_about(records, fit), theta, survival, model.centre)
    (each, _), placed = _each(replace(model, steep=True), arrays, theta)
    np.testing.assert_allclose(each, own, atol=within, rtol=0)
    assert not placed.lost
    if K == 4000:
        # the usual nodes are out by far more, or say that they do not know
        (each, _), usual = _each(model, arrays, theta)
        assert usual.lost or np.max(np.abs(each - own)) > 50 * within


@pytest.mark.parametrize("survival", ["PH", "AFT"])
def test_the_chance_of_a_truncated_item_to_be_in_the_data(items, survival):
    records, parts = items
    model, arrays, fit = parts[survival]
    n = len(records)
    entry, last = np.full(n, 1.5), np.full(n, np.inf)
    last[::2] = 7.0
    late = replace(arrays, L=entry, Rt=last)
    theta = _theta(survival, 100, model.layout.p)
    (_, chance), _ = _each(replace(model, steep=True), late, theta)
    # by hand: of an item with no readings, one whose reading says nothing
    # and is worth its own density
    none = dict(theta, sigma=1e6)
    blind = [
        (np.zeros(1), np.full(1, model.centre), z, lo, hi)
        for (_, _, z, _, _), lo, hi in zip(
            _about(records, fit), entry, last, strict=True
        )
    ]
    density = -np.log(1e6) - 0.5 * np.log(2 * np.pi)
    own = by_hand(blind, none, survival, model.centre) - density
    np.testing.assert_allclose(chance, own, atol=1e-4, rtol=0)


@pytest.mark.parametrize("survival", ["PH", "AFT"])
def test_the_nodes_move_with_the_parameters(items, survival):
    # A search holds the nodes while the parameters move. A step of 0.1 in
    # log alpha is 20 times what the hazard takes to go from next to nothing
    # to certain death, which is where the nodes crowd
    _, parts = items
    model, arrays, _ = parts[survival]
    steep = replace(model, steep=True)
    theta = _theta(survival, 100, model.layout.p)
    _, placed = _each(steep, arrays, theta)
    there = dict(theta, log_alpha=theta["log_alpha"] + 0.1)
    _, fresh = _each(steep, arrays, there)
    held = lk.neg_ll_at(there, steep, arrays, placed)
    assert held == pytest.approx(fresh.value, abs=1e-3)
    placed[0].crossings = ()
    left_behind = lk.neg_ll_at(there, steep, arrays, placed)
    assert abs(left_behind - fresh.value) > 10


def test_what_they_are_for(items):
    _, parts = items
    model, arrays, _ = parts["PH"]
    assert can_be_steep(model, arrays)
    assert not can_be_steep(replace(model, integration="laplace"), arrays)
    three = lk.Layout(3, 1, (0, 1, 2))
    assert not can_be_steep(replace(model, layout=three), arrays)
    causes = lk.Layout(2, 1, (0, 1), n_causes=2)
    assert not can_be_steep(replace(model, layout=causes), arrays)
    many = arrays.take(np.tile(np.arange(len(arrays.w)), 10))
    assert not can_be_steep(model, many)

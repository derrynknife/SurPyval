"""Healthy, ill and dead without recovery, seen at visits: the ceiling over
every value of the constant intensities
(``surpyval.multistate._illness_proof``)."""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

from surpyval import Exponential, PanelMultiState, ParametricPanelMultiState
from surpyval.multistate import _illness_proof as proof
from surpyval.multistate._constant_rates import checked_gap

ILL = [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")]
CHAIN = [ILL[0], ILL[2]]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _random(rng, m, exact):
    counts = {name: np.zeros(m) for name in proof.Seen._fields[1:]}
    names = [n for n in counts if exact or not n.endswith("_at")]
    for k in range(m):
        counts[names[rng.integers(len(names))]][k] = rng.integers(1, 4)
    return proof.Seen(rng.exponential(1, m) + 0.05, **counts)


def test_the_likelihood_is_the_markov_chains():
    rng = np.random.default_rng(1)
    d = _random(rng, 14, True)
    lam, mu, p = 0.7, 0.4, 0.6
    Q = np.array([[-lam, lam * p, lam * (1 - p)], [0, -mu, mu], [0.0, 0, 0]])
    want = 0.0
    for k, t in enumerate(d.t):
        P = expm(Q * t)
        into = P[:, :2] @ Q[:2, 2]
        chance = [*P[0], into[0], *P[1, 1:], into[1]]
        want += sum(d[1 + j][k] * np.log(v) for j, v in enumerate(chance))
    assert proof.log_likelihood(d, lam, mu, p) == pytest.approx(want)


@pytest.mark.parametrize("exact", [False, True])
def test_no_value_is_above_a_ceiling(exact):
    rng = np.random.default_rng(2 + exact)
    for _ in range(40):
        d = _random(rng, int(rng.integers(2, 12)), exact)
        c = np.r_[np.exp(rng.normal(0, 1.2, 2)), rng.uniform(0.2, 0.8)]
        r = c * rng.uniform(0.0, 0.6, 3)
        r[2] = min(r[2], 0.19)
        lo, hi = (c - r)[None], (c + r)[None]
        endless = np.array([[np.inf, np.inf, hi[0, 2]]])
        tops = (
            proof._at_middle(d, c[None], r[None])[0][0],
            proof._at_corners(d, lo, hi)[0],
        )
        far = [proof._at_corners(d, lo, endless)[0]]
        for k in (0, 1):
            one = hi.copy()
            one[0, k] = np.inf
            far.append(proof._at_corners(d, lo, one)[0])
        for _ in range(40):
            at = c + r * rng.uniform(-1, 1, 3)
            assert proof.log_likelihood(d, *at) <= min(tops) + 1e-9
            out = lo[0, :2] + rng.exponential(10, 2)
            assert proof.log_likelihood(d, *out, at[2]) <= far[0] + 1e-9
            for k in (0, 1):
                one = at.copy()
                one[k] = out[k]
                assert proof.log_likelihood(d, *one) <= far[1 + k] + 1e-9


def test_a_ceiling_is_sharp_to_the_second_order():
    d = _random(np.random.default_rng(4), 10, True)
    c = np.array([0.8, 0.6, 0.5])
    value = proof.log_likelihood(d, *c)
    over = []
    for size in (1e-2, 1e-3):
        r = np.full(3, size)
        top, slopes = proof._at_middle(d, c[None], r[None])
        over.append(top[0] - value - slopes.sum())
    assert over[0] > 0 and over[1] < 0.02 * over[0]


def _visits(seed, moves, rates, units=30, exact=False):
    rng = np.random.default_rng(seed)
    at = {"healthy": 0, "ill": 1, "dead": 2}
    Q = np.zeros((3, 3))
    for (a, b), rate in zip(moves, rates):
        Q[at[a], at[b]] = rate
    np.fill_diagonal(Q, -Q.sum(axis=1))
    x, s, i, how = [], [], [], []
    for unit in range(units):
        t, now, seen = 0.0, 0, 0.0
        while t < 6 and now < 2:
            leave = t + rng.exponential(-1 / Q[now, now])
            while seen < min(leave, 6):
                x.append(seen)
                s.append(list(at)[now])
                i.append(unit)
                how.append("panel")
                seen += rng.uniform(0.3, 1.8)
            t = leave
            p = np.clip(Q[now], 0, None)
            now = rng.choice(3, p=p / p.sum())
        if now == 2 and t < 6:
            x.append(t if exact else seen)
            s.append("dead")
            i.append(unit)
            how.append("exact_entry" if exact else "panel")
    return dict(x=x, s=s, i=i, obstype=how, transitions=moves)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize(
    "moves, rates", [(ILL, [0.4, 0.1, 0.5]), (CHAIN, [0.4, 0.5])]
)
def test_fits_are_proven_and_no_search_beats_them(moves, rates, exact):
    for seed in (1, 2):
        data = _visits(seed, moves, rates, exact=exact)
        model = PanelMultiState.fit(**data)
        assert model.maximum == "not proven"
        gap = checked_gap(model)
        assert gap is not None and 0 <= gap <= 1e-6
        lik = model._likelihood()
        rng = np.random.default_rng(seed)
        for _ in range(4):
            found = minimize(
                lik.fun,
                rng.normal(0, 1.5, len(moves)),
                jac=lik.jac,
                method="BFGS",
            )
            assert model.neg_ll() <= found.fun + gap + 1e-9
        worse = model.with_params(np.ravel(model.params) * 1.05)
        assert checked_gap(worse) is None


def test_a_move_best_at_0_and_the_parametric_fit():
    # Nobody dies but after being seen ill
    data = _visits(3, CHAIN, [0.4, 0.5], units=20)
    data["transitions"] = ILL
    model = PanelMultiState.fit(**data)
    assert checked_gap(model) is not None
    model = ParametricPanelMultiState.fit(
        **_visits(4, ILL, [0.4, 0.1, 0.5]), dist=Exponential
    )
    assert checked_gap(model) is not None


def test_what_it_is_not_asked_of():
    data = _visits(5, ILL, [0.4, 0.1, 0.5])
    back = [*ILL, ("ill", "healthy")]
    assert (
        checked_gap(PanelMultiState.fit(**{**data, "transitions": back}))
        is None
    )
    assert checked_gap(PanelMultiState.fit(**data, pci=[2.0])) is None


def test_the_remainder_of_each_chance_by_itself():
    """With one kind of unit alone nothing else makes up for a remainder that
    is too small: where the intensities are alike the first one is as large
    as it says."""
    none = {name: np.zeros(1) for name in proof.Seen._fields[1:]}
    ill = proof.Seen(np.array([2.0]), **{**none, "ab": np.ones(1)})
    c, r = np.array([[1.0, 1.0, 0.5]]), np.array([[0.0, 0.1, 0.0]])
    top = proof._at_middle(ill, c, r)[0][0]
    assert proof.log_likelihood(ill, 1.0, 0.9, 0.5) <= top + 1e-12

    rng = np.random.default_rng(19)
    for kind in proof.Seen._fields[1:]:
        for _ in range(60):
            d = proof.Seen(
                rng.exponential(1.5, 1) + 0.05, **{**none, kind: np.ones(1)}
            )
            c = np.r_[np.exp(rng.normal(0, 1, 2)), rng.uniform(0.2, 0.8)]
            r = c * rng.uniform(0.0, 0.9, 3)
            r[2] = min(r[2], 0.99 - c[2])
            top = proof._at_middle(d, c[None], r[None])[0][0]
            for _ in range(60):
                # (at the edges too, where a remainder is the largest)
                at = c + r * np.clip(rng.uniform(-1.6, 1.6, 3), -1, 1)
                assert proof.log_likelihood(d, *at) <= top + 1e-9, kind

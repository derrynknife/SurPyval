"""Two competing causes with a shape each and failures known to a window:
the ceiling over every parameter value
(``surpyval.univariate.competing_risks._shape_ratio_proof``)."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize

from surpyval import (
    Exponential,
    ExponentialPH,
    LogLogistic,
    LogNormal,
    LogNormalAFT,
    ParametricCompetingRisks,
    ParametricCompetingRisksRegression,
    ParametricMultiState,
    Rayleigh,
    Weibull,
    WeibullPH,
)
from surpyval.univariate.competing_risks import _shape_ratio_proof as proof


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _data(seed, m, step=3.0, exact=0.3):
    rng = np.random.default_rng(seed)
    T = np.column_stack([rng.weibull(1.5, m) * 10, rng.weibull(0.9, m) * 14])
    t, way = T.min(axis=1), T.argmin(axis=1)
    hi = np.ceil(t / step) * step
    c = np.where(t > 12, 1, np.where(rng.random(m) < exact, 0, 2))
    x = np.column_stack(
        [np.where(c == 2, hi - step, t), np.where(c == 2, hi, t)]
    )
    x[c == 1] = 12.0
    e = np.array(["a", "b"], dtype=object)[way]
    e[c == 1] = None
    return x, e, c


def _likelihood(x, e, c, dists, params):
    """The proof's own likelihood of two causes, and where the fit is."""
    kept = {}

    def keep(lik, theta, *_):
        kept.update(lik=lik, theta=theta)

    before, proof._checked = proof._checked, keep
    try:
        data = (x, c, np.ones(len(c)), e, None)
        proof.gap_of(["a", "b"], dists, params, data, 0.0)
    finally:
        proof._checked = before
    return kept["lik"], kept["theta"]


@pytest.mark.parametrize(
    "dists",
    [
        {"a": Weibull, "b": Weibull},
        {"a": Weibull, "b": Exponential},
        {"a": LogNormal, "b": LogLogistic},
    ],
)
def test_a_fit_is_proven_and_no_search_beats_it(dists):
    x, e, c = _data(1, 60)
    model = ParametricCompetingRisks.fit(x, e, c=c, dist=dists)
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    gap = proof.of_fit(model)
    assert gap is not None and 0 <= gap <= 1e-6
    kinds = [dists["a"], dists["b"]]
    params = [model.models[k].params for k in "ab"]
    lik, theta = _likelihood(x, e, c, kinds, params)
    top = lik(theta, *proof.ITSELF)[0]
    rng = np.random.default_rng(1)

    def down(t):
        with np.errstate(all="ignore"):
            if np.any(t[[s.slope for s in lik.sides if not s.given]] <= 0):
                return 1e10
            value = -lik(t, *proof.ITSELF)[0]
        return value if np.isfinite(value) else 1e10

    for _ in range(4):
        start = theta + rng.normal(0, 0.8, theta.size)
        start = np.where(theta > 0, np.abs(start) + 0.1, start)
        found = minimize(down, start, method="Nelder-Mead")
        assert -found.fun <= top + gap + 1e-9


def test_a_worse_point_is_not_proven():
    x, e, c = _data(2, 60)
    model = ParametricCompetingRisks.fit(x, e, c=c, dist=Weibull)
    params = [np.array(model.models[k].params) for k in "ab"]
    params[1][1] *= 1.05
    lik, theta = _likelihood(x, e, c, [Weibull, Weibull], params)
    assert proof.shortfall(lik, theta) is None


def test_the_likelihood_is_the_fits_and_its_derivatives_are_right():
    x, e, c = _data(3, 40)
    x[c == 2, 0] = np.where(x[c == 2, 0] == 0, 0, x[c == 2, 0])
    dists = [Weibull, LogLogistic]
    params = [(9.0, 1.7), (15.0, 1.2)]
    lik, theta = _likelihood(x, e, c, dists, params)
    value = 0.0
    for (lo, hi), way, flag in zip(x, e, c):
        if flag == 1:
            value -= sum(
                float(d.Hf(np.array([hi]), *p)[0])
                for d, p in zip(dists, params)
            )
            continue
        k = "ab".index(way)
        d, o = dists[k], dists[1 - k]
        p, q = params[k], params[1 - k]
        both = lambda t: float(  # noqa: E731
            d.df(np.array([t]), *p)[0] * o.sf(np.array([t]), *q)[0]
        )
        if flag == 0:
            value += np.log(both(lo) * lo)  # (a density by the log age)
        else:
            value += np.log(quad(both, lo, hi, epsabs=0, epsrel=1e-12)[0])
    assert lik(theta, *proof.ITSELF)[0] == pytest.approx(value, abs=1e-8)
    ratio = theta[3] / theta[1]
    for r0, r1 in (proof.ITSELF, (0.5 * ratio, 1.5 * ratio), (0.0, np.inf)):
        lik.chosen = [None, None]
        at = theta * 1.05
        _, g, H = lik(at, r0, r1)
        for j in range(4):
            step = 1e-5 * np.eye(4)[j]
            up, down = lik(at + step, r0, r1), lik(at - step, r0, r1)
            assert (up[0] - down[0]) / 2e-5 == pytest.approx(g[j], abs=1e-5)
            np.testing.assert_allclose(
                -(up[1] - down[1]) / 2e-5, H[j], atol=1e-5
            )


def test_each_bound_is_above_the_likelihood_and_concave():
    x, e, c = _data(4, 40)
    lik, _ = _likelihood(
        x, e, c, [Weibull, Weibull], [(10.0, 1.5), (14.0, 0.9)]
    )
    rng = np.random.default_rng(4)
    for _ in range(60):
        r0, r1 = np.sort(np.exp(rng.normal(-0.5, 0.8, 2)))
        lik.chosen = [None, None]
        for _ in range(4):
            b1 = np.exp(rng.normal(0.4, 0.5))
            b2 = b1 * rng.uniform(r0, r1)
            theta = np.array([*rng.normal(0, 1, 1), b1, rng.normal(), b2])
            above, _, H = lik(theta, r0, r1)
            chosen, lik.chosen = lik.chosen, [None, None]
            itself = lik(theta, *proof.ITSELF)[0]
            lik.chosen = chosen
            assert above >= itself - 1e-9 * abs(itself)
            assert np.linalg.eigvalsh(H).min() >= -1e-8 * np.abs(H).max()


def test_the_information_is_nowhere_less_in_the_box():
    x, e, c = _data(5, 50)
    model = ParametricCompetingRisks.fit(x, e, c=c, dist=Weibull)
    params = [model.models[k].params for k in "ab"]
    lik, theta = _likelihood(x, e, c, [Weibull, Weibull], params)
    S = proof.inverse_root(lik(theta, *proof.ITSELF)[2])
    rng = np.random.default_rng(5)
    looked = 0
    for R in (0.05, 0.3, 1.0):
        least, rounding = proof._least_information(lik, theta, S, R)
        if np.isnan(least).any():
            continue
        looked += 1
        assert rounding < 1e-6
        for _ in range(25):
            u = rng.uniform(-R, R, 4)
            u[rng.integers(4)] = R * rng.choice([-1, 1])
            H = lik(theta + S @ u, *proof.ITSELF)[2]
            gap = S.T @ (H - least) @ S
            assert np.linalg.eigvalsh(gap).min() > -1e-9
    assert looked >= 2


def test_two_given_shapes_are_one_concave_function():
    x, e, c = _data(6, 60)
    dists = {"a": Exponential, "b": Rayleigh}
    model = ParametricCompetingRisks.fit(x, e, c=c, dist=dists)
    assert proof.of_fit(model) <= 1e-6


def test_regressions_with_a_shape_each():
    x, e, c = _data(7, 80)
    Z = np.random.default_rng(7).normal(size=(80, 1))
    for fitter in (
        WeibullPH,
        LogNormalAFT,
        {"a": WeibullPH, "b": ExponentialPH},
    ):
        model = ParametricCompetingRisksRegression.fit(
            x, Z, e, c=c, model=fitter
        )
        assert model.maximum == "not proven"
        gap = proof.of_fit(model)
        assert gap is not None and gap <= 1e-6


def test_what_is_left_out():
    x, e, c = _data(8, 60)
    # a window whose cause is not known, and a late entry
    unknown = e.copy()
    unknown[np.flatnonzero(c == 2)[0]] = None
    model = ParametricCompetingRisks.fit(x, unknown, c=c, dist=Weibull)
    assert proof.of_fit(model) is None
    tl = np.where(x[:, 0] > 3, 1.0, 0.0)
    model = ParametricCompetingRisks.fit(x, e, c=c, tl=tl, dist=Weibull)
    assert proof.of_fit(model) is None
    # exact ages alone are proven a cause at a time
    model = ParametricCompetingRisks.fit(x[c != 2], e[c != 2], c=c[c != 2])
    assert proof.of_fit(model) is None
    assert model.maximum == "verified"


def test_a_narrow_window_has_the_width_that_its_ages_give():
    """Forty windows of 2e-11 of the age: the density at their middle times
    their width, which the logs of their ends give to one digit in a
    hundred thousand."""
    x, e, c = _data(9, 60)
    at = np.linspace(2.0, 9.0, 40)
    low, high = at * (1 - 1e-11), at * (1 + 1e-11)
    x = np.concatenate([x[c == 1], np.column_stack([low, high])])
    ways = np.array(["a", "b"] * 20, dtype=object)
    e, c = np.append(e[c == 1], ways), np.append(c[c == 1], np.full(40, 2))
    dists, params = [Weibull, Weibull], [(9.0, 1.7), (15.0, 1.2)]
    lik, theta = _likelihood(x, e, c, dists, params)
    want = 0.0
    for (lo, hi), way in zip(x, e):
        H = [float(d.Hf(np.array([hi]), *p)[0]) for d, p in zip(dists, params)]
        want -= sum(H)
        if way is not None:
            k = "ab".index(way)
            rate = float(
                dists[k].hf(np.array([0.5 * (lo + hi)]), *params[k])[0]
            )
            want += np.log(rate) + np.log(hi - lo)
    # (the hazard over a window is 1e-10 of the rest)
    assert lik(theta, *proof.ITSELF)[0] == pytest.approx(want, abs=1e-8)


def test_a_bound_above_the_fit_outside_the_box_proves_nothing(monkeypatch):
    """Not even one within 1e-6 of it: the likelihood could be highest at an
    edge there, which no parameters reach."""
    from surpyval import ParametricCompetingRisks

    x = np.array([[1, 2], [2, 4], [3, 3], [5, 6], [6, 6], [7, 9], [9, 9.0]])
    causes = ["a", "b", "a", "b", "b", "a", None]
    model = ParametricCompetingRisks.fit(
        x, causes, c=[2, 2, 0, 2, 0, 2, 1], dist=Weibull
    )
    assert proof.of_fit(model) <= 1e-6
    highest = proof._highest

    def nearly(lik, theta, r0, r1, beyond=None, enough=-np.inf):
        found = highest(lik, theta, r0, r1, beyond, enough)
        if found is None or beyond is None:
            return found
        return max(found[0], enough + 5e-7), found[1]

    monkeypatch.setattr(proof, "_highest", nearly)
    assert proof.of_fit(model) is None


def test_every_ratio_is_covered(monkeypatch):
    """The ranges that are bounded, below the fit's ratio and above it, leave
    no ratio out from 0 to infinity."""
    x, e, c = _data(1, 60)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    asked, highest = [], proof._highest

    def noted(lik, start, r0, r1, wall, level):
        found = highest(lik, start, r0, r1, wall, level)
        if wall is None and found is not None:
            asked.append((r0, r1))
        return found

    monkeypatch.setattr(proof, "_highest", noted)
    assert model.maximum_check().status == "proven"
    reached = 0.0
    for r0, r1 in sorted(asked):
        assert r0 <= reached * (1 + 1e-12)
        reached = max(reached, r1)
    assert reached == np.inf


def test_the_name_alone_of_a_law_proves_nothing():
    """The same numbers, of a user's class called Weibull, with a hazard of
    its own."""
    x, e, c = _data(1, 60)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    own = {"__module__": "users"}
    own["Hf"] = lambda self, x, *params: Weibull.Hf(x, *params)
    mine = type("Mine", (type(Weibull),), own)("Weibull")
    params = [model.models[k].params for k in "ab"]
    data = (x, c, np.ones(len(c)), e, None)
    args = params, data, model.neg_ll()
    assert proof.gap_of(["a", "b"], [Weibull] * 2, *args) is not None
    for dists in ([mine, Weibull], [Weibull, mine]):
        assert proof.gap_of(["a", "b"], dists, *args) is None


def test_a_proof_that_is_stopped_says_so(monkeypatch):
    """By the count of its work, in which every look at the likelihood is
    some points."""
    x, e, c = _data(1, 60)
    model = ParametricCompetingRisks.fit(x, e, c=c)
    lik, theta = _likelihood(
        x, e, c, [Weibull] * 2, [model.models[k].params for k in "ab"]
    )
    before = lik.read
    lik(theta, *proof.ITSELF)
    assert lik.read > before + proof._LOOK
    monkeypatch.setattr(proof, "_READ", 1000)
    check = model.maximum_check()
    assert check.status == "exists"
    assert "more work than it is given" in check.why
    assert "nothing was found against the fit" in check.why
    states = ParametricMultiState.fit(x, e, ["s"] * len(e), dist=Weibull)
    assert "more work than it is given" in states.maximum_check().why

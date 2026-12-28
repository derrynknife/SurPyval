"""Competing risks with windows whose causes all have a constant hazard:
the fit is proven to be the maximum, and data that have none are refused
(``surpyval.utils.constant_rates_proof``)."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval
from surpyval import (
    Exponential,
    ExponentialAFT,
    ExponentialPH,
    ParametricCompetingRisks,
    ParametricCompetingRisksRegression,
    Rayleigh,
    Weibull,
)
from surpyval.univariate.competing_risks import _constant_rates
from surpyval.utils.constant_rates_proof import (
    Rows,
    _window,
    concave_shortfall,
    has_maximum,
    rising_direction,
    slope_and_information,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


@pytest.fixture(autouse=True)
def _few_events():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _data(seed, m, p, blank=0.0, entries=True):
    """Exact, right-censored, windowed and late rows of three causes."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.normal(size=m), rng.integers(0, 2, m)])[:, :p]
    rate = np.array([0.5, 0.8, 0.3]) * np.exp(Z @ rng.normal(0, 0.4, (p, 3)))
    T = rng.exponential(1 / rate)
    tl = np.where(rng.random(m) < 0.3, rng.uniform(0, 0.5, m), 0.0)
    tl = tl if entries else np.zeros(m)
    t, way = T.min(axis=1) + tl, T.argmin(axis=1)
    hi = np.ceil(t / 0.4) * 0.4
    c = np.where(t > 2.5, 1, np.where(rng.random(m) < 0.4, 0, 2))
    x = np.where(c == 1, 2.5, t)
    X = np.column_stack([np.where(c == 2, hi - 0.4, x)] * 2)
    X[c == 2, 1] = hi[c == 2]
    c = np.where((c == 2) & (X[:, 0] <= tl), -1, c)
    X[c == -1, 0] = X[c == -1, 1]
    e = np.array(["a", "b", "d"], dtype=object)[way]
    e[(c == 1) | ((np.abs(c - 0.5) > 1) & (rng.random(m) < blank))] = None
    return X, Z, e, c, tl


def _neg_ll(X, Z, e, c, tl, causes, power):
    """The negative log-likelihood by the log rates at mean covariates
    and the coefficients, written out here."""
    way = np.array([-1 if v is None else causes.index(v) for v in e])
    a = np.where(c == -1, tl, np.maximum(X[:, 0], tl)) ** power
    b, s = X[:, 1] ** power, tl**power
    Zc = Z - Z.mean(axis=0)
    exact = power * X[:, 1] ** (power - 1)

    def nll(theta):
        theta = theta.reshape(len(causes), -1)
        q = np.exp(theta[:, 0] + Zc @ theta[:, 1:].T)
        total = q.sum(axis=1)
        own = np.where(way >= 0, q[np.arange(len(c)), way], total)
        with np.errstate(all="ignore"):
            window = np.log(own / total) + np.log(-np.expm1(-total * (b - a)))
            out = np.where(
                c == 1, 0.0, np.where(c == 0, np.log(own * exact), window)
            )
        return -float(np.sum(out - total * (a - s)))

    return nll


@pytest.mark.parametrize("seed", [11, 12, 13])
@pytest.mark.parametrize("dist, power", [(Exponential, 1), (Rayleigh, 2)])
@pytest.mark.parametrize("blank", [0.0, 0.3])
def test_the_fit_is_proven_and_no_search_beats_it(seed, dist, power, blank):
    X, Z, e, c, tl = _data(seed, 60, 0, blank)
    model = ParametricCompetingRisks.fit(X, e, c=c, tl=tl, dist=dist)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    nll = _neg_ll(X, Z, e, c, tl, model.causes, power)
    rng = np.random.default_rng(seed)
    best = min(
        minimize(nll, rng.normal(0, 1.5, 3), method="BFGS").fun
        for _ in range(4)
    )
    assert model.neg_ll() <= best + model.maximum_gap + 1e-9
    assert model.neg_ll() == pytest.approx(best, abs=1e-6)
    # (the proof of the whole, not a sum of one for each cause)
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum == "verified"
    assert restored.maximum_gap == model.maximum_gap


@pytest.mark.parametrize("seed", [21, 22, 23])
@pytest.mark.parametrize("fitter", [ExponentialPH, ExponentialAFT])
def test_the_regression_is_proven_and_no_search_beats_it(seed, fitter):
    X, Z, e, c, tl = _data(seed, 80, 2)
    model = ParametricCompetingRisksRegression.fit(
        X, Z, e, c=c, tl=tl, model=fitter
    )
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    nll = _neg_ll(X, Z, e, c, tl, model.causes, 1)
    rng = np.random.default_rng(seed)
    best = min(
        minimize(nll, rng.normal(0, 1, 9), method="BFGS").fun for _ in range(3)
    )
    assert model.neg_ll() <= best + model.maximum_gap + 1e-9
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum_gap == model.maximum_gap


def test_what_is_not_proven():
    X, Z, e, c, tl = _data(31, 80, 1, entries=False)
    model = ParametricCompetingRisks.fit(X, e, c=c, dist=Weibull)
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    mixed = {"a": Weibull, "b": Exponential, "d": Exponential}
    model = ParametricCompetingRisks.fit(X, e, c=c, dist=mixed)
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    # With covariates, a window whose cause is not known
    e[np.flatnonzero(c == 2)[0]] = None
    model = ParametricCompetingRisksRegression.fit(
        X, Z, e, c=c, model=ExponentialPH
    )
    assert (model.maximum, model.maximum_gap) == ("not proven", None)


def test_a_window_of_unknown_cause_is_not_concave_in_the_log_rates():
    # log(1 - exp(-w (1 + e^eta))) curves up where eta is small
    eta = np.array([-6.0, -5.0, -4.0])
    f = np.log(-np.expm1(-(1 + np.exp(eta))))
    assert f[0] + f[2] > 2 * f[1]


def test_the_window_moments():
    # Against exact series sums: E[u^k] of a cut-off Exponential
    for y in (1e-8, 1e-3, 0.0999, 0.1001, 0.7, 6.0, 40.0):
        rate = np.array([y / 2.0])
        mean, var = _window(rate, np.array([2.0]))
        # int_0^1 u^k exp(-y u) du, by its series in exact arithmetic
        z = Fraction(y)

        def moment(k, z=z):
            term, total = Fraction(1), Fraction(0)
            for j in range(220):
                total += term / (j + k + 1)
                term = term * -z / (j + 1)
                term = term.limit_denominator(10**60)
            return total

        m0, m1, m2 = moment(0), moment(1), moment(2)
        assert mean[0] == pytest.approx(float(2 * m1 / m0), rel=1e-12)
        exact = float(4 * (m2 / m0 - (m1 / m0) ** 2))
        assert var[0] == pytest.approx(exact, rel=1e-11)
        # what the concavity rests on
        assert rate[0] * var[0] <= mean[0]


def test_the_second_derivative_is_that_of_the_slope():
    rng = np.random.default_rng(5)
    size = 30
    kind = rng.integers(0, 3, size)
    rows = Rows(
        kind,
        np.where(kind == 0, -1, rng.integers(0, 2, size)),
        rng.exponential(1, size),
        np.where(kind == 2, rng.exponential(1, size), 0.0),
        rng.integers(1, 4, size).astype(float),
    )
    design = rng.normal(size=(size, 2, 3))
    theta = rng.normal(size=3)
    g, H = slope_and_information(rows, design, theta)
    assert np.linalg.eigvalsh(H).min() > 0
    for j in range(3):
        step = 1e-5 * np.eye(3)[j]
        up = slope_and_information(rows, design, theta + step)[0]
        down = slope_and_information(rows, design, theta - step)[0]
        assert -(up - down) / 2e-5 == pytest.approx(H[j], abs=1e-6)


def test_no_unit_seen_to_run_is_refused():
    x = [[0, 1], [0, 2], [0, 3]]
    with pytest.raises(NoFiniteMaximumError, match="first inspection"):
        ParametricCompetingRisks.fit(
            x, ["a", "b", "a"], c=[2, 2, 2], dist=Exponential
        )
    # ... and one that was is enough
    model = ParametricCompetingRisks.fit(
        [*x, [1e-3, 1e-3]],
        ["a", "b", "a", None],
        c=[2, 2, 2, 1],
        dist=Exponential,
    )
    assert model.maximum == "verified"


def test_covariates_that_leave_no_maximum_are_refused():
    # In the group every unit was found failed at its first look, from one
    # cause or the other; no cause is told apart from the rest by itself.
    x = [[0, 1], [0, 2], [0, 1], [1, 1], [2, 2], [3, 3]]
    Z = [[1], [1], [1], [0], [0], [0]]
    e = ["a", "b", "a", "a", "b", None]
    c = [2, 2, 2, 0, 0, 1]
    with pytest.raises(NoFiniteMaximumError, match="keeps rising"):
        ParametricCompetingRisksRegression.fit(
            x, Z, e, c=c, model=ExponentialPH
        )
    with fit_anyway():
        model = ParametricCompetingRisksRegression.fit(
            x, Z, e, c=c, model=ExponentialPH
        )
    assert model.maximum != "verified"
    # One unit of the group seen still running, and there is one
    x.append([0.5, 0.5])
    Z.append([1])
    e.append(None)
    c.append(1)
    model = ParametricCompetingRisksRegression.fit(
        x, Z, e, c=c, model=ExponentialPH
    )
    assert model.maximum == "verified"


def _random_rows(rng):
    size = int(rng.integers(2, 7))
    kind = rng.integers(0, 3, size)
    rows = Rows(
        kind,
        np.where(kind == 0, -1, rng.integers(0, 2, size)),
        np.where((kind == 2) & (rng.random(size) < 0.7), 0.0, 1.0),
        np.where(kind == 2, 1.0, 0.0),
        np.ones(size),
    )
    z = rng.integers(-1, 2, size).astype(float)
    design = np.zeros((size, 2, 4))
    design[:, 0, 0] = design[:, 1, 2] = 1
    design[:, 0, 1] = design[:, 1, 3] = z
    return rows, design


def test_a_maximum_exists_where_the_search_finds_one_and_nowhere_else():
    rng = np.random.default_rng(41)
    said = {True: 0, False: 0}
    for _ in range(150):
        rows, design = _random_rows(rng)
        exists, _ = has_maximum(rows, design)
        assert exists is not None
        said[exists] += 1
        if not exists:
            along = rising_direction(rows, design)
            slopes = [
                slope_and_information(rows, design, far * along)[0] @ along
                for far in (0.0, 1.0, 3.0, 8.0)
            ]
            assert min(slopes) >= -1e-12 and max(slopes) > 0
            continue
        theta = np.zeros(4)
        # (Newton's method from 0; where the likelihood does not hang on a
        # direction at all, the least change)
        for _ in range(200):
            g, H = slope_and_information(rows, design, theta)
            step = np.linalg.lstsq(H, g, rcond=1e-10)[0]
            theta = theta + step / max(1.0, np.abs(step).max())
        assert np.abs(g).max() < 1e-8
        if np.linalg.eigvalsh(H).min() > 1e-6:
            assert concave_shortfall(rows, design, theta) < 1e-6
    assert min(said.values()) > 20


def test_the_rows_do_not_hang_on_the_unit_or_the_form_of_a_window():
    X, _, e, c, tl = _data(51, 50, 0)
    a = _constant_rates.rows_of(["a", "b", "d"], X, c, np.ones(50), e, tl, 1)
    left = c == -1
    X2, c2 = X.copy(), c.copy()
    X2[left, 0], c2[left] = 0.0, 2
    b = _constant_rates.rows_of(["a", "b", "d"], X2, c2, np.ones(50), e, tl, 1)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v)

"""The proofs for the regressions that are not fitted by a likelihood
(``_measure_proof``), against searches and exact programmes of their own.
Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize

import surpyval as sp
from surpyval.univariate.regression._measure_proof import (
    additive_hazards_gap,
    buckley_james_step,
    gehan_gap,
    grouped_gap,
    level_gaps,
    quadratic_gap,
    rank_aft_gap,
    root_beside,
)
from surpyval.univariate.regression.cox_aalen import cox_aalen
from surpyval.univariate.regression.rank_aft.rank_aft import smoothed_gehan


def _data(seed, n=40, ties=False):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    t = np.exp(1 + Z @ [0.5, -0.3] + rng.normal(size=n))
    end = rng.exponential(10, n)
    x, c = np.minimum(t, end), (t > end).astype(int)
    if ties:
        x, Z = np.ceil(x), np.round(Z)
    return x, Z, c


def test_a_parabola():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(6, 3))
    A, b = M.T @ M, rng.normal(size=3)
    best = np.linalg.solve(A, b)
    at = best + rng.normal(size=3)

    def value(v):
        return 0.5 * v @ A @ v - b @ v

    assert quadratic_gap(A, b, at) == pytest.approx(value(at) - value(best))
    assert quadratic_gap(A, b, best) < 1e-28
    assert quadratic_gap(np.ones((2, 2)), [1.0, 1.0], [0.5, 0.5]) is None


def test_an_additive_hazards_fit_is_the_least():
    x, Z, c = _data(1)
    model = sp.AdditiveHazards.fit(x, Z, c=c)
    loss = 0.5 * abs(model._b @ model.beta)
    assert additive_hazards_gap(model) <= 1e-20 * loss


def test_the_equations_have_an_answer_where_a_column_has_none():
    # A covariate that does not vary among those at risk once time runs: the
    # right hand side is 0 along it too
    Z = np.array([[1.0, 2.0], [1.0, 5.0], [1.0, 3.0], [1.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AdditiveHazards.fit([1.0, 2.0, 3.0, 4.0], Z)
    assert model._A[0, 0] == model._b[0] == 0.0
    assert additive_hazards_gap(model) < 1e-25


@pytest.mark.parametrize("seed", range(6))
def test_a_gehan_fit_is_the_least(seed):
    x, Z, c = _data(seed, ties=seed % 2 == 1)
    model = sp.RankAFT.fit(x, Z, c=c)
    found = rank_aft_gap(model)
    assert found.above <= 1e-9 * found.loss
    Y, delta, Zs, w = model._data

    def loss(gamma):
        return smoothed_gehan(gamma, Y, delta, Zs, w, model._smoothing)[0]

    rng = np.random.default_rng(seed)
    for _ in range(3):
        start = -model.beta + rng.normal(0, 2, 2)
        other = minimize(loss, start, method="Nelder-Mead")
        assert other.fun >= found.loss - found.above - 1e-10 * found.loss


def test_the_gap_of_a_point_beside_the_least():
    # Steps of up to 2e-5 standard deviations of the smoothing: the bound is
    # above what a further Newton step gains, and not by much
    x, Z, c = _data(3)
    model = sp.RankAFT.fit(x, Z, c=c)
    Y, delta, Zs, w = model._data
    G = model._smoothing
    unit = np.sqrt(np.diag(G))

    def at(gamma):
        return smoothed_gehan(gamma, Y, delta, Zs, w, G)

    best = -model.beta
    for by in (1e-5, -5e-6):
        loss, slope, bend = at(best + by * unit * [1.0, 0.3])
        step = np.linalg.solve(bend, slope)
        want = 0.5 * slope @ step
        gap = gehan_gap(slope, bend, G)
        assert want <= gap <= 1.03 * want
        assert at(best)[0] >= loss - gap - 1e-12 * loss
    loss, slope, bend = at(best + 0.1 * unit)
    assert gehan_gap(slope, bend, G) is None


def test_the_log_rank_weights_have_no_measure():
    x, Z, c = _data(2)
    assert rank_aft_gap(sp.RankAFT.fit(x, Z, c=c, rank_weights="logrank")) is (
        None
    )


@pytest.mark.parametrize("method", ["peng-huang", "portnoy"])
@pytest.mark.parametrize("ties", [False, True])
def test_each_level_of_a_quantile_process(method, ties):
    x, Z, c = _data(5, ties=ties)
    model = sp.QuantileRegression.fit(x, Z, c=c, method=method, step=0.05)
    levels = level_gaps(model)
    assert [v.tau for v in levels] == pytest.approx(model.taus)
    assert max(v.above for v in levels) < 1e-9
    if not ties:
        assert all(v.only for v in levels)


def test_a_median_between_two_ages_is_not_the_only_one():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.QuantileRegression.fit(
            np.exp([1.0, 2.0, 3.0, 4.0] * 2),
            np.repeat([0.0, 1.0], 4),
            step=0.25,
            method="portnoy",
        )
    levels = level_gaps(model)
    assert [v.only for v in levels] == [False] * len(levels)
    assert max(v.above for v in levels) < 1e-12


# -- Buckley-James -----------------------------------------------------------


def _roots(x, z, c):
    """Every slope, of one covariate, that a round leaves where it is: on
    each piece between those at which two residuals change places the round is
    a line, found from two points."""
    Y, Z = np.log(x), np.asarray(z, dtype=float)[:, None]
    data = (Y, 1.0 - np.asarray(c), Z, np.ones(len(x)))
    i, j = np.triu_indices(len(x), 1)
    apart = Z[i, 0] != Z[j, 0]
    cuts = (Y[i] - Y[j])[apart] / (Z[i, 0] - Z[j, 0])[apart]
    ends = np.unique(np.round(np.r_[cuts, min(cuts) - 9, max(cuts) + 9], 12))

    def step(at):
        return buckley_james_step([at], *data)[0]

    found = [float(at) for at in ends if abs(step(at)) < 1e-10]
    for low, high in zip(ends, ends[1:]):
        p, q = low + 0.25 * (high - low), low + 0.75 * (high - low)
        fp, fq = step(p), step(q)
        root = p - fp * (q - p) / (fq - fp)
        if low < root < high:
            found.append(float(root))
    return found


NO_ROOT = (
    [5.96, 0.13, 0.92, 2.81, 3.92, 1.97],
    [2, 1, 0, 2, 0, 3],
    [1, 0, 0, 0, 1, 1],
)
TWO_ROOTS = (
    [1.4, 0.81, 0.46, 0.68, 0.42, 1.11, 3.87, 0.66],
    [2, 0, 1, 3, 1, 1, 1, 2],
    [0, 0, 0, 0, 0, 0, 0, 1],
)


def test_buckley_james_equations_with_no_root():
    x, z, c = NO_ROOT
    assert _roots(x, z, c) == []
    with pytest.warns(UserWarning, match="did not converge"):
        model = sp.BuckleyJames.fit(x, np.array(z, dtype=float)[:, None], c=c)
    # (the middle of a cycle, which solves nothing)
    assert not model.converged
    found = root_beside(model)
    assert not found.there
    assert found.away > 0.01


def test_buckley_james_equations_with_two_roots():
    x, z, c = TWO_ROOTS
    roots = _roots(x, z, c)
    assert roots == pytest.approx([0.0169006, 0.0363127], abs=1e-6)
    model = sp.BuckleyJames.fit(x, np.array(z, dtype=float)[:, None], c=c)
    found = root_beside(model)
    assert found.there
    assert found.slopes == pytest.approx([roots[0]], abs=1e-9)
    assert found.away < 1e-3


def test_a_fit_beside_a_root_is_known():
    with_one = 0
    for seed in range(40):
        rng = np.random.default_rng(700 + seed)
        n = int(rng.integers(5, 15))
        x = rng.lognormal(0, 1, n)
        z, c = rng.normal(size=n), (rng.random(n) < 0.4).astype(int)
        if c.all():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.BuckleyJames.fit(x, z[:, None], c=c)
        found, roots = root_beside(model), _roots(x, z, c)
        if found.there:
            with_one += 1
            assert min(abs(found.slopes[0] - r) for r in roots) < 1e-8
        else:
            assert found.away > 1e-9
    assert with_one > 10


# -- CoxAalen ----------------------------------------------------------------


def test_a_cox_aalen_fit_with_groups_is_a_stratified_cox_fit():
    x, Z, c = _data(8, n=80)
    group = (np.arange(80) % 2).astype(float)
    order = np.argsort(x)
    x, Z, c, group = x[order], Z[order], c[order], group[order]
    model = sp.CoxAalen.fit(x, np.column_stack([group, Z]), additive=[0], c=c)
    cox = sp.CoxPH.fit(x, Z, c=c, strata=group, tie_method="breslow")
    assert model.beta == pytest.approx(cox.beta, abs=1e-7)
    n, tl = np.ones(80), np.full(80, -np.inf)
    X = np.column_stack([np.ones(80), group])
    times = np.unique(x[(c == 0) & (x <= model.x[-1])])
    pieces = cox_aalen.score_pieces(x, c, n, tl, X, Z, model.beta, times)
    groups = cox_aalen.additive_groups(X)
    args = (pieces["U"], pieces["I"], Z, float(np.sum(c == 0)))
    assert grouped_gap(groups, *args) <= 1e-6
    # Another additive covariate leaves no groups, and no measure
    assert (
        cox_aalen.additive_groups(np.column_stack([np.ones(80), Z[:, 0]]))
        is None
    )
    assert grouped_gap(None, *args) is None


def test_cox_aalen_equations_with_several_roots():
    x = np.array([0.253, 0.42, 1.453, 2.703, 2.886, 14.371])
    additive = np.array([-1.6, -0.2, -1.0, 1.6, -0.4, 2.1])
    z = np.array([3.3, 0.5, 5.1, -0.4, 0.4, -1.4])
    c = np.array([1, 0, 1, 0, 0, 0])
    with warnings.catch_warnings():
        # (it stops where one unit is left at risk)
        warnings.simplefilter("ignore")
        model = sp.CoxAalen.fit(
            x, np.column_stack([additive, z]), additive=[0], c=c
        )
    assert model.converged

    def score(beta):
        """The equations as they are written: each failure's covariate less
        the weighted regression of the covariate on the additive ones."""
        X, total = np.column_stack([np.ones(6), additive]), 0.0
        for t in model.x:
            risk = x >= t
            w = np.exp(beta * z[risk])[:, None] * X[risk]
            fitted = np.linalg.solve(X[risk].T @ w, w.T @ z[risk])
            failed = (x == t) & (c == 0)
            total += np.sum(z[failed] - X[failed] @ fitted)
        return total

    roots = [
        brentq(score, low, high, xtol=1e-13)
        for low, high in ((-3.2, -2.8), (-0.5, -0.1))
    ]
    assert roots[0] == pytest.approx(-2.98095, abs=1e-5)
    assert model.beta == pytest.approx([roots[1]], abs=1e-8)
    assert max(abs(score(b)) for b in roots) < 1e-11


def test_a_failure_at_age_0_can_leave_an_equation_without_a_root():
    """No time at risk is before it: it is in ``b`` and not in ``A``."""

    def fit(x, Z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sp.AdditiveHazards.fit(x, np.array(Z, float))

    alone = fit([0, 1, 2], [[1], [0], [0]])
    assert (alone._A[0, 0], alone._b[0]) == (0, pytest.approx(2 / 3))
    Z = [[1, 0], [0, 1], [0, 3], [0, -1], [0, 2]]
    beside = fit([0, 1, 2, 3, 4], Z)
    for model in (alone, beside):
        found = model.maximum_check()
        assert (found.status, found.maximum_exists) == ("not a root", False)
        assert model.maximum_exists is False
        assert "column 0 has no root: a unit fails at age 0" in found.why
    # The other coefficient is that of the fit without the column
    later = fit([0, 1, 2, 3, 4], np.array(Z)[:, 1:])
    assert beside.beta[1] == pytest.approx(later.beta[0])
    # With every column kept, or no failure at age 0, there is a root
    assert later.maximum_check().status == "root"
    assert fit([0.5, 1, 2, 3, 4], np.ones((5, 1))).maximum_exists
    # The column left out is a mix of a kept one and of who fails at 0
    mixed = fit([0, 1, 2, 3, 4], np.array(Z) @ [[1, 0], [1, 1]])
    assert np.isnan(mixed.beta).sum() == 1
    found = mixed.maximum_check()
    assert (found.status, found.maximum_exists) == ("not known", None)


# -- asked of the model ------------------------------------------------------


def _models():
    x, Z, c = _data(12, n=60)
    group = (np.arange(60) % 3 == 0).astype(float)
    mixed = np.column_stack([group, Z])
    return {
        "additive": sp.AdditiveHazards.fit(x, Z, c=c),
        "aalen": sp.AalenAdditive.fit(x, group[:, None], c=c),
        "groups": sp.CoxAalen.fit(x, mixed, additive=[0], c=c),
        "none additive": sp.CoxAalen.fit(x, Z, additive=[], c=c),
        "gehan": sp.RankAFT.fit(x, Z, c=c),
        "quantiles": sp.QuantileRegression.fit(x, Z, c=c, step=0.1),
        "not groups": sp.CoxAalen.fit(x, mixed, additive=[1], c=c),
        "log-rank": sp.RankAFT.fit(x, Z, c=c, rank_weights="logrank"),
        "buckley-james": sp.BuckleyJames.fit(x, Z, c=c),
        "penalised": sp.AdditiveHazards.fit(x, Z, c=c, penalizer=0.1),
    }


def test_what_a_model_says():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = _models()
    roots = [
        "additive",
        "aalen",
        "groups",
        "none additive",
        "gehan",
        "quantiles",
    ]
    for name, model in models.items():
        found = model.maximum_check()
        assert found.why
        assert found.measure == "estimating equations"
        if name in roots:
            assert (found.status, model.maximum_exists) == ("root", True)
        elif name != "buckley-james":
            assert (found.status, model.maximum_exists) == ("not known", None)


def test_what_a_buckley_james_fit_says():
    for (x, z, c), status, exists in (
        (NO_ROOT, "not a root", None),
        (TWO_ROOTS, "root", True),
    ):
        model = sp.BuckleyJames.fit(x, np.array(z, dtype=float)[:, None], c=c)
        assert model.maximum_check().status == status
        assert model.maximum_exists is exists


@pytest.mark.parametrize("name", ["additive", "groups", "gehan", "quantiles"])
def test_a_model_moved_off_its_root_is_not_said_to_be_there(name):
    # (any finite distance was called a root)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _models()[name]
    assert model.maximum_check().status == "root"
    which = "coefs" if name == "quantiles" else "beta"
    best = np.array(getattr(model, which))
    for off in (0.01, 1.0):
        setattr(model, which, best + off)
        assert model.maximum_check().status in ("exists", "not known")

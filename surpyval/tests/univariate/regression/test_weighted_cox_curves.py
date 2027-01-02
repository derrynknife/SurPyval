"""The bounds of the curves of a Cox fit with weights (#2508;
``docs/proofs/cox_weights.rst``): the sum of the squares of each unit's
influence on the curve. The influences are held to the derivatives of refitted
curves, and the whole to the page's formulas written out one unit and one time
at a time."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

import surpyval as sp
from surpyval.univariate.regression.proportional_hazards import (
    _weighted_curve,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

ONE_SE = 2 * norm.sf(1.0)
AT = np.array([0.4, -0.2])


def _se(model, t, z=AT):
    """The standard error of ``Hf``, from its bounds."""
    rows = np.tile(z, (len(t), 1))
    upper = model.cb(t, rows, on="Hf", bound_type="log", alpha_ci=ONE_SE)
    return np.asarray(upper)[:, 1] - np.ravel(model.Hf(t, rows))


def _sample(seed, ties=False, late=False, counts=False, n=30):
    rng = np.random.default_rng([2508, seed])
    Z = rng.normal(size=(n, 2))
    x = rng.exponential(np.exp(-Z @ [0.5, -0.3])) + 0.01
    end = rng.exponential(3.0, n) + 0.01
    c = (end < x).astype(int)
    x = np.minimum(x, end)
    tl = np.where(rng.random(n) < 0.5, 0.0, 0.6 * x * rng.random(n))
    if ties:
        x, tl = np.ceil(4 * x) / 4, np.floor(4 * tl) / 4
    data = dict(x=x, Z=Z, c=c, w=np.exp(rng.normal(0, 0.7, n)))
    if late:
        data["tl"] = np.where(tl >= x, 0.0, tl)
    if counts:
        data["n"] = rng.integers(1, 4, n)
    return data


def _written_out(model, data, tie_method, limit=0.5, cluster=None):
    """The variance of ``Hf`` at ``AT`` at each event time, by the page."""
    x, Z, c, w = (np.asarray(data[k], float) for k in ("x", "Z", "c", "w"))
    size = x.size
    tl = np.asarray(data.get("tl", np.zeros(size)), float)
    n = np.asarray(data.get("n", np.ones(size)), int)
    rows = np.repeat(np.arange(size), n)  # one line for each unit
    x, Z, c, w, tl = x[rows], Z[rows], c[rows], w[rows], tl[rows]
    risk = np.exp(Z @ model.params)
    times = np.unique(x[c == 0])
    units, p = x.size, 2
    score, a = np.zeros((units, p)), np.zeros(units)
    info, q, out = np.zeros((p, p)), np.zeros(p), []
    aside, steps = 0.0, []
    for t in times:
        there, dead = (tl < t) & (t <= x), (x == t) & (c == 0)
        m, wbar = dead.sum(), w[dead].mean()
        share = w * risk / np.sum((w * risk)[there])
        alone = dead & (share > limit + 1e-9)
        if limit < 1 and not np.any(there & ~dead):
            alone = dead
        for k in range(m):
            f = k / m if tie_method == "efron" else 0.0
            at = there * 1.0 - f * dead
            S0 = at @ (w * risk)
            E = (at * w * risk) @ Z / S0
            info += (
                wbar * ((at * w * risk)[:, None] * (Z - E)).T @ (Z - E) / S0
            )
            score += (dead / m)[:, None] * (Z - E)
            score -= (at * risk * wbar / S0)[:, None] * (Z - E)
            steps.append((t, wbar / S0, E))
        gain = np.mean(
            [
                1
                / (
                    (there - (k / m if tie_method == "efron" else 0) * dead)
                    @ (w * risk)
                )
                for k in range(m)
            ]
        )
        loss = np.zeros(units)
        for k in range(m):
            at = there - (k / m if tie_method == "efron" else 0) * dead
            loss += at * wbar / (at @ (w * risk)) ** 2
        left = 1 - w[alone].sum() / w[dead].sum()
        a += w * ((dead & ~alone) * gain - risk * loss * left)
        aside += np.sum((w[alone] * gain) ** 2)
        out.append((t, a.copy(), aside))
    D = (w[:, None] * score) @ np.linalg.inv(info)
    group = np.arange(units) if cluster is None else np.asarray(cluster)[rows]
    var = []
    for t, a_t, aside_t in out:
        q = sum(h * (AT - E) for s, h, E in steps if s <= t)
        each = np.bincount(group, a_t + D @ q)
        var.append(np.sum(each**2) + aside_t)
    return times, np.exp(2 * AT @ model.params) * np.array(var)


KINDS = pytest.mark.parametrize(
    "ties, late, counts",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
        (False, False, True),
    ],
)
METHODS = pytest.mark.parametrize("tie_method", ["efron", "breslow"])


@KINDS
@METHODS
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_variance_is_that_of_the_page(
    ties, late, counts, tie_method, seed
):
    data = _sample(seed, ties, late, counts)
    model = sp.CoxPH.fit(**data, tie_method=tie_method)
    times, var = _written_out(model, data, tie_method)
    assert_allclose(_se(model, times), np.sqrt(var), rtol=1e-8)


@KINDS
@METHODS
def test_the_influence_is_the_derivative_in_the_weight(
    ties, late, counts, tie_method, monkeypatch
):
    """Of the curve, the coefficients fitted again (Theorem 1), where no
    failure is set aside."""
    data = _sample(4, ties, late, counts)
    monkeypatch.setattr(
        _weighted_curve,
        "_set_aside",
        lambda lik, *a: np.zeros(lik.x.size, bool),
    )
    model = sp.CoxPH.fit(**data, tie_method=tie_method)
    t = np.unique(data["x"][data["c"] == 0])
    rows = np.tile(AT, (t.size, 1))
    n = np.asarray(data.get("n", np.ones(data["x"].size)), float)

    def curve(i, by):
        w = data["w"].copy()
        w[i] *= 1 + by
        fit = sp.CoxPH.fit(**{**data, "w": w}, tie_method=tie_method)
        return np.ravel(fit.Hf(t, rows))

    # (of a row's n units together)
    each = np.array(
        [(curve(i, 1e-5) - curve(i, -1e-5)) / 2e-5 for i in range(n.size)]
    )
    var = np.sum(each**2 / n[:, None], axis=0)
    assert_allclose(_se(model, t), np.sqrt(var), rtol=1e-6)


@METHODS
@pytest.mark.parametrize("scale", [1e-6, 0.01, 100.0, 1e6])
def test_the_scale_of_the_weights(scale, tie_method):
    data = _sample(5, ties=True, late=True)
    t = np.unique(data["x"])
    one = sp.CoxPH.fit(**data, tie_method=tie_method)
    other = sp.CoxPH.fit(
        **{**data, "w": scale * data["w"]}, tie_method=tie_method
    )
    assert_allclose(_se(other, t), _se(one, t), rtol=1e-8)
    ends = [m.quantile_cb(0.5, [AT]) for m in (one, other)]
    assert_array_equal(*ends)


def test_whole_number_counts_are_units():
    """A row of count 3 is three rows."""
    data = _sample(6, ties=True, late=True, counts=True)
    rows = np.repeat(np.arange(data["n"].size), data["n"])
    written = {k: v[rows] for k, v in data.items() if k != "n"}
    t = np.unique(data["x"])
    one, other = sp.CoxPH.fit(**data), sp.CoxPH.fit(**written)
    assert_allclose(_se(one, t), _se(other, t), rtol=1e-9)


@pytest.mark.parametrize("heavier", [1e3, 1e6, 1e10])
def test_late_entrants_of_great_weight(heavier):
    """Nothing is had as the difference of two large sums."""
    rng = np.random.default_rng([2508, 10])
    data = dict(
        x=np.r_[2.5, rng.uniform(0.1, 1.8, 19), 2 + rng.exponential(1, 20)],
        tl=np.r_[np.zeros(20), np.full(20, 1.9)],
        Z=rng.normal(size=(40, 2)),
        c=np.zeros(40, int),
        w=np.r_[np.ones(20), np.full(20, heavier)],
    )
    model = sp.CoxPH.fit(**data)
    times, var = _written_out(model, data, "efron")
    assert_allclose(_se(model, times), np.sqrt(var), rtol=1e-7)


# -- subjects of several rows ------------------------------------------------


def _in_stretches(seed):
    """The rows of units cut into stretches, their covariates changing."""
    rng = np.random.default_rng([2508, 9, seed])
    i, xl, xr, c, Z = [], [], [], [], []
    for unit in range(20):
        end = float(np.round(rng.exponential(3.0) + 0.5, 2))
        cuts = [0.0, *np.sort(np.round(rng.random(2) * end, 2)), end]
        cuts = np.unique(cuts)
        for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            i.append(unit), xl.append(a), xr.append(b)
            c.append(0 if k == cuts.size - 2 and rng.random() < 0.8 else 1)
            Z.append(rng.normal(size=2))
    w = np.exp(rng.normal(0, 0.7, 20))[np.array(i)]
    return np.array(i), np.array(xl), np.array(xr), np.array(c), np.array(Z), w


@METHODS
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_subject_of_several_rows_is_one(seed, tie_method):
    i, xl, xr, c, Z, w = _in_stretches(seed)
    model = sp.CoxPH.fit_tvc(i, xl, xr, c, Z, w=w, tie_method=tie_method)
    data = dict(x=xr, Z=Z, c=c, w=w, tl=xl)
    times, var = _written_out(model, data, tie_method, cluster=i)
    assert_allclose(_se(model, times), np.sqrt(var), rtol=1e-8)
    # and cut into rows without a change of its covariates, it is as uncut
    whole = _sample(7)
    half = whole["x"] / 2
    n = half.size
    cut = sp.CoxPH.fit_tvc(
        np.tile(np.arange(n), 2),
        np.r_[np.zeros(n), half],
        np.r_[half, whole["x"]],
        np.r_[np.ones(n, int), whole["c"]],
        np.r_[whole["Z"], whole["Z"]],
        w=np.tile(whole["w"], 2),
        tie_method=tie_method,
    )
    uncut = sp.CoxPH.fit(**whole, tie_method=tie_method)
    t = np.unique(whole["x"][whole["c"] == 0])
    assert_allclose(_se(cut, t), _se(uncut, t), rtol=1e-8)


# -- the last ages -----------------------------------------------------------


def _by_hand(x, w):
    """Units alike in their covariates but for one that is censored first,
    without a coefficient to estimate."""
    size = len(x)
    model = sp.CoxPH.fit(x, np.ones((size, 1)), w=w, tie_method="breslow")
    return np.ravel(model.Hf(x, np.ones((size, 1)))), _se(
        model, np.array(x), np.array([1.0])
    )


def test_the_last_unit_alone():
    """Weights 1, 2 and 1: the first failure has a share of 1/4, the second
    of 2/3 and the last of all."""
    H, se = _by_hand([1.0, 2.0, 3.0], [1.0, 2.0, 1.0])
    assert_allclose(H, np.cumsum([1 / 4, 2 / 3, 1.0]), rtol=1e-12)
    first = (3 / 16) ** 2 + (2 / 16) ** 2 + (1 / 16) ** 2
    assert_allclose(se**2, [first, first + 4 / 9, first + 4 / 9 + 1])


@pytest.mark.parametrize("weight, aside", [(1.0, False), (1.001, True)])
def test_by_a_hair(weight, aside):
    """The first of two units to fail has a half of the risk, or more."""
    _, se = _by_hand([1.0, 2.0], [weight, 1.0])
    share = weight / (1 + weight)
    kept = share**2 * ((1 - share) ** 2 + (1 - share) ** 2)
    assert se[0] ** 2 == pytest.approx(share**2 if aside else kept, rel=1e-9)


def test_a_great_weight_among_few():
    _, se = _by_hand([1.0, 2.0], [100.0, 1.0])
    assert se[0] == pytest.approx(100 / 101, rel=1e-9)


@METHODS
def test_failures_that_no_unit_survives(tie_method):
    model = sp.CoxPH.fit(
        [1.0, 2.0, 2.0],
        np.ones((3, 1)),
        w=[1.0, 1.0, 1.0],
        tie_method=tie_method,
    )
    var = _se(model, np.array([1.0, 2.0]), np.array([1.0])) ** 2
    each = 1 / 2 if tie_method == "breslow" else (1 / 2 + 1) / 2
    assert var[1] - var[0] == pytest.approx(2 * each**2, rel=1e-9)


# -- what does not change ----------------------------------------------------


@METHODS
def test_without_weights_the_variance_is_that_of_counts(tie_method):
    """Tsiatis's: no influences, and so no covariance of the two parts."""
    data = _sample(8, ties=True, late=True, counts=True)
    data.pop("w")
    model = sp.CoxPH.fit(**data, tie_method=tie_method)
    parts = model._curve_parts(None)
    assert set(parts) == {"times", "A", "V", "B"}


# -- curves averaged over a population ---------------------------------------


@pytest.mark.parametrize("on", ["sf", "rmst"])
def test_adjusted_curves(on, monkeypatch):
    """Their variance is that of the derivatives in the weights, too."""
    monkeypatch.setattr(
        _weighted_curve,
        "_set_aside",
        lambda lik, *a: np.zeros(lik.x.size, bool),
    )
    rng = np.random.default_rng([2508, 11])
    data = _sample(11, n=40)
    group = (rng.random(40) < 0.5).astype(float)
    data["Z"] = np.column_stack([group, data["Z"][:, 1]])
    t, tau = np.array([0.3, 0.8]), 1.0
    people = data["Z"]

    def adjusted(w):
        fit = sp.CoxPH.fit(**{**data, "w": w})
        return sp.direct_adjustment(fit, 0, Z=people)

    def value(w):
        curves = adjusted(w)
        if on == "sf":
            return np.array([curves.sf(t, level) for level in (0, 1)]).ravel()
        return np.array([curves.rmst(tau, level)["rmst"] for level in (0, 1)])

    each = []
    for i in range(40):
        up, down = data["w"].copy(), data["w"].copy()
        up[i], down[i] = up[i] * (1 + 1e-5), down[i] * (1 - 1e-5)
        each.append((value(up) - value(down)) / 2e-5)
    known = np.sqrt(np.sum(np.array(each) ** 2, axis=0))
    engine = adjusted(data["w"])._engine
    levels, omega = np.eye(2), adjusted(data["w"])._omega
    if on == "sf":
        got = [np.sqrt(engine.sf_var(t, L, omega)) for L in levels]
    else:
        got = [np.sqrt(engine.rmst_var(tau, L, omega)) for L in levels]
    assert_allclose(np.ravel(got), known, rtol=1e-6)


def test_adjusted_curves_by_cluster():
    """The clusters given are the baseline's as well."""
    data = _sample(12, n=40)
    data["Z"][:, 0] = np.arange(40) % 2
    # (the fit sorts its rows: labels are of the order it keeps)
    fit = sp.CoxPH.fit(**data)
    levels, omega, t = np.eye(2), np.full(40, 1 / 40), np.array([0.3, 0.8])

    def variance(**options):
        curves = sp.direct_adjustment(fit, 0, Z=data["Z"], **options)
        engine = curves._engine
        return [
            *(engine.sf_var(t, L, omega) for L in levels),
            *([engine.rmst_var(1.0, L, omega)] for L in levels),
        ]

    plain = np.concatenate(variance())
    alone = np.concatenate(variance(robust=True, cluster=np.arange(40)))
    pairs = np.concatenate(variance(robust=True, cluster=np.arange(40) // 2))
    assert_allclose(alone, plain, rtol=1e-10)
    assert np.all(np.abs(pairs / plain - 1) > 1e-3)

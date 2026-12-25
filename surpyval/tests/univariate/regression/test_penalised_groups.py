"""The group penalty (``penalty_groups=``) of the penalised regressions.

The columns of a group enter or leave together. What is checked, on fixed
seeds and tolerances:

- the optimality (Karush-Kuhn-Tucker) conditions, written out here in the
  covariates' own coefficients with the score of a partial likelihood (or a
  Weibull likelihood) written in this file;
- the same minimum from a proximal gradient search written in this file, on
  each group orthonormalised by a QR decomposition;
- groups of one column are the lasso and elastic net to the last digit, and
  a penalty of 0 is the unpenalised fit;
- the path's largest penalty is the closed form from the score at 0;
- the answer does not depend on the order of the columns, the names of the
  groups or, standardised, the coding of a categorical covariate;
- the right groups are found in simulated data, the design fixed before the
  result was seen;
- saving, the printout, the bootstrap and every refusal.
"""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
from surpyval import from_dict
from surpyval.serialisation import required_schema
from surpyval.univariate.regression._group_penalty import solve_block

SEED = 20261224
GROUPS = ["site"] * 3 + ["grade"] * 4 + [None]
COLUMNS = [[0, 1, 2], [3, 4, 5, 6], [7]]
NAMES = ["s1", "s2", "s3", "g1", "g2", "g3", "g4", "z"]


def _dummies(codes, levels, reference=0):
    return np.column_stack(
        [codes == k for k in range(levels) if k != reference]
    ).astype(float)


def _data(n=250, seed=SEED):
    rng = np.random.default_rng(seed)
    site, grade = rng.integers(0, 4, n), rng.integers(0, 5, n)
    z = rng.normal(size=n)
    lp = np.array([0.0, 0.8, -0.5, 0.6])[site] + 0.2 * z
    t = 10 * (rng.exponential(size=n) * np.exp(-lp)) ** (1 / 1.5)
    u = rng.uniform(0, 25, n)
    Z = np.column_stack([_dummies(site, 4), _dummies(grade, 5), z])
    return np.minimum(t, u), Z, (u < t).astype(int), site, grade


X, Z, C, SITE, GRADE = _data()
N = len(X)

FITS = {
    "CoxPH": sp.CoxPH,
    "WeibullPH": sp.WeibullPH,
    "WeibullAFT": sp.WeibullAFT,
    "LogNormalAFT": sp.LogNormalAFT,
    "WeibullPO": sp.WeibullPO,
    "RoystonParmarPH": sp.RoystonParmarPH,
}


def _cox(beta, Z=Z):
    """The negative partial log-likelihood over N and its gradient (no
    ties), written out."""
    order = np.argsort(X)
    Zs, d = Z[order], C[order] == 0
    risk = np.exp(Zs @ beta)
    S0 = np.cumsum(risk[::-1])[::-1]
    S1 = np.cumsum((risk[:, None] * Zs)[::-1], axis=0)[::-1]
    value = -np.sum((Zs @ beta - np.log(S0))[d]) / N
    return value, -np.sum((Zs - S1 / S0[:, None])[d], axis=0) / N


def _weibull(theta, Z=Z):
    """The same of a Weibull proportional hazards model, in
    ``(log alpha, log shape, beta)``."""
    a, s, beta = theta[0], theta[1], theta[2:]
    k, d = np.exp(s), C == 0
    logz = np.log(X) - a
    H = np.exp(k * logz + Z @ beta)
    value = -(np.sum((s - np.log(X) + k * logz + Z @ beta)[d]) - H.sum()) / N
    r = d - H
    g = [-k * r.sum(), d.sum() + np.sum(r * k * logz), *(Z.T @ r)]
    return value, -np.array(g) / N


def _covariance(columns, Z=Z):
    return np.atleast_2d(np.cov(Z[:, columns].T, bias=True))


def _breach(beta, u, lam, a=1.0, groups=COLUMNS, Z=Z):
    """The largest breach of the optimality conditions at ``beta``, ``u``
    the gradient of the smooth part."""
    worst = 0.0
    for g in groups:
        S, w = _covariance(g, Z), lam * a * np.sqrt(len(g))
        b = beta[g]
        if np.any(b != 0):
            size = np.sqrt(b @ S @ b)
            breach = u[g] + w * S @ b / size + lam * (1 - a) * S @ b
            worst = max(worst, np.max(np.abs(breach)))
        else:
            worst = max(worst, np.sqrt(u[g] @ np.linalg.solve(S, u[g])) - w)
    return worst


@pytest.mark.parametrize("a", [1.0, 0.5])
@pytest.mark.parametrize("lam", [0.002, 0.02, 0.05, 0.08])
def test_optimality_conditions(lam, a):
    options = dict(c=C, penalizer=lam, l1_ratio=a, penalty_groups=GROUPS)
    cox = sp.CoxPH.fit(X, Z, **options)
    assert cox.maximum == "not proven"
    assert _breach(cox.params, _cox(cox.params)[1], lam, a) < 1e-8
    weibull = sp.WeibullPH.fit(X, Z, **options)
    assert weibull.maximum == "not proven"
    alpha, shape, *beta = weibull.params
    u = _weibull(np.array([np.log(alpha), np.log(shape), *beta]))[1]
    assert np.max(np.abs(u[:2])) < 1e-8
    assert _breach(np.array(beta), u[2:], lam, a) < 1e-8


def _proximal_gradient(f, k, lam, a):
    """An independent minimum: accelerated proximal gradient on the groups
    orthonormalised by QR, ``k`` free parameters first. Returns the
    parameters with the linear predictor's own coefficients."""
    centred = Z - Z.mean(axis=0)
    design, back = np.empty_like(Z), np.zeros((8, 8))
    for g in COLUMNS:
        Q, R = np.linalg.qr(centred[:, g])
        design[:, g] = Q * np.sqrt(N)
        back[np.ix_(g, g)] = np.linalg.inv(R) * np.sqrt(N)
    theta = np.zeros(k + 8)
    if k:
        theta[0] = np.log(X.mean())
    y, momentum, step = theta.copy(), 1.0, 1.0
    for _ in range(20000):
        fy, gy = f(y, design)
        while True:
            new = y - step * gy
            for g in COLUMNS:
                at = np.array(g) + k
                size = np.linalg.norm(new[at])
                w = step * lam * a * np.sqrt(len(g))
                shrink = max(0.0, 1 - w / size) if size else 0.0
                new[at] *= shrink / (1 + step * lam * (1 - a))
            d = new - y
            bound = fy + gy @ d + d @ d / (2 * step)
            if f(new, design)[0] <= bound + 1e-15:
                break
            step /= 2
        if np.max(np.abs(new - theta)) < 1e-13:
            break
        if (y - new) @ (new - theta) > 0:  # restart the momentum
            momentum = 1.0
        nxt = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        y = new + (momentum - 1) / nxt * (new - theta)
        theta, momentum = new, nxt
    beta = back @ theta[k:]
    return theta[:k], beta


@pytest.mark.parametrize("lam, a", [(0.02, 1.0), (0.05, 1.0), (0.03, 0.6)])
def test_an_independent_proximal_gradient_search(lam, a):
    options = dict(c=C, penalizer=lam, l1_ratio=a, penalty_groups=GROUPS)
    _, beta = _proximal_gradient(_cox, 0, lam, a)
    cox = sp.CoxPH.fit(X, Z, **options)
    assert_allclose(cox.params, beta, atol=1e-7)
    assert_array_equal(cox.params == 0, beta == 0)
    free, beta = _proximal_gradient(_weibull, 2, lam, a)
    weibull = sp.WeibullPH.fit(X, Z, **options)
    assert_allclose(weibull.params[2:], beta, atol=1e-6)
    assert_allclose(weibull.params[1], np.exp(free[1]), rtol=1e-6)


def test_a_baseline_that_takes_no_constant_depends_on_the_reference_level():
    recoded = np.column_stack(
        [_dummies(SITE, 4, reference=2), _dummies(GRADE, 5, 4), Z[:, 7]]
    )
    a = sp.WeibullPO.fit(X, Z, c=C).neg_ll()
    b = sp.WeibullPO.fit(X, recoded, c=C).neg_ll()
    assert abs(a - b) > 1e-2


@pytest.mark.parametrize("name", FITS)
@pytest.mark.parametrize("a, standardise", [(1.0, True), (0.4, False)])
def test_groups_of_one_are_the_lasso(name, a, standardise):
    options = dict(c=C, penalizer=0.02, l1_ratio=a, standardise=standardise)
    plain = FITS[name].fit(X, Z, **options)
    for groups in ([None] * 8, list(range(8)), {}):
        grouped = FITS[name].fit(X, Z, penalty_groups=groups, **options)
        assert_array_equal(grouped.params, plain.params)
        assert grouped.penalty.effective_df == plain.penalty.effective_df
        assert grouped.neg_ll() == plain.neg_ll()


@pytest.mark.parametrize("name", ["CoxPH", "WeibullPH", "LogNormalAFT"])
def test_the_group_solver_on_groups_of_one_finds_the_lasso(name, monkeypatch):
    # The two solvers, on the one objective they share: a group of two whose
    # second column is noise of its own would not do, so the group solver is
    # called on the lasso's groups directly.
    from surpyval.univariate.regression import _penalised

    plain = FITS[name].fit(X, Z, c=C, penalizer=0.02, l1_ratio=0.8)
    solve = _penalised.solve_penalised

    def by_groups(*args, **kwargs):
        p = len(args[4])
        kwargs["groups"] = [np.array([j]) for j in range(p)]
        return solve(*args, **kwargs)

    monkeypatch.setattr(_penalised, "solve_penalised", by_groups)
    grouped = FITS[name].fit(X, Z, c=C, penalizer=0.02, l1_ratio=0.8)
    assert grouped.maximum == "not proven"
    assert_allclose(grouped.params, plain.params, rtol=1e-7, atol=1e-8)
    assert_array_equal(grouped.params == 0, plain.params == 0)
    assert grouped.penalty.effective_df == pytest.approx(
        plain.penalty.effective_df, rel=1e-7
    )


@pytest.mark.parametrize("name", FITS)
def test_no_penalty_is_the_unpenalised_fit(name):
    full = FITS[name].fit(X, Z, c=C)
    for lam in (0.0, 1e-10):
        model = FITS[name].fit(
            X, Z, c=C, penalizer=lam, l1_ratio=1, penalty_groups=GROUPS
        )
        assert_allclose(model.params, full.params, rtol=2e-4, atol=1e-5)
        assert model.neg_ll() == pytest.approx(full.neg_ll(), abs=1e-6)


@pytest.mark.parametrize("a", [1.0, 0.5])
def test_largest_penalty_of_the_path_is_the_closed_form(a):
    def largest(u):
        return max(
            np.sqrt(u[g] @ np.linalg.solve(_covariance(g), u[g]) / len(g))
            for g in COLUMNS
        )

    options = dict(c=C, l1_ratio=a, penalty_groups=GROUPS, n_penalties=3)
    path = sp.penalty_path(sp.CoxPH.fit, X, Z, **options)
    exact = largest(_cox(np.zeros(8))[1]) / a
    assert exact <= path.penalizers[0] * (1 + 1e-9)
    assert path.penalizers[0] == pytest.approx(exact, rel=2e-6)
    assert np.all(path.coefficients[0] == 0)
    just_below = sp.CoxPH.fit(
        X, Z, c=C, l1_ratio=a, penalizer=exact * 0.999, penalty_groups=GROUPS
    )
    assert np.sum(just_below.penalty.group_norms > 0) == 1
    # The parametric fit's score is at its own null fit
    null = sp.Weibull.fit(X, c=C).params
    u = _weibull(np.array([*np.log(null), *np.zeros(8)]))[1][2:]
    path = sp.penalty_path(sp.WeibullPH.fit, X, Z, **options)
    assert path.penalizers[0] == pytest.approx(largest(u) / a, rel=5e-6)


def test_path_records_the_groups():
    path = sp.penalty_path(
        sp.CoxPH.fit, X, Z, c=C, l1_ratio=1, penalty_groups=GROUPS,
        n_penalties=8,
    )  # fmt: skip
    table = path.table()
    assert path.groups == tuple(GROUPS)
    assert_array_equal(table["nonzero_groups"], path.nonzero_groups)
    assert path.nonzero_groups[0] == 0 and path.nonzero_groups[-1] == 3
    # A group is in whole or out
    for row in path.coefficients:
        for g in COLUMNS:
            assert np.all(row[g] == 0) or np.all(row[g] != 0)
    # A weaker penalty never fits worse, nor penalises less
    assert np.all(np.diff(path.neg_ll) <= 1e-9)
    assert np.all(np.diff(path.effective_df) > 0)
    plain = sp.penalty_path(sp.CoxPH.fit, X, Z, c=C, l1_ratio=1, n_penalties=2)
    assert plain.groups is None and plain.nonzero_groups is None
    assert "nonzero_groups" not in plain.table()


@pytest.mark.parametrize("name", ["CoxPH", "WeibullPH", "LogNormalAFT"])
def test_the_order_of_columns_and_the_names_do_not_matter(name):
    options = dict(c=C, penalizer=0.02, l1_ratio=0.9)
    model = FITS[name].fit(X, Z, penalty_groups=GROUPS, **options)
    order = np.array([4, 7, 1, 3, 0, 6, 2, 5])
    renamed = {"site": 7, "grade": 2, None: None}
    other = FITS[name].fit(
        X,
        Z[:, order],
        penalty_groups=[renamed[GROUPS[j]] for j in order],
        **options,
    )
    k = len(model.params) - 8
    assert_allclose(
        other.params[k:], model.params[k:][order], rtol=1e-7, atol=1e-9
    )
    assert_allclose(other.params[:k], model.params[:k], rtol=1e-7)


@pytest.mark.parametrize(
    "name",
    [
        "CoxPH",
        "WeibullPH",
        "WeibullAFT",
        "LogNormalAFT",
        "LogLogisticPO",
        "RoystonParmarPH",
    ],
)
def test_the_reference_level_does_not_matter(name):
    # The group is orthonormalised, so its coding is not part of the model:
    # the linear predictors differ by a constant and the baseline takes it.
    # (Not WeibullPO: odds of a Weibull times a constant are not a
    # Weibull's, so its unpenalised fit depends on the level too: below.)
    fitter = sp.PO(sp.LogLogistic) if name.endswith("PO") else FITS[name]
    options = dict(c=C, penalizer=0.02, l1_ratio=1, penalty_groups=GROUPS)
    model = fitter.fit(X, Z, **options)
    recoded = np.column_stack(
        [_dummies(SITE, 4, reference=2), _dummies(GRADE, 5, 4), Z[:, 7]]
    )
    other = fitter.fit(X, recoded, **options)
    assert other.neg_ll() == pytest.approx(model.neg_ll(), rel=1e-9)
    assert_allclose(
        other.sf([3.0], recoded[:20]), model.sf([3.0], Z[:20]), rtol=1e-6
    )
    # The lasso on each column is not so
    del options["penalty_groups"]
    a = fitter.fit(X, Z, **options).neg_ll()
    b = fitter.fit(X, recoded, **options).neg_ll()
    assert abs(a - b) > 1e-3


def test_standardise_false_is_the_length_of_the_coefficients():
    lam = 0.004
    model = sp.CoxPH.fit(
        X, Z, c=C, penalizer=lam, l1_ratio=1, standardise=False,
        penalty_groups=GROUPS,
    )  # fmt: skip
    u = _cox(model.params)[1]
    b = model.params
    assert np.all(b[:3] != 0)
    size = np.linalg.norm(b[:3])
    assert_allclose(u[:3], -lam * np.sqrt(3) * b[:3] / size, atol=1e-8)
    assert model.penalty.group_norms[0] == pytest.approx(size)


def test_the_norms_are_the_spread_of_each_groups_part():
    model = sp.CoxPH.fit(
        X, Z, c=C, penalizer=0.01, l1_ratio=1, penalty_groups=GROUPS
    )
    spread = [np.std(Z[:, g] @ model.params[g]) for g in COLUMNS]
    assert_allclose(model.penalty.group_norms, spread, rtol=1e-9)


def test_effective_df():
    # For a smooth part b'b / 2 - v'b the trace is, by hand, the sum over the
    # groups kept of 1 + (p_g - 1) |b_g| / |v_g|, with |b_g| = |v_g| - w_g.
    from surpyval.univariate.regression._group_penalty import solve_grouped

    v = np.array([1.0, 2.0, -2.0, 0.1, 0.2, 0.7])
    groups = [np.arange(3), np.arange(3, 5), np.array([5])]
    w = np.array([1.2, 0.5, 0.3])
    res = solve_grouped(
        lambda b: 0.5 * b @ b - v @ b,
        lambda b: b - v,
        lambda b: np.eye(6),
        np.zeros(6),
        np.arange(6),
        np.zeros(6),
        groups,
        w,
        1e-10,
    )
    assert res.verified
    assert_allclose(res.x[:3], v[:3] * (1 - 1.2 / 3), rtol=1e-12)
    assert_array_equal(res.x[3:5], 0.0)
    assert res.x[5] == pytest.approx(0.4)
    assert res.effective_df == pytest.approx(1 + 2 * (3 - 1.2) / 3 + 1)


def test_solve_block_against_its_conditions():
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        A = rng.normal(size=(4, 4))
        Q = A @ A.T + 1e-3 * np.eye(4)
        v = rng.normal(size=4) * 10 ** rng.uniform(-3, 3)
        w = np.linalg.norm(v) * rng.uniform(0.05, 1.3)
        b = solve_block(*np.linalg.eigh(Q), v, w)
        if np.linalg.norm(v) <= w:
            assert_array_equal(b, 0.0)
        else:
            breach = Q @ b - v + w * b / np.linalg.norm(b)
            assert np.max(np.abs(breach)) < 1e-10 * np.linalg.norm(v)


def test_more_columns_than_units():
    rng = np.random.default_rng(SEED)
    wide = rng.normal(size=(60, 90))
    x = rng.exponential(np.exp(-(wide[:, 0] - wide[:, 1] + wide[:, 2])))
    groups = np.repeat(np.arange(30), 3)
    model = sp.CoxPH.fit(
        x, wide, penalizer=0.12, l1_ratio=1, penalty_groups=groups
    )
    assert model.maximum == "not proven"
    assert model.penalty.group_norms[0] > 0
    assert 1 <= np.sum(model.penalty.group_norms > 0) < 30


def test_recovers_the_groups():
    # Fixed before it was run: 20 data sets of 400 units, eight categorical
    # covariates of four levels, two of them with effects (0.8, -0.8, 0.4).
    # Both are to be the first two groups in on at least 19, and in the fit
    # BIC chooses on all 20.
    rng = np.random.default_rng(SEED)
    first, chosen = 0, 0
    effect = np.array([0.0, 0.8, -0.8, 0.4])
    for _ in range(20):
        levels = rng.integers(0, 4, (400, 8))
        lp = effect[levels[:, 2]] + effect[levels[:, 5]]
        t = rng.exponential(np.exp(-lp))
        u = rng.exponential(2.0, 400)
        design = np.column_stack([_dummies(levels[:, j], 4) for j in range(8)])
        path = sp.penalty_path(
            sp.CoxPH.fit, np.minimum(t, u), design, c=(u < t).astype(int),
            l1_ratio=1, penalty_groups=np.repeat(np.arange(8), 3),
            n_penalties=15, min_ratio=0.02,
        )  # fmt: skip
        inside = np.array([m.penalty.group_norms > 0 for m in path.models])
        entry = np.where(inside.any(axis=0), inside.argmax(axis=0), 99)
        others = np.delete(entry, [2, 5])
        first += max(entry[2], entry[5]) < others.min()
        chosen += bool(np.all(path.best("bic").penalty.group_norms[[2, 5]]))
    assert first >= 19
    assert chosen == 20


def test_adaptive_path():
    path = sp.penalty_path(
        sp.CoxPH.fit, X, Z, c=C, l1_ratio=1, penalty_groups=GROUPS,
        adaptive=True, n_penalties=4,
    )  # fmt: skip
    full = sp.CoxPH.fit(X, Z, c=C).params
    spread = np.array([np.std(Z[:, g] @ full[g]) for g in COLUMNS])
    assert_allclose(
        path.models[1].penalty.penalizer,
        path.penalizers[1] / np.repeat(spread, [3, 4, 1]),
        rtol=1e-6,
    )
    start = sp.CoxPH.fit(X, Z, c=C, penalizer=0.0, penalty_groups=GROUPS)
    same = sp.penalty_path(
        sp.CoxPH.fit, X, Z, c=C, l1_ratio=1, penalty_groups=GROUPS,
        adaptive=start, penalizers=path.penalizers,
    )  # fmt: skip
    assert_array_equal(same.coefficients, path.coefficients)
    for other in (full, sp.CoxPH.fit(X, Z, c=C, penalizer=0.1)):
        with pytest.raises(ValueError, match="same `penalty_groups`"):
            sp.penalty_path(
                sp.CoxPH.fit, X, Z, c=C, l1_ratio=1, penalty_groups=GROUPS,
                adaptive=other,
            )  # fmt: skip


def test_weights_and_strata():
    rng = np.random.default_rng(SEED)
    copies = rng.integers(1, 4, N)
    options = dict(penalizer=0.03, l1_ratio=1, penalty_groups=GROUPS)
    counts = sp.WeibullPH.fit(X, Z, c=C, n=copies, **options)
    weighted = sp.WeibullPH.fit(X, Z, c=C, w=0.1 * copies, **options)
    rows = np.repeat(np.arange(N), copies)
    repeated = sp.WeibullPH.fit(X[rows], Z[rows], c=C[rows], **options)
    assert_allclose(weighted.params, counts.params, rtol=1e-6, atol=1e-9)
    assert_allclose(repeated.params, counts.params, rtol=1e-6, atol=1e-9)
    cox = dict(c=C, tie_method="breslow", **options)
    assert_allclose(
        sp.CoxPH.fit(X, Z, w=0.1 * copies, **cox).params,
        sp.CoxPH.fit(X, Z, n=copies, **cox).params,
        rtol=1e-6,
        atol=1e-9,
    )
    one = sp.CoxPH.fit(X, Z, strata=np.zeros(N), c=C, **options)
    assert_allclose(
        one.params, sp.CoxPH.fit(X, Z, c=C, **options).params, atol=1e-8
    )


@pytest.mark.parametrize("name", ["CoxPH", "WeibullPH", "WeibullAFT"])
def test_start_stop_rows(name):
    # Splitting a unit's follow-up into rows changes nothing.
    options = dict(penalizer=0.02, l1_ratio=1, penalty_groups=GROUPS)
    model = FITS[name].fit(X, Z, c=C, **options)
    i = np.repeat(np.arange(N), 2)
    xl = np.column_stack([0 * X, X / 2]).ravel()
    xr = np.column_stack([X / 2, X]).ravel()
    c = np.column_stack([np.ones(N, int), C]).ravel()
    split = FITS[name].fit_tvc(i, xl, xr, c, Z[i], **options)
    assert_allclose(split.params, model.params, rtol=1e-5, atol=1e-6)
    assert split.penalty.groups == tuple(GROUPS)
    # and so for the timeline of the same units (the value from each start)
    x = np.column_stack([0 * X, X]).ravel()
    timeline = FITS[name].fit_tvc_timeline(i, x, Z[i], c, **options)
    assert_allclose(timeline.params, model.params, rtol=1e-5, atol=1e-6)


def test_groups_by_name():
    frame = pd.DataFrame(Z, columns=NAMES)
    options = dict(c=C, penalizer=0.03, l1_ratio=1)
    model = sp.CoxPH.fit(X, Z, penalty_groups=GROUPS, **options)
    for groups in (
        {"site": NAMES[:3], "grade": NAMES[3:7]},
        {"site": [0, 1, 2], "grade": NAMES[3:7], "alone": "z"},
    ):
        named = sp.CoxPH.fit(X, frame, penalty_groups=groups, **options)
        assert_array_equal(named.params, model.params)
        assert_array_equal(
            named.penalty.group_norms, model.penalty.group_norms
        )
    assert named.penalty.groups == ("site",) * 3 + ("grade",) * 4 + ("alone",)


@pytest.mark.parametrize("name", FITS)
def test_saving_the_printout_and_no_inference(name):
    model = FITS[name].fit(
        X, Z, c=C, penalizer=0.05, l1_ratio=1, penalty_groups=GROUPS
    )
    d = json.loads(json.dumps(model.to_dict()))
    assert d["penalty"]["groups"] == GROUPS
    assert d["schema"] == required_schema(d) == 8
    for back in (from_dict(d), pickle.loads(pickle.dumps(model))):
        assert back.penalty.groups == model.penalty.groups
        assert_array_equal(back.penalty.group_norms, model.penalty.group_norms)
        assert_allclose(back.sf([3.0], Z[:2]), model.sf([3.0], Z[:2]))
        assert repr(back) == repr(model)
    kept = int(np.sum(model.penalty.group_norms > 0))
    assert f"{kept} of 3 groups of columns not 0" in repr(model)
    assert np.all(np.isnan(model.summary().filter(like="se(")))
    with pytest.raises(ValueError, match="fitted with a penalty"):
        model.standard_errors()
    k = model.penalty.effective_df
    assert model.aic() == pytest.approx(2 * k + 2 * model.neg_ll())
    # A fit without groups is saved as it was
    plain = FITS[name].fit(X, Z, c=C, penalizer=0.05, l1_ratio=1).to_dict()
    assert set(plain["penalty"]) == {
        "penalizer", "l1_ratio", "standardise", "scale", "effective_df"
    }  # fmt: skip
    assert required_schema(plain) < 8


def test_bootstrap_refits_the_groups():
    model = sp.CoxPH.fit(
        X, Z, c=C, penalizer=0.05, l1_ratio=1, penalty_groups=GROUPS
    )
    from surpyval._bootstrap import Resample
    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    resampling = _cox_bootstrap.cox_resampling(model)
    order = np.arange(N)
    refit = resampling.refit(Resample(drawn=order, counts=np.ones(N, int)))
    assert refit.penalty.groups == model.penalty.groups
    assert_allclose(refit.params, model.params, atol=1e-10)
    bounds = model.cb(5.0, Z[0], method="bootstrap", n_boot=20, random_state=1)
    assert np.all(np.isfinite(bounds))


OPTIONS = dict(c=C, penalizer=0.05, l1_ratio=1)


@pytest.mark.parametrize(
    "options, match",
    [
        (dict(penalizer=None, l1_ratio=0.0), "needs a penalizer"),
        (dict(l1_ratio=0.0), "leave l1_ratio out for the group lasso"),
        (dict(penalty_groups=["a", "b"]), r"one label per .*\(8\); got 2"),
        (dict(penalty_groups="site"), "one label per covariate column"),
        (dict(penalty_groups=[0.5] * 8), "a string or a whole number"),
        (dict(penalty_groups={"a": [0, 8]}), "columns 0 to 7"),
        (dict(penalty_groups={"a": [0, 1], "b": [1]}), "given twice"),
        (dict(penalty_groups={"a": []}), "has no columns"),
        (dict(penalty_groups={"a": ["s1"]}), "no column names"),
        (dict(penalty_groups={None: [1]}), "needs a name"),
        (
            dict(penalizer=[0.1, 0.2, 0.1] + [0.1] * 5),
            "columns of one group take one penalty",
        ),
    ],
)
def test_refusals(options, match):
    call = {**OPTIONS, "penalty_groups": GROUPS, **options}
    with pytest.raises(ValueError, match=match):
        sp.CoxPH.fit(X, Z, **call)


def test_refuses_a_column_name_that_is_not_there():
    with pytest.raises(ValueError, match="'s9', which is not a column"):
        sp.CoxPH.fit(
            X,
            pd.DataFrame(Z, columns=NAMES),
            penalty_groups={"site": ["s1", "s9"]},
            **OPTIONS,
        )


def test_refuses_dependent_columns_in_a_group():
    # Every level's dummy: with a baseline they are linearly dependent.
    every = np.column_stack([(SITE == k).astype(float) for k in range(4)])
    with pytest.raises(ValueError, match=r"column\(s\) 3 of Z.*reference"):
        sp.CoxPH.fit(X, every, penalty_groups=["site"] * 4, **OPTIONS)
    # Without standardisation nothing is inverted, and it is a model
    model = sp.CoxPH.fit(
        X, every, penalty_groups=["site"] * 4, standardise=False,
        c=C, penalizer=0.01, l1_ratio=1,
    )  # fmt: skip
    assert model.maximum == "not proven"
    assert np.all(model.params != 0)


def test_refused_by_name_where_it_is_not_built():
    groups = dict(penalizer=0.1, l1_ratio=1, penalty_groups=GROUPS)
    e = np.where(C == 1, None, "a").astype(object)
    for call, name in [
        (lambda: sp.WeibullFrailty.fit(X, Z, np.arange(N) % 9, **groups),
         "Frailty"),
        (lambda: sp.ProportionalOdds.fit(X, Z, c=C, **groups),
         "ProportionalOdds"),
        (lambda: sp.WeibullDistributional.fit(X, Z, c=C, **groups),
         "WeibullDistributional"),
        (lambda: sp.AdditiveHazards.fit(X, Z, c=C, **groups),
         "AdditiveHazards"),
        (lambda: sp.FineGray.fit(X, Z, e, event="a", **groups), "FineGray"),
        (lambda: sp.ProportionalIntensityHPP.fit(X, Z, **groups),
         "ProportionalIntensityHPP"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match="does not take penalty_groups"):
            call()
        with pytest.raises(ValueError, match=name):
            call()
    with pytest.raises(ValueError, match="does not take penalty_groups"):
        sp.stability_selection(
            sp.CoxPH.fit, X, Z, c=C, q=2, cutoff=0.7, penalty_groups=GROUPS
        )

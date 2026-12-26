"""The group lasso, ``fit(..., penalizer=, penalty_groups=)``: columns
penalised together. Checked against its closed form where the covariates are
orthonormal, the conditions that define the minimum (the gradient of the
model's own likelihood by finite differences), the lasso for groups of one,
and the choice of a category's reference level, which must not matter.

(Written for a second implementation, given up for this one after their fits
agreed, coefficients to 2e-9, on 288 random fits.)"""

import json
import math

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval import CoxPH, penalty_path
from surpyval.univariate.regression._group_penalty import (
    group_columns,
    resolve_groups,
    solve_grouped,
)

GROUPS = ["cat"] * 3 + ["noise"] * 2 + ["z"]


def _data(N=250, seed=20261228):
    rng = np.random.default_rng(seed)
    cat, noise = rng.integers(0, 4, N), rng.integers(0, 3, N)
    z = rng.normal(size=N)
    eta = np.array([0.0, 0.6, 0.9, -0.3])[cat] + 0.4 * z
    t = 10 * rng.weibull(1.5, N) * np.exp(-eta / 1.5)
    end = rng.uniform(5, 20, N)
    x, c = np.minimum(t, end), (t > end).astype(int)
    return x, c, cat, noise, z


def _design(cat, noise, z, reference=0):
    levels = [cat == k for k in range(4) if k != reference]
    return np.column_stack([*levels, noise == 1, noise == 2, z]).astype(float)


# -- closed forms -----------------------------------------------------------
def test_two_groups_on_an_orthonormal_design():
    """``f = |b - y|^2 / 2``: each group is ``y_g`` shortened by the weight,
    ``max(1 - l1 / |y_g|, 0) y_g``. Its degrees of freedom are Yuan and Lin's
    there: 1 a group kept and ``(p_g - 1) |b_g| / |y_g|``."""
    y = np.array([3.0, 4.0, 0.3, -0.2, 0.4])
    groups = [np.array([0, 1]), np.array([2, 3, 4])]
    l1 = np.array([1.0, 0.6])
    for scale in (1.0, 0.5):  # (with the second group out, and in)
        found = solve_grouped(
            lambda b: 0.5 * float(np.sum((b - y) ** 2)),
            lambda b: b - y,
            lambda b: np.eye(5),
            np.zeros(5),
            np.arange(5),
            np.zeros(5),
            groups,
            l1 * scale,
            1e-12,
        )
        want = np.empty(5)
        df = 0.0
        for g, w in zip(groups, l1 * scale):
            size = np.linalg.norm(y[g])
            want[g] = max(1 - w / size, 0) * y[g]
            if size > w:
                df += 1 + (g.size - 1) * np.linalg.norm(want[g]) / size
        np.testing.assert_allclose(found.x, want, atol=1e-12)
        assert found.verified
        assert found.effective_df == pytest.approx(df, rel=1e-10)
        assert not found.x[2:].any() == (scale == 1.0)


@pytest.mark.parametrize("fitter", [CoxPH, sp.WeibullPH])
def test_groups_of_one_are_the_lasso(fitter):
    x, c, *rest = _data()
    Z = _design(*rest)
    kw = {"c": c, "penalizer": 0.04}
    ours = fitter.fit(x, Z, penalty_groups=range(6), **kw)
    lasso = fitter.fit(x, Z, l1_ratio=1, **kw)
    np.testing.assert_allclose(ours.params, lasso.params, atol=1e-8)
    assert ours.penalty.effective_df == pytest.approx(
        lasso.penalty.effective_df, rel=1e-8
    )


@pytest.mark.parametrize("fitter", [CoxPH, sp.WeibullPH, sp.WeibullPO])
def test_no_penalty_is_the_unpenalised_fit(fitter):
    x, c, *rest = _data()
    Z = _design(*rest)
    ours = fitter.fit(x, Z, c=c, penalizer=0, penalty_groups=GROUPS)
    plain = fitter.fit(x, Z, c=c)
    # The two are different searches. The plain one may stop with a gradient
    # of about 1e-4 (WeibullPO: 7e-5, where the penalised one reaches
    # 1e-14), so they agree to about 1e-5 in the coefficients, and the
    # penalised fit is never the higher of the two.
    np.testing.assert_allclose(ours.params, plain.params, rtol=0, atol=1e-5)
    value, _ = _neg_ll(ours)
    assert value(np.array(ours.params)) <= value(np.array(plain.params)) + 1e-9
    assert ours.penalty.effective_df == pytest.approx(len(plain.params))


# -- the defining conditions ------------------------------------------------
FITS = {
    "CoxPH": (CoxPH, {}),
    "CoxPH strata": (CoxPH, {"strata": np.arange(250) % 2}),
    "CoxPH weights": (CoxPH, {"w": 1 + (np.arange(250) % 3)}),
    "WeibullPH": (sp.WeibullPH, {}),
    "WeibullAFT": (sp.WeibullAFT, {}),
    "WeibullPO": (sp.WeibullPO, {}),
    "RoystonParmarPH": (sp.RoystonParmarPH, {}),
}


def _neg_ll(model):
    """The model's negative log-likelihood as a function of the parameters
    it searched, and where its coefficients start."""
    if hasattr(model, "neg_ll_of"):
        return model.neg_ll_of, 0
    return (lambda p: float(model.model.neg_ll(model.data, *p))), model.k_dist


@pytest.mark.parametrize("standardise", [True, False])
@pytest.mark.parametrize("name", FITS)
def test_the_fit_meets_the_conditions_of_the_minimum(name, standardise):
    x, c, *rest = _data()
    Z = _design(*rest)
    fitter, extra = FITS[name]
    seen = set()
    weights = np.asarray(extra.get("w", np.ones(x.size)), dtype=float)
    weights = weights / weights.sum()
    for lam in (0.02, 0.12, 0.4):
        model = fitter.fit(
            x,
            Z,
            c=c,
            penalizer=lam,
            standardise=standardise,
            penalty_groups=GROUPS,
            **extra,
        )
        fun, k = _neg_ll(model)
        at = np.asarray(model.params, dtype=float)
        slope = np.empty(at.size)
        for j in range(at.size):
            h = 1e-5 * max(1, abs(at[j]))
            e = np.eye(at.size)[j] * h
            slope[j] = (fun(at + e) - fun(at - e)) / (2 * h)
        # (a weighted Cox model's function is of the weights as given)
        slope /= weights.size if "w" not in extra else extra["w"].sum()
        b = at[k:]
        assert np.max(np.abs(slope[:k]), initial=0) < 1e-5
        for g in group_columns(tuple(GROUPS)):
            X = Z[:, g] - weights @ Z[:, g]
            M = (X * weights[:, None]).T @ X if standardise else np.eye(g.size)
            size = math.sqrt(b[g] @ M @ b[g])
            pull = slope[k + g]
            weight = lam * math.sqrt(g.size)
            if b[g].any():
                assert np.all(b[g] != 0)
                np.testing.assert_allclose(
                    pull, -weight * M @ b[g] / size, atol=2e-6
                )
            else:
                dual = math.sqrt(pull @ np.linalg.solve(M, pull))
                assert dual <= weight + 2e-6
            seen.add(bool(b[g].any()))
    assert seen == {True, False}  # both conditions were looked at


@pytest.mark.parametrize("fitter", [CoxPH, sp.WeibullPH, sp.WeibullAFT])
def test_the_reference_level_does_not_matter(fitter):
    """Another reference level is the same model, group for group: its
    coefficients are the differences to the new level. (Of the fits whose
    baseline takes up a constant.) The plain lasso does depend on it."""
    x, c, *rest = _data()
    kw = {"c": c, "penalizer": 0.05}
    fits = [
        fitter.fit(x, _design(*rest, reference=r), penalty_groups=GROUPS, **kw)
        for r in (0, 2)
    ]
    a, b = (np.asarray(m.params, dtype=float)[-6:] for m in fits)
    np.testing.assert_allclose(b[0], -a[1], atol=1e-5)
    np.testing.assert_allclose(b[1:3], [a[0] - a[1], a[2] - a[1]], atol=1e-5)
    np.testing.assert_allclose(b[3:], a[3:], atol=1e-5)
    assert fits[0].neg_ll() == pytest.approx(fits[1].neg_ll(), abs=1e-6)
    assert fits[0].penalty.effective_df == pytest.approx(
        fits[1].penalty.effective_df, abs=1e-4
    )
    plain = [
        fitter.fit(x, _design(*rest, reference=r), l1_ratio=1, **kw).neg_ll()
        for r in (0, 2)
    ]
    assert abs(plain[0] - plain[1]) > 0.01


# -- the path ---------------------------------------------------------------
def test_a_path_keeps_or_drops_whole_groups():
    x, c, *rest = _data()
    path = penalty_path(
        CoxPH.fit,
        x,
        _design(*rest),
        c=c,
        n_penalties=12,
        penalty_groups=GROUPS,
    )
    sizes = set()
    for model in path.models:
        kept = np.asarray(model.params) != 0
        for g in group_columns(tuple(GROUPS)):
            assert kept[g].all() or not kept[g].any()
        sizes.add(int(kept.sum()))
    assert 0 in sizes and 6 in sizes and len(sizes) > 2
    best = np.asarray(path.best("bic").params) != 0
    assert best[[0, 5]].all()  # (the two that matter)
    # The largest penalty is where the first group comes in: its slope at 0
    top = path.penalizers[0]
    below = CoxPH.fit(
        x,
        _design(*rest),
        c=c,
        penalizer=0.999 * top,
        penalty_groups=GROUPS,
    )
    assert np.any(np.asarray(below.params) != 0)


def test_a_group_can_go_unpenalised():
    x, c, *rest = _data()
    Z = _design(*rest)
    pen = np.array([0, 0, 0, 5, 5, 5.0])
    model = CoxPH.fit(x, Z, c=c, penalizer=pen, penalty_groups=GROUPS)
    plain = CoxPH.fit(x, Z[:, :3], c=c)
    np.testing.assert_allclose(model.params[:3], plain.params, atol=1e-6)
    assert not np.any(model.params[3:])


# -- how groups are given, kept and refused ---------------------------------
def test_groups_by_name():
    x, c, *rest = _data()
    names = ["b", "c", "d", "n1", "n2", "z"]
    Z = pd.DataFrame(_design(*rest), columns=names)
    kw = {"c": c, "penalizer": 0.05}
    by_label = CoxPH.fit(x, Z, penalty_groups=GROUPS, **kw)
    by_name = CoxPH.fit(
        x, Z, penalty_groups={"cat": ["b", "c", "d"], "noise": [3, 4]}, **kw
    )
    np.testing.assert_array_equal(by_label.params, by_name.params)
    assert by_label.penalty.groups == tuple(GROUPS)
    assert by_name.penalty.groups == ("cat",) * 3 + ("noise",) * 2 + (None,)
    back = sp.from_dict(json.loads(json.dumps(by_name.to_dict())))
    assert back.penalty.groups == by_name.penalty.groups
    assert repr(back) == repr(by_name)
    assert "of 3 groups of columns not 0" in repr(by_name)
    assert "groups" not in CoxPH.fit(x, Z, **kw).to_dict()["penalty"]
    # A group with a column's name does not take that column in
    assert resolve_groups({"z": ["b"]}, 6, names)[-1] is None


@pytest.mark.parametrize(
    "groups,match",
    [
        (["a", "b"], "one label per covariate column"),
        ("cat", "one label per covariate column"),
        ({"g": ["b"]}, "Z has no column"),
        (["a"] * 4 + ["b", "c"], "take one penalty"),
    ],
)
def test_groups_refused(groups, match):
    x, c, *rest = _data()
    pen = [0.1, 0.1, 0.1, 0.2, 0.2, 0.1]
    with pytest.raises(ValueError, match=match):
        CoxPH.fit(x, _design(*rest), c=c, penalizer=pen, penalty_groups=groups)


def test_groups_refused_by_name():
    x, c, *rest = _data()
    Z = pd.DataFrame(_design(*rest), columns=list("bcdefz"))
    kw = {"c": c, "penalizer": 0.1}
    with pytest.raises(ValueError, match="not a column"):
        CoxPH.fit(x, Z, penalty_groups={"g": ["nope"]}, **kw)
    with pytest.raises(ValueError, match="given twice"):
        CoxPH.fit(x, Z, penalty_groups={"g": ["b"], "h": ["b", "c"]}, **kw)
    with pytest.raises(ValueError, match="needs a penalizer"):
        CoxPH.fit(x, Z, c=c, penalty_groups={"g": ["b", "c"]})
    with pytest.raises(ValueError, match="does not take penalty_groups"):
        sp.ProportionalOdds.fit(x, Z, penalty_groups={"g": ["b", "c"]}, **kw)
    with pytest.raises(ValueError, match="no effect with l1_ratio=0"):
        CoxPH.fit(x, Z, penalty_groups=GROUPS, l1_ratio=0, **kw)
    with pytest.raises(ValueError, match="no effect with l1_ratio=0"):
        penalty_path(CoxPH.fit, x, Z, c=c, l1_ratio=0, penalty_groups=GROUPS)


@pytest.mark.parametrize("fitter", [CoxPH, sp.WeibullPH])
def test_without_an_l1_ratio_it_is_the_group_lasso(fitter):
    x, c, *rest = _data()
    Z = _design(*rest)
    kw = {"c": c, "penalty_groups": GROUPS}
    alone = fitter.fit(x, Z, penalizer=0.05, **kw)
    assert alone.penalty.l1_ratio == 1.0
    asked = fitter.fit(x, Z, penalizer=0.05, l1_ratio=1, **kw)
    np.testing.assert_array_equal(alone.params, asked.params)
    # a ridge part beside it is asked for
    both = fitter.fit(x, Z, penalizer=0.05, l1_ratio=0.5, **kw)
    assert np.max(np.abs(both.params - alone.params)) > 1e-3
    path = penalty_path(fitter.fit, x, Z, penalizers=[0.05], **kw)
    assert path.l1_ratio == 1.0
    np.testing.assert_array_equal(path.models[0].params, alone.params)
    # and without groups the default is a ridge, as before
    ridge = fitter.fit(x, Z, c=c, penalizer=0.05)
    assert ridge.penalty.l1_ratio == 0.0 and np.all(ridge.params != 0)


def test_every_level_of_a_category_is_refused():
    x, c, cat, *_ = _data()
    Z = np.column_stack([cat == k for k in range(4)]).astype(float)
    with pytest.raises(ValueError, match="not linearly independent"):
        CoxPH.fit(x, Z, c=c, penalizer=0.1, penalty_groups=["g"] * 4)


def test_a_bootstrap_refits_with_the_groups():
    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    x, c, *rest = _data()
    model = CoxPH.fit(
        x, _design(*rest), c=c, penalizer=0.05, penalty_groups=GROUPS
    )
    data = model._fit_data
    rows = [data[k] for k in ("x", "Z", "c", "n", "tl")]
    again = _cox_bootstrap._refit(model, *rows, None, None)
    np.testing.assert_allclose(again.params, model.params, atol=1e-8)
    assert again.penalty.groups == model.penalty.groups

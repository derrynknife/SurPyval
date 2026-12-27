"""The Wald bounds of a regression with no finite maximum
(``utils.wald_maximum``, ``univariate.regression._ran_off``).

In a group nobody failed, so its coefficient runs off. The reference for a
bound that stays is the same bound of the fit without that group: the
likelihood that is left at the limit is the others' alone.
"""

import copy
import functools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.wald_maximum import wald_as_computed

X = np.array([3.1, 4.7, 5.2, 6.8, 7.7, 8.1, 9.4, 10.6, 11.9, 13.5, 14.2, 17.3])
C = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
W = np.array([0.3, -1.1, 0.6, 1.4, -0.2, -0.9, 0.1, 0.8, -1.6, 0.5, -0.4, 1.2])
#: The group in which nobody failed
LATE, W_LATE = np.array([2.5, 4.0, 6.5, 7.0]), np.array([0.2, -0.7, 1.0, 0.4])
AT = 0.4  # the second covariate asked of
CLOSE = 5e-5  # (the search stops where 1e-4 failures or fewer are expected)

ANY_GROUP = [
    sp.WeibullPH,
    sp.ExponentialPH,
    sp.WeibullAFT,
    sp.LogNormalAFT,
]
GROUP_1 = [*ANY_GROUP, sp.LogNormalPH, sp.WeibullPO, sp.LogNormalPO]


def data(others):
    """Every unit, the group ``others`` being that in which some failed."""
    g = np.r_[np.full(X.size, others), np.full(LATE.size, 1 - others)]
    Z = np.column_stack([g.astype(float), np.r_[W, W_LATE]])
    return np.r_[X, LATE], Z, np.r_[C, np.ones(LATE.size, dtype=int)]


def quietly_fitted(fitter, x, Z, c):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            model = fitter.fit(x, Z=Z, c=c)
    assert model.maximum == "no finite maximum"
    return model


@functools.cache
def fitted(fitter, others=0):
    x, Z, c = data(others)
    model = quietly_fitted(fitter, x, Z, c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        left = fitter.fit(X, Z=W[:, None], c=C)
    assert left.maximum in ("verified", "not proven")
    return model, left


def told(call):
    """``(what it gave, its warnings)``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(call(), dtype=float)
    return out, [str(w.message) for w in caught]


FUNCTIONS = [
    ("sf", lambda m, Z: m.cb([4.0, 9.0], Z=Z)),
    ("hf", lambda m, Z: m.cb([4.0, 9.0], Z=Z, on="hf")),
    ("upper", lambda m, Z: m.cb([4.0, 9.0], Z=Z, bound="upper")),
    ("quantile", lambda m, Z: m.quantile_cb([0.1, 0.5], Z=Z)),
    ("mean", lambda m, Z: m.mean_cb(Z=Z)),
    ("rmst", lambda m, Z: m.rmst_cb(8.0, Z=Z)),
    ("cs", lambda m, Z: m.cs_cb(3.0, 2.0, Z=Z)),
]


@pytest.mark.parametrize(
    "fitter, others",
    [(f, 0) for f in GROUP_1] + [(f, 1) for f in ANY_GROUP],
    ids=str,
)
def test_the_bounds_that_stay_are_those_of_the_units_left(fitter, others):
    model, left = fitted(fitter, others)
    names = {"coef_1": "coef_0"}
    baseline = list(left.parameter_names[: left.k_dist])
    names.update({k: k for k in baseline if k not in model._ran_off})
    assert ("coef_0" in model._ran_off) and "coef_1" not in model._ran_off
    if others == 0:
        assert set(names) == {"coef_1", *baseline}
    for name, same in names.items():
        found, said = told(lambda: model.param_cb(name))
        np.testing.assert_allclose(
            found, left.param_cb(same), rtol=CLOSE, atol=CLOSE
        )
        assert said == []
    for what, ask in FUNCTIONS:
        found, said = told(lambda: ask(model, [[others, AT]]))
        want, _ = told(lambda: ask(left, [[AT]]))
        np.testing.assert_allclose(found, want, rtol=CLOSE, err_msg=what)
        assert said == [], what


@pytest.mark.parametrize("fitter", ANY_GROUP, ids=str)
@pytest.mark.parametrize("others", [0, 1])
def test_what_depends_on_the_group_is_nan_with_one_warning(fitter, others):
    model, _ = fitted(fitter, others)
    asks = [("coef", lambda m, _: m.param_cb("coef_0")), *FUNCTIONS]
    for what, ask in asks:
        found, said = told(lambda: ask(model, [[1 - others, AT]]))
        assert np.isnan(found).all(), what
        assert len(said) == 1, (what, said)
        assert "no finite maximum" in said[0]


def test_only_the_rows_that_depend_on_it_are_nan():
    model, left = fitted(sp.WeibullPH)
    Z = [[0, AT], [1, AT], [0, -AT]]
    found, said = told(lambda: model.cb([5.0, 5.0, 8.0], Z=Z))
    assert np.isnan(found[1]).all()
    np.testing.assert_allclose(
        found[[0, 2]], left.cb([5.0, 8.0], Z=[[AT], [-AT]]), rtol=CLOSE
    )
    assert len(said) == 1 and "at 1 of 3 points" in said[0]


def test_cox_curves():
    for others in (0, 1):
        model, left = fitted(sp.CoxPH, others)
        found, said = told(lambda: model.cb([5.0, 9.0], Z=[[others, AT]]))
        np.testing.assert_allclose(
            found, left.cb([5.0, 9.0], Z=[[AT]]), rtol=CLOSE
        )
        assert said == []
        found, said = told(lambda: model.cb([5.0, 9.0], Z=[[1 - others, AT]]))
        assert np.isnan(found).all() and len(said) == 1


def test_proportional_odds_coefficients():
    model, left = fitted(sp.ProportionalOdds)
    np.testing.assert_allclose(
        model.param_cb("coef_1"), left.param_cb("coef_0"), rtol=CLOSE
    )
    found, said = told(lambda: model.param_cb("coef_0"))
    assert np.isnan(found).all() and len(said) == 1


def test_a_fit_short_of_its_limit_gives_no_bound():
    """Stopped where the group is still expected to fail now and then, the
    others' parameters are not at their values without it."""
    model = copy.copy(fitted(sp.WeibullPH)[0])
    model.params = model.params.copy()
    model.params[model.k_dist] = -3.0
    model._fit_centring = None
    found, said = told(lambda: model.param_cb("beta"))
    assert np.isnan(found).all() and len(said) == 1


def test_with_no_record_of_what_ran_off_every_bound_is_nan():
    """As where a shape runs off, with which everything moves (the record
    then names every parameter), or of a model restored from a dictionary."""
    model = copy.copy(fitted(sp.WeibullPH)[0])
    for record in (frozenset(model.parameter_names), frozenset()):
        model._ran_off = record
        for name in model.parameter_names:
            found, said = told(lambda: model.param_cb(name))
            assert np.isnan(found).all() and len(said) == 1
        found, said = told(lambda: model.cb([5.0], Z=[[0, AT]]))
        assert np.isnan(found).all() and len(said) == 1


@pytest.mark.parametrize(
    "state", ["verified", "not proven", "unverified", "local maximum"]
)
def test_any_other_state_keeps_its_bounds(state):
    """The rule is for "no finite maximum" alone: a model in any other state
    has the bounds that are computed, and none of the rule's warnings."""
    model, left = fitted(sp.WeibullPH)
    model = copy.copy(model)
    with wald_as_computed(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = [ask(model, [[1, AT]]) for _, ask in FUNCTIONS]
        param = model.param_cb("coef_0")
    model.maximum = state
    for (what, ask), was in zip(FUNCTIONS, want):
        found, said = told(lambda: ask(model, [[1, AT]]))
        np.testing.assert_array_equal(found, was, err_msg=what)
        assert not any("no finite maximum" in s for s in said)
    np.testing.assert_array_equal(
        told(lambda: model.param_cb("coef_0"))[0], param
    )
    for _, ask in FUNCTIONS:
        assert np.isfinite(told(lambda: ask(left, [[AT]]))[0]).all()


@pytest.mark.parametrize("fitter", [sp.WeibullPH, sp.WeibullDistributional])
def test_the_likelihood_ratio_bound_is_named_and_answers(fitter):
    x, Z, c = data(0)
    model = quietly_fitted(fitter, x, Z, c)
    asks = [("coef", lambda m, _, **kw: m.param_cb("coef_0", **kw))]
    asks = asks if fitter is sp.WeibullPH else []
    asks += [("sf", lambda m, Z, **kw: m.cb([4.0], Z=Z, **kw))]
    for what, ask in asks:
        said = told(lambda: ask(model, [[1, AT]]))[1]
        assert "Use method='lr'" in said[0], what
        found = told(lambda: ask(model, [[1, AT]], method="lr"))[0]
        assert not np.isnan(found).any(), what


def test_other_kinds_of_bound_are_as_they_were():
    model, _ = fitted(sp.WeibullPH)
    found, said = told(lambda: model.param_cb("beta", method="lr"))
    assert np.isfinite(found).all()
    assert not any("Wald" in s for s in said)


#: What each unit failed of: "a" never in the group that runs off
CAUSE = [["a", "b", None][k] for k in (0, 1, 2, 0, 1, 0, 2, 0, 0, 1, 2, 0)]
CAUSE_LATE = ["b", None, "b", None]


def test_competing_risks_keep_what_no_cause_ran_off_in():
    """The all-cause bound at the group with every cause's failures has the
    variance of the two causes' hazards, that of "a" from its fit without
    the other group."""
    from surpyval.univariate.competing_risks._assembly import (
        wald_all_cause_bound,
    )

    x, Z, _ = data(0)
    fit = sp.ParametricCompetingRisksRegression.fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            model = fit(x, Z, CAUSE + CAUSE_LATE)
    states = {k: part.maximum for k, part in model.models.items()}
    assert states["a"] == "no finite maximum" != states["b"]
    is_a = np.array([0 if k == "a" else 1 for k in CAUSE])
    alone = sp.WeibullPH.fit(X, Z=W[:, None], c=is_a)

    def hazard(part, row, t=5.0):
        p = np.asarray(part.params)

        def H(q):
            return (t / q[0]) ** q[1] * np.exp(np.dot(row, q[2:]))

        steps = np.eye(p.size) * 1e-6
        slope = np.array([(H(p + s) - H(p - s)) / 2e-6 for s in steps])
        return H(p), slope @ part.covariance() @ slope

    H_a, var_a = hazard(alone, [AT])
    H_b, var_b = hazard(model.models["b"], [0, AT])
    want = wald_all_cause_bound(
        np.array([H_a + H_b]),
        np.array([var_a + var_b]),
        np.array([5.0]),
        "sf",
        0.05,
        "two-sided",
    )
    found, said = told(lambda: model.cb([5.0], Z=[[0, AT]], on="sf"))
    np.testing.assert_allclose(found, want, rtol=CLOSE)
    assert said == []
    for on, event in (("sf", None), ("cif", "b"), ("sf", "a")):
        found, said = told(
            lambda: model.cb([5.0], Z=[[1, AT]], on=on, event=event)
        )
        assert np.isnan(found).all() and len(said) == 1
    # The cause that has a maximum has its own bounds everywhere
    found, said = told(
        lambda: model.cb([5.0], Z=[[1, AT]], on="sf", event="b")
    )
    np.testing.assert_allclose(
        found, model.models["b"].cb([5.0], Z=[[1, AT]]), rtol=1e-12
    )
    assert said == []


def test_a_frailty_model_keeps_what_the_group_does_not_touch():
    x, Z, c = data(0)
    clusters = np.arange(x.size) % 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            model = sp.WeibullFrailty.fit(x, Z=Z, c=c, groups=clusters)
        left = sp.WeibullFrailty.fit(
            X, Z=W[:, None], c=C, groups=clusters[: X.size]
        )
    assert model.maximum == "no finite maximum" != left.maximum
    for name, same in (("alpha",) * 2, ("beta",) * 2, ("coef_1", "coef_0")):
        found, said = told(lambda: model.param_cb(name))
        np.testing.assert_allclose(found, left.param_cb(same), rtol=CLOSE)
        assert said == []
    found, said = told(lambda: model.param_cb("coef_0"))
    assert np.isnan(found).all() and len(said) == 1


def test_the_warning_points_at_the_caller():
    with pytest.warns(UserWarning, match="no finite maximum") as caught:
        fitted(sp.WeibullPH)[0].param_cb("coef_0")
    assert [w.filename for w in caught] == [__file__]

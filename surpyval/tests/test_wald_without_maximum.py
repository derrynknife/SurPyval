"""The Wald bounds of copulas and recurrent-event models with no finite
maximum (``utils.wald_maximum``): ``nan``, with one warning, but for those of
an event type whose own fit has one. (Distributions and regressions have
files of their own, by the same name.)"""

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import surpyval as sp
from surpyval.multivariate import Clayton, Frank, Gumbel, Joe
from surpyval.recurrent import (
    AndersenGill,
    CauseSpecificAndersenGill,
    CoxLewis,
    CrowAMSAA,
    GoelOkumoto,
)
from surpyval.utils.no_maximum import fit_anyway


def quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            return call()


def told(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(call(), dtype=float)
    return out, [str(w.message) for w in caught]


def is_nan_once(call):
    found, said = told(call)
    assert np.isnan(found).all(), found
    assert len(said) == 1, said
    assert re.search("no finite maximum|is undefined", said[0])


@pytest.mark.parametrize("copula", [Clayton, Frank, Gumbel, Joe], ids=str)
def test_a_copula_of_two_series_in_one_order(copula):
    """theta ran to 1.8e15, with an interval of [1.7836e15, 1.7837e15] and a
    Kendall's tau of [1, 1], in silence."""
    x = 10.0 * (-np.log1p(-(np.arange(1, 21) - 0.3) / 20.4)) ** 0.5
    model = quietly(
        lambda: copula.fit(
            np.column_stack([x, x / 2]), margins=[sp.Weibull, sp.Weibull]
        )
    )
    assert model.maximum == "no finite maximum"
    is_nan_once(lambda: model.param_cb(model.parameter_names[0]))
    is_nan_once(lambda: model.cb([[5.0, 2.5]]))
    is_nan_once(lambda: model.kendall_tau_cb())


#: Counts of two systems: all three events of one before 2, of 5 watched
COUNTS = dict(
    x=[[0, 10], [0, 2], [2, 5]], i=[0, 1, 1], c=[2, 2, 2], n=[2, 3, 0]
)


@pytest.mark.parametrize("fitter", [GoelOkumoto, CoxLewis, CrowAMSAA], ids=str)
def test_a_rate_that_gathers_at_the_start(fitter):
    model = quietly(lambda: fitter.fit(**COUNTS))
    assert model.maximum == "no finite maximum"
    for name in model.parameter_names:
        is_nan_once(lambda: model.param_cb(name))
    is_nan_once(lambda: model.cif_cb([5.0]))
    named = "Use method='lr'" in told(lambda: model.cif_cb([5.0]))[1][0]
    found = told(lambda: model.cif_cb([5.0], method="lr"))[0]
    assert named == (fitter != CoxLewis)
    # (a Cox-Lewis had none: no events where none are expected had no
    # likelihood, and its search met nan)
    assert np.isfinite(found).all()
    if fitter is not CrowAMSAA:
        np.testing.assert_allclose(found, [[0.896502, 5.373195]], rtol=1e-5)
    is_nan_once(lambda: model.iif_cb([5.0]))


#: Three items of each group; "a" happens in group 0 alone, "b" in both
ROWS = [
    # item, group, time, type
    (1, 0, 2.0, "a"),
    (1, 0, 5.0, "b"),
    (1, 0, 7.0, "a"),
    (1, 0, 9.0, None),
    (2, 0, 3.0, "b"),
    (2, 0, 6.0, "a"),
    (2, 0, 9.0, None),
    (3, 0, 4.0, "a"),
    (3, 0, 9.0, None),
    (4, 1, 3.5, "b"),
    (4, 1, 9.0, None),
    (5, 1, 6.5, "b"),
    (5, 1, 9.0, None),
    (6, 1, 9.0, None),
]


def test_an_event_type_with_a_maximum_keeps_its_bounds():
    i, g, x, e = (list(column) for column in zip(*ROWS))
    Z = np.array(g, dtype=float)[:, None]
    c = np.array([k is None for k in e]).astype(int)
    model = quietly(lambda: CauseSpecificAndersenGill.fit(x, Z, i=i, c=c, e=e))
    assert model.models["a"].maximum == "no finite maximum"
    assert model.models["b"].maximum != "no finite maximum"
    is_nan_once(lambda: model.cif_cb([5.0], [[1.0]], "a"))
    # "b" alone: an event of the other type is none of its own
    is_b = np.array([0 if k == "b" else 1 for k in e])
    keep = [k for k in range(len(e)) if e[k] in ("b", None)]
    alone = AndersenGill.fit(
        np.array(x)[keep], Z[keep], i=np.array(i)[keep], c=is_b[keep]
    )
    found, said = told(lambda: model.cif_cb([5.0], [[1.0]], "b"))
    np.testing.assert_allclose(
        found, told(lambda: alone.cif_cb([5.0], [[1.0]]))[0], rtol=1e-6
    )
    assert not any("no finite maximum" in s for s in said)


def _said_to_have_none(model):
    model.maximum = "no finite maximum"
    return model


@pytest.mark.parametrize("fitter", [sp.WeibullPH, sp.CoxPH])
def test_adjusted_curves_ask_the_fit_they_are_made_from(fitter):
    rng = np.random.default_rng(1)
    Z = rng.binomial(1, 0.5, (80, 2)).astype(float)
    x = 10 * rng.weibull(2.0, 80) * np.exp(-0.3 * Z[:, 0])
    model = fitter.fit(x, Z)
    adjusted = sp.direct_adjustment(model, group=0)
    level = adjusted.levels[0], adjusted.levels[1]
    before = adjusted.sf_diff(5.0, *level), adjusted.rmst_diff(5.0, *level)
    assert np.isfinite([before[0]["lower"], before[1]["lower"]]).all()
    _said_to_have_none(model)
    for name, given, estimates in (
        ("cb", (5.0, level[0]), ()),
        ("sf_diff", (5.0, *level), ("difference", "sf_a", "sf_b")),
        ("rmst", (5.0, level[0]), ("rmst",)),
        ("rmst_diff", (5.0, *level), ("difference", "ratio", "rmst_a")),
    ):
        with pytest.warns(UserWarning, match="no finite maximum") as caught:
            out = getattr(adjusted, name)(*given)
        assert len(caught) == 1
        if name == "cb":
            assert np.isnan(out).all()
            continue
        assert np.isnan([out["se"], out["lower"], out["upper"]]).all()
        assert np.isfinite([out[k] for k in estimates]).all()
    with pytest.warns(UserWarning, match="no finite maximum") as caught:
        ax = adjusted.plot([2.0, 5.0, 8.0], ax=plt.figure().gca())
    plt.close(ax.figure)
    assert len(caught) == 1  # (once, not for each level)
    assert len(ax.get_lines()) == 2 and not ax.collections


def test_a_serviced_life_asks_the_fit_it_is_made_from():
    """Its bounds take their options by ``**kwargs``."""
    true = sp.WeibullServiceAgeing.from_params([20, 4, 0.3])
    every = np.repeat([1, 2, 3, 5], 25)
    days = true.random(100, every, random_state=1)
    model = sp.WeibullServiceAgeing.fit(
        days, [np.arange(e, d, e) for e, d in zip(every, days)]
    )
    life = model.at_interval(3)
    lr = life.cb(10.0, method="lr")
    _said_to_have_none(model)
    for name, given in (
        ("cb", (10.0,)),
        ("quantile_cb", (0.5,)),
        ("mean_cb", ()),
    ):
        for asked in ({}, {"method": "wald", "alpha_ci": 0.1}):
            with pytest.warns(UserWarning, match="no finite maximum") as said:
                assert np.isnan(getattr(life, name)(*given, **asked)).all()
            assert len(said) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(life.cb(10.0, method="lr"), lr)


def test_a_warning_of_another_kind_names_the_callers_line():
    model = _said_to_have_none(sp.Weibull.fit([2, 3, 4, 5, 6, 7]))
    with pytest.warns(UserWarning, match="tested up to") as said:
        model.cb([5.0], alpha_ci=0.005, method="lr")
    assert [w.filename for w in said] == [__file__]


def test_a_difference_of_restricted_means_takes_no_error_from_such_a_fit():
    a = _said_to_have_none(sp.Weibull.fit([2, 3, 4, 5, 6, 7]))
    b = sp.Weibull.fit([1, 2, 2, 3, 4, 5])
    with pytest.warns(UserWarning, match="rmst_cb with method='lr'"):
        out = sp.rmst_diff(a, b)
    assert np.isfinite(out["difference"])
    assert np.isnan([out[k] for k in ("lower", "upper", "p_value")]).all()


def test_a_life_at_a_usage_asks_its_fit():
    rng = np.random.default_rng(1)
    rate = rng.choice([0.02, 0.1, 0.5], 100)
    hours = 2000 * rng.weibull(2.0, 100) / (1 + 10 * rate)
    model = _said_to_have_none(sp.WeibullEquivalence.fit(hours, rate * hours))
    with pytest.warns(UserWarning, match="no finite maximum"):
        out = model.at_usage(0.1).rmst(500)
    assert np.isfinite(out["rmst"])
    assert np.isnan([out["lower"], out["upper"]]).all()

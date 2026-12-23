"""A bootstrap bound from too few refits says that it rests on the most
extreme refit or two at its end, once a call: at 99% or above where it is
between those two (#1907), below where it is the most extreme one (#2043)."""

import warnings

import numpy as np
import pytest

from surpyval import (
    DiscreteTimeRegression,
    KaplanMeier,
    NelsonAalen,
    Turnbull,
    Weibull,
)
from surpyval._bootstrap import (
    bca_interval,
    one_end_warning,
    percentile_interval,
    warn_end_refits,
)
from surpyval.recurrent import LloydLipow
from surpyval.univariate._refit_bounds import bca_bounds

SAID = "bootstrap refits are few for a bound at"
X = [2.1, 3.4, 4.0, 5.2, 5.9, 6.6, 7.3, 8.1, 9.4, 12.0]


def said(call):
    """``call()`` and the end-refits warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, [w for w in caught if SAID in str(w.message)]


@pytest.mark.parametrize("n, alpha_ci, bound, warned", [
    (200, 0.05, "two-sided", False),
    (200, 0.02, "two-sided", False),
    (200, 0.01, "two-sided", True),
    (200, 1 - 0.99, "two-sided", True),
    (398, 0.01, "two-sided", True),
    (399, 0.01, "two-sided", False),
    (2000, 0.01, "two-sided", False),
    (2000, 0.001, "two-sided", True),
    (198, 0.01, "lower", True),
    (199, 0.01, "upper", False),
    # below 99% only where the bound is the end refit itself
    (20, 0.05, "two-sided", True),
    (39, 0.05, "two-sided", True),
    (40, 0.05, "two-sided", False),
    (19, 0.05, "lower", True),
    (20, 0.05, "upper", False),
    (99, 0.02, "two-sided", True),
    (100, 0.02, "two-sided", False),
    (200, 0.011, "two-sided", False),
])  # fmt: skip
def test_the_rule(n, alpha_ci, bound, warned):
    draws = np.arange(float(n))
    middle = (n - 1) / 2.0  # (so that BCa has no bias to correct)
    for call in (
        lambda: percentile_interval(draws, alpha_ci, bound, middle),
        lambda: bca_interval(draws, middle, 0.0, alpha_ci, bound),
    ):
        _, caught = said(call)
        assert len(caught) == int(warned)


def test_the_bound_it_warns_of_is_the_end_refit():
    # At 99.9% the 200 refits' bound is their ends; the text says how many
    # refits, the level and an n_boot, which itself is enough.
    draws = np.arange(200.0)
    got, caught = said(lambda: percentile_interval(draws, 0.001))
    np.testing.assert_array_equal(got, [0.0, 199.0])
    text = str(caught[0].message)
    assert text.startswith("200 ") and "99.9%" in text
    assert "n_boot=20000 " in text
    _, caught = said(lambda: percentile_interval(np.arange(20000.0), 0.001))
    assert not caught


@pytest.mark.parametrize("n, end", [(39, True), (40, False)])
def test_below_99_it_is_said_where_the_bound_is_the_end_refit(n, end):
    draws = np.arange(float(n))
    got, caught = said(lambda: percentile_interval(draws, 0.05))
    assert np.array_equal(got, [0.0, n - 1.0]) is end
    assert len(caught) == int(end)
    if end:
        text = str(caught[0].message)
        assert text.startswith("39 ") and "at 95%: each end" in text
        assert "n_boot=400 " in text


def test_bca_below_99_is_judged_by_the_levels_it_reads():
    # 10 of the 39 refits are below the estimate: the correction moves the
    # lower level past the end refit and the upper one in from it
    draws = np.arange(39.0)

    def ask(bound, alpha_ci=0.05):
        return lambda: bca_interval(draws, 9.5, 0.0, alpha_ci, bound)

    (lower, upper), caught = said(ask("two-sided"))
    assert lower == 0.0 and upper < 38.0
    assert ["95%: an end rests" in str(w.message) for w in caught] == [True]
    assert len(said(ask("lower", 0.025))[1]) == 1
    assert not said(ask("upper", 0.025))[1]


def test_np_quantiles_default_rule():
    # read at (n - 1) p from the first refit: between the first two only
    # where (n - 1) tail < 1
    for n, warned in ((200, True), (201, False)):
        _, caught = said(
            lambda n=n: warn_end_refits(
                np.arange(float(n)), 0.01, "two-sided", default_rule=True
            )
        )
        assert len(caught) == int(warned)
    # and below 99% where the shared rule holds
    for n, warned in ((39, True), (40, False)):
        _, caught = said(
            lambda n=n: warn_end_refits(
                np.arange(float(n)), 0.05, "two-sided", default_rule=True
            )
        )
        assert len(caught) == int(warned)


def test_missing_refits_are_not_counted():
    draws = np.column_stack([np.arange(410.0)] * 3)
    draws[:20, 1] = np.nan  # 390 left: too few
    draws[:300, 2] = np.nan  # past half: refused, no bound to warn of
    _, caught = said(lambda: percentile_interval(draws, 0.01, nan_skip=True))
    assert len(caught) == 1
    assert str(caught[0].message).startswith("390 ")
    _, caught = said(
        lambda: percentile_interval(draws[:, [0, 2]], 0.01, nan_skip=True)
    )
    assert not caught
    # (nor below 99%, where half may be left out of enough)
    draws = np.arange(60.0)
    draws[:25] = np.nan
    _, caught = said(lambda: percentile_interval(draws, 0.05, nan_skip=True))
    assert [str(w.message)[:3] for w in caught] == ["35 "]


def test_a_value_every_refit_agrees_on_has_no_end():
    same = np.ones(200)
    assert not said(lambda: percentile_interval(same, 0.01))[1]
    draws = np.column_stack([same, np.arange(200.0)])
    assert len(said(lambda: percentile_interval(draws, 0.01))[1]) == 1


def test_a_loop_of_bounds_says_it_once_with_the_fewest():
    draws = np.random.default_rng(1).normal(size=(300, 3))
    draws[:10, 1] = np.nan
    jack = np.random.default_rng(2).normal(size=(12, 3))
    _, caught = said(
        lambda: bca_bounds(
            draws, np.zeros(3), jack, np.ones(12), 0.01, "two-sided"
        )
    )
    assert len(caught) == 1
    assert str(caught[0].message).startswith("290 ")

    def nested():
        with one_end_warning():
            warn_end_refits(draws[:, 0], 0.01, "two-sided")
            with one_end_warning():
                warn_end_refits(draws[:100, 0], 0.01, "two-sided")

    _, caught = said(nested)
    assert [str(w.message)[:4] for w in caught] == ["100 "]


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_model_says_it_once_and_gives_the_same_number(method):
    model = Weibull.fit(X)

    def bound(alpha_ci):
        return model.cb(
            [3, 6, 9],
            alpha_ci=alpha_ci,
            method=method,
            n_boot=40,
            random_state=1,
        )

    _, caught = said(lambda: bound(0.05))
    assert not caught
    loud, caught = said(lambda: bound(0.01))
    assert len(caught) == 1
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(bound(0.01), loud)


@pytest.mark.parametrize("bound", ["two-sided", "lower"])
def test_discrete_time_regression_says_it(bound):
    # (it reads its percentiles itself, and a one-sided BCa bound as an end
    # of the two-sided interval at twice the level)
    x = np.array([1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 1, 2, 3, 4, 5, 6])
    Z = np.array([0.1, 1.2, 0.4, 0.9, 1.5, 0.3, 1.1, 0.2] * 2)[:, None]
    model = DiscreteTimeRegression.fit(x, Z)
    name = model.parameter_names[-1]
    for ask in (
        lambda a, **kw: model.cb([2, 4], [0.5], alpha_ci=a, **kw),
        lambda a, **kw: model.param_cb(name, alpha_ci=a, **kw),
        lambda a, **kw: model.param_cb(
            name, alpha_ci=a, **{**kw, "method": "bca"}
        ),
    ):
        for alpha_ci, count in ((0.05, 0), (0.01, 1)):
            _, caught = said(
                lambda ask=ask, a=alpha_ci: ask(
                    a,
                    bound=bound,
                    method="bootstrap",
                    n_boot=40,
                    random_state=1,
                )
            )
            assert len(caught) == count
            assert all("at 99%" in str(w.message) for w in caught)


@pytest.mark.parametrize("on", ["sf", "Hf", "hf"])
def test_discrete_time_bca_warns_of_the_side_it_gives(on):
    # A one-sided bound on sf is the other side's of the cumulative hazard:
    # the warning is due exactly where the bound is the end refit.
    x = np.array([1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 1, 2, 3, 4, 5, 6])
    Z = np.array([0.1, 1.2, 0.4, 0.9, 1.5, 0.3, 1.1, 0.2] * 2)[:, None]
    model = DiscreteTimeRegression.fit(x, Z)
    kw = dict(method="bca", n_boot=19, random_state=1, on=on)
    said_so = []
    for bound in ("lower", "upper"):
        got, caught = said(
            lambda b=bound: model.cb(2, [0.5], alpha_ci=0.05, bound=b, **kw)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            end = model.cb(2, [0.5], alpha_ci=1e-9, bound=bound, **kw)
        assert len(caught) == int(np.array_equal(got, end))
        assert all("at 95%" in str(w.message) for w in caught)
        said_so.append(len(caught))
    assert sorted(said_so) == [0, 1]


@pytest.mark.parametrize("fitter", [KaplanMeier, NelsonAalen, Turnbull])
def test_a_time_the_refits_are_not_read_at(fitter):
    # Before the first time every refit is at 1, and past the last the
    # bound is nan: there is no end to warn of. At the first time there is.
    model = fitter.fit(X)

    def ask(x, on="sf", **options):
        return said(
            lambda: model.cb(
                x,
                on=on,
                alpha_ci=0.01,
                method="bootstrap",
                n_boot=60,
                random_state=1,
                **options,
            )
        )

    bound, caught = ask(0.0001)
    np.testing.assert_array_equal(bound, [1.0, 1.0])
    assert not caught
    bound, caught = ask([0.0001, 2.0], on="ff")
    np.testing.assert_array_equal(bound, np.zeros((2, 2)))
    assert not caught
    for options in ({}, {"interp": "linear"}):
        bound, caught = ask(100.0, **options)
        assert np.isnan(bound).all() and not caught
        assert len(ask(5.0, **options)[1]) == 1
    assert len(ask([0.0001, 2.1])[1]) == 1
    # carried past the last time by a support, it is the bound there
    model.set_support(0.0, 200.0)
    assert not ask(0.0001)[1]
    assert not ask(300.0)[1]
    at_last, carried = ask(12.0), ask(100.0)
    np.testing.assert_array_equal(at_last[0], carried[0])
    assert len(at_last[1]) == len(carried[1])


def test_the_other_routes_say_it_too():
    km = KaplanMeier.fit(X)
    growth = LloydLipow.fit(failures=[6, 5, 4, 3, 3, 2], trials=[10] * 6)
    few = {"n_boot": 60, "random_state": 1}
    for bound in (
        lambda a: km.cb([3, 6], alpha_ci=a, method="bootstrap", **few),
        lambda a: growth.reliability_cb(
            [2, 5], alpha_ci=a, method="parametric_bootstrap", **few
        ),
    ):
        assert not said(lambda b=bound: b(0.05))[1]
        assert len(said(lambda b=bound: b(0.01))[1]) == 1

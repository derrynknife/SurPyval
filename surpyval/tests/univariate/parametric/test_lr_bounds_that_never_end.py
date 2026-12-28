"""A likelihood-ratio bound on a parameter has no end where, on data that are
all truncated on one side, the law runs off towards an exponential one that the
level allows (``_lr_tails``). The walk used to stop at a number on the way, a
different one from release to release, with no warning."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate.parametric._lr_tails import tail_limit_nlls

LIVES = [0.00805, 0.00611, 0.012, 0.0129, 0.00683, 0.00949]
ENTRY = 0.0050915


def _limits(model):
    return tail_limit_nlls(
        lambda p: model.dist._neg_ll_func(model.surv_data, *p, 0.0, 0.0, 1.0),
        model.params,
        model.surv_data,
        model.dist,
    )


def test_a_normal_after_an_entry_time_has_no_upper_sigma():
    """It ended at 446.1 in 0.36 and at 1015.6 later; twice the fall of the
    log-likelihood stays below 1.898 as sigma grows, where 3.84 is needed."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    low, high = model.param_cb("sigma", method="lr")
    assert high == np.inf
    np.testing.assert_allclose(low, 0.0016466754, rtol=1e-6)
    low, high = model.param_cb("mu", method="lr")
    assert low == -np.inf
    np.testing.assert_allclose(high, 0.0113818915, rtol=1e-6)
    # The limit in closed form: the exponential law of the time since entry
    since = np.asarray(LIVES) - ENTRY
    closed = 6 + 6 * np.log(since.mean())
    limits = _limits(model)
    assert set(limits) == {(0, -1.0), (1, 1.0)}
    np.testing.assert_allclose(list(limits.values()), closed, rtol=1e-10)
    # ... and members come as near to it as one likes
    k = 1 / since.mean()
    near = [
        2 * (-model.log_likelihood_at([-k * s * s, s]) - closed)
        for s in (0.1, 1.0)
    ]
    assert abs(near[1]) < 0.1 * abs(near[0]) < 0.01


@pytest.mark.parametrize("censored", [False, True])
def test_a_level_that_the_limit_is_outside_of_still_has_an_end(censored):
    c = [0, 0, 1, 0, 0, 0] if censored else None
    model = sp.Normal.fit(LIVES, c=c, tl=ENTRY)
    fall = 2 * (_limits(model)[(1, 1.0)] + model.log_likelihood)
    assert 0.5 < fall < 2.7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        high = [
            model.param_cb("sigma", alpha_ci=a, method="lr")[1]
            for a in (0.5, 0.05)
        ]
    assert high[1] == np.inf
    assert np.isfinite(high[0])
    at = model.params.copy()

    def fall_at(sigma):
        best = minimize_scalar(
            lambda mu: -model.log_likelihood_at([mu, sigma]),
            bounds=(at[0] - 60 * sigma**2 / at[1], at[0] + 5 * at[1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return 2 * (best.fun + model.log_likelihood)

    np.testing.assert_allclose(fall_at(high[0]), 0.45493642, rtol=1e-4)


@pytest.mark.parametrize(
    "name, first, second",
    [
        ("LogNormal", (-np.inf, None), (None, np.inf)),
        ("Gumbel", (-np.inf, None), (None, np.inf)),
        ("GumbelLEV", (-np.inf, None), (None, None)),
        ("Logistic", (-np.inf, None), (None, None)),
        ("LogLogistic", (0.0, None), (None, None)),
    ],
)
def test_the_sides_that_run_off(name, first, second):
    model = getattr(sp, name).fit(LIVES, tl=ENTRY)
    for parameter, ends in zip(model.dist.param_map, (first, second)):
        bound = model.param_cb(parameter, method="lr")
        for value, end in zip(bound, ends):
            if end is None:
                assert np.isfinite(value) and value != 0
            else:
                assert value == end


@pytest.mark.parametrize("name", ["Normal", "GumbelLEV", "Gumbel", "Logistic"])
def test_exit_times_are_entry_times_the_other_way_round(name):
    """The law of ``-x``: a Gumbel's is the GumbelLEV."""
    mirror = {"GumbelLEV": "Gumbel", "Gumbel": "GumbelLEV"}.get(name, name)
    x = np.asarray(LIVES)
    c = [0, 0, 1, 0, 0, 2]
    pairs = [[a, a] if k != 2 else [a, a + 0.002] for a, k in zip(x, c)]
    left = getattr(sp, name).fit(x=pairs, c=c, tl=ENTRY)
    turned = [[-b, -a] for a, b in pairs]
    right = getattr(sp, mirror).fit(x=turned, c=[0, 0, -1, 0, 0, 2], tr=-ENTRY)
    a, b = _limits(left), _limits(right)
    assert {(i, d if i else -d) for i, d in a} == set(b)
    np.testing.assert_allclose(
        sorted(a.values()), sorted(b.values()), rtol=1e-9
    )


FAMILIES = (
    "Normal",
    "LogNormal",
    "Gumbel",
    "GumbelLEV",
    "Logistic",
    "LogLogistic",
    "Weibull",
)


def _far_member(name, k, size):
    """A member whose tail falls at the rate ``k`` (of the time, or of its
    log), ``size`` of its scales from the times (Theorem 1's sequences)."""
    log = name in ("LogNormal", "LogLogistic", "Weibull")
    if name in ("Normal", "LogNormal"):
        scale = size / k
        place = -k * scale**2
    elif name in ("Logistic", "GumbelLEV", "LogLogistic"):
        scale = 1 / k
        place = -size * scale
    else:
        scale = np.exp(size) / k
        place = -scale * size
    if name in ("LogLogistic", "Weibull"):
        return [np.exp(place), 1 / scale]
    return [place, scale], log


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("name", FAMILIES)
def test_members_reach_the_limit_through_different_entries(name, unit):
    """Entries of the units' own, counts, a unit still running, a range, and
    two found failed, one of them with no entry time: the log-likelihood of
    members on the way of Theorem 1 of docs/proofs/truncated.rst tends to the
    limit's."""
    x = unit * np.array([[3, 3], [4, 4], [5, 5], [6, 7.5], [9, 9], [4, 4],
                         [3.5, 3.5], [7, 7.0]])  # fmt: skip
    c = np.array([0, 0, 0, 2, 0, -1, -1, 1])
    start = (
        -np.inf if name not in ("LogNormal", "Weibull", "LogLogistic") else 0
    )
    tl = np.array([1, 2, 4, 5, 2.5, 1.5, start / unit, 1]) * unit
    n = [2, 1, 1, 3, 1, 1, 2, 2]
    model = getattr(sp, name).fit(x=x.tolist(), c=c, n=n, tl=tl)
    limits = _limits(model)
    down = [v for (i, d), v in limits.items() if i == 0]
    assert len(down) == 1
    log = name in ("LogNormal", "LogLogistic", "Weibull")
    if name == "Weibull":
        # (its scale would be exp(-1e4) on the way: the law of the log of the
        # time is the LogNormal's, whose members are looked at)
        other = _limits(sp.LogNormal.fit(x=x.tolist(), c=c, n=n, tl=tl))
        np.testing.assert_allclose(down[0], other[(0, -1.0)], rtol=1e-12)
        return

    def member(u, size):
        out = _far_member(name, np.exp(u) / (1 if log else unit), size)
        return out[0] if isinstance(out, tuple) else out

    # (a Gumbel's scale grows as exp(size); each to where digits last)
    size = 9.0 if name == "Gumbel" else 25.0
    size = 2000.0 if name in ("Normal", "LogNormal") else size
    best = minimize_scalar(
        lambda u: -model.log_likelihood_at(member(u, size)),
        bounds=(-6, 4),
        method="bounded",
        options={"xatol": 1e-9},
    )
    np.testing.assert_allclose(best.fun, down[0], atol=3e-3)


def test_a_hair_to_each_side_of_the_level():
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    fall = 2 * (_limits(model)[(1, 1.0)] + model.log_likelihood)
    for share, open_side in ((1 + 1e-6, True), (1 - 1e-4, False)):
        level = float(chi2.sf(fall * share, 1))
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            high = model.param_cb("sigma", alpha_ci=level, method="lr")[1]
        if open_side:
            assert high == np.inf and not said
        else:
            # (it ends, a hundred spreads out: a number, or a word about it)
            assert said or np.isfinite(high)
            assert high > 0.1


ONE = [
    [6.968397, 2.630201, 3.541294, 3.963755, 4.463419, 8.310441, 4.625001,
     3.665611, 18.947817, 2.227905, 4.246365, 8.080382, 4.50224, 3.843736,
     1.066645],
    [0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1],
    [1, 2, 1, 2, 3, 1, 2, 2, 3, 2, 2, 1, 2, 2, 1],
]  # fmt: skip


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize(
    "level, low", [(0.3, 3.2563657), (0.300003, None), (0.05, 2.1324341)]
)
def test_the_other_side_of_a_fit_that_ran_off(level, low, turned):
    """The profile of sigma was searched by the standard errors of a mu many
    ranges of the data away, and stopped short of its least (1.12 for 0.32 at
    a sigma of 4.3): the lower end was 0 or a number by the last digits of
    the level."""
    x, c, t = np.array(ONE)
    window = {"tr": -t} if turned else {"tl": t}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Logistic.fit(
            -x if turned else x, c=-c if turned else c, **window
        )
    assert model.maximum == "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("sigma", alpha_ci=level, method="lr")[0]
    if low is not None:
        np.testing.assert_allclose(got, low, rtol=1e-6)
    side = -1 if turned else 1
    best = minimize_scalar(
        lambda q: -model.log_likelihood_at([side * np.sinh(q), got]),
        bounds=(-6, 6),
        method="bounded",
        options={"xatol": 1e-10},
    )
    lowest = min(_limits(model).values())
    np.testing.assert_allclose(
        2 * (best.fun - lowest), chi2.isf(level, 1), rtol=1e-4
    )


def test_no_limit_without_a_window_for_every_unit():
    entry = [ENTRY] * 5 + [-np.inf]
    assert _limits(sp.Normal.fit(LIVES, tl=entry)) == {}
    assert _limits(sp.Normal.fit(LIVES)) == {}


def test_the_fit_is_as_it_was():
    """The limit is asked for the bounds alone, not by the fit."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    assert model.maximum == "verified"
    assert not hasattr(model.dist, "_lr_limit_nlls")

"""Maximum product of spacings (``how="MPS"``): an offset above the age of a
unit still running, a start at which a spacing is 0, and every parameter
fixed (with ``how="MSE"`` too).

The judge is the spacings written by hand here, on a grid.
"""

import warnings

import numpy as np
import pytest
from autograd import numpy as anp
from scipy.optimize import approx_fprime

import surpyval as sp
from surpyval.univariate.parametric.fitters import Gradient, identity, mps
from surpyval.univariate.parametric.fitters.spacings_in_a_window import (
    Measured,
    measured,
)

#: An Exponential given by its cumulative hazard
_LINE = sp.CustomDistribution(
    "MpsLine", lambda x, a: a * x, ["a"], ((0, None),), (0, np.inf)
)

#: And a Gompertz
_BENT = sp.CustomDistribution(
    "MpsBent",
    lambda x, b, a: a * (anp.exp(b * x) - 1) / b,
    ["b", "a"],
    ((None, None), (0, None)),
    (0, np.inf),
)


def _dist(name):
    return _LINE if name == "custom" else getattr(sp, name)


def _spacings(chance, x, c):
    """Minus the mean log spacing of distinct failures and of units running,
    where ``chance`` is the chance of failure by an age, 0 below 0."""
    x, c = np.asarray(x, dtype=float), np.asarray(c)

    def by(ages):
        return np.where(ages > 0, chance(np.maximum(ages, 1e-300)), 0.0)

    ends = np.concatenate([[0.0], by(np.sort(x[c == 0])), [1.0]])
    with np.errstate(divide="ignore"):
        logs = np.sum(np.log(np.diff(ends)))
        logs += np.sum(np.log(1 - by(x[c == 1])))
    return -logs / x.size


# -- an offset above a unit still running -------------------------------------


@pytest.mark.parametrize(
    "name, params",
    [
        ("Exponential", (0.3,)),
        ("Rayleigh", (4.0,)),
        ("custom", (0.3,)),
        ("Weibull", (4.0, 1.7)),
        ("LogNormal", (1.0, 0.6)),
        ("LogLogistic", (4.0, 2.0)),
        ("Gamma", (2.0, 0.4)),
        ("BirnbaumSaunders", (0.6, 4.0)),
        ("InverseGaussian", (5.0, 8.0)),
        ("Gompertz", (0.1, 0.1)),
        ("ExpoWeibull", (4.0, 1.5, 1.2)),
        ("GeneralizedGamma", (1.0, 0.6, 0.5)),
    ],
)
@pytest.mark.parametrize("gamma", [0.5, 1.5, 3.0])
def test_the_value_and_slope_the_search_is_given(name, params, gamma):
    # Units run at 1 and 2. In autograd's trace the first three gave the
    # formula carried on below 0, and the others nan
    dist = _dist(name)
    x = np.array([1.0, 2.0, 4.5, 6.0, 9.0, 11.0, 13.0])
    c = np.array([1, 1, 0, 0, 0, 0, 0])
    whole = np.tile([-np.inf, np.inf], (7, 1))
    spaced = Measured(x, c, np.ones(7, dtype=int), whole)
    args = (dist, spaced, identity, identity, True)
    at = np.array([gamma, *params])
    value, slope = Gradient(mps.mps_fun).value_and_grad(at, *args)
    by_hand = _spacings(lambda a: dist.ff(a, *params), x - gamma, c)
    assert value == pytest.approx(by_hand, abs=1e-9)
    differences = approx_fprime(at, lambda v: mps.mps_fun(v, *args), 1e-7)
    assert slope == pytest.approx(differences, abs=1e-4)
    # By the made up rows it is the same, with units found failed between two
    # ages as well: from before the offset, across it and after it
    whole = np.tile([-np.inf, np.inf], (10, 1))
    ends = np.column_stack([np.r_[x, 0.2, 2.5, 5.0], np.r_[x, 5.0, 4.4, 8.0]])
    spaced = Measured(ends, np.r_[c, 2, 2, 2], np.ones(10, dtype=int), whole)
    args = (dist, spaced, identity, identity, True)
    value, slope = Gradient(mps.mps_fun).value_and_grad(at, *args)
    by = [
        0.0 if a <= gamma else float(dist.ff(a - gamma, *params))
        for a in ends[7:].ravel()
    ]
    more = np.log(np.diff(np.reshape(by, (3, 2))))
    assert 10 * value == pytest.approx(7 * by_hand - more.sum(), abs=1e-9)
    differences = approx_fprime(at, lambda v: mps.mps_fun(v, *args), 1e-7)
    assert slope == pytest.approx(differences, abs=1e-4)


@pytest.mark.parametrize("name", ["Exponential", "custom"])
@pytest.mark.parametrize(
    "x, c, gamma, rate",
    [
        # It gave a rate of 0.394 at 5.43, in silence
        ([2, 6, 8, 11], [1, 0, 0, 0], 4.6669, 0.21581),
        ([1, 3, 6, 8, 11, 15], [1, 1, 0, 0, 0, 0], 4.5018, 0.14895),
    ],
)
def test_an_offset_above_a_running_unit(name, x, c, gamma, rate):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _dist(name).fit(x, c=c, how="MPS", offset=True)
    assert model.gamma == pytest.approx(gamma, abs=1e-3)
    assert model.params == pytest.approx([rate], abs=1e-4)

    def at(gamma, rate):
        return _spacings(
            lambda a: -np.expm1(-rate * a), np.asarray(x) - gamma, c
        )

    best = min(
        at(g, r)
        for g in np.linspace(0, 5.99, 150)
        for r in np.geomspace(0.02, 2, 150)
    )
    assert at(model.gamma, *model.params) <= best + 1e-9
    assert model.res.fun == pytest.approx(at(model.gamma, *model.params))


# -- a start at which a spacing is 0 ------------------------------------------


@pytest.mark.parametrize(
    "dist, x, c, options",
    [
        (sp.Gompertz, [1, 2, 4, 4, 84], None, {}),
        (sp.Gompertz, [1, 13, 15, 21, 87, 462], [0, 0, 0, 0, 0, 1], {}),
        (sp.Weibull, [20, 23, 23, 35], [0, 0, 0, 1], {}),
        (sp.Gumbel, [17, 19, 27, 28, 47, 68, 110], [0] * 5 + [1, 1], {}),
        # A parameter held at a value
        (sp.Gompertz, [1, 2, 4, 9, 84], None, dict(fixed={"shape": 0.05})),
        # A family whose laws are not known starts from its likelihood fit
        (_BENT, [1, 6, 14, 46, 76], [1, 0, 0, 0, 0], {}),
    ],
)
def test_a_start_with_no_room_for_a_spacing(dist, x, c, options):
    # Each was returned at its start, with "MPS FAILED"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = dist.fit(x, c=c, how="MPS", **options)
    assert np.isfinite(model.res.fun)
    for name, value in options.get("fixed", {}).items():
        assert getattr(model, name) == value
    # No law near it, at any distance, has a higher product of spacings
    data = model.surv_data
    rest = (data.c, data.n, -np.inf, np.inf)
    held = [
        dist.parameter_names.index(name) for name in options.get("fixed", {})
    ]
    free = np.setdiff1d(np.arange(len(model.params)), held)
    rng = np.random.default_rng(20270123)
    for size in (1e-3, 1e-2, 0.1, 1.0):
        for step in rng.normal(size=(100, free.size)) * size:
            near = np.array(model.params, dtype=float)
            near[free] *= np.exp(step)
            with np.errstate(all="ignore"):
                value = dist.neg_mean_D(data.x, *rest, *near)
            assert not value < model.res.fun - 1e-8


def test_a_start_with_room_is_kept():
    model = sp.Weibull.fit([3, 5, 8, 9, 14], how="MPS")
    init = np.array(model.fitting_info["init"])
    info = model.fitting_info
    data = model.data
    args = (sp.Weibull, measured(sp.Weibull, data), info["inv_trans"])
    args = (*args, info["const"], False)
    assert mps._finite_start(model, args, init) is init


def test_no_start_with_room_is_still_said():
    # A Gamma of so little spread has no room for the last failure
    with pytest.warns(UserWarning, match="MPS FAILED"):
        sp.Gamma.fit([1, 2, 5, 90], how="MPS", fixed={"beta": 100.0})


def test_a_best_answer_past_the_doubles_is_reached():
    # A Normal of sigma 0.01 has no room for a failure 60 of them away, and
    # the search failed. The log of the product is still a number: next to
    # -((mu - 1)^2 + (mu - 2)^2 + (mu - 5)^2 + (90 - mu)^2) / (2 sigma^2),
    # which is highest at the mean of the ages
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Normal.fit([1, 2, 5, 90], how="MPS", fixed={"sigma": 0.01})
    assert model.params == pytest.approx([24.5, 0.01], abs=1e-5)


# -- every parameter fixed ----------------------------------------------------


@pytest.mark.parametrize("how", ["MPS", "MSE"])
@pytest.mark.parametrize("offset", [False, True])
def test_every_parameter_fixed(how, offset):
    # It ended in "zero-size array to reduction operation maximum"
    fixed = {"alpha": 5.0, "beta": 2.0}
    if offset:
        fixed["gamma"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit([3, 8, 9], how=how, offset=offset, fixed=fixed)
    assert model.params.tolist() == [5.0, 2.0]
    assert model.gamma == (1.0 if offset else 0.0)
    assert model.optimizer == "all parameters fixed"
    assert model.sf(8.0) == pytest.approx(
        np.exp(-(((8.0 - model.gamma) / 5.0) ** 2))
    )
    likelihood = sp.Weibull.fit([3, 8, 9], offset=offset, fixed=fixed)
    assert likelihood.optimizer == model.optimizer


@pytest.mark.parametrize(
    "x, n",
    [
        ([16.0, 16.68, 23.95, 36.631], [1, 8, 58, 1]),
        ([13.77, 15.13, 19.28, 21.143], [1, 1, 54, 1]),
    ],
)
@pytest.mark.parametrize("name", ["LogNormal", "Weibull"])
def test_an_offset_is_said_to_run_off_only_where_it_does(name, x, n):
    # Of the first, the search stopped on the ridge at an offset of -510 and
    # said that there was no finite maximum. A member at -771 is above the
    # limit law
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = getattr(sp, name).fit(x, n=n, how="MPS", offset=True)
    found = model.maximum_check()
    said = any("No finite maximum" in str(w.message) for w in caught)
    assert found.status == ("none" if said else "proven")
    if (name, x[0]) == ("LogNormal", 16.0):
        assert not caught
        # (the member at -771 in 40 digits, ``test_spacings_proof``)
        data = [np.array(v) for v in (x, np.zeros(4, int), n)]
        value = sp.LogNormal.neg_mean_D(
            data[0] - model.gamma, *data[1:], -np.inf, np.inf, *model.params
        )
        assert -value * sum(n) >= -171.10742929564 - 1e-8


def test_the_unit_of_the_ages_does_not_decide_the_answer():
    x, options = np.array([6.0, 5.0, 3.0]), dict(c=[1, 0, 1], n=[2, 3, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        near = sp.Gompertz.fit(x, how="MPS", **options)
        far = sp.Gompertz.fit(1e4 * x, how="MPS", **options)
    assert far.sf(1e4 * x) == pytest.approx(near.sf(x), abs=1e-5)


def test_an_offset_that_is_not_settled_is_not_said_to_run_off(monkeypatch):
    from surpyval.univariate.parametric.fitters.offset_spacings import Verdict

    def warned():
        with pytest.warns(UserWarning) as caught:
            sp.LogLogistic.fit(
                [10, 14, 16, 17, 17.5, 18], how="MPS", offset=True
            )
        return str(caught[0].message)

    assert "No finite maximum" in warned()
    monkeypatch.setattr(mps, "best_offset", lambda *a: Verdict(None))
    assert "No finite maximum" not in warned()


def test_a_run_off_is_said_whatever_another_scale_shows(monkeypatch):
    # An ExpoWeibull whose product rises with beta all the way was searched
    # again on ages divided by their median. That search stopped in silence,
    # which was taken for a best answer
    x = [4.0, 6.0, 9.0, 13.0, 20.0]
    best = sp.ExpoWeibull.fit(x, how="MPS").params
    looks = iter([(1,), (), (), ()])
    monkeypatch.setattr(mps._RunsOff, "check", lambda *a: next(looks))
    monkeypatch.setattr(mps._RunsOff, "__call__", lambda *a: False)
    monkeypatch.setattr(mps, "is_local_minimum", lambda *a, **k: False)
    monkeypatch.setattr(mps, "_at_a_scale_of_1", lambda model: (best, True))
    with pytest.warns(UserWarning, match="No finite maximum.* as beta"):
        sp.ExpoWeibull.fit(x, how="MPS")

"""What ``_covering.maximum_of`` says of fitted models: whether there is a
maximum and whether the fit is it, with truncation that ``maximum`` cannot
say it of."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import a_law_of_ones_own
from surpyval.univariate.regression import (
    Eyring,
    InversePower,
    Linear,
    Power,
    _covering,
)
from surpyval.univariate.regression._covering import (
    Maximum,
    _log_linear,
    _scaled,
    exists,
    maximum_of,
)
from surpyval.utils.covering_proof import cover
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.theorems import is_read

INF = np.inf


def fit(model, x, Z, c, tl, tr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(
            x, Z=np.array(Z), c=c, tl=np.array(tl), tr=np.array(tr)
        )


def log_likelihood(model, params):
    return -float(model.model.neg_ll(model.data, *params))


def test_a_fit_at_the_lower_of_two_peaks():
    # the covariate's effect has the other sign at the higher one
    model = fit(
        sp.WeibullPH,
        [24.0, [4.9, 9.3], 15.9, 12.0, 4.8, 14.4, 2.2],
        [0.6, -1.5, -0.2, -0.5, -1.9, 0.5, -1.9],
        [0, 2, 1, 1, 0, -1, 0],
        [-INF, 3.0, 11.3, -INF, -INF, -INF, -INF],
        [60.7, 11.8, INF, 18.4, 10.5, 17.7, 4.0],
    )
    found = maximum_of(model)
    assert found.exists
    # (whichever of the two the fit stops at)
    best = model.params if found.verified else found.params
    np.testing.assert_allclose(best, [19.8608, 3.8975, -2.7332], rtol=1e-4)
    lower = [83.78436174, 2.14649934, 4.54693936]
    assert log_likelihood(model, best) - log_likelihood(
        model, lower
    ) == pytest.approx(0.68237, abs=1e-4)


def test_a_likelihood_that_only_rises():
    x = [21.2, [17.7, 35.6], 4.4, 5.9, 7.9, 7.4, 2.6, [3.2, 4.6], 2.8]
    Z = [0.7, 0.3, -1.7, -1.1, -0.5, 0.1, -0.6, -1.1, -1.2]
    c = [0, 2, 1, -1, 0, 0, 0, 2, 1]
    tl = [7.4, 9.9, -INF, 2.7, 2.9, 5.3, 2.5, 3.0, 1.1]
    tr = [32.8, INF, INF, 8.4, 17.2, INF, INF, INF, INF]

    def further_out(model, by, start=None):
        """What the log-likelihood gains from ``start`` (the fit) with the
        location and the coefficient ``by`` times as large."""
        start = np.array(model.params) if start is None else start
        out = np.array(start)
        out[[0, 2]] *= by
        gain = log_likelihood(model, out) - log_likelihood(model, start)
        assert np.isfinite(gain)
        return gain

    model = fit(sp.LogisticPO, x, Z, c, tl, tr)
    found = maximum_of(model)
    assert found.exists is False and found.verified is False
    # wherever on its way out the fit stopped, also where rounding hides which
    # way the likelihood rises
    scaled = _scaled(model, _log_linear(model))
    for by in (0.01, 0.8, 1.0, 3.0, 30.0):
        there = np.append(scaled.at[:-1] * by, scaled.at[-1])
        assert cover(scaled.law, there, exact=scaled.exact).none
    # so on a way out it is higher and higher (one of many, and not the one
    # that the fit took): from exp(beta'Z) of e^480 on the last row past
    # e^709, where that is no double and the likelihood was nan (#2532)
    way = np.array([-2602.7, 5.9135, -400.0])
    gains = [further_out(model, by, way) for by in (1.0, 1.4, 1.6, 5.0, 25.0)]
    assert np.all(np.diff(gains) > 1e-3)
    assert log_likelihood(model, model.params) > (
        log_likelihood(model, way) + gains[-1]
    )
    # and not where there is a maximum: the same rows without their windows
    ordinary = fit(sp.LogisticPO, x, Z, c, [-INF] * 9, [INF] * 9)
    assert maximum_of(ordinary).verified
    assert further_out(ordinary, 1.5) < -1.0


def data(seed, positive=False, units=16):
    """Ages near 10, windows of every sort and rows of every sort."""
    rng = np.random.default_rng([seed, 41])
    Z = np.round(rng.normal(size=(units, 1)), 1)
    if positive:
        Z = np.round(np.exp(0.5 * Z), 2) + 0.5
    x = 10 * np.exp(0.4 * Z[:, 0] + 0.5 * rng.normal(size=units))
    late, ends = rng.random(units) < 0.7, rng.random(units) < 0.6
    tl = np.where(late, x * rng.uniform(0.3, 0.95, units), -INF)
    tr = np.where(ends, x * rng.uniform(1.05, 3, units), INF)
    c = rng.choice([0, 1, -1, 2], units, p=[0.55, 0.25, 0.1, 0.1])
    low = np.where(late, (x + tl) / 2, 0.6 * x)
    high = np.where(ends, (x + np.where(ends, tr, x)) / 2, 1.4 * x)
    rows = [
        [a, b] if k == 2 else b if k == -1 else y
        for y, a, b, k in zip(x, low, high, c)
    ]
    return rows, Z, c, tl, tr


MODELS = {
    "WeibullPH": sp.WeibullPH,
    "WeibullAFT": sp.WeibullAFT,
    "GumbelPH": sp.GumbelPH,
    "ExponentialPH": sp.ExponentialPH,
    "ExponentialAFT": sp.ExponentialAFT,
    "LogNormalAFT": sp.LogNormalAFT,
    "AFT(LogLogistic)": sp.AFT(sp.LogLogistic),
    "LogisticPO": sp.LogisticPO,
    "PO(LogLogistic)": sp.PO(sp.LogLogistic),
    "Weibull, Power": sp.AcceleratedLife(sp.Weibull, Power),
    "Weibull, Eyring": sp.AcceleratedLife(sp.Weibull, Eyring),
    "LogNormal, Power": sp.AcceleratedLife(sp.LogNormal, Power),
    "Normal, Linear": sp.AcceleratedLife(sp.Normal, Linear),
    "Exponential, Power": sp.AcceleratedLife(sp.Exponential, Power),
}


@pytest.mark.parametrize("name", MODELS)
def test_each_family_is_proven(name):
    model = fit(MODELS[name], *data(5, positive="," in name))
    found = maximum_of(model)
    assert found.exists, found
    if found.verified:
        assert found.gap <= 1e-6
    elif found.params is not None:
        there = log_likelihood(model, found.params)
        assert there + model.neg_ll() == pytest.approx(
            found.higher_by, abs=1e-6
        )


@pytest.mark.parametrize(
    "law", ["Weibull", "LogNormal", "LogLogistic", "Normal", "Exponential"]
)
def test_a_distributional_regression_of_the_life(law):
    law = getattr(sp, law)
    x, Z, c, tl, tr = data(5)
    on_the_life = {law.parameter_names[0]: [0]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Distributional(law).fit(
            x, Z=Z, c=c, tl=tl, tr=tr, covariates=on_the_life
        )
        both = sp.Distributional(law).fit(x, Z=Z, c=c, tl=tl, tr=tr)
    found = maximum_of(model)
    assert found.exists and found.verified, found
    # (covariates on the shape too are more than ``z`` is linear in)
    if law.k > 1:
        assert "not linear" in maximum_of(both).why


def with_zeros(seed, units=24):
    """Units that failed at 0, and others that entered late or did not."""
    rng = np.random.default_rng([seed, 43])
    Z = np.round(rng.normal(size=(units, 1)), 1)
    x = 10 * np.exp(0.4 * Z[:, 0] + 0.5 * rng.normal(size=units))
    late, ends = rng.random(units) < 0.6, rng.random(units) < 0.6
    x[~late & (rng.random(units) < 0.5)] = 0
    tl = np.where(late, x * rng.uniform(0.3, 0.95, units), -INF)
    tr = np.where(late & ends, x * rng.uniform(1.05, 3, units), INF)
    c = np.where((x > 0) & (rng.random(units) < 0.25), 1, 0)
    return x, Z, c, tl, tr


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
@pytest.mark.parametrize(
    "law", ["Weibull", "LogNormal", "LogLogistic", "Exponential"]
)
def test_a_zero_inflated_regression_is_two(law, link):
    x, Z, c, tl, tr = with_zeros(1)
    fitter = sp.ZeroInflated(getattr(sp, law))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(
            x, Z=Z, c=c, tl=tl, tr=tr, links={"f0": link}, center=True
        )
    found = maximum_of(model)
    assert found.exists and found.verified and found.gap <= 1e-6, found


def test_what_is_higher_in_a_zero_inflated_regression():
    model = fit(sp.ZeroInflated(sp.Weibull), *with_zeros(1))
    fitted = np.array(model.params)
    away = np.array(fitted)
    # the scale and its coefficient, but not the share's
    away[[0, 3]] *= [0.6, -1.0]
    model.params, model._neg_ll = away, -log_likelihood(model, away)
    found = maximum_of(model)
    assert found.exists and found.verified is False
    np.testing.assert_allclose(found.params, fitted, rtol=1e-3)
    there = log_likelihood(model, found.params)
    assert there + model.neg_ll() == pytest.approx(found.higher_by, abs=1e-6)


def test_an_unproven_share_is_not_passed_over():
    x, Z, c, tl, tr = with_zeros(1)
    model = fit(sp.ZeroInflated(sp.Weibull), x, Z, c, tl, tr)
    params = np.array(model.params)
    params[2] *= 0.8
    model.params = params
    found = maximum_of(model)
    assert found.verified is None and "share" in found.why


def test_an_aliased_column_is_left_out():
    x, Z, c, tl, tr = data(5)
    model = fit(sp.WeibullPH, x, np.column_stack([Z, 2 * Z + 1]), c, tl, tr)
    assert np.isnan(model.params[3])
    assert maximum_of(model).exists


@pytest.mark.parametrize(
    "model, options, why",
    [
        (sp.WeibullPO, {}, "not linear"),
        (sp.WeibullPH, {"fixed": {"beta": 1.5}}, "is held"),
    ],
)
def test_what_is_not_covered_says_why(model, options, why):
    x, Z, c, tl, tr = data(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(x, Z=Z, c=c, tl=tl, tr=tr, **options)
    found = maximum_of(fitted)
    assert found.exists is None and found.verified is None
    assert why in found.why


def _another_law():
    return sp.PH(a_law_of_ones_own(sp.Weibull))


def _another_link(phi, bounds):
    return sp.ProportionalHazardsFitter(
        "Mine",
        sp.Weibull,
        phi,
        "mine",
        phi_bounds=lambda Z: (bounds,) * Z.shape[1],
        phi_param_map=lambda Z: {f"b{i}": i for i in range(Z.shape[1])},
    )


def _square(Z, *params):
    return 1.0 + anp.dot(Z, anp.array(params)) ** 2


@pytest.mark.parametrize(
    "model, options, word",
    [
        (_another_link(_square, (None, None)), {}, "link of the user's own"),
        (_another_link(sp.WeibullPH.phi, (-9.0, None)), {}, "bounds"),
        (sp.WeibullPH, {"penalizer": 1.0}, "penalty"),
        (sp.Distributional(sp.Weibull), {"penalizer": 1.0}, "penalty"),
        (_another_law(), {}, "distribution of the user's own"),
        (sp.WeibullPH, {"w": np.linspace(0.5, 1.5, 16)}, "weights"),
        (sp.WeibullPH, {"fixed": {"coef_0": 0.0}}, "held"),
    ],
)
def test_nothing_is_said_of_another_likelihood(model, options, word):
    x, Z, c, tl, tr = data(5)
    if model.name.startswith("Distributional"):
        options = {**options, "covariates": {"alpha": [0]}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(x, Z=Z, c=c, tl=tl, tr=tr, **options)
    found = maximum_of(fitted)
    assert found.exists is None and found.verified is None
    assert word in found.why
    assert fitted.maximum_check().status == "not known"


def test_rows_that_say_nothing_change_nothing():
    x, Z, c, tl, tr = data(5)
    model = fit(sp.WeibullPH, x, Z, c, tl, tr)
    # still running at the age 0 (at the age of its entry is refused)
    Z = np.vstack([Z, [[-9.0]]])
    more = fit(sp.WeibullPH, [*x, 0.0], Z, [*c, 1], [*tl, -INF], [*tr, INF])
    found = maximum_of(more)
    assert found.exists and found.verified
    np.testing.assert_allclose(more.params, model.params, rtol=1e-4)


@pytest.mark.parametrize("model", [sp.WeibullPH, sp.LogNormalAFT])
def test_a_hundred_units_each_with_its_own_window(model):
    fitted = fit(model, *data(5, units=100))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = maximum_of(fitted, work=3e5)
    # (that the work runs out is an answer, and that the fit is short is not)
    assert found.verified or (found.verified is None and found.why)


def test_the_public_check_names_its_theorem():
    model = fit(sp.WeibullPH, *data(5))
    found = model.maximum_check()
    assert found.status == "proven" and found.maximum_exists
    assert found.gap <= 1e-6
    # (named once the proof has been read)
    name = "proofs/truncated_regressions: Theorem 4"
    assert found.theorem == (name if is_read(name) else "")


@pytest.mark.parametrize("model", [sp.WeibullPH, sp.LogNormalAFT])
def test_the_rows_that_make_sure_of_a_best_answer(model):
    # two ages in one group and one in the other, none of them truncated
    x, Z, tr = [2, 3, 4, 5], [[0], [0], [1], [1]], [INF, INF, INF, 6]
    none = [-INF] * 4
    enough = fit(model, x, Z, None, none, tr)
    assert enough.maximum_exists is True
    assert enough.maximum_check().maximum_exists is True
    # one of the two ages truncated: the rows alone do not say it
    late = fit(model, x, Z, None, [-INF, 2, -INF, -INF], tr)
    assert late.maximum_exists is not False
    # nor where every unit of a group is truncated, but for a normal law with
    # exact failures alone: all the rows together show it then
    group = fit(model, x, Z, None, none, [INF, INF, 7, 6])
    if model is sp.WeibullPH:
        assert exists(group) is None
    else:
        assert exists(group)[0] and maximum_of(group).exists
    with pytest.raises(NoFiniteMaximumError):
        fit(model, [2, 4, 4], [[0], [1], [1]], None, none[:3], [INF, INF, 6])


def test_work_that_runs_out_says_so():
    found = maximum_of(fit(sp.LogisticPO, *data(5)), work=1000)
    assert found.exists is None and "ran out" in found.why


@pytest.mark.parametrize("unit", [1.0, 1e-6, 1e6])
def test_a_search_that_ends_at_the_edge_names_no_parameters(unit):
    def ages(*x):
        return unit * np.array(x)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GumbelPH.fit(
            ages(2.96, 4.5, 3.38, 1.28, 4.47),
            Z=[[2.0], [0.0], [1.0], [0.0], [0.0]],
            c=[1, 0, 0, 0, 0],
            n=[3, 3, 1, 2, 2],
            tl=ages(2.8, 2.5, 3.0, 1.1, 4.0),
            tr=ages(INF, 4.5, 5.07, INF, 4.47),
        )
    found = maximum_of(model, work=1e5)
    assert found.exists is None and not found.verified
    assert found.params is None or np.all(np.isfinite(found.params))


@pytest.mark.parametrize("life", [Power, Eyring, InversePower])
def test_the_better_parameters_of_an_accelerated_life_model(life):
    x = [6.7, 21.1, 13.2, 26.2, 19.5, 27.4]
    stress = np.array([[0.65], [0.89], [1.06], [1.49], [1.1], [0.99]])
    c = [0, 0, 1, 1, 0, 0]
    tl = [3.75, -INF, 12.02, 20.16, 9.7, -INF]
    tr = [10.73, 26.43, INF, 54.55, INF, INF]
    fitter = sp.AcceleratedLife(sp.Weibull, life)
    model = fit(fitter, x, stress, c, tl, tr)
    answer = model.maximum_check()
    assert "too far out" not in answer.why
    if life is Power:
        assert answer.by == pytest.approx(0.0677, abs=1e-3)
    if answer.status == "beaten":
        assert "init=" in answer.why
        there = log_likelihood(model, answer.params)
        assert there + model.neg_ll() == pytest.approx(answer.by)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(
                x, Z=stress, c=c, tl=tl, tr=tr, init=answer.params
            )
    assert model.maximum_check().status == "proven"


def test_better_parameters_that_cannot_be_named_are_not_far_out(monkeypatch):
    model = fit(sp.WeibullPH, *data(5))
    near = Maximum(True, False, 0.1, np.array(model.params), 0.1)
    monkeypatch.setattr(_covering, "maximum_of", lambda model: near)
    answer = _covering.check(model)
    assert answer.status == "exists"
    assert "by 0.1" in answer.why and "too far out" not in answer.why


def test_a_life_that_is_not_finite_has_no_parameters():
    # as next to the edge, where the spread is all but without end
    model = fit(sp.AcceleratedLife(sp.Weibull, Power), *data(5, positive=True))
    with np.errstate(all="ignore"):
        named = _covering._life(model).back(5.0, 1e-309, np.array([1.0]))
    assert np.isnan(named).all()
    assert _covering._better(model, named) == 0


@pytest.mark.parametrize(
    "fitter",
    [
        sp.WeibullPH,
        sp.GumbelPH,
        sp.AcceleratedLife(sp.Weibull, Power),
        sp.AcceleratedLife(sp.Weibull, Eyring),
        sp.AcceleratedLife(sp.Gumbel, Linear),
        sp.AcceleratedLife(sp.LogNormal, Power),
    ],
    ids=["PH", "GumbelPH", "Power", "Eyring", "Linear", "LogNormal"],
)
def test_two_units_alike_show_that_there_is_a_best_answer(fitter):
    # (one was watched from the start, and one like it failed)
    x = [[9, 9], [5, 5], [10, 11], [1, 1], [3, 3], [8, 8], [2, 2]]
    c, tl = [0, -1, 2, 1, 1, 0, 0], [3, 4, 4, -INF, -INF, 6, -INF]
    Z = np.array([2.0, 1, 2, 1, 2, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z=Z, c=c, tl=tl)
        found = exists(model)
        held = fitter.fit(x, Z=Z, c=c, tl=tl, fixed=_held_spread(fitter))
    assert found is not None and found[0] and model.maximum_exists is True
    smallest = fitter.dist.name in ("Weibull", "Gumbel")
    assert found[2].endswith("Theorem 14") == smallest
    assert exists(held) is None


def _held_spread(fitter):
    name = {"Weibull": "beta"}.get(fitter.dist.name, "sigma")
    return {name: 1.5}


def test_the_spread_that_runs_off_is_told_of():
    from surpyval.tests.univariate.regression import test_every_peak as peaks

    data = peaks._two_groups(peaks._built(3, 40, 2000))
    off = np.random.default_rng(0).normal(size=data["Z"].shape)
    data["Z"] = data["Z"] + 0.05 * off
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = sp.LogNormalAFT.fit(**data)
    assert len(said) == 1 and "sigma" in str(said[0].message)
    assert model.maximum == "no finite maximum"

"""Every peak of a regression's likelihood on truncated data, where it has one
best value of the other parameters at each shape or spread
(``regression/_every_peak``, ``ParametricRegressionModel.other_peaks``)."""

import json
import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import THREE, _built
from surpyval.univariate.regression import Linear, Power, _covering
from surpyval.univariate.regression import _every_peak as ep

inf = np.inf


def _quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _two_groups(rows, later=2.0):
    """The rows of one sample at ``Z = 0``, and again at ``Z = 1`` with every
    age ``later`` times as much: at each peak of the sample there is one."""
    x = np.array([np.broadcast_to(v, 2) for v in rows["x"]], dtype=float)
    t = np.column_stack([rows["tl"], rows["tr"]]).astype(float)
    return {
        "x": np.r_[x, x * later],
        "Z": np.repeat([0.0, 1.0], len(x))[:, None],
        "c": np.tile(rows["c"], 2),
        "n": np.tile(rows["n"], 2),
        "t": np.r_[t, t * later],
    }


def _on_the_log(data):
    with np.errstate(divide="ignore"):
        return {**data, "x": np.log(data["x"]), "t": np.log(data["t"])}


def _late(N, p, seed, normal=False):
    """Units that entered late; an eighth found failed, some still running."""
    rng = np.random.default_rng([seed, N, p])
    Z = rng.normal(size=(N, p))
    e = rng.normal(size=N) if normal else np.log(rng.exponential(size=N))
    x = np.exp(3 + 0.4 * Z.sum(axis=1) / np.sqrt(p) + 0.5 * e)
    tl = x * rng.uniform(0.05, 0.9, N) * (rng.random(N) < 0.6)
    c = (rng.random(N) < 0.25).astype(int)
    c[: N // 8] = -1
    return {"x": x, "Z": Z, "c": c, "tl": tl}


def _peaks(fitter, model):
    fixed = {k: 1.0 for k in [model.life_parameter] if k}
    return ep.peaks_of(
        model.kind,
        fitter,
        model.data,
        np.asarray(model.params, dtype=float),
        fixed,
        dict(model.phi_param_map),
    )


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "GumbelPH"])
def test_the_fit_goes_to_the_highest_and_keeps_the_others(name):
    # The sample of one group alone has peaks at these two and a third
    alone = _quietly(sp.Weibull.fit, **THREE)
    data = _two_groups(THREE)
    if name == "GumbelPH":
        data = _on_the_log(data)
    model = _quietly(getattr(sp, name).fit, **data)
    assert model.neg_ll() == pytest.approx(2 * alone.neg_ll(), abs=1e-5)
    below = [peak.below for peak in model.other_peaks]
    wanted = [2 * peak.below for peak in alone.other_peaks]
    np.testing.assert_allclose(below, wanted, atol=1e-5)
    shapes = [alone.params[1], *(p.params[1] for p in alone.other_peaks)]
    at = [model.params, *(peak.params for peak in model.other_peaks)]
    for params, (scale, shape) in zip(
        at, [alone.params, *(p.params for p in alone.other_peaks)]
    ):
        # (twice the age is worth 2 ** -shape in the hazard)
        if name == "GumbelPH":
            scale, shape = np.log(scale), 1 / shape
        coef = {"WeibullPH": -shape, "WeibullAFT": -1.0, "GumbelPH": -1}[name]
        coef = -1 / shape if name == "GumbelPH" else coef
        wanted = [scale, shape, coef * np.log(2)]
        np.testing.assert_allclose(params, wanted, rtol=1e-4)
    assert len(shapes) == len(at) == 3


def test_a_peak_that_the_search_does_not_settle_at():
    # The highest is at a shape of 23,900, where the search passes no check:
    # the fit stops at the next, and says so
    data = _two_groups(_built(3, 40, 2000))
    with pytest.warns(UserWarning, match="A local maximum") as said:
        model = sp.WeibullAFT.fit(**data)
    assert len(said) == 1 and "init=[99.9966, 23862" in str(said[0].message)
    assert model.maximum == "local maximum"
    assert len(model.other_peaks) == 2
    alone = _quietly(sp.Weibull.fit, **_built(3, 40, 2000))
    highest = -model.neg_ll() - model.other_peaks[0].below
    assert highest == pytest.approx(-2 * alone.neg_ll(), abs=1e-3)
    assert model.other_peaks[0].below < 0 < model.other_peaks[1].below


def test_the_normal_law_on_any_covariate():
    # Each covariate is a number of its own: no two units are alike
    data = _two_groups(THREE)
    data["Z"] = data["Z"] * np.log(2) + 1e-3 * np.arange(16)[:, None]
    model = _quietly(sp.LogNormalAFT.fit, **data)
    found = [
        (-model.neg_ll(), model.params),
        *((-model.neg_ll() - p.below, p.params) for p in model.other_peaks),
    ]
    assert len(found) == 3
    rng = np.random.default_rng(3)
    for value, params in found:
        there = -model.model.neg_ll(model.data, *params)
        assert there == pytest.approx(value, abs=1e-6)
        # a top: lower at every point about it
        for _ in range(40):
            off = 0.02 * rng.normal(size=3) * [params[1], params[1], 1]
            assert -model.model.neg_ll(model.data, *(params + off)) < value


@pytest.mark.parametrize(
    "name, N, p",
    [
        ("WeibullPH", 40, 1),
        ("WeibullPH", 200, 3),
        ("WeibullAFT", 200, 10),
        ("GumbelPH", 40, 2),
        ("LogNormalAFT", 40, 1),
        ("LogNormalAFT", 200, 10),
    ],
)
def test_one_peak_is_the_fit_s(name, N, p):
    data = _late(N, p, 2390, normal=name == "LogNormalAFT")
    if name == "GumbelPH":
        with np.errstate(divide="ignore"):
            data["x"], data["tl"] = np.log(data["x"]), np.log(data["tl"])
    fitter = getattr(sp, name)
    model = _quietly(fitter.fit, **data)
    found = _peaks(fitter, model)
    assert len(found) == 1 and model.other_peaks == []
    # (one is given at the shape of the grid, no higher than the fit)
    assert 0 <= -model.neg_ll() - found[0].log_likelihood < 1.5


@pytest.mark.parametrize("name, N, p", [("WeibullPH", 30, 2)] * 1)
def test_each_shape_s_best_against_a_plain_search(name, N, p):
    from scipy.optimize import minimize

    data = _late(N, p, 7)
    fitter = getattr(sp, name)
    model = _quietly(fitter.fit, **data)
    for shape in (0.5, 1.5, 4.0):
        held = _quietly(fitter.fit, **data, fixed={"beta": shape})

        def off(u, shape=shape):
            params = [np.exp(u[0]), shape, *u[1:]]
            return model.model.neg_ll(model.data, *params)

        start = [np.log(held.params[0]), *held.params[2:]]
        plain = min(
            minimize(off, np.array(start) + k, method="Nelder-Mead").fun
            for k in (0.0, 0.5)
        )
        here = -_curve_at(fitter, model, shape)
        assert here <= plain + 1e-6
        assert here == pytest.approx(float(held.neg_ll()), abs=1e-6)


def _curve_at(fitter, model, shape):
    """The curve at a shape, from what ``peaks_of`` climbs."""
    kept = []

    def look(curve, climb, params, grid):
        kept.append(climb(curve, [shape * curve.wide]).value[0])
        return []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ep.one, "every_peak", look)
        _peaks(fitter, model)
    return float(kept[0])


@pytest.mark.parametrize("name", ["Normal", "LogNormal"])
def test_the_life_models(name):
    life = Linear if name == "Normal" else Power
    fitter = sp.AcceleratedLife(getattr(sp, name), life)
    data = _two_groups(THREE)
    data["Z"] = data["Z"] + 1.0
    if name == "Normal":
        data = _on_the_log(data)
    model = _quietly(fitter.fit, **data)
    aft = _quietly(sp.LogNormalAFT.fit, **_two_groups(THREE))
    if name == "LogNormal":
        assert model.neg_ll() == pytest.approx(aft.neg_ll(), abs=1e-6)
    wanted = [peak.below for peak in aft.other_peaks]
    found = [peak.below for peak in model.other_peaks]
    np.testing.assert_allclose(found, wanted, atol=1e-4)
    for peak in model.other_peaks:
        there = model.model.neg_ll(model.data, *peak.params)
        wanted = model.neg_ll() + peak.below
        assert there == pytest.approx(wanted, abs=1e-5)


def _many_rows(times):
    """The rows of ``THREE`` in two groups, ``times`` for each unit, each at
    ages of its own."""
    data = _two_groups(THREE)
    n = np.repeat(np.arange(16), data["n"].astype(int) * times)
    rng = np.random.default_rng(2390)
    off = np.exp(1e-4 * rng.normal(size=(len(n), 1)))
    return {
        "x": data["x"][n] * off,
        "Z": data["Z"][n],
        "c": data["c"][n],
        "t": data["t"][n] * off,
    }


@pytest.mark.parametrize("name", ["WeibullPH", "LogNormalAFT"])
def test_many_rows_have_the_peaks_that_some_of_them_show(name, monkeypatch):
    fitter, data = getattr(sp, name), _many_rows(6)
    assert len(data["x"]) > ep._MANY
    climbed, rows = ep._Climb._climb_at, []

    def counted(self, b, k):
        rows.append((len(self.X), len(b)))
        return climbed(self, b, k)

    monkeypatch.setattr(ep._Climb, "_climb_at", counted)
    few = _quietly(fitter.fit, **_two_groups(THREE))
    rows.clear()
    model = _quietly(fitter.fit, **data)
    assert model.maximum == "not proven"
    for a, b in zip(few.other_peaks, model.other_peaks, strict=True):
        assert b.below == pytest.approx(6 * a.below, rel=0.01)
        np.testing.assert_allclose(b.params, a.params, rtol=0.02)
        there = model.model.neg_ll(model.data, *b.params)
        assert there == pytest.approx(model.neg_ll() + b.below, abs=1e-6)
    # (all the rows are climbed with at one shape after another, and not
    # over the grid)
    whole = [many for size, many in rows if size == len(data["x"])]
    assert all(many == 1 for many in whole) and len(whole) <= 100


def test_many_rows_with_one_peak_are_not_climbed_with(monkeypatch):
    data = _late(3000, 3, 4)
    climbed = ep._Climb._climb_at

    def some_only(self, b, k):
        assert len(self.X) < 1100
        return climbed(self, b, k)

    monkeypatch.setattr(ep._Climb, "_climb_at", some_only)
    model = _quietly(sp.WeibullPH.fit, **data)
    assert model.other_peaks == [] and model.maximum == "not proven"


def test_some_of_the_rows_carry_the_units_of_each_kind():
    seen = []

    def look(climb, *args):
        some = climb.some()
        for kind in (
            lambda c: c.exact,
            lambda c: ~c.exact & np.isposinf(c.end),
            lambda c: np.isfinite(c.opens),
        ):
            seen.append(
                (
                    climb.curve.n @ kind(climb.curve),
                    some.curve.n @ kind(some.curve),
                )
            )
        raise ep._NotKnown

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ep, "_of_many", look)
        _quietly(sp.WeibullPH.fit, **_late(5000, 2, 4))
    assert len(seen) == 3
    for whole, some in seen:
        assert some == pytest.approx(whole)


def _five_peaks(seed):
    """Two groups with five peaks, and a covariate that also varies in them,
    with the ages (``counting_peaks``, Theorem 8)."""
    data = _two_groups(_built(5, 40, 5000))
    off = 0.05 * np.random.default_rng(seed).normal(size=data["Z"].shape)
    data["x"], data["t"] = data["x"] * 2**off, data["t"] * 2**off
    data["Z"] = data["Z"] + off
    return data


def test_a_shape_that_no_climb_arrives_at_is_left_out():
    seen = []
    known = ep._Climb.known

    def look(self, grid):
        out = known(self, grid)
        seen.append(len(grid) - len(out))
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ep._Climb, "known", look)
        model = _quietly(sp.LogNormalAFT.fit, **_five_peaks(6))
    assert seen[0] > 0
    assert len(model.other_peaks) == 4


def test_a_higher_peak_too_far_out_to_be_reported_refuses_no_fit():
    # (at a spread of 2e-8 the baseline cannot be moved to Z = 0)
    model = _quietly(sp.LogNormalAFT.fit, **_five_peaks(8))
    assert model.maximum == "local maximum"
    assert model.other_peaks[0].below < 0


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT"])
@pytest.mark.parametrize("center", [False, True])
def test_a_first_search_that_ran_off_refuses_no_best_answer(name, center):
    # 0.36 refused these: its one search ran off, towards a limit that is
    # 0.013 lower than the best answer
    model = _quietly(
        getattr(sp, name).fit,
        [[32, 32], [16, 16], [8, 32]],
        Z=[[0.0], [1.0], [2.0]],
        c=[1, -1, 2],
        n=[7, 1, 4],
        tl=[8, 0, 2],
        center=center,
    )
    assert model.maximum == "not proven"
    assert -model.neg_ll() == pytest.approx(-3.391711, abs=1e-6)
    assert model.params[1] == pytest.approx(2.96911, abs=1e-4)
    if name == "WeibullPH":
        assert model.params[2] == pytest.approx(2.35415, abs=1e-4)
        if not center:
            assert model.params[0] == pytest.approx(78.637, abs=1e-2)


def test_what_is_said():
    data = _two_groups(THREE)
    with pytest.warns(UserWarning, match="nearly as well") as said:
        model = sp.WeibullPH.fit(**data)
    text = [str(w.message) for w in said if "nearly as" in str(w.message)]
    assert len(text) == 1 and len(said) == 1
    assert "alpha = 36.23, beta = 0.9058, coef_0 = -0.6278" in text[0]
    assert "alpha = 679.5, beta = 0.1289" in text[0]
    assert model.maximum == "not proven"
    calls = (
        lambda: model.param_cb("beta", method="lr"),
        lambda: model.cb([100.0], [[0]], method="lr"),
        lambda: model.quantile_cb(0.1, [[0]], method="lr"),
        lambda: model.cs_cb(100.0, 50.0, [[0]], method="lr"),
        lambda: model.rmst_cb(400.0, [[0]], method="lr"),
    )
    for call in calls:
        with pytest.warns(UserWarning, match="leaves out"):
            call()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.param_cb("beta", method="wald")


def test_nothing_is_said_of_a_baseline_that_was_not_asked_for():
    # (the start of these is a Weibull fit to all the rows, with two peaks)
    data = _two_groups(THREE)
    for fitter in (
        sp.Distributional(sp.Weibull),
        sp.PO(sp.Weibull),
        sp.AcceleratedLife(sp.Weibull, Power),
    ):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*nearly as well.*")
            fitter.fit(**{**data, "Z": data["Z"] + 1.0})


def test_a_saved_model_and_another_centre():
    data = _two_groups(THREE)
    model = _quietly(sp.WeibullPH.fit, **data)
    back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    centred = _quietly(sp.WeibullPH.fit, **data, center=True)
    assert len(back.other_peaks) == len(centred.other_peaks) == 2
    for a, b, c in zip(
        model.other_peaks, back.other_peaks, centred.other_peaks
    ):
        assert a.params.tolist() == b.params.tolist() and a.below == b.below
        assert c.below == pytest.approx(a.below, abs=1e-6)
        np.testing.assert_allclose(c.params[1:], a.params[1:], rtol=1e-4)
    assert model.with_params(model.params).other_peaks == []


def test_weights():
    data = _two_groups(THREE)
    model = _quietly(sp.WeibullPH.fit, **data)
    half = _quietly(sp.WeibullPH.fit, **data, w=np.full(16, 0.5))
    for a, b in zip(model.other_peaks, half.other_peaks, strict=True):
        assert b.below == pytest.approx(0.5 * a.below, rel=1e-5)


def test_a_coefficient_that_the_data_cannot_determine():
    data = _two_groups(THREE)
    data["Z"] = np.column_stack([data["Z"], data["Z"]])
    model = _quietly(sp.WeibullPH.fit, **data)
    assert np.isnan(model.params[3])
    assert [round(peak.below, 3) for peak in model.other_peaks] == [
        1.381,
        9.641,
    ]
    assert all(np.isnan(peak.params[3]) for peak in model.other_peaks)


def test_who_is_not_asked(monkeypatch):
    data = _late(40, 1, 5)
    rows = {**data, "c": np.abs(data["c"])}

    def never(*args):
        raise AssertionError("climbed")

    monkeypatch.setattr(ep._Climb, "__call__", never)
    # One peak at most, by a theorem: failures and units still running, late
    # entry or none; and any rows without windows
    assert _quietly(sp.WeibullPH.fit, **rows).other_peaks == []
    del data["tl"]
    assert _quietly(sp.WeibullPH.fit, **data).other_peaks == []
    # Not covered
    late = _late(40, 1, 5)
    for fit in (
        lambda: sp.WeibullPH.fit(**late, fixed={"beta": 1.2}),
        lambda: sp.AFT(sp.LogLogistic).fit(**late),
        lambda: sp.PH(sp.LogNormal).fit(**late),
        lambda: sp.ExponentialPH.fit(**late),
    ):
        assert _quietly(fit).other_peaks == []


def test_right_truncation_with_a_numeric_covariate_is_not_known():
    # (the proof is of one curve for no such data: today's search stays)
    data = _late(40, 1, 9)
    data["tr"] = 40.0 * np.max(data["x"])
    model = _quietly(sp.WeibullPH.fit, **data)
    assert _peaks(sp.WeibullPH, model) is None


def test_a_search_that_fails_leaves_the_fit(monkeypatch):
    data = _late(40, 1, 5)
    model = _quietly(sp.WeibullPH.fit, **data)

    def fails(self, *args):
        raise FloatingPointError("no")

    monkeypatch.setattr(ep._Climb, "__call__", fails)
    again = _quietly(sp.WeibullPH.fit, **data)
    assert again.params.tolist() == model.params.tolist()


def test_refits_take_the_highest_peak_and_say_nothing():
    model = _quietly(sp.WeibullPH.fit, **_two_groups(THREE))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*nearly as well.*")
        low, high = model.cb(
            [100.0], [[0]], method="bootstrap", n_boot=20, random_state=1
        )[0]
    assert low < model.sf([100.0], [[0]])[0] < high


@pytest.mark.parametrize("normal", [False, True])
def test_no_member_past_the_grid_is_as_good(normal):
    """The ceiling that ends the grid, against the curve itself."""
    fitter = sp.LogNormalAFT if normal else sp.WeibullPH
    model = _quietly(fitter.fit, **_late(40, 2, 11, normal))
    seen = []

    def look(curve, climb, params, grid):
        b, far = np.geomspace(0.5, 60, 25), np.geomspace(1e3, 1e5, 5)
        missed = climb._missed()
        assert missed > 0
        with np.errstate(all="ignore"):
            most = climb._ceiling(b[:, None], missed)
            past = climb._ceiling(far[:, None], missed)
        seen.append((most, climb(curve, b).value, past))
        return []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ep.one, "every_peak", look)
        _peaks(fitter, model)
    ((most, value, past),) = seen
    assert np.all(value <= most + 1e-9)
    assert np.all(past < -model.neg_ll() - 30) and np.all(np.diff(past) < 0)


def test_a_fit_on_its_way_to_a_limit_stays_with_its_reason():
    """A search that did not arrive goes on to a peak only if no end of the
    curve is higher; one at a lower peak goes on in any case."""
    peaks = ep.Peaks([ep.Top(np.ones(3), -5.0), ep.Top(np.ones(3), -7.0)])
    peaks.highest = -4.0
    assert ep.higher_than(peaks, 6.0, False, 1e-6) == []
    assert ep.higher_than(peaks, 6.0, True, 1e-6) == peaks[:1]
    peaks.highest = -5.0
    assert ep.higher_than(peaks, 8.0, False, 1e-6) == peaks[:1]
    assert ep.higher_than(peaks, 8.0, True, 1e-6) == peaks
    assert ep.higher_than(peaks, 5.0, True, 1e-6) == []


#: Issue #2400: failures that are in the data because they came by an age
_RARE = {
    "x": [10.7, 4.8, 5, 2.4, 1.3, 4.9],
    "tr": [11, 6, 9, 4, 3, 5],
    "Z": [0, 1, 0, 0, 1, 1],
}


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "GumbelPH"])
@pytest.mark.parametrize("center", [False, True])
def test_a_scale_that_the_data_say_nothing_of(name, center):
    data = dict(_RARE)
    if name == "GumbelPH":
        data["x"], data["tr"] = np.log(data["x"]), np.log(data["tr"])
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = getattr(sp, name).fit(**data, center=center)
    assert len(said) == 1
    text = str(said[0].message)
    assert "failures become rare" in text
    first = "mu" if name == "GumbelPH" else "alpha"
    assert f"no best value of {first}." in text
    assert model.maximum == "no finite maximum" and model.other_peaks == []


@pytest.mark.parametrize("group", [0, 1])
def test_what_runs_off_is_named(group):
    # the units of one group are watched whether they fail or not
    data = {
        "x": [*_RARE["x"], 3, 6, 8],
        "tr": [*_RARE["tr"], inf, inf, inf],
        "Z": [*_RARE["Z"], group, group, group],
    }
    with pytest.warns(UserWarning, match="failures become rare") as said:
        model = sp.WeibullPH.fit(**data)
    text = str(said[0].message)
    assert model.maximum == "no finite maximum"
    # (with group 0 known, its scale is too)
    assert ("alpha and coefficient(s) [0]" in text) == (group == 1)
    assert "coefficient(s) [0]" in text
    # Where both are watched there is a best answer
    both = {
        "x": [*data["x"], 3, 6, 8],
        "tr": [*data["tr"], inf, inf, inf],
        "Z": [*data["Z"], *[1 - group] * 3],
    }
    assert _quietly(sp.WeibullPH.fit, **both).maximum == "not proven"


def test_no_peak_of_rounding_is_listed():
    class Fitted:
        maximum = "not proven"
        params = np.ones(2)
        _other_peaks = ()

    tops = [ep.Top(np.array([1.0, 2.0]), 0.0), ep.Top(np.ones(2), -1.5e-9)]
    asked = (ep.Peaks(tops), np.ones(2), 1.5e-9, np.asarray, 1.0)
    model = Fitted()
    ep.keep_other_peaks(model, *asked)
    assert model._other_peaks == ()


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "GumbelPH"])
@pytest.mark.parametrize("center", [False, True])
def test_issue_2414_the_same_model_in_three_ways(name, center):
    # The first search of WeibullAFT ends where a chance is 0 to rounding,
    # and that of WeibullPH at a shape of 0.016
    log_x = np.array([0.25, 0.2, 0.15, 5, 4, 3])
    log_entry = np.array([0, 0.1, 0, 0, 2, 0])
    on_log = name == "GumbelPH"
    model = _quietly(
        getattr(sp, name).fit,
        log_x if on_log else np.exp(log_x),
        Z=np.repeat([[0.0], [1.0]], 3, axis=0),
        c=[-1, 1, 0, -1, 1, 0],
        n=[100, 50, 10, 10, 5, 1],
        tl=log_entry if on_log else np.exp(log_entry),
        center=center,
    )
    # (on the ages, the logs of the failures' less)
    value = -model.neg_ll() - (4.5 if on_log else 0)
    assert value == pytest.approx(-54.09579, abs=1e-5)
    shape = 1 / model.params[1] if on_log else model.params[1]
    assert shape == pytest.approx(2.75727, abs=1e-4)
    assert model.maximum == "not proven"


def test_a_fit_above_the_curve_is_of_rounding(monkeypatch):
    # no member at a shape is above the curve there
    model = _quietly(sp.WeibullPH.fit, **_two_groups(THREE))
    real = sp.WeibullPH.neg_ll

    def lost(data, *params):
        value = real(data, *params)
        return value - 50.0 if tuple(params) == tuple(model.params) else value

    with monkeypatch.context() as patch:
        patch.setattr(sp.WeibullPH, "neg_ll", lost, raising=False)
        found = _peaks(sp.WeibullPH, model)
    assert not found.fit_stands
    assert _peaks(sp.WeibullPH, model).fit_stands


@pytest.mark.parametrize("distinct", [1500, 40])
def test_no_table_has_a_line_for_each_row_and_a_column_too(
    distinct, monkeypatch
):
    # (units found failed before a window of their own ended; their rows of
    # covariates are all different, or a few)
    N, climbs, exact = 1500, [], []
    rng = np.random.default_rng([2500, N])
    Z = rng.normal(size=(distinct, 2))[np.arange(N) % distinct]
    x = 100 * (rng.exponential(size=N) * np.exp(-0.3 * Z[:, 0])) ** 0.6

    class Watched(ep._Climb):
        def _by_kind(self, each):
            climbs.append((self, np.array(each), super()._by_kind(each)))
            return climbs[-1][-1]

    def fraction(*args):
        exact.append(args)
        return Fraction(*args)

    monkeypatch.setattr(ep, "_Climb", Watched)
    monkeypatch.setattr(_covering, "Fraction", fraction)
    _quietly(sp.WeibullPH.fit, x=x, Z=Z, tr=x * rng.uniform(1.05, 2, N))
    assert climbs
    for climb, each, sums in climbs[:3]:
        held = [v for v in vars(climb).values() if isinstance(v, tuple)]
        for array in [a for v in held for a in v]:
            assert np.size(array) <= climb.X.size
        rows, which = np.unique(climb.X, axis=0, return_inverse=True)
        table = np.ravel(which) == np.arange(len(rows))[:, None]
        by_hand = each @ table.T
        np.testing.assert_allclose(sums, by_hand, rtol=1e-12, atol=1e-12)
    # (that the covariates have full rank is seen from the first rows)
    assert len(exact) <= 30


def test_full_rank_in_fractions():
    rank = _covering._full_rank
    z = np.arange(6.0)
    assert rank(z[:, None]) and rank(np.column_stack([z, z**2]))
    assert not rank(np.ones((6, 1)))
    assert not rank(np.column_stack([z, 2 * z + 1]))
    # (one row, the last, is out of the line; by the last bit of a number)
    line = np.column_stack([z, 2 * z + 1])
    line[-1, 1] = np.nextafter(line[-1, 1], 99)
    assert rank(line)

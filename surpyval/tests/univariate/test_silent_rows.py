"""A row that says nothing about the life, a unit still running at age 0 or
known only to fail at some time after it, changes neither what a fit reached,
nor its warnings, nor (but for the search's own rounding) its estimates
(#2346). What a model counts still has it."""

import copy
import pickle
import warnings

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate import regression
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.regression.accelerated_life import (
    AcceleratedLife,
    InversePower,
)
from surpyval.utils.silent_rows import says_nothing, silent_rows, telling

KINDS = ("running", "open")
FROM_0 = [
    "BirnbaumSaunders",
    "Exponential",
    "Gamma",
    "Gompertz",
    "InverseGaussian",
    "LogLogistic",
    "LogNormal",
    "Rayleigh",
    "Weibull",
]
WHOLE_LINE = ["Gumbel", "GumbelLEV", "Logistic", "Normal"]


def _lives(seed, shape=0.7, n=60):
    rng = np.random.default_rng([2346, seed])
    x = 5.0 * rng.weibull(shape, n) + 1e-3
    return np.minimum(x, 8.0), (x > 8.0).astype(int), rng


def _with_row(x, c, kind):
    if kind is None:
        return {"x": x, "c": c}
    if kind == "running":
        return {"x": np.r_[x, 0.0], "c": np.r_[c, 1]}
    pairs = np.r_[np.c_[x, x], [[0.0, np.inf]]]
    return {"x": pairs, "c": np.r_[c, 2]}


def _fit(fit, **data):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = fit(**data)
    return model, [str(w.message)[:80] for w in said]


def _values(model):
    more = [getattr(model, name, 0.0) for name in ("gamma", "p", "theta")]
    return np.r_[np.ravel(model.params), [float(v or 0.0) for v in more]]


def _same(fit, x, c, kind, more=None, extra=None):
    """``more`` the other arguments by row, ``extra`` those of the row."""
    more, extra = more or {}, extra or {}
    whole = {k: v for k, v in more.items() if k not in extra}
    rows = {k: v for k, v in more.items() if k in extra}
    without, said = _fit(fit, **_with_row(x, c, None), **rows, **whole)
    rows = {k: np.concatenate([v, extra[k]]) for k, v in rows.items()}
    model, also = _fit(fit, **_with_row(x, c, kind), **rows, **whole)
    assert model.maximum == without.maximum
    assert also == said
    np.testing.assert_allclose(
        _values(model), _values(without), rtol=1e-4, atol=1e-6
    )
    return without, model


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("name", FROM_0)
def test_one_sample(name, censored, kind):
    x, c, _ = _lives(1)
    if name in ("Gompertz", "InverseGaussian"):
        # (lives drawn with a shape of 0.7 and cut off give these no maximum)
        x = _lives(1, shape=2.0)[0]
    without, model = _same(getattr(sp, name).fit, x, c * censored, kind)
    assert without.maximum in ("verified", "not proven")
    assert model.neg_ll() == pytest.approx(without.neg_ll(), abs=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_the_issues_example(kind):
    x = np.array([1.0, 1, 2, 3, 3, 6, 9, 9, 9])
    c = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])
    without, _ = _same(sp.Weibull.fit, x, c, kind)
    assert without.maximum == "verified"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", WHOLE_LINE)
def test_a_life_on_the_whole_line_learns_from_it(name, kind):
    x, c, _ = _lives(2)
    fit = getattr(sp, name).fit
    without, _ = _fit(fit, **_with_row(x, c, None))
    model, _ = _fit(fit, **_with_row(x, c, kind))
    assert model.neg_ll() - without.neg_ll() > 1e-3
    assert not np.allclose(model.params, without.params, rtol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["Weibull", "Gamma"])
@pytest.mark.parametrize("option", ["lfp", "offset", "MPS", "weights"])
def test_options(name, option, kind):
    x, c, rng = _lives(3, shape=1.6 if option == "offset" else 0.7)
    fit = getattr(sp, name).fit
    if option == "lfp":
        out = rng.uniform(size=x.size) < 0.4
        x, c = np.where(out, 8.0, x), np.where(out, 1, c)
        _same(fit, x, c, kind, {"lfp": True})
    elif option == "offset":
        _same(fit, x + 3.0, c, kind, {"offset": True})
    elif option == "MPS":
        if kind == "open":
            pytest.skip("MPS takes no intervals")
        _same(fit, x, c, kind, {"how": "MPS"})
    else:
        w = rng.uniform(0.5, 2.0, x.size)
        _same(fit, x, c, kind, {"w": w}, {"w": [1.3]})


@pytest.mark.parametrize("window", [{}, {"tr": 60.0}])
@pytest.mark.parametrize("name", FROM_0)
def test_the_best_by_spacings_is_as_well_proven(name, window):
    """A unit running at 0 has a spacing of 1, whatever the law."""
    x, c, _ = _lives(9)
    fit = getattr(sp, name).fit
    without, _ = _fit(fit, **_with_row(x, c, None), how="MPS", **window)
    model, _ = _fit(fit, **_with_row(x, c, "running"), how="MPS", **window)
    assert model.maximum == without.maximum
    assert model.maximum_exists == without.maximum_exists
    assert model.maximum_check().status == without.maximum_check().status
    np.testing.assert_allclose(model.params, without.params, rtol=1e-4)


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "LogNormal"])
def test_with_zeros_a_unit_running_at_0_tells_of_their_share(name):
    """It did not fail at 0; and it costs the fit nothing of its label."""
    x, c, _ = _lives(4)
    x, c = np.r_[np.zeros(4), x], np.r_[np.zeros(4, int), c]
    fit = getattr(sp, name).fit
    without, said = _fit(fit, **_with_row(x, c, None), zi=True)
    model, also = _fit(fit, **_with_row(x, c, "running"), zi=True)
    assert (model.maximum, also) == (without.maximum, said)
    assert without.f0 == pytest.approx(4 / 64, rel=1e-4)
    assert model.f0 == pytest.approx(4 / 65, rel=1e-4)
    np.testing.assert_allclose(model.params, without.params, rtol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_a_mixture(kind):
    x = np.r_[_lives(5, shape=3.0)[0], _lives(6, shape=0.6)[0] / 20.0]
    c = np.zeros(x.size, dtype=int)

    def fit(**data):
        model = sp.MixtureModel(dist=sp.Weibull, m=2)
        model.fit(**data)
        return model

    _same(fit, x, c, kind)


REGRESSIONS = [
    *(f"{d}PH" for d in ("Exponential", "Weibull", "Gamma", "LogNormal")),
    *(f"{d}AFT" for d in ("Exponential", "Weibull", "Gamma", "LogNormal")),
    *(f"{d}PO" for d in ("Exponential", "Weibull", "Gamma", "LogNormal")),
    *(f"{d}AH" for d in ("Exponential", "Weibull", "LogNormal")),
    *(f"{d}Distributional" for d in ("Weibull", "Gamma", "LogNormal")),
    *(f"{d}Frailty" for d in ("Weibull", "Gamma")),
    "WeibullMixtureCure",
]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", REGRESSIONS)
def test_regressions(name, kind):
    rng = np.random.default_rng([2346, 7])
    Z = rng.normal(size=(60, 2))
    x = 5.0 * np.exp(0.4 * Z[:, 0]) * rng.weibull(0.7, 60) + 1e-3
    if name.endswith("Cure"):
        x[rng.uniform(size=60) < 0.4] = 99.0
    c = (x > 8.0).astype(int)
    more, extra = {"Z": Z}, {"Z": [[0.3, -0.2]]}
    if name.endswith("AH"):
        # (a row whose hazard is above 0 at the fit; the next test has others)
        extra = {"Z": [[-0.3, 0.2]]}
    if name.endswith("Frailty"):
        more["groups"], extra["groups"] = np.arange(60) // 5, [3]
    _same(getattr(sp, name).fit, np.minimum(x, 8.0), c, kind, more, extra)


@pytest.mark.parametrize("kind", KINDS)
def test_additive_hazards_ask_every_row_for_a_hazard(kind):
    """The row says nothing of the life, but its hazard at 0 is that of its
    covariates alone under a LogNormal baseline, and may not be below 0."""
    rng = np.random.default_rng([2346, 7])
    Z = rng.normal(size=(60, 2))
    x = 5.0 * np.exp(0.4 * Z[:, 0]) * rng.weibull(0.7, 60) + 1e-3
    c = (x > 8.0).astype(int)
    x, z = np.minimum(x, 8.0), np.array([1.0, -1.0])
    without, _ = _fit(sp.LogNormalAH.fit, x=x, c=c, Z=Z)
    assert without.params[2:] @ z < -1e-2
    rows = _with_row(x, c, kind)
    model, _ = _fit(sp.LogNormalAH.fit, **rows, Z=np.r_[Z, [z]])
    assert model.params[2:] @ z > -1e-9
    assert model.held_at == 0.0
    assert model.neg_ll() > without.neg_ll() + 0.1
    # An infinite hazard is not below 0 whatever the covariates add
    without, _ = _fit(sp.WeibullAH.fit, x=x, c=c, Z=Z)
    model, _ = _fit(sp.WeibullAH.fit, **rows, Z=np.r_[Z, [z]])
    assert without.params[1] < 1 and without.params[2:] @ z < 0
    np.testing.assert_allclose(model.params, without.params, rtol=1e-4)
    assert model.maximum == without.maximum


@pytest.mark.parametrize("name", ["Exponential", "Gamma", "Weibull"])
def test_the_limits_slopes_at_the_start(name):
    """Of a baseline whose hazard at 0 is neither 0 nor infinite too."""
    from surpyval.univariate.regression.additive_hazards import _boundary

    fitter = getattr(sp, f"{name}AH")
    Z = np.array([[0.1], [0.4], [0.2]])
    data = sp.SurpyvalData([1.0, 2.0, 0.0], c=[0, 0, 1], group_and_sort=False)
    data.add_covariates(Z)
    limits = _boundary._Limits(fitter, data)
    at = np.r_[[1.3, 1.4][: limits.k], 0.2]
    slope = limits.slope(at)
    for j in range(at.size):
        step = 1e-6 * np.eye(at.size)[j]
        by_steps = (limits.value(at + step) - limits.value(at - step)) / 2e-6
        np.testing.assert_allclose(slope[:, j], by_steps, atol=1e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_accelerated_life(kind):
    x, _, _ = _lives(8)
    Z = np.repeat([1.0, 2.0, 3.0], 20)
    fit = AcceleratedLife(sp.Weibull, InversePower).fit
    c = np.zeros(60, dtype=int)
    _same(fit, x / Z, c, kind, {"Z": Z}, {"Z": [2.0]})


def test_what_is_counted_still_has_the_row():
    x, c, rng = _lives(9)
    without = sp.Weibull.fit(x, c=c)
    model = sp.Weibull.fit(np.r_[x, 0.0], c=np.r_[c, 1])
    # (equal ages share a row, with their count)
    assert model.surv_data.x.size == without.surv_data.x.size + 1
    assert model.surv_data.n.sum() == 61
    assert model.surv_data.x_r.size == without.surv_data.x_r.size + 1
    assert model.data["n"].sum() == 61
    back = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(back.data["x"], model.data["x"])
    Z = rng.normal(size=(61, 1))
    ph = sp.WeibullPH.fit(np.r_[x, 0.0], Z, c=np.r_[c, 1])
    assert ph.data.n.sum() == 61 and ph.data.n_r.sum() == c.sum() + 1
    ah = sp.WeibullAH.fit(np.r_[x, 0.0], Z, c=np.r_[c, 1])
    assert ah.data.n.sum() == 61


def test_which_rows_say_nothing():
    data = sp.SurpyvalData(
        x=[[0, 0], [0, np.inf], [0, 3], [2, 2], [4, np.inf], [-1, np.inf]],
        c=[1, 2, 2, 0, 2, 2],
        group_and_sort=False,
    )
    x = data.x if data.x.ndim == 1 else data.x[:, 0]
    from_0 = np.isin(x, (0, -1)) & (np.asarray(data.c) == 1)
    from_0 |= (data.x[:, 0] <= 0) & np.isinf(data.x[:, 1])
    np.testing.assert_array_equal(silent_rows(data, sp.Weibull), from_0)
    assert from_0.sum() == 3
    assert not silent_rows(data, sp.Normal).any()
    assert not silent_rows(data, sp.Weibull, offset=True).any()
    # A discrete law can have a chance of its first value
    counts = sp.SurpyvalData([0, 1, 3], c=[1, 0, 0])
    assert not silent_rows(counts, sp.Poisson).any()


def test_the_data_for_the_likelihood():
    """Windows, weights and covariates go with the rows that stay."""
    data = sp.SurpyvalData(
        [5.0, 0.0, 6.0, 7.0, 3.0],
        c=[1, 1, 0, 1, 0],
        n=[1, 4, 2, 1, 3],
        t=[[2, 9], [-np.inf, np.inf], [1, np.inf], [2, 9], [2, 9]],
        w=[1.0, 2.0, 1.0, 1.0, 3.0],
        Z=np.arange(5.0)[:, None],
    )
    read = telling(data, sp.Weibull)
    assert read is not data and read.x_r.size == 0
    np.testing.assert_array_equal(read.x_il, [5, 7])
    np.testing.assert_array_equal(read.Z_i[:, 0], [0, 3])
    np.testing.assert_array_equal(read.n_i, data.n_i)
    np.testing.assert_array_equal(read.n_t_unique, data.n_t_unique)
    np.testing.assert_array_equal(data.x_r, [0])
    params = (4.0, 0.8, 0.0, 0.0, 1.0)
    assert sp.Weibull._neg_ll_func(read, *params) == pytest.approx(
        sp.Weibull._neg_ll_func(data, *params), rel=1e-14
    )
    only = sp.SurpyvalData([0.0, 0.0], c=[1, 1])
    assert telling(only, sp.Weibull) is only


def _with_a_mass_at_0():
    return sp.CustomDistribution(
        "Jump",
        lambda x, a, b: a + b * x,
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )


def test_a_law_of_ones_own_can_have_a_mass_at_its_start():
    """Of which a unit running at 0 tells: 20 of 120 failed there."""
    law = _with_a_mass_at_0()
    x = np.random.default_rng(1).exponential(2, 40) + 0.01
    x = np.r_[x, np.full(20, 0.01), np.zeros(60)]
    c = np.r_[np.zeros(40, int), -np.ones(20, int), np.ones(60, int)]
    data = sp.SurpyvalData(x, c=c)
    assert not silent_rows(data, law).any()
    model, _ = _fit(law.fit, x=x, c=c)
    # (seen by 0.01, of which the slope has a small part)
    assert model.params[0] == pytest.approx(-np.log(5 / 6), abs=0.01)
    assert model.neg_ll() == pytest.approx(-_own_value(model, x, c), rel=1e-9)


def _own_value(model, x, c):
    a, b = model.params
    H = a + b * x
    rows = [np.log(b) - H, -H, np.log(-np.expm1(-H))]
    return np.sum(np.where(c == 0, rows[0], np.where(c == 1, *rows[1:])))


@pytest.mark.parametrize("kind", ["PH", "AH"])
def test_a_regression_on_a_law_of_ones_own(kind):
    kinds = {"PH": "ProportionalHazardsFitter", "AH": "AdditiveHazardsFitter"}
    fitter = getattr(regression, kinds[kind]).create(_with_a_mass_at_0())
    data = sp.SurpyvalData([1.0, 2.0, 0.0], c=[0, 0, 1])
    assert not silent_rows(data, fitter).any()


def test_every_law_that_is_taken_to_start_with_nothing_does():
    """The hypothesis of the theorem in ``utils.silent_rows``."""
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )
    from surpyval.utils.aliases import is_own
    from surpyval.utils.silent_rows import _start_of

    rng = np.random.default_rng([2346, 11])
    seen = []
    for name in dir(sp):
        law = getattr(sp, name)
        if (
            not isinstance(law, ParametricFitter)
            or getattr(law, "discrete", False)
            or not is_own(law)
            or not np.isfinite(_start_of(law))
        ):
            continue
        for _ in range(20):
            params = [
                rng.uniform(
                    *(
                        (
                            lo + 0.05,
                            min(lo + 3.0, np.inf if hi is None else hi),
                        )
                        if lo is not None
                        else (-1.5, 1.5)
                    )
                )
                for lo, hi in law.bounds
            ]
            if name == "Hypoexponential":
                params = list(rng.uniform(0.1, 3, 2))
            with np.errstate(all="ignore"):
                assert law.ff(_start_of(law), *params) == 0, (name, params)
        seen.append(name)
    assert {*FROM_0} <= set(seen)


def test_a_row_that_rules_a_path_out():
    """It says nothing of the life, but its hazard at 0 may not be below 0,
    which the path to no highest point would need: that there is such a path
    was said of these data."""
    rng = np.random.default_rng(5)
    x = np.r_[np.sort(rng.weibull(1.7, 20) * 5 + 0.2), 0.0]
    Z = np.r_[rng.uniform(0.5, 1.5, 19), 0.0, -1.0][:, None]
    c = np.r_[np.zeros(20, int), 1]
    for name in ("LogNormalAH", "WeibullAH", "GammaAH"):
        model, said = _fit(getattr(sp, name).fit, x=x, Z=Z, c=c)
        assert model.maximum != "local maximum"
        assert not any("no highest point" in w for w in said)
        assert model.params[-1] <= 1e-9
        without, _ = _fit(getattr(sp, name).fit, x=x[:-1], Z=Z[:-1], c=c[:-1])
        assert without.maximum == "local maximum"


class _Shifted(Weibull_):
    """A user's law, named like ours, with a mass at 0."""

    def Hf(self, x, alpha, beta):
        return 0.2 + super().Hf(x, alpha, beta)


def test_whose_law_it_is():
    """A subclass, one that has the name of ours, a law read back from saved
    data, and a law made of a user's."""
    from surpyval.univariate.parametric.parametric_fitter import (
        _held_at_start,
    )

    data = sp.SurpyvalData([0, 2, 5], c=[1, 0, 1])
    _Shifted.__module__, was = "mine", _Shifted.__module__
    try:
        named = type("Weibull_", (_Shifted,), {"__module__": "mine"})
        for law in (_Shifted("Weibull"), named("Weibull")):
            assert not silent_rows(data, law).any()
            made_of = regression.ProportionalHazardsFitter.create(law)
            assert not silent_rows(data, made_of).any()
    finally:
        _Shifted.__module__ = was
    model, _ = _fit(sp.Weibull.fit, x=[1.0, 2, 3, 5], c=[0, 0, 0, 1])
    back = sp.from_dict(model.to_dict())
    assert silent_rows(data, back.dist).tolist() == [True, False, False]
    assert not _held_at_start("Hf", _with_a_mass_at_0(), (1.0, 1.0))


def test_a_regression_of_ones_own():
    """Of which it is not known what it is at 0, with a baseline of ours."""
    data = sp.SurpyvalData([0, 2, 5], c=[1, 0, 1])
    ours = type(sp.WeibullPH)
    assert silent_rows(data, sp.WeibullPH).any()
    mine = copy.copy(sp.WeibullPH)
    mine.__class__ = type("Mine", (ours,), {"__module__": "mine"})
    assert not silent_rows(data, mine).any()


def _own_multiplier(Z, *params):
    return 1 + anp.exp(anp.dot(Z, anp.array(params)))


@pytest.mark.parametrize("phi", [_own_multiplier, sp.WeibullPH.phi])
def test_a_multiplier_of_ones_own(phi):
    """A PH model that the user puts together, with a function of the
    covariates of their own or of ours: at 0 its cumulative hazard is 0."""
    x, c, rng = _lives(12)
    Z = rng.normal(size=(60, 1))
    fitter = regression.ProportionalHazardsFitter(
        "Mine",
        sp.Weibull,
        phi,
        "a multiplier",
        lambda Z: ((None, None),),
        phi_param_map=lambda Z: {"b": 0},
        phi_init=lambda Z: np.zeros(1),
    )
    without, said = _fit(fitter.fit, x=x, Z=Z, c=c)
    model, also = _fit(
        fitter.fit, x=np.r_[x, 0.0], Z=np.r_[Z, [[0.3]]], c=np.r_[c, 1]
    )
    np.testing.assert_allclose(model.params, without.params, rtol=1e-4)
    assert model.neg_ll() == pytest.approx(without.neg_ll(), abs=1e-6)
    assert model.maximum == without.maximum and also == said


# ---------------------------------------------------------------------------
# What is counted (#2447)
# ---------------------------------------------------------------------------
#: Seen only as they failed by 6: between 2 and 6 (from 2 on), or by then
#: (from the start of their lives)
BY_6 = {
    "a range as wide as its window": ([2.0, 6.0], 2, 2.0),
    "found failed by its tr": ([6.0, 6.0], -1, 0.0),
    "a range from 0": ([0.0, 6.0], 2, 0.0),
}
FITS = {
    "Weibull": lambda **k: sp.Weibull.fit(**k),
    "LogNormal": lambda **k: sp.LogNormal.fit(**k),
    "MixtureModel": lambda **k: sp.MixtureModel.fit(
        dist=sp.Exponential, m=2, **k
    ),
    "RoystonParmar": lambda **k: sp.RoystonParmar.fit(df=2, **k),
    "WeibullPH": lambda **k: sp.WeibullPH.fit(
        Z=(np.arange(len(k["c"])) % 2)[:, None], **k
    ),
}


def _seen_by_6(kind):
    x, c, _ = _lives(24)
    rows = dict(x=np.column_stack([x, x]), c=c, n=np.ones(len(c), int))
    rows.update(tl=np.zeros(len(c)), tr=np.full(len(c), np.inf))
    ends, code, entry = BY_6[kind]
    more = dict(
        x=np.vstack([rows["x"], [ends]]),
        c=np.append(c, code),
        n=np.append(rows["n"], 9),
        tl=np.append(rows["tl"], entry),
        tr=np.append(rows["tr"], 6.0),
    )
    return rows, more


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("kind", BY_6)
@pytest.mark.parametrize("name", FITS)
def test_aic_c_and_bic_do_not_count_them(name, kind):
    rows, more = _seen_by_6(kind)
    if name == "RoystonParmar" and kind == "a range from 0":
        pytest.skip("it takes no age of 0")
    without, model = FITS[name](**rows), FITS[name](**more)
    for each in ("neg_ll", "aic", "aic_c", "bic"):
        assert getattr(model, each)() == pytest.approx(
            getattr(without, each)(), rel=1e-6
        ), each
    assert model._ic_sample_size() == np.sum(rows["c"] != 1)
    saved = sp.from_dict(model.to_dict())
    assert saved.aic_c() == pytest.approx(model.aic_c(), rel=1e-12)


def test_the_example_of_a_range_as_wide_as_its_window():
    rows = dict(x=[[3, 3], [5, 5], [8, 8], [9, 9], [4, 7]], c=[0, 0, 0, 1, 2])
    more = dict(
        x=rows["x"] + [[2, 6]],
        c=rows["c"] + [2],
        n=[1, 1, 1, 1, 1, 3],
        tl=[0] * 5 + [2],
        tr=[np.inf] * 5 + [6],
    )
    without, model = sp.Weibull.fit(**rows), sp.Weibull.fit(**more)
    assert model.aic_c() == pytest.approx(without.aic_c(), rel=1e-6)
    assert model.bic() == pytest.approx(without.bic(), rel=1e-6)
    # what the data hold is said as before
    assert "8 units" in str(model) and "4 interval censored" in str(model)


def test_a_range_narrower_than_its_window_is_counted():
    x, c, t = [[2, 5], [3, 6], [2, 6]], [2, 2, 2], [[2, 6]] * 3
    silent = says_nothing(x, c, t)
    assert silent.tolist() == [False, False, True]
    assert ic_sample_size(c, [1, 2, 4], t=t, silent=silent) == 3.0
    # with nothing else there, all are
    assert ic_sample_size([2], [4], t=[[2, 6]], silent=[True]) == 4.0
    # and with no failure, the units that say something
    assert ic_sample_size([1, 1], [3, 5], silent=[False, True]) == 3.0
    # (a law that starts lower than 0 is another matter)
    row = ([[0.0, 6.0]], [2], [[-np.inf, 6.0]])
    assert says_nothing(*row, sp.Weibull).all()
    assert not says_nothing(*row, sp.Normal).any()
    assert not says_nothing(*row).any() and says_nothing(*row, start=0.0).all()


RANKED = ("Blom", "Median", "Exact", "ECDF", "Filliben", "Hazen")


@pytest.mark.parametrize("heuristic", [*RANKED, "Nelson-Aalen", "Mean"])
def test_plotting_positions_do_not_count_them(heuristic):
    """(i - A) / (N + B) counts every unit in N."""
    x = [3, 5, 8, 9, 14, 11]
    c = [0, 0, 0, 0, 0, 1]
    options = dict(how="MPP", heuristic=heuristic)
    without = sp.Weibull.fit(x, c=c, **options)
    model = sp.Weibull.fit(
        x + [0], c=c + [1], n=[1] * 6 + [30], **options, unit="hours"
    )
    np.testing.assert_array_equal(model.params, without.params)
    drawn, known = (
        m.get_plot_data(heuristic=heuristic) for m in (model, without)
    )
    for name in ("x_", "F", "failed"):
        np.testing.assert_array_equal(drawn[name], known[name])
    assert "36 units" in str(model)
    # a unit running at 0 tells of a law of the whole line, and of an offset
    for law, more in ((sp.Normal, {}), (sp.Weibull, {"offset": True})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            moved, still = (
                law.fit(x=each, c=code, n=n, **options, **more).params
                for each, code, n in (
                    (x + [0], c + [1], [1] * 6 + [30]),
                    (x, c, None),
                )
            )
        assert (heuristic in RANKED) == (
            not np.allclose(moved, still, rtol=1e-6)
        )


def test_the_example_of_the_plotting_positions():
    x = [3, 5, 8, 9, 14]
    known = sp.Weibull.fit(x, how="MPP", heuristic="Blom").params
    assert known[1] == pytest.approx(1.831, abs=5e-4)
    for n in (5, 30):
        c = [0] * 5 + [1] * n
        model = sp.Weibull.fit(x + [0] * n, c=c, how="MPP", heuristic="Blom")
        np.testing.assert_array_equal(model.params, known)


def test_a_pivotal_bound_ranks_the_units_as_its_fit_does():
    x, c = [3, 5, 8, 9, 14, 11], [0, 0, 0, 0, 0, 1]
    options = dict(how="MPP", heuristic="Median")
    without = sp.Weibull.fit(x, c=c, **options)
    model = sp.Weibull.fit(x + [0], c=c + [1], n=[1] * 6 + [9], **options)
    asked = dict(method="pivotal", n_sim=500, random_state=1)
    np.testing.assert_array_equal(
        model.param_cb("beta", **asked), without.param_cb("beta", **asked)
    )

"""The bounds on the curves the semi-parametric regressions predict, and on
their quantiles, by the case bootstrap (``cb``, ``quantile_cb``).

The bootstrap is checked against one written here: the same draws of the
units, each refitted by the public ``fit``, its curve read by the public
``sf``, and the ``(n + 1) p``-th smallest value taken (Davison and Hinkley
1997, section 5.2.2).
"""

import pickle
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import (
    BuckleyJames,
    CoxFrailty,
    CoxMixedEffects,
    CoxPH,
    ProportionalOdds,
    RankAFT,
)
from surpyval._bootstrap import Resampling
from surpyval.univariate.competing_risks import (
    CompetingRisksProportionalHazards,
)
from surpyval.univariate.nonparametric import KaplanMeier

N_BOOT = 39
HOW = {"alpha_ci": 0.1, "n_boot": N_BOOT, "random_state": 3}
AT = np.array([1.0, 3.0, 6.0, 9.0])
Z0 = np.array([0.0, 0.5])


def _lives(n=60, seed=1602):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([np.arange(n) % 2, rng.normal(size=n)])
    x = 10 * rng.weibull(2, n) * np.exp(-(Z @ [0.4, 0.3]) / 2)
    end = rng.uniform(4, 16, n)
    # (in time order, as the fits keep them, so that a unit drawn here is
    # the one the model draws)
    seen = np.minimum(x, end)
    order = np.argsort(seen)
    return seen[order], Z[order], (x > end).astype(int)[order]


def _ends(draws):
    """The 90% percentile ends of each column, values missing left out."""
    out = []
    for column in np.asarray(draws, dtype=float).T:
        kept = column[~np.isnan(column)]
        if np.isinf(kept).any():
            # (``inf`` sorts last; an end that rests on one is open)
            kept = np.sort(kept)
            place = np.array([0.05, 0.95]) * (kept.size + 1)
            low = np.clip(np.floor(place).astype(int), 1, kept.size) - 1
            high = np.clip(np.ceil(place).astype(int), 1, kept.size) - 1
            ends = np.where(np.isinf(kept[high]), np.nan, 0.0)
            whole = np.isfinite(ends)
            share = place - np.floor(place)
            ends[whole] = (kept[low] + share * (kept[high] - kept[low]))[whole]
            out.append(ends)
        else:
            out.append(np.quantile(kept, [0.05, 0.95], method="weibull"))
    return np.array(out)


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def _draws(counts, units=None):
    """The resamples ``random_state=3`` draws."""
    plan = Resampling(counts, lambda r: r, units=units)
    rng = np.random.default_rng(3)
    return [plan.draw(rng) for _ in range(N_BOOT)]


@pytest.mark.parametrize("fitter", [ProportionalOdds, BuckleyJames, RankAFT])
def test_the_bootstrap_by_hand(fitter):
    x, Z, c = _lives()
    model = fitter.fit(x, Z, c=c)
    curves, lives = [], []
    for r in _draws(np.ones(x.size)):
        k = r.drawn
        fit = _quiet(lambda k=k: fitter.fit(x[k], Z[k], c=c[k]))
        # (no time asked for is past the last one of a resample: the curve
        # is the refit's own there)
        curves.append(fit.sf(AT, Z0))
        lives.append(fit.qf([0.1, 0.4], Z0))
    got = _quiet(lambda: model.cb(AT, Z0, **HOW))
    # (the refits of the two residual models stop at a looser tolerance
    # than their fits)
    rtol = 1e-7 if fitter is ProportionalOdds else 0.03
    np.testing.assert_allclose(got, _ends(curves), rtol=rtol, atol=1e-12)
    got = _quiet(lambda: model.quantile_cb([0.1, 0.4], Z0, **HOW))
    np.testing.assert_allclose(got, _ends(lives), rtol=max(rtol, 1e-7))


def _groups(n=30):
    rng = np.random.default_rng(1602)
    g = np.repeat(np.arange(n), 3)
    u = rng.gamma(2.0, 0.5, n)[g]
    Z = (np.arange(g.size) % 2)[:, None].astype(float)
    x = (
        10
        * (rng.exponential(size=g.size) / (u * np.exp(0.5 * Z[:, 0]))) ** 0.5
    )
    end = rng.uniform(4, 20, g.size)
    return np.minimum(x, end), Z, (x > end).astype(int), g


@pytest.mark.parametrize("fitter", [CoxFrailty, CoxMixedEffects])
def test_the_cluster_bootstrap_by_hand(fitter):
    x, Z, c, g = _groups()
    model = fitter.fit(x, Z=Z, c=c, groups=g)
    curves, lives = [], []
    for r in _draws(np.ones(x.size), units=g):
        rows = np.concatenate([np.flatnonzero(g == k) for k in r.drawn])
        # (a group drawn twice is two)
        own = np.repeat(np.arange(len(r.drawn)), 3)
        fit = _quiet(
            lambda rows=rows, own=own: fitter.fit(
                x[rows], Z=Z[rows], c=c[rows], groups=own
            )
        )
        curves.append(fit.sf(AT, np.ones((4, 1))))
        lives.append(np.nan_to_num(fit.qf([0.1, 0.4], [1.0]), nan=np.inf))
    got = _quiet(lambda: model.cb(AT, [1.0], **HOW))
    np.testing.assert_allclose(got, _ends(curves), rtol=1e-5)
    got = _quiet(lambda: model.quantile_cb([0.1, 0.4], [1.0], **HOW))
    np.testing.assert_allclose(got, _ends(lives), rtol=1e-7)


def _causes(n=80):
    rng = np.random.default_rng(1602)
    Z = (np.arange(n) % 2)[:, None].astype(float)
    a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
    b, end = rng.exponential(20, n), rng.uniform(2, 25, n)
    x = np.minimum(np.minimum(a, b), end)
    e = np.where(x == end, None, np.where(a < b, "a", "b"))
    order = np.argsort(x)
    return x[order], Z[order], e[order]


def test_an_incidence_by_hand():
    x, Z, e = _causes()
    model = CompetingRisksProportionalHazards.fit(x, Z, e)
    at = np.array([1.0, 3.0, 6.0])
    cif, sf = [], []
    for r in _draws(np.ones(x.size)):
        k = r.drawn
        fit = CompetingRisksProportionalHazards.fit(x[k], Z[k], e[k])
        cif.append(fit.cif(at, [1.0], "a"))
        sf.append(fit.sf(at, [1.0]))
    got = _quiet(lambda: model.cb(at, [1.0], "a", **HOW))
    np.testing.assert_allclose(got, _ends(cif), rtol=1e-6)
    got = _quiet(lambda: model.cb(at, [1.0], on="sf", **HOW))
    np.testing.assert_allclose(got, _ends(sf), rtol=1e-6)


def test_a_cause_s_own_bounds():
    # those of its Cox model, the other cause's failures censored
    x, Z, e = _causes()
    model = CompetingRisksProportionalHazards.fit(x, Z, e)
    alone = CoxPH.fit(x, Z, c=(e != "a").astype(int))
    for method in ("wald", "lr"):
        np.testing.assert_allclose(
            model.param_cb("a: coef_0", method=method),
            alone.param_cb("coef_0", method=method),
            rtol=1e-6,
        )
    np.testing.assert_allclose(
        model.cb([2, 5], [1.0], "a", on="sf", method="wald"),
        alone.cb([2, 5], [1.0]),
        rtol=1e-6,
    )
    fine = CompetingRisksProportionalHazards.fit(x, Z, e, model="Fine-Gray")
    own = sp.FineGray.fit(x, Z, e, event="a")
    np.testing.assert_allclose(
        fine.cb([2, 5], [1.0], "a", method="wald"),
        own.cb([2, 5], [1.0], method="wald"),
    )
    np.testing.assert_allclose(
        fine.param_cb("a: coef_0"), own.param_cb("coef_0"), rtol=1e-6
    )


MODELS = {
    "ProportionalOdds": lambda: ProportionalOdds.fit(*_lives()),
    "BuckleyJames": lambda: BuckleyJames.fit(*_lives()),
    "CoxFrailty": lambda: CoxFrailty.fit(*_groups()[:3], groups=_groups()[3]),
}


@pytest.mark.parametrize("name", MODELS)
def test_the_curves_agree(name):
    model = MODELS[name]()
    z = np.zeros(model.beta.size)
    sf = _quiet(lambda: model.cb(AT, z, **HOW))
    ff = _quiet(lambda: model.cb(AT, z, on="F", **HOW))
    H = _quiet(lambda: model.cb(AT, z, on="Hf", **HOW))
    np.testing.assert_allclose(ff, 1 - sf[:, ::-1], atol=1e-14)
    np.testing.assert_allclose(H, -np.log(sf[:, ::-1]), atol=1e-14)
    one = _quiet(
        lambda: model.cb(AT, z, bound="upper", **{**HOW, "alpha_ci": 0.05})
    )
    np.testing.assert_allclose(one, sf[:, 1])
    low = _quiet(
        lambda: model.cb(
            AT, z, on="ff", bound="lower", **{**HOW, "alpha_ci": 0.05}
        )
    )
    np.testing.assert_allclose(low, ff[:, 0])
    # one row a time
    rows = np.tile(z, (4, 1))
    np.testing.assert_array_equal(
        _quiet(lambda: model.cb(AT, rows, **HOW)), sf
    )
    assert _quiet(lambda: model.cb(3.0, z, **HOW)).shape == (2,)
    bca = _quiet(lambda: model.cb(AT, z, method="bca", **HOW))
    assert np.all(bca[:, 0] <= bca[:, 1])
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(_quiet(lambda: again.cb(AT, z, **HOW)), sf)


@pytest.mark.parametrize("fitter", [BuckleyJames, RankAFT])
def test_the_residuals_curve_with_no_effect(fitter):
    # With the covariate's coefficient at 0 a refit's curve is the
    # Kaplan-Meier's, and is missing from a last life that is censored on
    from surpyval.univariate.regression._residual_aft import ResidualCurve

    x, Z, c = _lives()
    curve = ResidualCurve(
        np.zeros(2), np.log(x), (c == 0).astype(int), Z, np.ones(x.size)
    )
    t = np.r_[np.sort(x)[:-1], AT]
    np.testing.assert_allclose(
        curve._curve_known(t, np.zeros((t.size, 2))),
        KaplanMeier.fit(x, c=c).sf(t),
        atol=1e-12,
    )
    last = np.array([x.max(), x.max() + 1])
    assert c[np.argmax(x)] == 1
    assert np.all(np.isnan(curve._curve_known(last, np.zeros((2, 2)))))


def test_past_the_data_there_is_no_bound():
    x, Z, c = _lives()
    model = ProportionalOdds.fit(x, Z, c=c)
    with pytest.warns(UserWarning, match="no unit of the data is at risk"):
        out = model.cb([3.0, 40.0], Z0, **HOW)
    assert np.all(np.isfinite(out[0])) and np.all(np.isnan(out[1]))
    # a fraction no refit's curve reaches: the interval is open
    out = _quiet(lambda: model.quantile_cb([0.4, 0.999], Z0, **HOW))
    assert np.all(np.isfinite(out[0])) and np.isnan(out[1, 1])


def test_a_level_few_units_have():
    # a coefficient a resample cannot estimate, its column 0 throughout:
    # the refit is left out where the covariate is used, and counted
    x, _, c = _lives()
    Z = np.zeros((x.size, 2))
    Z[:, 0] = np.arange(x.size) % 2
    Z[[2, 5, 11], 1] = 1
    model = ProportionalOdds.fit(x, Z, c=c)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = model.cb(3.0, [0.0, 1.0], **HOW)
    assert np.all(np.isfinite(out))
    assert any("could not estimate" in str(w.message) for w in said)


def test_a_stratum_s_curve():
    x, Z, c, g = _groups()
    strata = np.where(g % 2, "a", "b")
    model = CoxMixedEffects.fit(x, Z, c=c, groups=g, strata=strata)
    out = _quiet(lambda: model.cb(5.0, [1.0], stratum="a", **HOW))
    assert out[0] < model.sf(5.0, [1.0], stratum="a") < out[1]
    typical = _quiet(
        lambda: model.cb(5.0, [1.0], stratum="a", marginal=False, **HOW)
    )
    assert (
        typical[0]
        <= model.sf(5.0, [1.0], stratum="a", marginal=False)
        <= typical[1]
    )
    with pytest.raises(ValueError, match="pass stratum="):
        model.cb(5.0, [1.0])


def test_kendall_s_tau_of_a_cox_frailty():
    x, Z, c, g = _groups()
    model = CoxFrailty.fit(x, Z, c=c, groups=g)
    for method in ("wald", "lr"):
        theta = model.param_cb("theta", method=method)
        np.testing.assert_allclose(
            model.kendall_tau_cb(method=method), theta / (theta + 2)
        )
    low, high = _quiet(lambda: model.kendall_tau_cb(method="bca", **HOW))
    assert 0 <= low < model.kendall_tau < high < 1


@pytest.mark.parametrize("name", MODELS)
def test_what_is_refused(name):
    model = MODELS[name]()
    z = np.zeros(model.beta.size)
    for method in ("wald", "lr"):
        with pytest.raises(ValueError, match="Use method='bootstrap'"):
            model.cb(3.0, z, method=method)
        with pytest.raises(ValueError, match="Use method='bootstrap'"):
            model.quantile_cb(0.5, z, method=method)
    with pytest.raises(ValueError, match="jackknife, which is inconsistent"):
        model.quantile_cb(0.5, z, method="bca")
    with pytest.raises(ValueError, match="'on' must be one of"):
        model.cb(3.0, z, on="hf")
    back = type(model).from_dict(model.to_dict())
    if name == "BuckleyJames":
        # (its dict keeps the data)
        np.testing.assert_allclose(
            back.cb(3.0, z, **HOW), model.cb(3.0, z, **HOW)
        )
        return
    with pytest.raises(ValueError, match="Refit the model to its data"):
        back.cb(3.0, z)


def test_what_a_causes_model_refuses():
    x, Z, e = _causes()
    model = CompetingRisksProportionalHazards.fit(x, Z, e)
    with pytest.raises(ValueError, match="pass `event`"):
        model.cb(3.0, [1.0])
    with pytest.raises(ValueError, match="covariance of the causes' base"):
        model.cb(3.0, [1.0], "a", method="wald")
    with pytest.raises(ValueError, match="expected one of"):
        model.param_cb("coef_0")
    back = CompetingRisksProportionalHazards.from_dict(model.to_dict())
    np.testing.assert_allclose(
        back.param_cb("a: coef_0"), model.param_cb("a: coef_0")
    )
    for call in (
        lambda: back.cb(3.0, [1.0], "a"),
        lambda: back.cb(3.0, [1.0], "a", on="sf"),
    ):
        with pytest.raises(ValueError, match="[Rr]efit the model to its data"):
            call()
    penalised = CompetingRisksProportionalHazards.fit(x, Z, e, penalizer=0.1)
    with pytest.raises(ValueError, match="penalised"):
        penalised.param_cb("a: coef_0")
    weighted = CompetingRisksProportionalHazards.fit(
        x, Z, e, w=np.linspace(0.5, 2, x.size)
    )
    with pytest.raises(ValueError, match="models\\[event\\].cb"):
        weighted.cb(3.0, [1.0], "a")

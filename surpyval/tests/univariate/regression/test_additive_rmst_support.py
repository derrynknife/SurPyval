"""The restricted mean of an additive hazards model where the model is not
a distribution on ``[0, tau]`` (#1972, #1971), and the proportional
hazards model its warnings name (#1992).

At a covariate row where ``h_0(t) + beta'(Z - center)`` is negative on
part of ``[0, tau]``, ``sf`` is ``nan`` with a warning, but ``rmst``,
``rmst_cb`` and ``rmst_diff`` integrated ``exp(-H)`` all the same and
returned numbers with no warning, one of them an RMST above ``tau``. They
are now ``nan``, with one warning that counts the pairs of ``tau`` and
row. A bootstrap refit with no restricted mean at a pair is left out of
its interval and counted (as ``mean_cb``'s, #1939), and a likelihood-ratio
search that stops on scipy's "function value is NaN" gives a ``nan``
bound said in a warning.

References are worked out here from scipy's baselines.
"""

import functools
import re
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

import surpyval as sp
from surpyval._bootstrap import percentile_interval
from surpyval._likelihood_ratio import engine
from surpyval.tests._helpers import (
    lift_weibull_ah_lr_gap,
    quietly,
    search_from_the_estimate,
)
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.tests.univariate.regression import (
    test_additive_hazards_boundary as boundary,
)
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.univariate.regression import _bootstrap, _prediction

UNDEFINED = "is negative on part of [0, tau]"
#: The Wald bound's own warning, at a row with a restricted mean whose
#: failure rate's interval goes below 0 (#1987).
REACH = "the bound can reach parameters at which the failure rate"
DATA = CASE_BY_NAME["NormalAH"].data()
KINDS = {
    "GumbelAH": stats.gumbel_l,
    "LogisticAH": stats.logistic,
    "NormalAH": stats.norm,
}


@functools.lru_cache(maxsize=None)
def _fit(name, center=False):
    fitter = (
        getattr(sp, name) if name.endswith("AH") else sp.AH(getattr(sp, name))
    )
    return quietly(fitter.fit, **DATA, center=center)


def _said(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return out, [str(w.message) for w in caught]


def _row_with(model, b):
    """A covariate row at which ``beta'(Z - center)`` is ``b`` (to the
    last bit or two)."""
    beta = np.asarray(model.params)[model.k_dist :]
    center = np.zeros(2) if model.center is None else np.array(model.center)
    return center + np.array([0.0, b / beta[1]])


def _h0(model, t):
    params = np.asarray(model.params)[: model.k_dist]
    with np.errstate(all="ignore"):
        return np.asarray(
            model.model.hf_dist(np.atleast_1d(np.asarray(t, float)), *params),
            dtype=float,
        )


# -- the calls of the issue --------------------------------------------------


def test_the_issues_three_calls_are_nan_and_say_so():
    centred, plain = _fit("NormalAH", True), _fit("NormalAH")
    sf = quietly(centred.sf, [0.0, 0.5, 1.0], [0.0, 1.0])
    assert np.all(np.isnan(sf))
    bound, said = _said(lambda: centred.rmst_cb(5.0, [0.0, 1.0]))
    assert np.all(np.isnan(bound)) and bound.shape == (2,)
    assert said == [
        "rmst_cb(method='wald'): at 1 of the 1 pairs of tau and covariate "
        "row the additive hazard h_0(t) + beta'(Z - center) is negative on "
        "part of [0, tau], where the model is not a distribution (sf is nan "
        "there), so the restricted mean is not defined at such a pair, and "
        "it and its bounds are nan. Use rows where the model is a "
        "distribution, or a proportional hazards model (NormalPH), which "
        "has no such limit."
    ]
    # rmst was 5.0007 to tau = 5, and rmst_cb [5.0007, 5.0007]
    res, said = _said(lambda: plain.rmst(5.0, [0.0, -0.5]))
    assert all(np.isnan(res[k]) for k in ("rmst", "se", "lower", "upper"))
    assert res["tau"] == 5.0
    assert len(said) == 1 and said[0].startswith("rmst: at 1 of the 1 pairs")
    assert "beta'Z is negative" in said[0]
    bound, said = _said(lambda: plain.rmst_cb(5.0, [0.0, -0.5]))
    assert np.all(np.isnan(bound)) and len(said) == 1


PROTECTIVE = [
    ("NormalAH", True, [0.0, 1.0]),
    ("NormalAH", False, [0.0, -0.5]),
    ("GumbelAH", True, [0.0, 1.0]),
    ("GumbelAH", False, [0.0, -0.5]),
    ("WeibullAH", False, [0.0, -0.5]),
    ("LogNormalAH", True, [0.0, 1.0]),
    ("ExponentialAH", False, [0.0, -2.0]),
]


@pytest.mark.parametrize(
    "name, center, row, method",
    [
        (*case, method)
        for case in PROTECTIVE
        for method in ("wald", "lr", "bootstrap", "bca")
        # (the likelihood-ratio bounds of the others are a documented gap)
        if method != "lr" or case[0] == "ExponentialAH"
    ],
)
def test_every_method_is_nan_at_a_row_outside_the_support(
    name, center, row, method
):
    model = _fit(name, center)
    k = {"n_boot": 4, "random_state": 1} if method[0] == "b" else {}
    for bound, shape in (("two-sided", (2,)), ("lower", ())):
        got, said = _said(
            lambda: model.rmst_cb(5.0, row, method=method, bound=bound, **k)
        )
        assert np.all(np.isnan(got)) and np.shape(got) == shape
        # The one warning: nothing is searched, and no refit is drawn
        assert len(said) == 1, said
        assert said[0].startswith(f"rmst_cb(method='{method}'): at 1 of the 1")
        assert UNDEFINED in said[0]


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap", "bca"])
def test_a_pair_inside_keeps_its_bound_beside_one_outside(method):
    # (a Gumbel baseline refuses the likelihood ratio)
    name, out = ("GumbelAH", -0.5) if method != "lr" else ("ExponentialAH", -2)
    model = _fit(name)
    k = {"n_boot": 6, "random_state": 1} if method[0] == "b" else {}
    rows = np.array([[0.0, out], [1.0, 0.7], [np.nan, 1.0]])
    got, said = _said(lambda: model.rmst_cb(5.0, rows, method=method, **k))
    alone, _ = _said(lambda: model.rmst_cb(5.0, rows[1], method=method, **k))
    np.testing.assert_allclose(got[1], alone, rtol=1e-9)
    assert np.all(np.isfinite(got[1]))
    assert np.all(np.isnan(got[[0, 2]]))
    # (a row with a missing covariate is nan, and not counted)
    assert (
        sum(UNDEFINED in s and "at 1 of the 3 pairs" in s for s in said) == 1
    )


def test_n_boot_is_checked_where_no_refit_is_drawn():
    with pytest.raises(ValueError, match="n_boot"):
        quietly(
            _fit("NormalAH").rmst_cb,
            5.0,
            [0.0, -0.5],
            method="bootstrap",
            n_boot=0,
        )


def test_rmst_diff_with_one_row_outside():
    model = _fit("NormalAH", True)
    inside = quietly(model.rmst, 5.0, [1.0, 1.5])["rmst"]
    res, said = _said(lambda: model.rmst_diff(5.0, [0.0, 1.0], [1.0, 1.5]))
    for key in ("difference", "se", "lower", "upper", "p_value", "ratio"):
        assert np.isnan(res[key]), key
    assert np.isnan(res["rmst_a"]) and res["rmst_b"] == inside
    assert len(said) == 1
    assert said[0].startswith("rmst_diff: at 1 of the 2 pairs")
    # The undefined row second
    res, said = _said(lambda: model.rmst_diff(5.0, [1.0, 1.5], [0.0, 1.0]))
    for key in ("difference", "se", "lower", "upper", "p_value", "ratio"):
        assert np.isnan(res[key]), key
    assert np.isnan(res["rmst_b"]) and res["rmst_a"] == inside
    assert len(said) == 1
    # Both rows have one. Here the hazard is negative before 0 alone, but
    # for 0.6% of the parameters' draws, which is no part of the mean ...
    res, said = _said(lambda: model.rmst_diff(5.0, [1.0, 1.5], [1.0, 1.2]))
    assert np.isfinite(res["se"]) and said == []
    # ... and here it is negative at 0 for 26% and 19% of them
    res, said = _said(lambda: model.rmst_diff(5.0, [0.0, 1.8], [0.0, 2.2]))
    assert np.isfinite(res["se"]) and len(said) == 1
    assert said[0].startswith("rmst_diff: at 2 of the 2 covariate rows")


# -- where the hazard is negative --------------------------------------------


@pytest.mark.parametrize("name", ["NormalAH", "GumbelAH"])
def test_a_hazard_of_0_at_0_keeps_its_number(name):
    # beta'Z = -h_0(0), to its rounding on either side of 0; below 0 by
    # more than that, there is no restricted mean.
    model = _fit(name)
    h = float(_h0(model, 0.0)[0])
    row = _row_with(model, -h)
    for scale in (1 - 2**-52, 1.0, 1 + 2**-52):
        res, said = _said(lambda: model.rmst_cb([0.0, 5.0], row * scale))
        assert np.all(np.isfinite(res))
        assert len(said) == 1 and REACH in said[0]
    res, said = _said(lambda: model.rmst_cb([0.0, 5.0], row * (1 + 1e-12)))
    assert np.all(np.isnan(res)) and len(said) == 1
    assert UNDEFINED in said[0]


@pytest.mark.parametrize("name", ["WeibullAH", "LogNormalAH", "Rayleigh"])
def test_the_covariate_means_of_a_centred_fit_are_inside(name):
    # Z.mean(axis=0) differs from the fit's centre in the last bit, so
    # beta'(Z - center) is about -1e-17 there on some of the fits: the
    # restricted mean, the mean and their bounds are those at the centre.
    below = covered = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        Z = np.column_stack([rng.integers(0, 2, 40), rng.normal(60, 10, 40)])
        x = 10 * rng.weibull(2, 40)
        fitter = getattr(sp, name) if name[-2:] == "AH" else sp.AH(sp.Rayleigh)
        model = quietly(fitter.fit, x=x, Z=Z, center=True)
        row, at = Z.mean(axis=0), np.asarray(model.center)
        below += (row - at) @ model.params[model.k_dist :] < 0
        for ask in (
            lambda z: model.rmst(15.0, z)["rmst"],
            lambda z: model.rmst_cb([5.0, 15.0], z),
            lambda z: model.rmst_diff(15.0, z, z)["rmst_b"],
            model.mean,
        ):
            got, said = _said(lambda: ask(row))
            assert not [s for s in said if "negative" in s], (seed, said)
            np.testing.assert_allclose(got, quietly(ask, at), rtol=1e-9)
        got = quietly(model.mean_cb, row)
        want = quietly(model.mean_cb, at)
        # (nan at both where the fit has no covariance)
        np.testing.assert_allclose(got, want, rtol=1e-6)
        covered += bool(np.all(np.isfinite(got)))
        # Off the centre by a part in 1e9, on the side where it is
        # negative, the hazard is negative
        z = _row_with(
            model,
            -1e-9 * float(np.abs(at) @ np.abs(model.params[model.k_dist :])),
        )
        assert np.isnan(quietly(model.rmst, 15.0, z)["rmst"])
        assert np.isnan(quietly(model.mean, z))
    assert below > 0 and covered > 0


def test_a_whole_line_mean_at_the_covariate_means():
    # On the whole line any beta'Z < 0 leaves mean() undefined
    below = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        Z = np.column_stack([rng.integers(0, 2, 40), rng.normal(60, 10, 40)])
        x = 10 * rng.weibull(2, 40)
        model = quietly(sp.NormalAH.fit, x=x, Z=Z, center=True)
        row = Z.mean(axis=0)
        below += (row - model.center) @ model.params[2:] < 0
        got, said = _said(lambda: model.mean(row))
        assert said == []
        np.testing.assert_allclose(got, model.mean(model.center), rtol=1e-9)
        assert np.all(np.isfinite(quietly(model.mean_cb, row)))
    assert below > 0


def test_a_baseline_that_starts_at_0_with_no_effect_keeps_its_number():
    # beta'Z = 0: the Weibull hazard (shape 2.6) is exactly 0 at 0
    model = _fit("WeibullAH")
    assert _h0(model, 0.0)[0] == 0.0
    res, said = _said(lambda: model.rmst(5.0, [0.0, 0.0]))
    assert 0 < res["rmst"] < 5.0 and said == []


def test_a_shorter_horizon_is_named_only_where_it_serves():
    # A Weibull baseline whose hazard falls (shape 0.76): where beta'Z is
    # -h_0(10) the hazard is negative from 10 on, and the restricted mean
    # is defined up to there.
    rng = np.random.default_rng(2)
    x = 10 * rng.weibull(0.6, 60)
    Z = np.column_stack([np.arange(60) % 2, rng.uniform(0, 2, 60)])
    model = quietly(sp.WeibullAH.fit, x=x, Z=Z)
    alpha, shape = model.params[:2]
    assert shape < 1
    b = -float(_h0(model, 10.0)[0])
    row = _row_with(model, b)
    got, said = _said(lambda: model.rmst_cb([9.99, 10.01, 15.0], row))
    assert np.all(np.isfinite(got[0])) and np.all(np.isnan(got[1:]))
    assert len(said) == 1 and "at 2 of the 3 pairs" in said[0]
    assert (
        "Use a shorter tau (at 2 of them, where the hazard turns negative "
        "only after 0), rows where" in said[0]
    )
    want = quad(
        lambda t: np.exp(-((t / alpha) ** shape) - b * t),
        0,
        9.99,
        epsabs=0,
        epsrel=1e-12,
    )[0]
    np.testing.assert_allclose(
        quietly(model.rmst, 9.99, row)["rmst"], want, rtol=1e-9
    )
    # Negative from 0 on: no horizon serves
    _, said = _said(lambda: _fit("WeibullAH").rmst(5.0, [0.0, -0.5]))
    assert "shorter tau" not in said[0]


ENDS: dict[str, list[tuple]] = {
    "Exponential": [(0.1,)],
    "Weibull": [(10.0, 0.5), (10.0, 1.0), (10.0, 1.5), (10.0, 4.0)],
    "Gamma": [(0.4, 0.2), (1.0, 0.2), (3.0, 0.5), (20.0, 2.0)],
    "Gompertz": [(-0.2, 0.1), (0.0, 0.1), (0.3, 0.01)],
    "Rayleigh": [(5.0,)],
    "LogNormal": [(2.0, 0.2), (2.0, 1.0), (1.0, 3.0)],
    "InverseGaussian": [(10.0, 55.0), (1.0, 0.1), (5.0, 5.0)],
    "BirnbaumSaunders": [(0.4, 10.0), (3.0, 1.0), (0.1, 5.0)],
    "LogLogistic": [(8.0, 0.5), (8.0, 1.0), (8.0, 1.5), (8.0, 6.0)],
    "Normal": [(10.0, 4.0), (-3.0, 1.0)],
    "Gumbel": [(10.0, 4.0), (-3.0, 1.0)],
    "Logistic": [(10.0, 4.0), (-3.0, 1.0)],
    "GumbelLEV": [(10.0, 4.0), (-3.0, 1.0)],
}


def test_the_baselines_read_at_the_ends_are_the_ones_tested():
    assert set(ENDS) == set(_prediction._LEAST_AT_ENDS)


@pytest.mark.parametrize(
    "dist, params", [(d, p) for d, ps in ENDS.items() for p in ps]
)
def test_the_least_hazard_is_at_an_end(dist, params):
    # Monotone, or one peak: so on every [0, tau]
    t = np.append(0.0, np.geomspace(1e-6, 60.0, 4000))
    with np.errstate(all="ignore"):
        h = np.asarray(getattr(sp, dist).hf(t, *params), dtype=float)
    assert not np.any(np.isnan(h))
    least_so_far = np.minimum.accumulate(h)
    ends = np.minimum(h[0], h)
    assert np.all(least_so_far >= ends * (1 - 1e-9))


@pytest.fixture(scope="module")
def bathtub():
    """An ExpoWeibull additive hazards model whose baseline hazard is a
    bathtub, high at 0 and at the horizon with its least value between,
    and that least value."""
    from scipy.optimize import minimize_scalar

    rng = np.random.default_rng(3)
    x = 10.0 * rng.weibull(2.0, 40)
    z = np.column_stack([np.arange(40) % 2, rng.uniform(0, 1, 40)])
    fitted = quietly(sp.AH(sp.ExpoWeibull).fit, x=x, Z=z)
    base = [10.0, 4.0, 0.15]

    def h0(t):
        return float(sp.ExpoWeibull.hf(np.array([t]), *base)[0])

    found = minimize_scalar(
        h0, bounds=(0.5, 9.0), method="bounded", options={"xatol": 1e-12}
    )
    assert h0(0.0) > 2 * found.fun and h0(9.0) > 2 * found.fun
    return fitted, base, float(found.fun)


def test_a_dip_inside_the_horizon_is_found(bathtub):
    # Both ends are positive; the hazard is negative by one part in 1e8 of
    # its least value, over a stretch of about 1e-4 of the horizon.
    fitted, base, least = bathtub
    row = [0.0, 1.0]
    just = fitted.with_params([*base, 0.0, -least * (1 - 1e-8)])
    past = fitted.with_params([*base, 0.0, -least * (1 + 1e-8)])
    for model, undefined in ((just, False), (past, True)):
        rows, tau = np.array([row]), np.array([9.0])
        got, later = model._rmst_undefined(tau, rows, model.params)
        assert got.tolist() == [undefined] and later.tolist() == [undefined]


def test_a_row_that_mean_cb_sends_to_rmst_cb_has_a_number_there():
    for name in ("NormalAH", "GumbelAH", "LogisticAH", "GumbelLEV"):
        for center in (False, True):
            model = _fit(name, center)
            h = float(_h0(model, 0.0)[0])
            for b, serves in ((-0.5 * h, True), (-3.0 * h, False)):
                row = _row_with(model, b)
                _, said = _said(lambda: model.mean_cb(row))
                said = [s for s in said if s.startswith("mean_cb")]
                assert len(said) == 1
                assert ("rmst_cb(tau, Z)" in said[0]) == serves, (name, b)
                got, said = _said(lambda: model.rmst_cb([1.0, 5.0], row))
                assert np.all(np.isfinite(got)) == serves, (name, b)
                assert len(said) == 1
                assert (REACH if serves else UNDEFINED) in said[0]


# -- the bootstrap's refits --------------------------------------------------


def _refit_rmst(name, params, b, tau):
    """A refit's restricted mean, by quadrature from scipy's baseline;
    ``nan`` where its hazard (which increases) is negative at 0."""
    d = KINDS[name](loc=params[0], scale=params[1])
    if np.exp(d.logpdf(0.0) - d.logsf(0.0)) + b < 0:
        return np.nan
    return quad(
        lambda t: np.exp(d.logsf(t) - b * t), 0, tau, epsabs=0, epsrel=1e-12
    )[0]


def test_a_refit_with_no_restricted_mean_is_left_out_and_counted():
    name, row, tau = "NormalAH", [0.0, 1.8], 5.0
    model = _fit(name, True)
    args = {"n_boot": 12, "random_state": 1}
    got, said = _said(
        lambda: model.rmst_cb(tau, row, method="bootstrap", **args)
    )
    fits = _bootstrap.refits(model, 12, 1)
    values = np.array(
        [
            _refit_rmst(
                name, f.params, f.params[2:] @ (np.array(row) - f.center), tau
            )
            for f in fits.draws.fits
        ]
    )
    kept = values[~np.isnan(values)]
    assert 0 < values.size - kept.size <= 6
    est = quietly(model.rmst, tau, row)["rmst"]
    np.testing.assert_allclose(
        got, percentile_interval(kept, 0.05, "two-sided", est), rtol=1e-9
    )
    said = [s for s in said if s.startswith("rmst_cb(method='bootstrap')")]
    assert len(said) == 1
    assert said[0].startswith(
        "rmst_cb(method='bootstrap'): {} of the 12 bootstrap refits have no "
        "restricted mean at 1 of the 1 pairs of tau and covariate row".format(
            values.size - kept.size
        )
    )
    # What it names gives a bound there
    assert said[0].endswith("Use method='wald', which needs no refits.")
    assert np.all(np.isfinite(quietly(model.rmst_cb, tau, row)))


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_past_half_the_restricted_means_bound_is_refused(method):
    # A refit of WeibullAH has none where its beta'Z < 0 (its hazard is
    # 0 at 0): here at more than half, with beta'Z > 0 at the estimate.
    model, row = _fit("WeibullAH"), np.array([1.0, -4.83])
    assert row @ model.params[2:] > 0
    fits = quietly(_bootstrap.refits, model, 12, 2)
    lacking = sum(f.params[2:] @ row < 0 for f in fits.draws.fits)
    assert lacking > 6
    got, said = _said(
        lambda: model.rmst_cb(
            5.0, row, method=method, n_boot=12, random_state=2
        )
    )
    assert np.all(np.isnan(got))
    refused = [s for s in said if "is refused" in s]
    assert len(refused) == 1, said
    assert "the restricted mean to tau = 5 at position 0" in refused[0]
    assert f"{lacking} of the 12 kept refits lack it" in refused[0]
    assert "Use method='wald', which needs no refits" in refused[0]
    assert not [s for s in said if "have no restricted mean" in s]
    assert np.all(np.isfinite(quietly(model.rmst_cb, 5.0, row)))


def test_the_bootstrap_mean_names_rmst_cb_only_where_it_serves():
    # Rows with no mean at the estimate, the hazard negative before 0
    # alone at the first and past 0 too at the second.
    model = _fit("GumbelAH", True)
    for rows, serves in (
        ([[0.0, 1.8]], True),
        ([[0.0, 1.0]], False),
        ([[0.0, 1.8], [0.0, 1.0]], False),
    ):
        _, said = _said(
            lambda: model.mean_cb(
                rows, method="bootstrap", n_boot=6, random_state=1
            )
        )
        said = [s for s in said if s.startswith("mean_cb(method='bootstrap')")]
        assert len(said) == 1
        assert ("Use rmst_cb(tau, Z)" in said[0]) == serves
        assert ("proportional hazards model (GumbelPH)" in said[0]) != serves
        got, said = _said(lambda: model.rmst_cb(5.0, rows))
        assert np.all(np.isfinite(got)) == serves
        assert sum(UNDEFINED in s for s in said) == int(not serves)
        # (the first row has one, whose bound can reach a negative rate)
        assert sum(REACH in s for s in said) == int(rows[0][1] == 1.8)


def test_a_row_refused_past_half_has_a_restricted_mean():
    # The engine refuses a bound only where the mean is defined at the
    # estimate: rmst_cb, which it names, has a number there.
    model, row = _fit("GumbelAH"), [0.05, -0.11]
    assert np.isfinite(quietly(model.mean, row))
    _, said = _said(
        lambda: model.mean_cb(
            [row, [0.0, -0.5]], method="bootstrap", n_boot=12, random_state=1
        )
    )
    refused = [s for s in said if "refused (nan)" in s]
    assert len(refused) == 1 and "covariate row 1" not in refused[0]
    assert "covariate row 0 is refused (nan): 7 of the 12" in refused[0]
    assert "Use rmst_cb(tau, Z)" in refused[0]
    got, said = _said(lambda: model.rmst_cb([1.0, 5.0, 15.0], row))
    assert np.all(np.isfinite(got)) and len(said) == 1 and REACH in said[0]


# -- the likelihood-ratio searches (#1971) -----------------------------------


def _let_nan_stop_a_search(monkeypatch):
    """A line out from the estimate on which the likelihood is ``nan``
    stops the search with the root finder's error, as it did before #2078
    (it is left out now, and the search goes on with the others). For a
    model of the test's own: one keeps the bounds it has found."""
    root, crossing = engine.brentq, EstimateAtOneHalf._lr_crossing
    met = []

    def solve(*args, **kwargs):
        try:
            return root(*args, **kwargs)
        except ValueError as err:
            met.append(err)
            raise

    def stopped(*args):
        met.clear()
        found = crossing(*args)
        if met:
            raise met[0]
        return found

    monkeypatch.setattr(engine, "brentq", solve)
    monkeypatch.setattr(
        EstimateAtOneHalf, "_lr_crossing", staticmethod(stopped)
    )


def _stopped_short(monkeypatch):
    """LogNormalAH's centred fit, short of the maximum on the boundary of
    its support. (The searches from the maximum itself were not seen to meet
    a nan likelihood.)"""
    boundary.stop_at_the_support_boundary(monkeypatch)
    return _fit.__wrapped__("LogNormalAH", True)


def test_a_line_that_meets_nan_does_not_stop_the_search(monkeypatch):
    # LogNormalAH's centred fit ended on the boundary of the support, and
    # the root finder of a search met a nan likelihood: the bound was nan.
    # The search goes on without that line (#2078), and says that what it
    # finds is short. (The model refuses these bounds: the search is every
    # baseline's.)
    lift_weibull_ah_lr_gap(monkeypatch)
    model, row = _stopped_short(monkeypatch), [0.0, 1.0]
    got, said = _said(lambda: model.cb(8.0, row, method="lr"))
    assert np.all(np.isfinite(got)) and len(said) == 2
    assert "not confirmed as the region's extreme" in said[0]
    assert "boundary of its support" in said[1]


def test_the_solvers_error_does_not_come_out(monkeypatch):
    # The same fit, with the search that stopped there
    lift_weibull_ah_lr_gap(monkeypatch)
    _let_nan_stop_a_search(monkeypatch)
    model, row = _stopped_short(monkeypatch), [0.0, 1.0]
    # x = 2 is outside the support at the estimate: nan, not searched
    got, said = _said(lambda: model.cb(2.0, row, method="lr"))
    assert np.all(np.isnan(got)) and len(said) == 1
    assert "outside the model's support" in said[0]
    got, said = _said(lambda: model.rmst_cb(10.0, row, method="lr"))
    assert np.all(np.isnan(got)) and len(said) == 1 and UNDEFINED in said[0]
    # x = 8 is inside, and its search stops
    assert np.isfinite(quietly(model.sf, 8.0, row))
    got, said = _said(lambda: model.cb(8.0, row, method="lr"))
    assert np.all(np.isnan(got)) and len(said) == 1
    assert said[0].startswith(
        "The likelihood-ratio bound could not be found at x = [8.0] (a "
        "search stopped at parameters where the likelihood"
    )
    assert "method='wald' gives a bound in its place" in said[0]
    assert np.all(np.isfinite(quietly(model.cb, 8.0, row)))


def test_a_search_that_stops_leaves_the_others_as_they_are(monkeypatch):
    lift_weibull_ah_lr_gap(monkeypatch)
    _let_nan_stop_a_search(monkeypatch)
    model, row = _stopped_short(monkeypatch), [0.0, 1.0]
    got = quietly(model.cb, [2.0, 5.0, 8.0], row, method="lr")
    assert np.all(np.isnan(got[[0, 2]]))
    np.testing.assert_array_equal(
        got[1], quietly(model.cb, 5.0, row, method="lr")
    )
    # The region's extremes of sf(5), from an ensemble search of the
    # region with the likelihood written out apart: some of its models
    # have a negative hazard before 5, as the estimate has, and
    # exp(-H(5)) is theirs all the same.
    np.testing.assert_allclose(got[1], [0.68929, 0.92514], atol=2e-5)


def test_the_fallback_reports_each_query_at_its_own_place(monkeypatch):
    # Four quantiles asked together stop on the root finder's error; asked
    # alone the first is found, the second stops, the third is not found
    # and the fourth is not confirmed.
    from surpyval.univariate.regression import _likelihood_ratio as lr

    def band(self, queries, order, *rest):
        if len(queries) > 1 or queries[0] == 1:
            raise ValueError(
                "The function value at x=0.1 is NaN; solver cannot continue."
            )
        i = int(queries[0])
        nan = np.array([np.nan])
        if i == 2:
            return nan, np.array([-0.1]), [0], []
        lo, hi = np.array([-0.5 - i]), np.array([-0.1 - i])
        return lo, hi, [], ([(0, 1.0)] if i == 3 else [])

    search_from_the_estimate(monkeypatch)
    monkeypatch.setattr(lr.RegressionLikelihoodRatio, "_lr_band", band)
    model = _fit("ExponentialAH")
    got, said = _said(
        lambda: model.quantile_cb(
            [0.2, 0.4, 0.6, 0.8], [0.0, 1.8], method="lr"
        )
    )
    assert np.isnan(got).tolist() == [
        [False, False],
        [True, True],
        [True, False],
        [False, False],
    ]
    np.testing.assert_array_equal(got[[0, 3]], [[-0.5, -0.1], [-3.5, -3.1]])
    assert len(said) == 2, said
    (unsure,) = [s for s in said if "not confirmed" in s]
    (lost,) = [s for s in said if "could not be found" in s]
    assert "at p = [0.8]" in unsure
    assert "at p = [0.4, 0.6] (a search stopped at parameters" in lost


def test_another_error_of_a_search_is_not_swallowed(monkeypatch):
    from surpyval.univariate.regression._likelihood_ratio import (
        RegressionLikelihoodRatio,
    )

    def fails(*args, **kwargs):
        raise ValueError("another fault")

    search_from_the_estimate(monkeypatch)
    monkeypatch.setattr(RegressionLikelihoodRatio, "_lr_band", fails)
    _fit("ExponentialAH")._lr_searches = None  # (what it has kept)
    with pytest.raises(ValueError, match="another fault"):
        quietly(_fit("ExponentialAH").cb, 5.0, [0.0, 1.8], method="lr")


# -- an average over rows ----------------------------------------------------


def test_an_adjusted_restricted_mean_over_a_row_outside_is_nan():
    # Setting the first covariate to 0 leaves protective rows; at 1 every
    # row is inside.
    model = _fit("NormalAH", True)
    Z = np.asarray(DATA["Z"])
    curves = quietly(sp.direct_adjustment, model, group=0)
    at_1 = np.column_stack([np.ones(len(Z)), Z[:, 1]])
    at_0 = np.column_stack([np.zeros(len(Z)), Z[:, 1]])
    out = int(np.isnan(quietly(model.rmst_cb, 5.0, at_0)[:, 0]).sum())
    assert out > 0
    inside, said = _said(lambda: curves.rmst(5.0, 1.0))
    assert np.isfinite(inside["lower"]) and said == []
    np.testing.assert_allclose(
        inside["rmst"],
        np.average(
            [model.rmst(5.0, z)["rmst"] for z in at_1], weights=DATA["n"]
        ),
        rtol=1e-9,
    )
    got, said = _said(lambda: curves.rmst(5.0, 0.0))
    assert all(np.isnan(got[k]) for k in ("rmst", "se", "lower", "upper"))
    assert len(said) == 1
    assert f"at {out} of the {len(Z)} covariate rows it averages" in said[0]
    assert "(NormalPH)" in said[0]
    diff, said = _said(lambda: curves.rmst_diff(5.0, 1.0, 0.0))
    assert np.isnan(diff["difference"]) and np.isnan(diff["rmst_b"])
    np.testing.assert_allclose(diff["rmst_a"], inside["rmst"], rtol=1e-12)
    assert len(said) == 1


# -- the proportional hazards model a warning names (#1992) ------------------

PH_NAMES = {
    "Exponential": "ExponentialPH",
    "Weibull": "WeibullPH",
    "Gamma": "GammaPH",
    "LogNormal": "LogNormalPH",
    "Galton": "LogNormalPH",
    "Normal": "NormalPH",
    "Gauss": "NormalPH",
    "Gumbel": "GumbelPH",
    "Logistic": "LogisticPH",
    "GumbelLEV": "PH(GumbelLEV)",
    "Rayleigh": "PH(Rayleigh)",
    "LogLogistic": "PH(LogLogistic)",
    "InverseGaussian": "PH(InverseGaussian)",
    "BirnbaumSaunders": "PH(BirnbaumSaunders)",
    "Gompertz": "PH(Gompertz)",
    "GeneralizedGamma": "PH(GeneralizedGamma)",
    "ExpoWeibull": "PH(ExpoWeibull)",
}


def _named(text):
    (found,) = re.findall(
        r"proportional hazards model \((\w+PH|PH\(\w+\))\)", text
    )
    return found


@pytest.mark.parametrize("dist", sorted(PH_NAMES))
def test_a_support_warning_names_a_ph_model_that_serves(dist):
    model = _fit(dist)
    row = [0.0, -50.0]
    _, said = _said(lambda: model.sf(5.0, row))
    assert len(said) == 1
    name = _named(said[0])
    assert name == PH_NAMES[dist]
    # It is there, it fits the same data, and it has no such limit
    fitter = sp.PH(getattr(sp, dist)) if "(" in name else getattr(sp, name)
    ph = quietly(fitter.fit, **DATA)
    got, said = _said(lambda: ph.sf([0.5, 5.0, 12.0], row))
    assert np.all((got >= 0) & (got <= 1))
    assert not [s for s in said if "support" in s]
    # and a restricted mean at every row and horizon of the data, with its
    # Wald bound, which is nan of a fit with no finite maximum
    ran_off = ph.maximum == "no finite maximum"
    for z in ([0.0, 1.0], [0.0, -0.5]):
        assert np.all(np.isfinite(quietly(ph.rmst, 12.0, z)["rmst"]))
        wald = quietly(ph.rmst_cb, [5.0, 12.0], z)
        assert np.all(np.isnan(wald) if ran_off else np.isfinite(wald))


@pytest.mark.parametrize("dist", sorted(PH_NAMES))
def test_the_fits_boundary_warnings_name_the_same_model(dist):
    fitter = sp.AH(getattr(sp, dist))
    model = _fit(dist)
    params = np.array(model.params)
    # One failure alone with a covariate, whose hazard is a thousandth of
    # the baseline's (the positivity boundary), then 1e-9 of it (the
    # support's)
    x = np.asarray(DATA["x"], dtype=float)
    i = int(np.argmax(x * (np.asarray(DATA["c"]) == 0)))
    Z = np.zeros((x.size, 2))
    Z[i, 0] = 1.0
    data = quietly(
        sp.ExponentialAH.fit, x=x, Z=Z, c=DATA["c"], n=DATA["n"]
    ).data
    h = float(_h0(model, x[i])[0])
    params[-1] = 0.0
    params[-2] = -h * (1 - 1e-3)
    on, said = _said(
        lambda: fitter._warn_if_on_positivity_boundary(data, params)
    )
    assert on and _named(said[0]) == PH_NAMES[dist]
    params[-2] = -h * (1 - 1e-9)
    on, said = _said(lambda: fitter._warn_if_on_support_boundary(data, params))
    assert on and _named(said[0]) == PH_NAMES[dist]


def test_a_baseline_surpyval_does_not_name_is_not_named():
    class Mine:
        name = "Mine"

    assert _prediction.ph_model_named(Mine()) == ""

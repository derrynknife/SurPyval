"""The pivotal Monte Carlo bounds of a probability-plotting (MPP) fit,
``method="pivotal"``, and the reduced bias adjustment ``rba()`` of a
maximum-likelihood fit. Their reference checks are in
``reference/test_weibullr.py`` and their coverage in
``calibration/test_coverage_pivotal.py``."""

import json
import pickle
import re

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _pivotal
from surpyval.utils.rng import as_generator

X = np.array([30.0, 49, 82, 90, 96, 125, 151, 172, 199, 236])
C_MIXED = np.array([0, 0, 1, 0, 0, 0, 0, 1, 0, 0])

LOG_FAMILIES = [sp.Weibull, sp.LogNormal, sp.LogLogistic, sp.Exponential]
LINE_FAMILIES = [sp.Normal, sp.Logistic, sp.Gumbel, sp.GumbelLEV]
HEURISTICS = ["Nelson-Aalen", "Benard", "Blom", "Kaplan-Meier", "Filliben"]


def _data(dist):
    return X if dist in LOG_FAMILIES else np.log(X)


def _line(model):
    """The fit's line refitted by the simulation's regression to the
    data's own ordered values."""
    family = _pivotal._family(model)
    design = _pivotal._design(model, family)
    x = np.asarray(model.data["x"], dtype=float)
    c = np.asarray(model.data["c"])
    n = np.asarray(model.data["n"])
    order = np.lexsort((c, x))
    t = np.repeat(x[order], n[order])[design.ranks]
    y = design.y
    if family.origin:
        if design.rr == "y":
            rate = (t @ y) / (t @ t)
        else:
            rate = (y @ y) / (t @ y)
        return -np.log(rate), 1.0
    z = np.log(t) if family.log_time else t
    zc, yc = z - z.mean(), y - y.mean()
    if design.rr == "y":
        b = (zc @ zc) / (zc @ yc)
        return z.mean() - y.mean() * b, b
    b = (zc @ yc) / (yc @ yc)
    return z.mean() - b * y.mean(), b


@pytest.mark.parametrize("heuristic", HEURISTICS)
@pytest.mark.parametrize("rr", ["x", "y"])
@pytest.mark.parametrize("dist", LOG_FAMILIES + LINE_FAMILIES)
def test_the_simulation_fits_by_the_same_regression(dist, rr, heuristic):
    # The regression the simulated samples are fitted by, applied to the
    # data, gives the model's own fit: same positions, same direction.
    for c in (np.zeros(10, int), C_MIXED):
        model = dist.fit(
            _data(dist), c=c, how="MPP", rr=rr, heuristic=heuristic
        )
        family = _pivotal._family(model)
        np.testing.assert_allclose(
            _line(model), _pivotal._ub_hat(model, family), rtol=1e-10
        )


def test_on_d_is_0_is_followed():
    model = sp.Weibull.fit(X, c=C_MIXED, how="MPP", on_d_is_0=True)
    family = _pivotal._family(model)
    np.testing.assert_allclose(
        _line(model), _pivotal._ub_hat(model, family), rtol=1e-10
    )


def _own_simulation(z, q, rr):
    """``(u, b)`` of the lines through the rows of ``z`` against ``q``."""
    zc, qc = z - z.mean(axis=1, keepdims=True), q - q.mean()
    if rr == "y":
        b = np.sum(zc * zc, axis=1) / (zc @ qc)
    else:
        b = (zc @ qc) / (qc @ qc)
    return z.mean(axis=1) - b * q.mean(), b


@pytest.mark.parametrize("rr", ["x", "y"])
@pytest.mark.parametrize("heuristic", ["Nelson-Aalen", "Blom"])
@pytest.mark.parametrize("failures", [4, 10])
def test_running_units_are_plotted_where_they_were_taken_off(
    failures, heuristic, rr
):
    # The pivots against a simulation written out here: standard samples that
    # end at a set number of failures, plotted with the units still running at
    # the age of the last failure. They were at the ages at which they would
    # have failed, and a 90% interval of the shape held 46% of the time (#2406)
    n_sim, size = 4000, 10
    x = np.minimum(X, X[failures - 1])
    c = (np.arange(size) >= failures).astype(int)
    model = sp.Weibull.fit(
        x, c=c, how="MPP", rr=rr, heuristic=heuristic, on_d_is_0=True
    )
    pivots = _pivotal.pivots(model, n_sim, 5)

    U = np.sort(as_generator(5).uniform(size=(n_sim, size)), axis=1)
    z = np.log(-np.log1p(-U))[:, :failures]
    if heuristic == "Blom":
        # every unit is a point, a running one at the last position
        F = (np.arange(1, failures + 1) - 0.375) / (size + 0.25)
        more = size - failures
        z = np.hstack([z, np.repeat(z[:, -1:], more, axis=1)])
        F = np.append(F, np.repeat(F[-1], more))
    else:
        # every age is a point
        F = 1 - np.exp(-np.cumsum(1 / (size - np.arange(failures))))
    u, b = _own_simulation(z, np.log(-np.log1p(-F)), rr)
    np.testing.assert_allclose(pivots.b, b, rtol=1e-9)
    np.testing.assert_allclose(pivots.u, u, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("heuristic", HEURISTICS)
@pytest.mark.parametrize("rr", ["x", "y"])
def test_a_plot_with_the_running_units_is_the_fits_own(rr, heuristic):
    # ages shared by a failure and running units, by running units alone, and
    # a unit taken off before the first failure
    x = np.array([20.0, 30, 49, 49, 49, 82, 90, 90, 125, 151, 151, 151])
    c = np.array([1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
    for dist in (sp.Weibull, sp.Exponential, sp.LogNormal):
        model = dist.fit(
            x, c=c, how="MPP", rr=rr, heuristic=heuristic, on_d_is_0=True
        )
        family = _pivotal._family(model)
        np.testing.assert_allclose(
            _line(model), _pivotal._ub_hat(model, family), rtol=1e-10
        )


def test_running_units_share_the_age_of_the_last_of_tied_failures():
    # (tied failures are simulated as untied, and the units are taken off after
    # all of them)
    x = [30.0, 49, 82, 82, 82, 82, 82]
    c = [0, 0, 0, 0, 0, 1, 1]
    model = sp.Weibull.fit(x, c=c, how="MPP", heuristic="Blom", on_d_is_0=True)
    design = _pivotal._design(model, _pivotal._family(model))
    np.testing.assert_array_equal(design.ranks, [0, 1, 2, 3, 4, 4, 4])
    np.testing.assert_array_equal(design.y[4:], np.repeat(design.y[4], 3))


def test_running_units_off_the_plot_change_nothing():
    # (the default: their times do not matter, only their ranks)
    x, c = np.minimum(X, X[5]), (np.arange(10) > 5).astype(int)
    apart = _pivotal.pivots(sp.Weibull.fit(X, c=c, how="MPP"), 500, 1)
    level = _pivotal.pivots(sp.Weibull.fit(x, c=c, how="MPP"), 500, 1)
    np.testing.assert_array_equal(apart.b, level.b)
    np.testing.assert_array_equal(apart.u, level.u)


@pytest.fixture(scope="module")
def weibull():
    return sp.Weibull.fit(X, c=C_MIXED, how="MPP")


KW = {"method": "pivotal", "random_state": 7, "n_sim": 1999}


def test_bounds_contain_the_estimate(weibull):
    for name, value in zip(weibull.parameter_names, weibull.params):
        lo, hi = weibull.param_cb(name, **KW)
        assert lo < value < hi
    p = np.array([0.01, 0.1, 0.5, 0.9])
    q = weibull.quantile_cb(p, **KW)
    assert np.all(q[:, 0] < weibull.qf(p)) and np.all(weibull.qf(p) < q[:, 1])
    t = np.array([20.0, 100.0, 300.0])
    for on in ("sf", "ff", "Hf"):
        b = weibull.cb(t, on=on, **KW)
        f = getattr(weibull, on)(t)
        assert np.all(b[:, 0] < f) and np.all(f < b[:, 1])


def test_one_sided_bounds_are_ends_of_the_two_sided(weibull):
    two = weibull.cb([50.0, 150.0], alpha_ci=0.2, **KW)
    np.testing.assert_allclose(
        weibull.cb([50.0, 150.0], alpha_ci=0.1, bound="lower", **KW),
        two[:, 0],
    )
    np.testing.assert_allclose(
        weibull.cb([50.0, 150.0], alpha_ci=0.1, bound="upper", **KW),
        two[:, 1],
    )
    two = weibull.param_cb("beta", alpha_ci=0.2, **KW)
    assert weibull.param_cb("beta", alpha_ci=0.1, bound="lower", **KW)[
        0
    ] == pytest.approx(two[0])
    two = weibull.quantile_cb(0.1, alpha_ci=0.2, **KW)
    assert weibull.quantile_cb(
        0.1, alpha_ci=0.1, bound="upper", **KW
    ) == pytest.approx(two[1])


def test_the_band_and_the_quantile_bounds_are_one(weibull):
    # The band on ff at a bound on the p quantile is p.
    p = np.array([0.05, 0.1, 0.5])
    q = weibull.quantile_cb(p, **KW)
    ff_at_upper = weibull.cb(q[:, 1], on="ff", **KW)[:, 0]
    ff_at_lower = weibull.cb(q[:, 0], on="ff", **KW)[:, 1]
    np.testing.assert_allclose(ff_at_upper, p, rtol=1e-6)
    np.testing.assert_allclose(ff_at_lower, p, rtol=1e-6)


def test_sf_ff_and_Hf_are_one_band(weibull):
    t = np.array([20.0, 100.0, 300.0])
    sf = weibull.cb(t, on="sf", **KW)
    ff = weibull.cb(t, on="ff", **KW)
    Hf = weibull.cb(t, on="Hf", **KW)
    np.testing.assert_allclose(sf, 1 - ff[:, ::-1], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(Hf, -np.log(sf[:, ::-1]), rtol=1e-10)


def test_a_higher_level_is_wider(weibull):
    narrow = weibull.param_cb("alpha", alpha_ci=0.2, **KW)
    wide = weibull.param_cb("alpha", alpha_ci=0.05, **KW)
    assert wide[0] < narrow[0] and narrow[1] < wide[1]


def test_outside_the_support_and_missing():
    model = sp.Weibull.fit(X, how="MPP")
    b = model.cb([-1.0, 0.0, np.nan], **KW)
    np.testing.assert_array_equal(b[:2], [[1.0, 1.0], [1.0, 1.0]])
    assert np.isnan(b[2]).all()
    assert model.cb(np.inf, on="ff", **KW).tolist() == [1.0, 1.0]


def test_shapes(weibull):
    assert weibull.cb(50.0, **KW).shape == (2,)
    assert weibull.cb([[50.0, 60.0]], **KW).shape == (1, 2, 2)
    assert weibull.cb([50.0, 60.0], bound="lower", **KW).shape == (2,)
    assert weibull.quantile_cb(0.1, **KW).shape == (2,)
    assert weibull.quantile_cb([0.1, 2.0], **KW).shape == (2, 2)
    assert weibull.param_cb("beta", bound="upper", **KW).shape == (1,)


def test_seeds():
    model = sp.Weibull.fit(X, how="MPP")
    a = model.param_cb("beta", method="pivotal", random_state=3)
    assert model._pivotal_draws  # kept for the integer seed
    b = model.param_cb("beta", method="pivotal", random_state=3)
    np.testing.assert_array_equal(a, b)
    np.random.seed(11)
    c = model.param_cb("beta", method="pivotal")
    np.random.seed(11)
    d = model.param_cb("beta", method="pivotal")
    np.testing.assert_array_equal(c, d)
    gen = np.random.default_rng(3)
    e = model.param_cb("beta", method="pivotal", random_state=gen)
    f = model.param_cb("beta", method="pivotal", random_state=gen)
    assert not np.array_equal(e, f)


def test_the_monte_carlo_error_is_small_at_the_default():
    # Two seeds at the default 9999 simulations: the 95% bounds on the
    # shape differ by well under 2%.
    model = sp.Weibull.fit(X, how="MPP")
    a = model.param_cb("beta", method="pivotal", random_state=1)
    b = model.param_cb("beta", method="pivotal", random_state=2)
    np.testing.assert_allclose(a, b, rtol=0.02)


def test_case_and_exponential():
    model = sp.Exponential.fit(X, how="MPP")
    lo, hi = model.param_cb("failure_rate", method="Pivotal", random_state=1)
    assert lo < model.params[0] < hi
    q = model.quantile_cb(0.1, method="pivotal", random_state=1)
    # One parameter: the quantile's bounds are the rate's, mapped.
    np.testing.assert_allclose(q, -np.log(0.9) / np.array([hi, lo]))


def test_saved_and_loaded_with_its_data(weibull):
    rr_x = sp.LogNormal.fit(X, c=C_MIXED, how="MPP", rr="x", heuristic="Blom")
    for model in (weibull, rr_x):
        d = json.loads(json.dumps(model.to_dict(with_data=True)))
        back = sp.from_dict(d)
        np.testing.assert_array_equal(
            back.cb([50.0, 150.0], **KW), model.cb([50.0, 150.0], **KW)
        )
    with pytest.raises(ValueError, match="with_data=True"):
        sp.from_dict(weibull.to_dict()).cb(50.0, method="pivotal")


def test_the_draws_are_not_pickled(weibull):
    weibull.param_cb("beta", **KW)
    assert weibull._pivotal_draws
    assert pickle.loads(pickle.dumps(weibull))._pivotal_draws is None


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: sp.Weibull.fit(X), "method='wald', 'lr' or 'bootstrap'"),
        (lambda: sp.Weibull.fit(X, how="MPS"), "Refit with how='MPP'"),
        (lambda: sp.Weibull.from_params([100, 2]), "built by given"),
        (
            lambda: sp.Rayleigh.fit(X, how="MPP"),
            "the Rayleigh is not among them",
        ),
        (lambda: sp.Weibull.fit(X, how="MPP", offset=True), "offset"),
        (
            lambda: sp.Weibull.fit(X, how="MPP", tl=10.0),
            "without truncation",
        ),
        (
            lambda: sp.Weibull.fit(
                xl=X, xr=X + 5, how="MPP", heuristic="Turnbull"
            ),
            "interval-censored",
        ),
    ],
)
def test_refusals_say_what_to_use(make, match):
    model = make()
    for call in (
        lambda: model.cb(50.0, method="pivotal"),
        lambda: model.quantile_cb(0.1, method="pivotal"),
        lambda: model.param_cb(
            model.dist.parameter_names[0], method="pivotal"
        ),
    ):
        with pytest.raises(ValueError, match=match):
            call()


def test_other_refusals(weibull):
    with pytest.raises(ValueError, match="not a monotone function"):
        weibull.cb(50.0, on="hf", method="pivotal")
    with pytest.raises(ValueError, match="'on' must be one of"):
        weibull.cb(50.0, on="xx", method="pivotal")
    with pytest.raises(ValueError, match="'n_sim' must be"):
        weibull.cb(50.0, method="pivotal", n_sim=0)
    with pytest.raises(ValueError, match="Use n_sim of at least 199"):
        weibull.cb(50.0, method="pivotal", n_sim=50, alpha_ci=0.01)
    with pytest.raises(ValueError, match="Unknown parameter"):
        weibull.param_cb("gamma", method="pivotal")
    with pytest.raises(ValueError, match="'bound' must be one of"):
        weibull.cb(50.0, method="pivotal", bound="both")


def test_other_bounds_of_an_mpp_fit_point_to_pivotal(weibull):
    with pytest.raises(ValueError, match="method='pivotal'"):
        weibull.cb(50.0)


def test_bootstrap_refits_by_the_fits_own_method():
    # Before, every refit was by maximum likelihood, so an MPP fit's
    # bootstrap bound was the spread of the MLE about the MPP estimate.
    model = sp.Weibull.fit(X, c=C_MIXED, how="MPP", rr="x", heuristic="Blom")
    boot = model.bootstrap(20, random_state=1)
    assert {m.method for m in boot.models} == {"MPP"}
    info = boot.models[0].fitting_info
    assert (info["rr"], info["heuristic"]) == ("x", "Blom")


# -- the reduced bias adjustment ----------------------------------------------
def test_rba_shrinks_the_weibull_shape_and_keeps_the_scale():
    model = sp.Weibull.fit(X, c=C_MIXED)
    median = model.rba()
    mean = model.rba("mean")
    assert median.params[0] == model.params[0]
    assert mean.params[1] < median.params[1] < model.params[1]
    assert median.bias_adjustment == "rba (median, 8 failures)"
    back = sp.from_dict(json.loads(json.dumps(median.to_dict())))
    assert back.bias_adjustment == median.bias_adjustment


def test_rba_stretches_the_normal_sigma():
    for dist, data in ((sp.LogNormal, X), (sp.Normal, np.log(X))):
        model = dist.fit(data)
        adjusted = model.rba()
        assert adjusted.params[0] == model.params[0]
        assert adjusted.params[1] > model.params[1]
    # A complete normal sample: sigma becomes s / C4
    from surpyval.univariate.parametric._rba import c4

    x = np.log(X)
    sigma = sp.Normal.fit(x).rba().params[1]
    assert sigma == pytest.approx(np.std(x, ddof=1) / c4(x.size), rel=1e-6)


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: sp.Weibull.fit(X, how="MPP"), "Refit with how='MLE'"),
        (lambda: sp.Gamma.fit(X), "the Gamma has none"),
        (lambda: sp.Weibull.fit(X, offset=True), "plain two-parameter"),
        (lambda: sp.Weibull.fit(X, fixed={"beta": 2.0}), "'beta' was fixed"),
        (lambda: sp.Weibull.fit(X, tl=10.0), "without truncation"),
        (lambda: sp.Weibull.fit(X[:2]), "at least 3 failures"),
        (lambda: sp.Weibull.from_params([100, 2]), "Refit with how='MLE'"),
    ],
)
def test_rba_refusals(make, match):
    with pytest.raises(ValueError, match=match):
        make().rba()


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal, sp.Normal])
@pytest.mark.parametrize("basis", ["median", "mean"])
@pytest.mark.parametrize(
    "x, c, n, counts",
    [
        (X, [-1, *[0] * 9], [2, *[1] * 9], "2 units found.* and 0 failed"),
        ([[20, 30], *X[1:]], [2, *[0] * 9], None, "0 units found.* and 1 fa"),
        (
            [[0, 50], [50, 90], [90, 150], 150],
            [2, 2, 2, 1],
            [2, 5, 2, 1],
            "and 9 fa",
        ),
    ],
)
def test_issue_2567_rba_refuses_failures_at_unknown_ages(
    dist, basis, x, c, n, counts
):
    # Its factors are for failures at known ages. A saved model is refused
    # too. (The (log)normal's one basis is the default.)
    args = ("mean",) if basis == "mean" and dist is sp.Weibull else ()
    model = dist.fit(x, c=c, n=n)
    back = sp.from_dict(json.loads(json.dumps(model.to_dict(with_data=True))))
    for fitted in (model, back):
        with pytest.raises(ValueError, match="at known ages") as error:
            fitted.rba(*args)
        assert re.search(counts, str(error.value))
        assert "Use the fit as it is, and its bounds" in str(error.value)


def test_issue_2567_rba_of_exact_failures_and_running_units_is_unchanged():
    # The factors before the refusal: 8 failures, C4(8) = 0.9650304561
    n = [1, 1, 3, 1, 1, 1, 1, 4, 1, 1]  # seven units running, 8 failures
    for dist, basis, factor in (
        (sp.Weibull, "median", 0.9650304561**3.5),
        (sp.Weibull, "mean", 0.9650304561**6),
        (sp.LogNormal, "median", np.sqrt(8 / 7) / 0.9650304561),
        (sp.Normal, "median", np.sqrt(8 / 7) / 0.9650304561),
    ):
        model = dist.fit(X, c=C_MIXED, n=n)
        adjusted = model.rba(basis)
        np.testing.assert_allclose(
            adjusted.params, model.params * [1.0, factor], rtol=1e-9
        )
        assert adjusted.bias_adjustment == f"rba ({basis}, 8 failures)"
        # an interval that is one age is a failure at that age
        pairs = dist.fit(xl=X, xr=np.where(C_MIXED == 1, np.inf, X), n=n)
        np.testing.assert_allclose(
            pairs.rba(basis).params, adjusted.params, rtol=1e-9
        )


def test_rba_basis_refusals():
    with pytest.raises(ValueError, match="'basis' must be one of"):
        sp.Weibull.fit(X).rba("mode")
    with pytest.raises(ValueError, match="'basis' is for the Weibull"):
        sp.LogNormal.fit(X).rba("mean")


def test_issue_1657_mpp_param_cb_refusals_list_what_the_fit_takes():
    # A probability-plotting fit's param_cb takes the bootstrap's bounds
    # and, here, the pivotal one; it refuses the Wald and the
    # likelihood-ratio bound, and a refusal lists the three it takes.
    mpp = sp.Weibull.fit(X, how="MPP")
    takes = "'bootstrap', 'bca' or 'pivotal'"
    for kwargs in (
        dict(method="bootstrap", n_boot=5, random_state=0),
        dict(method="bca", n_boot=5, random_state=0),
        dict(method="pivotal", n_sim=50, random_state=0),
    ):
        assert np.all(np.isfinite(mpp.param_cb("beta", **kwargs)))
    for method in ("nonsense", "wald", "lr", "exact"):
        with pytest.raises(ValueError) as error:
            mpp.param_cb("beta", method=method)
        message = str(error.value)
        assert message.startswith(
            f"'method' must be one of {takes}; got {method!r}."
        )
        if method == "nonsense":
            assert message.endswith(
                "Weibull.param_cb offers 'bootstrap', 'bca' and 'pivotal'."
            )
        else:
            assert message.endswith(f"Use method={takes}.")
    assert "not a maximum of the likelihood" in _refusal(mpp, "lr")
    with pytest.raises(ValueError) as error:
        mpp.param_cb("beta")
    assert str(error.value).endswith(f"Use method={takes}.")


def _refusal(model, method):
    with pytest.raises(ValueError) as error:
        model.param_cb("beta", method=method)
    return str(error.value)


def test_issue_1657_param_cb_refusal_lists_pivotal_only_where_it_applies():
    # Not where the pivotal bound is refused: a maximum-likelihood fit, an
    # offset fit, truncated data, a restored model without its data.
    restored = sp.Parametric.from_dict(sp.Weibull.fit(X, how="MPP").to_dict())
    truncated = sp.Weibull.fit(
        X, tl=np.minimum(X * 0.5, 1.0), how="MPP", heuristic="Turnbull"
    )
    for model in (
        sp.Weibull.fit(X),
        sp.Weibull.fit(X, how="MPP", offset=True),
        truncated,
        restored,
    ):
        assert not model._offers_pivotal()
        with pytest.raises(ValueError) as error:
            model.param_cb("beta", method="nonsense")
        assert "pivotal" not in str(error.value)
    for model in (truncated, restored):
        with pytest.raises(ValueError, match="Pivotal bounds need"):
            model.param_cb("beta", method="pivotal")

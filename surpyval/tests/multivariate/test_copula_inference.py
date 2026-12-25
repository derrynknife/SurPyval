"""Standard errors and confidence bounds of a fitted copula model (#540).

``CopulaModel`` had no ``covariance``, ``param_cb`` or ``cb``: a fitted
copula parameter came with no measure of its uncertainty. These check
the joint-MLE covariance against an independent numerical Hessian, the
two-stage (IFM) Godambe covariance against a bootstrap, the Wald bounds
against their formulas, and the bounds' behaviour (options, units,
saving, boundaries). Their coverage is checked in
``calibration/test_coverage_copula.py``.
"""

import json
import pickle
import warnings

import numdifftools as nd  # type: ignore
import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import norm

import surpyval as sp
from surpyval import KaplanMeier, Weibull
from surpyval.multivariate import (
    AMH,
    Clayton,
    CopulaModel,
    Frank,
    Gaussian,
    Independence,
    StudentT,
    Vine,
)
from surpyval.tests._helpers import WEIBULL_MARGINS, textbook_bca

Z = norm.ppf(0.975)
PTS = np.array([[5.0, 15.0], [10.0, 20.0], [14.0, 12.0]])


@pytest.fixture(scope="module")
def sample():
    return Clayton.from_params([2.0], WEIBULL_MARGINS).random(
        300, random_state=0
    )


@pytest.fixture(scope="module")
def mle(sample):
    return Clayton.fit(sample, margins=[Weibull, Weibull], how="MLE")


@pytest.fixture(scope="module")
def ifm(sample):
    return Clayton.fit(sample, margins=[Weibull, Weibull])


def _joint_neg_ll(copula, data):
    """The joint negative log-likelihood in (copula, alpha_1, beta_1,
    alpha_2, beta_2), written from the copula's likelihood alone."""
    k = len(copula.parameter_names)

    def f(v):
        dims = [
            copula._prepare_dim(
                Weibull.from_params(v[k + 2 * d : k + 2 * d + 2]),
                *data.dimension(d),
            )
            for d in range(2)
        ]
        return copula.neg_ll(v[:k], dims, data.n)

    return f


def _vector(model):
    return np.r_[
        model.params, model.margins[0].params, model.margins[1].params
    ]


# -- the joint MLE ----------------------------------------------------------
def test_540_mle_covariance_is_the_inverse_joint_hessian(mle):
    # numdifftools' adaptive Hessian, independent of the central
    # differences the model takes.
    # (A fixed step: the default's largest leaves the parameters' space.)
    H = nd.Hessian(_joint_neg_ll(Clayton, mle.data), step=1e-4)(_vector(mle))
    want = np.linalg.inv(H)
    got = mle.covariance(margins=True)
    assert got.shape == (5, 5)
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-6)
    np.testing.assert_allclose(mle.covariance(), want[:1, :1], rtol=2e-3)
    np.testing.assert_allclose(
        mle.standard_errors(margins=True), np.sqrt(np.diag(want)), rtol=1e-3
    )


def test_540_param_cb_is_wald_on_the_log_scale(mle):
    theta = mle.params[0]
    se = np.sqrt(mle.covariance()[0, 0])
    # theta > 0: theta * exp(-+ z se / theta), the univariate models' rule
    want = theta * np.exp(np.array([-1, 1]) * Z * se / theta)
    np.testing.assert_allclose(mle.param_cb("theta"), want, rtol=1e-12)
    lower = mle.param_cb("theta", bound="lower", alpha_ci=0.025)
    np.testing.assert_allclose(lower, want[0], rtol=1e-12)
    # Symmetric about the estimate on the log scale (the transform's
    # round trip)
    logs = np.log(mle.param_cb("theta", alpha_ci=0.2))
    np.testing.assert_allclose(logs.mean(), np.log(theta), rtol=1e-12)


def test_540_param_cb_of_rho_is_on_fishers_z():
    X = Gaussian.from_params([0.6], WEIBULL_MARGINS).random(
        200, random_state=1
    )
    model = Gaussian.fit(X, margins=[Weibull, Weibull], how="MLE")
    rho, se = model.params[0], model.standard_errors()[0]
    z = np.arctanh(rho) + np.array([-1, 1]) * Z * se / (1 - rho**2)
    np.testing.assert_allclose(model.param_cb("rho"), np.tanh(z), rtol=1e-10)
    lo, hi = model.param_cb("rho", alpha_ci=1e-12)
    assert -1 < lo < rho < hi < 1


def test_540_param_cb_of_an_unbounded_parameter_is_plain():
    X = Frank.from_params([5.0], WEIBULL_MARGINS).random(200, random_state=2)
    model = Frank.fit(X, margins=[Weibull, Weibull])
    theta, se = model.params[0], model.standard_errors()[0]
    np.testing.assert_allclose(
        model.param_cb("theta"), theta + np.array([-1, 1]) * Z * se
    )


def test_540_student_t_bounds_each_parameter():
    X = StudentT.from_params([0.6, 5.0], WEIBULL_MARGINS).random(
        300, random_state=3
    )
    model = StudentT.fit(X, margins=[Weibull, Weibull])
    assert model.covariance().shape == (2, 2)
    for name, (low, high) in zip(model.parameter_names, model.copula.bounds):
        lo, hi = model.param_cb(name)
        assert (low is None or low < lo) and (high is None or hi < high)
        assert lo < model.params[model.parameter_names.index(name)] < hi


# -- the two-stage (IFM) fit ------------------------------------------------
def _copula_stage_variance(model):
    """The copula stage's inverse Hessian, the margins held as fitted."""
    dims = [
        model.copula._prepare_dim(model.margins[d], *model.data.dimension(d))
        for d in range(2)
    ]
    H = nd.Hessian(
        lambda t: model.copula.neg_ll(t, dims, model.data.n), step=1e-4
    )(model.params)
    return np.linalg.inv(np.atleast_2d(H))


def test_540_ifm_godambe_matches_the_bootstrap():
    X = Clayton.from_params([2.0], WEIBULL_MARGINS).random(150, random_state=7)
    model = Clayton.fit(X, margins=[Weibull, Weibull])
    godambe = model.standard_errors()[0]
    naive = np.sqrt(_copula_stage_variance(model)[0, 0])
    rng = np.random.default_rng(1)
    reps = 200
    draws = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(reps):
            rows = rng.integers(0, len(X), len(X))
            refit = Clayton.fit(X[rows], margins=[Weibull, Weibull])
            draws.append(refit.params[0])
    boot = np.std(draws, ddof=1)
    # The bootstrap's standard error has a Monte Carlo error of about
    # 1 / sqrt(2 reps) relative: 5%. Treating the margins as known (the
    # copula stage's Hessian alone) understates it.
    assert abs(godambe / boot - 1) < 3 / np.sqrt(2 * reps)
    assert abs(godambe / boot - 1) < abs(naive / boot - 1)
    assert naive < godambe


def test_540_ifm_with_given_margins_is_the_copula_stage_mle(sample):
    fitted = [Weibull.fit(sample[:, 0]), Weibull.fit(sample[:, 1])]
    model = Clayton.fit(sample, margins=fitted)
    want = _copula_stage_variance(model)
    np.testing.assert_allclose(model.covariance(), want, rtol=2e-3)
    full = model.covariance(margins=True)
    # The margins passed fitted are known: zero rows and columns
    np.testing.assert_array_equal(full[1:, :], 0.0)
    np.testing.assert_array_equal(full[:, 1:], 0.0)


def test_540_ifm_margin_blocks_are_their_sandwich(ifm, sample):
    # With the model right, each margin's sandwich is close to its own
    # univariate fit's inverse information.
    full = ifm.covariance(margins=True)
    for d, sl in ((0, slice(1, 3)), (1, slice(3, 5))):
        own = Weibull.fit(sample[:, d]).covariance()
        np.testing.assert_allclose(full[sl, sl], own, rtol=0.25, atol=0.01)


# -- bounds on the joint functions -----------------------------------------
@pytest.mark.parametrize("on", ["sf", "ff"])
def test_540_cb_is_the_delta_method_on_the_logit(mle, on):
    v0 = _vector(mle)

    def joint(v):
        built = Clayton.from_params(
            v[:1],
            [Weibull.from_params(v[1:3]), Weibull.from_params(v[3:5])],
        )
        return getattr(built, on)(PTS)

    p = joint(v0)
    J = nd.Jacobian(joint, step=1e-5)(v0)
    se = np.sqrt(np.einsum("ij,jk,ik->i", J, mle.covariance(margins=True), J))
    half = Z * se / (p * (1 - p))
    want = expit(logit(p)[:, None] + np.outer(half, [-1, 1]))
    np.testing.assert_allclose(mle.cb(PTS, on=on), want, rtol=1e-4)
    # The margins' uncertainty is in it: wider than the copula's alone
    copula_only = np.sqrt(J[:, 0] ** 2 * mle.covariance()[0, 0])
    assert np.all(se > copula_only)


def test_540_cb_options_and_shapes(ifm):
    two = ifm.cb(PTS)
    assert two.shape == (3, 2)
    assert np.all((two[:, 0] < ifm.sf(PTS)) & (ifm.sf(PTS) < two[:, 1]))
    np.testing.assert_array_equal(ifm.cb(PTS, on="R"), two)
    np.testing.assert_array_equal(ifm.cb(PTS, on="F"), ifm.cb(PTS, on="ff"))
    lower = ifm.cb(PTS, bound="lower", alpha_ci=0.025)
    np.testing.assert_allclose(lower, two[:, 0], rtol=1e-12)
    upper = ifm.cb(PTS, on="ff", bound="upper", alpha_ci=0.025)
    np.testing.assert_allclose(upper, ifm.cb(PTS, on="ff")[:, 1], rtol=1e-12)
    # One point, as a pair: [lower, upper]
    np.testing.assert_allclose(ifm.cb(PTS[1]), two[1], rtol=1e-12)
    assert ifm.cb(PTS[1], bound="lower").shape == ()
    assert ifm.cb(np.empty((0, 2))).shape == (0, 2)
    # A missing coordinate is missing there only, without a warning
    x = PTS.copy()
    x[1, 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = ifm.cb(x)
    assert np.isnan(got[1]).all() and not np.isnan(got[[0, 2]]).any()


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.cb(PTS, on="hf"),
        lambda m: m.cb(PTS, bound="both"),
        lambda m: m.cb(PTS, method="lr"),
        lambda m: m.cb(PTS, alpha_ci=1.5),
        lambda m: m.cb([[1.0, 2.0, 3.0]]),
        lambda m: m.param_cb("rho"),
        lambda m: m.param_cb("theta", bound="both"),
        lambda m: m.param_cb("theta", method="lr"),
        lambda m: m.param_cb("theta", alpha_ci=0.0),
    ],
)
def test_540_invalid_options_raise(ifm, call):
    with pytest.raises(ValueError):
        call(ifm)


# -- units, saving -----------------------------------------------------------
def test_540_bounds_do_not_depend_on_the_time_unit(sample):
    # A constant scale on the data changes nothing but the margins' scale
    hours = Clayton.fit(sample, margins=[Weibull, Weibull], how="MLE")
    minutes = Clayton.fit(60 * sample, margins=[Weibull, Weibull], how="MLE")
    np.testing.assert_allclose(
        minutes.param_cb("theta"), hours.param_cb("theta"), rtol=1e-3
    )
    np.testing.assert_allclose(minutes.cb(60 * PTS), hours.cb(PTS), rtol=1e-3)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
def test_540_bounds_survive_saving(sample, how):
    model = Clayton.fit(sample, margins=[Weibull, Weibull], how=how)
    text = json.dumps(model.to_dict(), allow_nan=False)
    for restored in (
        sp.from_dict(json.loads(text)),
        pickle.loads(pickle.dumps(model)),
    ):
        np.testing.assert_array_equal(
            restored.covariance(margins=True), model.covariance(margins=True)
        )
        np.testing.assert_array_equal(
            restored.param_cb("theta"), model.param_cb("theta")
        )
        np.testing.assert_array_equal(restored.cb(PTS), model.cb(PTS))


def test_540_a_dict_saved_without_the_covariance_says_to_refit(ifm):
    d = ifm.to_dict()
    del d["covariance"]
    restored = CopulaModel.from_dict(d)
    with pytest.raises(ValueError, match="refit"):
        restored.param_cb("theta")
    with pytest.raises(ValueError, match="refit"):
        restored.cb(PTS)


# -- models without a covariance, and boundaries ---------------------------
def test_540_from_params_has_no_covariance():
    model = Clayton.from_params([2.0], WEIBULL_MARGINS)
    for call in (model.covariance, lambda: model.param_cb("theta")):
        with pytest.raises(ValueError, match="no parameter covariance"):
            call()
    assert "covariance" not in model.to_dict()


def test_540_non_parametric_margins_have_no_covariance(sample):
    model = Clayton.fit(sample, margins=[KaplanMeier, Weibull])
    with pytest.raises(ValueError, match="pseudo-likelihood"):
        model.param_cb("theta")
    assert "covariance" not in model.to_dict()


def test_540_independence_bounds_the_margins_only(sample):
    model = Independence.fit(sample, margins=[Weibull, Weibull])
    assert model.covariance().shape == (0, 0)
    assert model.covariance(margins=True).shape == (4, 4)
    sf = model.sf(PTS)
    lo, hi = model.cb(PTS).T
    assert np.all((lo < sf) & (sf < hi))


def test_540_a_parameter_on_its_bound_has_no_wald_bound():
    # Kendall's tau of 0.5, past the AMH's 1/3: its estimate is on its
    # bound, theta = 1, where the likelihood is not regular.
    X = Clayton.from_params([2.0], WEIBULL_MARGINS).random(200, random_state=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AMH.fit(X, margins=[Weibull, Weibull])
    assert model.params[0] == 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cov = model.covariance(margins=True)
    assert not caught  # nan there by design, documented
    assert np.isnan(cov[0]).all() and np.isfinite(cov[1:, 1:]).all()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bound = model.param_cb("theta")
    assert np.isnan(bound).all()
    assert len(caught) == 1 and "edge of its support" in str(caught[0].message)
    assert caught[0].filename == __file__
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        joint = model.cb(PTS)
    assert np.isnan(joint).all()
    assert len(caught) == 1 and caught[0].filename == __file__


# -- the BCa interval of the case bootstrap ---------------------------------
@pytest.fixture(scope="module")
def small():
    """A Clayton copula fitted to 40 rows (IFM, Weibull margins): its
    refits are quick, and its bootstrap distribution of theta skewed."""
    X = Clayton.from_params([2.0], WEIBULL_MARGINS).random(40, random_state=3)
    return X, Clayton.fit(X, margins=[Weibull, Weibull])


def _leave_one_out(X, model, statistic):
    """``statistic`` of the IFM fit to the rows without each one in turn
    (every row of the fixture has count 1), fitted here by the public
    fitter, its search started from the estimate as every refit is (a
    search from elsewhere stops within its tolerance, ~1e-5, of it)."""
    out = []
    for i in range(len(X)):
        refit = Clayton.fit(
            np.delete(X, i, axis=0), margins=[Weibull] * 2, init=model.params
        )
        out.append(statistic(refit))
    return np.array(out)


def test_bca_is_the_textbook_interval_of_the_refits(small):
    # Efron's BCa interval, from the model's own bootstrap refits and a
    # jackknife fitted here, by the textbook formula (_helpers), is
    # method="bca"'s, on the parameter, a measure and a joint probability.
    X, model = small
    kw = dict(n_boot=200, random_state=4)
    refits = model._refits(**kw).models
    point = np.array([[8.0, 15.0]])
    statistics = {
        "theta": (
            lambda m: m.params[0],
            lambda: model.param_cb("theta", **kw),
        ),
        "tau": (
            lambda m: float(m.kendall_tau()),
            lambda: model.kendall_tau_cb(**kw),
        ),
        "sf": (
            lambda m: float(m.sf(point)[0]),
            lambda: model.cb(point, **kw)[0],
        ),
    }
    for name, (statistic, bca) in statistics.items():
        kw["method"] = "bca"
        expected = textbook_bca(
            [statistic(m) for m in refits],
            statistic(model),
            _leave_one_out(X, model, statistic),
        )
        np.testing.assert_allclose(bca(), expected, rtol=1e-6, err_msg=name)
        kw.pop("method")


def test_bca_moves_a_skewed_interval_the_way_its_bias_goes(small):
    # On 40 rows theta's refits are skewed: 0.565 of them above the
    # estimate (its bias correction z0 < 0, as the textbook formula reads
    # it), so BCa reads both ends at lower levels than the percentile
    # interval does, and moves the interval down, by more than rounding.
    _, model = small
    kw = dict(n_boot=200, random_state=4)
    draws = np.array([m.params[0] for m in model._refits(**kw).models])
    assert np.mean(draws > model.params[0]) > 0.55
    pct = model.param_cb("theta", method="bootstrap", **kw)
    bca = model.param_cb("theta", method="bca", **kw)
    assert bca[0] < pct[0] - 0.05 and bca[1] < pct[1] - 0.05


def test_bca_is_near_the_percentile_interval_of_a_symmetric_statistic():
    # A Gaussian copula's rho at 0 on 150 rows: its bootstrap distribution
    # is near symmetric and unbiased, so BCa's corrections are small.
    X = Gaussian.from_params([0.0], WEIBULL_MARGINS).random(
        150, random_state=5
    )
    model = Gaussian.fit(X, margins=[Weibull, Weibull])
    kw = dict(n_boot=200, random_state=6)
    pct = model.param_cb("rho", method="bootstrap", **kw)
    bca = model.param_cb("rho", method="bca", **kw)
    assert np.all(np.abs(bca - pct) < 0.1 * (pct[1] - pct[0]))


def test_bca_contract(small):
    _, model = small
    kw = dict(method="bca", n_boot=60, random_state=7)
    two = model.param_cb("theta", alpha_ci=0.2, **kw)
    lower = model.param_cb("theta", alpha_ci=0.1, bound="lower", **kw)
    upper = model.param_cb("theta", alpha_ci=0.1, bound="upper", **kw)
    # the one-sided bounds at alpha are the two-sided ends at 2 alpha
    np.testing.assert_array_equal(np.r_[lower, upper], two)
    assert lower.shape == (1,) and two.shape == (2,)
    assert np.all(
        np.diff(np.r_[model.param_cb("theta", alpha_ci=0.05, **kw)]) > 0
    )
    # wider at a higher level, and the estimate inside
    wide = model.param_cb("theta", alpha_ci=0.05, **kw)
    assert wide[0] <= two[0] and wide[1] >= two[1]
    assert two[0] < model.params[0] < two[1]
    # shapes: one row per point, and the same seed the same bounds
    pts = np.array([[5.0, 15.0], [10.0, 20.0], [14.0, 12.0]])
    assert model.cb(pts, **kw).shape == (3, 2)
    assert model.cb(pts, bound="upper", **kw).shape == (3,)
    np.testing.assert_array_equal(model.cb(pts, **kw), model.cb(pts, **kw))
    fresh = Clayton.fit(small[0], margins=[Weibull, Weibull])
    np.testing.assert_array_equal(fresh.cb(pts, **kw), model.cb(pts, **kw))
    with pytest.raises(ValueError, match="alpha_ci"):
        model.param_cb("theta", alpha_ci=1.5, **kw)
    with pytest.raises(ValueError, match="n_boot"):
        model.param_cb("theta", method="bca", n_boot=1)


def test_bca_counts_the_refits_it_left_out(small, monkeypatch):
    # A refit that fails is left out of the bootstrap and of the
    # jackknife, each counted in one warning; the bound is from the rest.
    X, _ = small
    model = Clayton.fit(X, margins=[Weibull, Weibull])
    fit = type(model.copula).fit
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] % 5 == 0:
            raise ValueError("a refit that fails")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(type(model.copula), "fit", flaky)
    with pytest.warns(Warning) as record:
        out = model.param_cb("theta", method="bca", n_boot=40, random_state=8)
    messages = " ".join(str(w.message) for w in record)
    assert "of the 40 bootstrap refits" in messages
    assert "jackknife refits (one unit left out) failed" in messages
    assert np.isfinite(out).all()


def test_bca_with_too_few_refits_is_nan_and_warned(small, monkeypatch):
    X, _ = small
    model = Clayton.fit(X, margins=[Weibull, Weibull])
    fit = type(model.copula).fit
    calls = {"n": 0}

    def all_but_one(self, *args, **kwargs):
        # (the first refit is the bootstrap's; the rest fail)
        calls["n"] += 1
        if calls["n"] > 1:
            raise ValueError("a refit that fails")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(type(model.copula), "fit", all_but_one)
    with pytest.warns(Warning, match="at least 2"):
        out = model.param_cb("theta", method="bca", n_boot=5, random_state=9)
    assert np.isnan(out).all()


def test_issue_1907_a_restored_model_names_the_method_and_wald(small):
    # A model restored from a dictionary keeps no data: method="bca" and
    # method="bootstrap" refuse naming the method given and the Wald bound,
    # which the saved covariance gives on the same restored model.
    _, model = small
    restored = CopulaModel.from_dict(model.to_dict())
    calls = {
        "param_cb": lambda kw: restored.param_cb("theta", **kw),
        "cb": lambda kw: restored.cb(PTS, **kw),
        "kendall_tau_cb": lambda kw: restored.kendall_tau_cb(**kw),
        "spearman_rho_cb": lambda kw: restored.spearman_rho_cb(**kw),
    }
    for name, call in calls.items():
        for method in ("bca", "bootstrap"):
            with pytest.raises(ValueError) as err:
                call({"method": method})
            said = str(err.value)
            assert said.startswith(f"method='{method}' refits"), said
            assert "method='wald'" in said and "restored" in said, name
            assert said.endswith(f"for method='{method}'."), said
        assert np.all(np.isfinite(call({"method": "wald"}))), name
    # saved without its covariance, it has no Wald bound to name: refit
    d = model.to_dict()
    del d["covariance"]
    bare = CopulaModel.from_dict(d)
    with pytest.raises(ValueError, match="method='bca'") as err:
        bare.param_cb("theta", method="bca")
    assert "refit the model to its data for method='bca'." in str(err.value)
    assert "Use method='wald'" not in str(err.value)
    # with non-parametric margins the saved (rank) covariance gives the
    # parameter's Wald bound but not a joint probability's: cb names none
    X, _ = small
    ranks = Clayton.fit(X, margins=[KaplanMeier, KaplanMeier])
    restored = CopulaModel.from_dict(ranks.to_dict())
    assert np.all(np.isfinite(restored.param_cb("theta")))
    with pytest.raises(ValueError, match="method='wald'") as err:
        restored.param_cb("theta", method="bca")
    assert "Use method='wald'" in str(err.value)
    with pytest.raises(ValueError, match="non-parametric margin") as err:
        ranks.cb(PTS)
    assert "Use the case bootstrap" in str(err.value)
    with pytest.raises(ValueError, match="non-parametric margin") as err:
        restored.cb(PTS)
    assert "Refit the model to its data" in str(err.value)
    assert "Use the case bootstrap" not in str(err.value)
    for method in ("bca", "bootstrap"):
        with pytest.raises(ValueError, match=f"method='{method}' ref") as err:
            restored.cb(PTS, method=method)
        assert "Use method='wald'" not in str(err.value)
        assert "unavailable here too" in str(err.value)
    # a model built from its parameters names the method too
    given = Clayton.from_params([2.0], WEIBULL_MARGINS)
    for method in ("bca", "bootstrap"):
        with pytest.raises(ValueError, match="`from_params`") as err:
            given.param_cb("theta", method=method)
        assert str(err.value).startswith(f"method='{method}' refits")


def test_issue_1907_failed_jackknife_refits_warned_on_each_bound(
    small, monkeypatch
):
    # The jackknife's refits are kept on the model and read by every BCa
    # bound of it: a bound on a measure after one on the parameter, and
    # the same bound again, each say how many of them failed.
    X, _ = small
    model = Clayton.fit(X, margins=[Weibull, Weibull])
    fit = type(model.copula).fit
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] % 5 == 0:
            raise ValueError("a refit that fails")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(type(model.copula), "fit", flaky)
    kw = dict(method="bca", n_boot=40, random_state=8)
    bounds = (
        lambda: model.param_cb("theta", **kw),
        lambda: model.kendall_tau_cb(**kw),
        lambda: model.param_cb("theta", **kw),
    )
    said = []
    for bound in bounds:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bound()
        said.append(
            [
                str(w.message)
                for w in caught
                if "jackknife refits (one unit left out)" in str(w.message)
            ]
        )
    assert len(said[0]) == 1 and said[1] == said[0] and said[2] == said[0]


def test_bca_refusals_are_unchanged_where_the_model_has_no_bootstrap():
    given = Clayton.from_params([2.0], WEIBULL_MARGINS)
    with pytest.raises(ValueError, match="`from_params`"):
        given.param_cb("theta", method="bca")
    with pytest.raises(ValueError, match=r"has no exact bound"):
        given.param_cb("theta", method="exact")


def test_1900_the_likelihood_at_the_estimate_is_evaluated_once():
    # (a Hessian's second differences ask for it twice per entry)
    from surpyval.multivariate.parametric.copula._inference import _neg_ll_in

    base, calls = np.array([0.5, 7.0, 2.0]), []

    def rows(vector):
        calls.append(vector.copy())
        return -np.array([1.0, 3.0]) * np.sum((vector - 1.0) ** 2)

    f = _neg_ll_in(rows, base, np.array([0, 2]), np.array([1.0, 2.0]))
    first = f(np.array([0.5, 2.0]))
    assert f(np.array([0.5, 2.0])) == first == 7.0 * (0.25 + 36.0 + 1.0)
    assert len(calls) == 1
    assert f(np.array([0.5, 3.0])) == 7.0 * (0.25 + 36.0 + 4.0)
    assert len(calls) == 2


def _no_tail_dependence(seed, d, rho, censored):
    """50 rows of a Gaussian copula with LogNormal margins, on which the t
    copula's ``nu`` runs off."""
    rng = np.random.default_rng([seed, d, 77])
    z = rng.normal(size=(50, d))
    z[:, 1] = rho * z[:, 0] + (1 - rho * rho) ** 0.5 * z[:, 1]
    x = np.exp(0.4 * z + 2).round(4)
    c = (rng.uniform(size=x.shape) < 0.15).astype(int) if censored else None
    return x, c


@pytest.mark.parametrize(
    "seed, d, rho, censored, how",
    [
        # nu ends at 1.2e17: every standard error was nan
        (7, 2, 0.8, True, "MLE"),
        # nu ends at 1.6e16: rho's was 0.0261, for 0.0334
        (7, 2, 0.8, True, "IFM"),
        (3, 3, 0.8, True, "IFM"),
    ],
)
def test_a_nu_that_ran_off_leaves_the_others_their_covariance(
    seed, d, rho, censored, how
):
    # The likelihood no longer depends on nu, so the correlations and the
    # margins have the Gaussian copula's covariance, and nu has none.
    x, c = _no_tail_dependence(seed, d, rho, censored)
    margins = [sp.LogNormal] * d
    with pytest.warns(UserWarning, match="nu grows without bound"):
        model = StudentT.fit(x, c=c, margins=margins, how=how)
    assert model.maximum == "no finite maximum" and model.params[-1] > 1e9
    limit = Gaussian.fit(x, c=c, margins=margins, how=how)
    k = len(limit.params)
    point = np.full((1, d), 6.0)
    with pytest.warns(UserWarning, match="No variance for 'nu'") as said:
        cov = model.covariance(margins=True)
    assert len(said) == 1 and said[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bounds = model.param_cb("rho" if d == 2 else "rho_0_1")
        joint = model.cb(point)
        tau = model.kendall_tau_cb() if d == 2 else None
    assert np.isnan(cov[k]).all() and np.isnan(cov[:, k]).all()
    others = np.delete(np.delete(cov, k, axis=0), k, axis=1)
    expected = limit.covariance(margins=True)
    scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
    np.testing.assert_allclose(others / scale, expected / scale, atol=1e-3)
    np.testing.assert_allclose(
        bounds, limit.param_cb(limit.parameter_names[0]), atol=1e-3
    )
    np.testing.assert_allclose(joint, limit.cb(point), atol=1e-3)
    if tau is not None:
        assert np.isfinite(tau).all()
    with pytest.warns(RuntimeWarning, match="'nu' is undefined: it ran") as w:
        assert np.isnan(model.param_cb("nu")).all()
    assert len(w) == 1 and w[0].filename == __file__
    assert ("and `how='MLE'` has" in str(w[0].message)) == (how == "IFM")


def test_only_a_nu_that_ran_off_is_held():
    margins = [sp.LogNormal] * 3
    given = [sp.LogNormal.from_params([2.0, 0.4])] * 3
    nd3 = StudentT.from_params([0.2, 0.1, 0.3, 5.0], given).copula
    assert nd3._run_off([0.2, 0.1, 0.3, 1e8]).tolist() == [False] * 4
    assert nd3._run_off([0.2, 0.1, 0.3, 1e10]).tolist() == [False] * 3 + [True]
    assert not StudentT._run_off([0.2, 300.0]).any()
    assert not Clayton._run_off([1e12]).any()
    x, _ = _no_tail_dependence(7, 3, 0.5, False)
    vine = Vine.fit(
        x, margins=margins, families=[[StudentT, Clayton], [StudentT]]
    )
    params = np.array([0.1, 1e10, 2.0, 0.1, 4.0])
    assert vine.copula._run_off(params).tolist() == [False, True] + [False] * 3


def test_a_nu_that_ran_off_leaves_the_rank_based_variance():
    x, _ = _no_tail_dependence(1, 2, -0.4, False)
    margins = [KaplanMeier] * 2
    with pytest.warns(UserWarning, match="nu grows without bound"):
        model = StudentT.fit(x, margins=margins)
    limit = Gaussian.fit(x, margins=margins)
    with pytest.warns(UserWarning, match="No variance for 'nu'"):
        se = model.standard_errors()
    np.testing.assert_allclose(se[0], limit.standard_errors()[0], rtol=1e-3)
    assert np.isnan(se[1])


def test_a_vine_names_the_pairs_whose_nu_ran_off():
    # The vine's fit does not say so, and its maximum is "not proven"
    x, _ = _no_tail_dependence(3, 3, 0.8, False)
    vine = Vine.fit(
        x,
        margins=[sp.LogNormal] * 3,
        families=[[StudentT] * 2, [StudentT]],
    )
    off = vine.copula._run_off(vine.params)
    assert off[1::2].any() and not off[::2].any()
    with pytest.warns(UserWarning, match="No variance for") as said:
        se = vine.standard_errors()
    assert len(said) == 1 and said[0].filename == __file__
    message = str(said[0].message)
    for name, gone, value in zip(vine.parameter_names, off, se):
        assert (repr(name) in message) == gone == np.isnan(value)


def test_the_bootstrap_gives_no_variance_to_a_nu_that_ran_off():
    # nu's was that of the few refits where it did not (or 1.9e31, in a
    # vine), and rho's came from those few too: 0.017, for a Wald 0.037.
    x, _ = _no_tail_dependence(7, 2, 0.8, False)
    margins = [sp.LogNormal] * 2
    with pytest.warns(UserWarning, match="nu grows without bound"):
        model = StudentT.fit(x, margins=margins)
    limit = Gaussian.fit(x, margins=margins)
    ask = dict(method="bootstrap", n_boot=40, random_state=0)
    with pytest.warns(UserWarning, match="No variance for 'nu'") as said:
        cov = model.covariance(margins=True, **ask)
    named = [w for w in said if "No variance" in str(w.message)]
    assert len(named) == 1 and named[0].filename == __file__
    assert np.isnan(cov[1]).all() and np.isnan(cov[:, 1]).all()
    # The same resamples, each refitted: the margins' part is the same
    others = np.delete(np.delete(cov, 1, axis=0), 1, axis=1)
    expected = limit.covariance(margins=True, **ask)
    np.testing.assert_allclose(others[1:, 1:], expected[1:, 1:], rtol=1e-6)
    assert np.sqrt(others[0, 0] / expected[0, 0]) == pytest.approx(1, abs=0.2)


def test_the_bootstrap_covariance_leaves_out_what_ran_off():
    from types import SimpleNamespace

    from surpyval.multivariate.parametric.copula._bootstrap import Refits

    def covariance(rows, finite, *run_off):
        models = [
            SimpleNamespace(
                _parameter_layout=lambda row=row: SimpleNamespace(
                    values=row, run_off=row > 1e9
                )
            )
            for row in rows
        ]
        refits = Refits(models, np.array(finite), len(rows), 0, 0, 0)
        return refits.covariance(np.array(run_off))

    # rho, nu, and another pair's nu
    rows = np.array(
        [
            [0.1, 4.0, 1.0],
            [0.4, 6.0, 3.0],
            [0.2, 1e14, 2.0],
            [0.3, 1e13, 1e14],
            [0.9, 5.0, 9.0],
        ]
    )
    finite = [True, True, False, True, False]
    # No nu ran off in the fit: the refits where one did are left out
    cov = covariance(rows, finite, False, False, False)
    np.testing.assert_array_equal(cov, np.cov(rows[:2], rowvar=False))
    # The first did: those refits are as good as the others, but for one
    # where the second, inside in the fit, ran off
    cov = covariance(rows, finite, False, True, False)
    assert np.isnan(cov[1]).all() and np.isnan(cov[:, 1]).all()
    want = np.cov(rows[:3, [0, 2]], rowvar=False)
    np.testing.assert_allclose(cov[np.ix_([0, 2], [0, 2])], want)
    # Fewer than two refits left
    assert np.isnan(covariance(rows[2:4], [True] * 2, *[False] * 3)).all()

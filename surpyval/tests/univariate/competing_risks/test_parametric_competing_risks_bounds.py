"""The likelihood-ratio and bootstrap bounds of ``ParametricCompetingRisks``
on a cause's cumulative incidence, the all-cause functions and the
restricted mean time lost (#1635), each against its textbook definition:

- the likelihood-ratio bound is the set of values whose profile deviance
  over every cause's parameters is within the chi-squared critical value
  (Cox & Hinkley 1974 §9.3; Meeker & Escobar 1998 §8.3). With exponential
  causes the profile is a closed form: the all-cause hazard's is the
  one-sample exponential deviance ``2d(r - 1 - log r)``, solved by the
  Lambert W function, and the cumulative incidence's and the time lost's
  are one-dimensional (the causes' rates are the all-cause rate and the
  share of failures, Kalbfleisch & Prentice 2002 §8.2);
- with one cause, the model is the univariate fit: its bounds are the
  univariate likelihood-ratio bounds on ``ff`` and on ``tau - rmst``;
- with Weibull causes, the deviance at each end, found by an independent
  constrained maximisation (SLSQP), is the critical value;
- the bootstrap is the percentile interval of the model refitted to
  multinomial resamples of the units (Efron & Tibshirani 1993 ch. 13),
  with a cause that has no failure in a resample at its limit (a
  cumulative hazard of 0).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.special import lambertw
from scipy.stats import chi2

import surpyval as sp
from surpyval._bootstrap import percentile_interval
from surpyval.univariate.competing_risks import ParametricCompetingRisks
from surpyval.utils.rng import as_generator

X = np.arange(1.0, 17.0)
E = np.array(["a", "b", "a", None, "a", "b", "a", "b"] * 2, dtype=object)
CRIT = float(chi2.ppf(0.95, 1))


def _fit(x=X, e=E, dist=sp.Exponential, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ParametricCompetingRisks.fit(x, e, dist=dist, **kw)


@pytest.fixture(scope="module")
def expo():
    return _fit()


# -- the exponential closed forms ------------------------------------------
# d failures (d_a, d_b by cause) in a total time T on test: the rates'
# estimates are d_k / T, and the log-likelihood in the all-cause rate L
# and the share p of cause a is d_a log p + d_b log(1 - p) + d log L - L T.
D_A = float(np.sum(E == "a"))
D_B = float(np.sum(E == "b"))
D = D_A + D_B
T = float(X.sum())


def _loglik(p, L):
    return D_A * np.log(p) + D_B * np.log1p(-p) + D * np.log(L) - L * T


LL_HAT = _loglik(D_A / D, D / T)


def _profile_deviance(psi_of, value):
    """The profile deviance of ``psi_of(p, L) = value`` (increasing in p):
    p solved for at each L, the log-likelihood maximised over log L."""

    def neg(logL):
        L = np.exp(logL)
        lo, hi = 1e-15, 1 - 1e-15
        if not psi_of(lo, L) < value < psi_of(hi, L):
            return 1e10
        # psi_of is linear in p for the CIF and the time lost
        p = value / psi_of(1.0, L)
        return -_loglik(p, L)

    res = minimize_scalar(
        neg,
        bracket=(np.log(D / T) - 1, np.log(D / T)),
        tol=1e-12,
    )
    return 2.0 * (LL_HAT + res.fun)


def test_exponential_all_cause_hazard_is_the_lambert_w_closed_form(expo):
    # 2d (r - 1 - log r) = c at r = L / L_hat: r = -W_k(-exp(-1 - c/2d)),
    # the principal branch below the estimate and the -1 branch above.
    t = np.array([2.0, 5.0, 10.0])
    arg = -np.exp(-1.0 - CRIT / (2.0 * D))
    r = np.array([-lambertw(arg, 0).real, -lambertw(arg, -1).real])
    expected = (D / T) * t[:, None] * r[None, :]
    np.testing.assert_allclose(
        expo.cb(t, on="Hf", method="lr"), expected, rtol=1e-6
    )
    np.testing.assert_allclose(
        expo.cb(t, on="sf", method="lr"), np.exp(-expected[:, ::-1]), rtol=1e-6
    )
    np.testing.assert_allclose(
        expo.cb(t, on="ff", method="lr"),
        -np.expm1(-expected),
        rtol=1e-6,
    )


@pytest.mark.parametrize("t", [3.0, 12.0])
def test_exponential_cif_bound_is_on_the_profile_deviance(expo, t):
    # CIF_a(t) = p (1 - exp(-L t)); at each end the profile deviance is
    # the critical value, and halfway to the estimate it is below it.
    lo, hi = expo.cb(t, "a", method="lr")
    F = float(expo.cif(t, "a"))
    assert lo < F < hi

    def cif(p, L):
        return p * -np.expm1(-L * t)

    for end in (lo, hi):
        assert _profile_deviance(cif, end) == pytest.approx(CRIT, abs=1e-5)
        assert _profile_deviance(cif, 0.5 * (end + F)) < CRIT - 0.5


def test_exponential_rmtl_bound_is_on_the_profile_deviance(expo):
    # RMTL_a(tau) = p (tau - (1 - exp(-L tau)) / L).
    tau = 8.0
    res = expo.rmtl("a", tau=tau, method="lr")
    assert res["lower"] < res["rmtl"] < res["upper"]
    # (the estimate and its standard error are the Wald fit's)
    wald = expo.rmtl("a", tau=tau)
    assert res["rmtl"] == wald["rmtl"] and res["se"] == wald["se"]

    def rmtl(p, L):
        return p * (tau + np.expm1(-L * tau) / L)

    assert rmtl(D_A / D, D / T) == pytest.approx(res["rmtl"], rel=1e-8)
    for end in (res["lower"], res["upper"]):
        assert _profile_deviance(rmtl, end) == pytest.approx(CRIT, abs=1e-5)


def test_one_sided_bound_is_the_end_of_the_two_sided_at_twice_alpha(expo):
    t = np.array([3.0, 9.0])
    two = expo.cb(t, "a", alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(
        expo.cb(t, "a", bound="lower", method="lr"), two[:, 0], rtol=1e-6
    )
    np.testing.assert_allclose(
        expo.cb(t, "a", bound="upper", method="lr"), two[:, 1], rtol=1e-6
    )
    sf = expo.cb(t, on="sf", alpha_ci=0.1, method="lr")
    np.testing.assert_allclose(
        expo.cb(t, on="sf", bound="lower", method="lr"), sf[:, 0], rtol=1e-6
    )


def test_where_nothing_can_have_failed_the_bound_is_the_estimate(expo):
    for method in ("lr", "bootstrap"):
        kw = {"n_boot": 10, "random_state": 0} if method == "bootstrap" else {}
        np.testing.assert_array_equal(
            expo.cb([0.0], "a", method=method, **kw), [[0.0, 0.0]]
        )
        np.testing.assert_array_equal(
            expo.cb([0.0], on="sf", method=method, **kw), [[1.0, 1.0]]
        )
        res = expo.rmtl("a", tau=0.0, method=method, **kw)
        assert res["lower"] == res["upper"] == 0.0
    assert expo.cb([], "a", method="lr").shape == (0, 2)


# -- one cause: the univariate fit -----------------------------------------
def test_one_cause_is_the_univariate_likelihood_ratio_bound():
    x = X
    e = np.where(E == None, None, "fail").astype(object)  # noqa: E711
    c = np.where(E == None, 1, 0)  # noqa: E711
    model = _fit(x, e, dist=sp.Weibull)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uni = sp.Weibull.fit(x=x, c=c)
    t = np.array([3.0, 10.0])
    np.testing.assert_allclose(
        model.cb(t, "fail", method="lr"),
        uni.cb(t, on="ff", method="lr"),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        model.cb(t, on="sf", method="lr"),
        uni.cb(t, on="sf", method="lr"),
        rtol=1e-5,
    )
    # The time lost is tau less the restricted mean survival time.
    tau = 10.0
    res = model.rmtl("fail", tau=tau, method="lr")
    lo, hi = uni.rmst_cb(tau, method="lr")
    assert res["lower"] == pytest.approx(tau - hi, rel=1e-5)
    assert res["upper"] == pytest.approx(tau - lo, rel=1e-5)


# -- Weibull causes: the definition, by an independent search --------------
def test_weibull_cif_bound_is_where_the_constrained_deviance_is_crit():
    # The Weibull log-likelihood written out, each cause's failures
    # observed and every other row right censored, maximised by SLSQP
    # with the cumulative incidence held at each end.
    model = _fit(dist=sp.Weibull)
    t = 5.0
    lo, hi = model.cb(t, "a", method="lr")
    theta_hat = model._estimates()

    def nll(v):
        total = 0.0
        for k, (alpha, beta) in zip(model.causes, np.exp(v).reshape(2, 2)):
            z = X / alpha
            mine = E == k
            total -= np.sum(
                np.log(beta / alpha) + (beta - 1) * np.log(z[mine])
            )
            total += np.sum(z**beta)
        return total

    nll_hat = nll(np.log(theta_hat))
    assert nll_hat == pytest.approx(model.neg_ll(), rel=1e-12)

    def cif(v):
        return float(model.with_params(np.exp(v)).cif(t, "a"))

    def deviance(value):
        res = minimize(
            nll,
            np.log(theta_hat),
            method="SLSQP",
            constraints=[
                {"type": "eq", "fun": lambda v: (cif(v) - value) / value}
            ],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        assert res.success, res.message
        return 2.0 * (res.fun - nll_hat)

    for end in (lo, hi):
        assert deviance(end) == pytest.approx(CRIT, abs=2e-3)


# -- the bootstrap ---------------------------------------------------------
def _refits_by_hand(x, e, n_boot, seed, dist=sp.Exponential):
    """The model refitted to each multinomial resample of the units, as
    the docstring says it is drawn; ``None`` for a resample with no
    failure of cause ``"b"``."""
    rng = as_generator(seed)
    out = []
    for _ in range(n_boot):
        drawn = rng.multinomial(x.size, np.full(x.size, 1.0 / x.size))
        keep = drawn > 0
        if not np.any(e[keep] == "b"):
            out.append(None)
            continue
        out.append(_fit(x[keep], e[keep], dist=dist, n=drawn[keep]))
    return out


def test_bootstrap_is_the_percentile_interval_of_the_refits(expo):
    t = np.array([3.0, 9.0])
    by_hand = _refits_by_hand(X, E, 40, 7)
    assert all(m is not None for m in by_hand)
    cif = np.array([m.cif(t, "a") for m in by_hand])
    sf = np.array([m.sf(t) for m in by_hand])
    np.testing.assert_allclose(
        expo.cb(t, "a", method="bootstrap", n_boot=40, random_state=7),
        percentile_interval(cif, 0.05),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        expo.cb(
            t,
            on="sf",
            bound="upper",
            method="bootstrap",
            n_boot=40,
            random_state=7,
        ),
        percentile_interval(sf, 0.05, "upper"),
        rtol=1e-6,
    )
    rmtl = np.array([[m._rmtl_at("b", 8.0)] for m in by_hand])
    res = expo.rmtl(
        "b", tau=8.0, method="bootstrap", n_boot=40, random_state=7
    )
    np.testing.assert_allclose(
        [res["lower"], res["upper"]],
        percentile_interval(rmtl, 0.05)[0],
        rtol=1e-6,
    )


def test_bootstrap_keeps_a_cause_with_no_failure_at_its_limit():
    # Cause b fails once in 12 units, so about a third of the resamples
    # have no failure of it: its likelihood is then highest as its hazard
    # runs to 0, so the refit is kept there (its cumulative incidence 0,
    # cause a's that of cause a alone), and counted in the warning.
    x = np.arange(1.0, 13.0)
    e = np.array(["a"] * 5 + ["b"] + ["a"] * 4 + [None] * 2, dtype=object)
    model = _fit(x, e)
    t = np.array([4.0])
    with pytest.warns(UserWarning, match="no finite maximum") as record:
        band = model.cb(t, "b", method="bootstrap", n_boot=60, random_state=2)
    by_hand = _refits_by_hand(x, e, 60, 2)
    at_limit = sum(m is None for m in by_hand)
    assert 10 < at_limit < 40
    message = " ".join(str(w.message) for w in record)
    assert str(at_limit) in message
    cif_b = np.array([[0.0] if m is None else m.cif(t, "b") for m in by_hand])
    np.testing.assert_allclose(band, percentile_interval(cif_b, 0.05))
    assert band[0, 0] == 0.0
    # Cause a's cumulative incidence there is that of cause a alone.
    alone = _alone(x, e, 60, 2, t)
    cif_a = np.array(
        [
            alone[i] if m is None else m.cif(t, "a")
            for i, m in enumerate(by_hand)
        ]
    )
    np.testing.assert_allclose(
        model.cb(t, "a", method="bootstrap", n_boot=60, random_state=2),
        percentile_interval(cif_a, 0.05),
        rtol=1e-6,
    )


def _alone(x, e, n_boot, seed, t):
    """Cause a's failure probability fitted alone to each resample (its
    cumulative incidence where cause b is at its limit)."""
    rng = as_generator(seed)
    out = []
    for _ in range(n_boot):
        drawn = rng.multinomial(x.size, np.full(x.size, 1.0 / x.size))
        keep = drawn > 0
        c = np.where(e[keep] == "a", 0, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sp.Exponential.fit(x[keep], c=c, n=drawn[keep])
        out.append(np.asarray(fit.ff(t), dtype=float))
    return out


# -- refusals --------------------------------------------------------------
def test_a_model_without_its_data_refuses_and_says_what_to_use():
    built = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Weibull.from_params([10.0, 2.0]),
            "b": sp.Weibull.from_params([15.0, 1.0]),
        }
    )
    with pytest.raises(
        ValueError, match="method='lr'.*built from parameters.*\\.fit\\.$"
    ):
        built.cb(5.0, "a", method="lr")
    with pytest.raises(ValueError, match="method='bootstrap'.*from_fitted"):
        built.cb(5.0, "a", method="bootstrap")
    # (no covariance either: no other method is named, only the refit)
    with pytest.raises(ValueError, match="ParametricCompetingRisks.fit\\.$"):
        built.rmtl("a", tau=5.0, method="bootstrap")


def test_from_fitted_causes_profile_their_own_likelihoods(expo):
    # The causes' own fits, assembled: the same likelihood, so the same
    # likelihood-ratio bound; no rows to resample.
    built = ParametricCompetingRisks.from_fitted(dict(expo.models))
    np.testing.assert_allclose(
        built.cb(5.0, "a", method="lr"), expo.cb(5.0, "a", method="lr")
    )
    with pytest.raises(
        ValueError,
        match="no rows to resample.*method='wald' or method='lr'",
    ):
        built.cb(5.0, "a", method="bootstrap")


def test_weighted_causes_refuse_the_likelihood_ratio():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.Exponential.fit(
            X, c=np.where(E == "a", 0, 1), w=np.linspace(0.5, 1.5, X.size)
        )
        b = sp.Exponential.fit(X, c=np.where(E == "b", 0, 1))
    built = ParametricCompetingRisks.from_fitted({"a": a, "b": b})
    with pytest.raises(ValueError, match="sampling weights.*method='wald'"):
        built.cb(5.0, "a", method="lr")


def test_exact_is_refused_by_name(expo):
    # (method="bca" is offered: the BCa tests below)
    with pytest.raises(ValueError, match="no exact bound"):
        expo.cb(5.0, "a", method="exact")
    with pytest.raises(ValueError, match="method"):
        expo.rmtl("a", tau=5.0, method="exact")


def test_a_fixed_parameter_of_an_offset_cause_is_the_one_held():
    # An offset Weibull with its shape fixed: its param_map puts gamma at
    # 0, so the fixed shape is index 2 there but row 1 of its covariance
    # (alpha, beta). The bound holds the shape (and the offset, which no
    # row holds) and profiles cause a's scale and cause b's rate: at each
    # end of the all-cause H(t), maximised over those two by an
    # independent search, the deviance is the critical value.
    ca = np.where(E == "a", 0, 1)
    cb_ = np.where(E == "b", 0, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ma = sp.Weibull.fit(X, c=ca, offset=True, fixed={"beta": 2.0})
        mb = sp.Exponential.fit(X, c=cb_)
    model = ParametricCompetingRisks.from_fitted({"a": ma, "b": mb})
    t = 8.0
    lo, hi = model.cb(t, on="Hf", method="lr")
    gamma = ma.gamma
    obs_a, obs_b = ca == 0, cb_ == 0

    def nll(v):
        alpha, rate = np.exp(v)
        z = (X - gamma) / alpha
        out = -np.sum(np.log(2.0 / alpha) + np.log(z[obs_a])) + np.sum(z**2)
        return out - np.sum(obs_b) * np.log(rate) + rate * X.sum()

    v_hat = np.log([ma.params[0], mb.params[0]])
    nll_hat = nll(v_hat)
    assert nll_hat == pytest.approx(ma.neg_ll() + mb.neg_ll(), rel=1e-10)

    def H(v):
        alpha, rate = np.exp(v)
        return ((t - gamma) / alpha) ** 2 + rate * t

    for end in (lo, hi):
        res = minimize(
            nll,
            v_hat,
            method="SLSQP",
            constraints=[{"type": "eq", "fun": lambda v: H(v) / end - 1}],
            options={"ftol": 1e-13, "maxiter": 500},
        )
        assert 2 * (res.fun - nll_hat) == pytest.approx(CRIT, abs=1e-3)


def test_a_resample_with_failures_of_unknown_cause_and_none_of_a_cause():
    # A joint fit with a window of unknown cause: a resample without
    # cause b's failures but with that window has no estimate of b at its
    # limit (the window's probability depends on b's hazard), so it is
    # left out, not kept at H_b = 0. Without any window, a resample with
    # no failure at all is every cause at its limit.
    from surpyval.univariate.competing_risks.parametric import _bounds
    from surpyval.utils.no_maximum import NoFiniteMaximumError

    x = np.array(
        [[1, 1], [2, 2], [3, 3], [4, 4], [2, 5], [6, 6], [7, 7], [8, 8]],
        dtype=float,
    )
    e = np.array(["a", "b", "a", "b", None, "a", "b", None], dtype=object)
    c = np.array([0, 0, 0, 0, 2, 0, 0, 1])
    model = _fit(x, e, c=c)
    counts = np.array([1, 0, 1, 0, 1, 1, 0, 1])
    with pytest.raises(NoFiniteMaximumError, match="unknown cause"):
        _bounds.refit_rows(model, counts)
    gone = _bounds.refit_rows(model, np.array([0, 0, 0, 0, 0, 0, 0, 3]))
    assert gone.model is None and gone.maximum == "no finite maximum"


# -- the BCa interval of the case bootstrap --------------------------------
X40 = np.arange(1.0, 41.0)
E40 = np.tile(E[:8], 5)


def test_bca_is_the_textbook_interval_of_the_refits():
    # Efron's BCa interval (_helpers.textbook_bca), from the public fits
    # to the resamples drawn here and a jackknife fitted here (each unit
    # left out), is method="bca"'s: on a cause's incidence, the all-cause
    # sf and the time lost to a cause.
    from surpyval.tests._helpers import textbook_bca

    model = _fit(X40, E40)
    by_hand = _refits_by_hand(X40, E40, 200, 9)
    assert all(m is not None for m in by_hand)
    jack = [_fit(np.delete(X40, i), np.delete(E40, i)) for i in range(40)]
    kw = dict(method="bca", n_boot=200, random_state=9)
    statistics = (
        ("two-sided", lambda m: m.cif(6.0, "a"), {"event": "a"}),
        ("upper", lambda m: m.sf(12.0), {"on": "sf"}),
    )
    for side, statistic, how in statistics:
        expected = textbook_bca(
            [float(np.ravel(statistic(m))[0]) for m in by_hand],
            float(np.ravel(statistic(model))[0]),
            [float(np.ravel(statistic(m))[0]) for m in jack],
            bound=side,
        )
        got = model.cb(12.0 if "on" in how else 6.0, bound=side, **how, **kw)
        np.testing.assert_allclose(np.ravel(got), expected, rtol=1e-6)
    res = model.rmtl("b", tau=8.0, **kw)
    expected = textbook_bca(
        [m._rmtl_at("b", 8.0) for m in by_hand],
        model._rmtl_at("b", 8.0),
        [m._rmtl_at("b", 8.0) for m in jack],
    )
    np.testing.assert_allclose(
        [res["lower"], res["upper"]], expected, rtol=1e-6
    )


def test_bca_differs_from_the_percentile_interval():
    # On 16 units the incidence of cause b at 3 is small (0.06) and its
    # refits are skewed to the right: BCa and the percentile interval read
    # the same refits at different levels.
    model = _fit()
    kw = dict(n_boot=200, random_state=9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pct = model.cb(3.0, "b", method="bootstrap", **kw)
        bca = model.cb(3.0, "b", method="bca", **kw)
    assert not np.allclose(pct, bca)


def test_bca_contract():
    model = _fit(X40, E40)
    kw = dict(method="bca", n_boot=60, random_state=4)
    t = np.array([3.0, 8.0, 15.0])
    two = model.cb(t, "a", alpha_ci=0.2, **kw)
    lower = model.cb(t, "a", alpha_ci=0.1, bound="lower", **kw)
    upper = model.cb(t, "a", alpha_ci=0.1, bound="upper", **kw)
    assert two.shape == (3, 2) and lower.shape == (3,)
    np.testing.assert_array_equal(two, np.column_stack([lower, upper]))
    np.testing.assert_array_equal(two, model.cb(t, "a", alpha_ci=0.2, **kw))
    cif = model.cif(t, "a")
    assert np.all((two[:, 0] <= cif) & (cif <= two[:, 1]))
    for on in ("sf", "ff", "Hf"):
        assert model.cb(t, on=on, **kw).shape == (3, 2)
    with pytest.raises(ValueError, match="n_boot"):
        model.cb(t, "a", method="bca", n_boot=1)
    # a model with no rows refuses it, naming the Wald bound
    built = ParametricCompetingRisks.from_fitted(model.models)
    with pytest.raises(ValueError, match="method='wald'"):
        built.cb(5.0, "a", method="bca")


def test_issue_2167_lr_curve_searches_all_but_the_scales_ends(monkeypatch):
    # An estimate at the cause's own cif(inf) was read as certain, and
    # given as both bounds in silence. Only 0 and 1 (inf, on a cumulative
    # hazard) are left alone. The search is replaced by a stub returning a
    # known pair on the searched scale.
    from types import SimpleNamespace

    from scipy.special import expit, logit

    from surpyval.univariate.competing_risks.parametric import _bounds

    searched = []
    pair = np.array([logit(0.1), logit(0.3)])

    def profile(rebuild, region, psi, alpha_ci, side):
        searched.append(side)
        return pair if side == "two-sided" else pair[:1]

    monkeypatch.setattr(_bounds, "profile", profile)
    region = SimpleNamespace(
        params=np.array([1.0]),
        hess_inv=np.array([[0.01]]),
        _bounds=[(0, None)],
        _free=lambda: [0],
    )

    model = SimpleNamespace(
        with_params=lambda theta: float(theta[0]),
        covariance=lambda: region.hess_inv,
        _fit_rows={},
    )

    def curve(on, est, bound="two-sided", value_at=None):
        # (the values are known: they do not move with the parameter)
        known = np.array(est, dtype=float)
        return _bounds.lr_curve(
            model,
            region,
            on,
            known,
            value_at or (lambda m, j: known[j]),
            0.05,
            bound,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(
            curve("cif", [0.0, 0.4, 1.0]), [[0, 0], expit(pair), [1, 1]]
        )
        assert searched == ["two-sided"]
        lower = curve("cif", [0.2], bound="lower")
        np.testing.assert_allclose(lower, [0.1], rtol=1e-12)
        # On a cumulative hazard the stub's pair is on the log scale.
        np.testing.assert_allclose(
            curve("Hf", [0.2, np.inf]),
            [np.exp(pair), [np.inf, np.inf]],
            rtol=1e-12,
        )
    # An end that other parameters leave is not known, and one that the
    # search did not leave is not a bound: both say so.
    with pytest.warns(RuntimeWarning, match="estimate itself at 1 of the 2"):
        curve("cif", [0.0, 0.4], value_at=lambda m, j: abs(m - 1) / 10)
    pair[:] = logit(0.4)
    with pytest.warns(RuntimeWarning, match="narrow. Use method='bootstrap'"):
        curve("cif", [0.4], value_at=lambda m, j: 0.4 * m)
    # A model with no rows to resample is told of a bound it has
    model._fit_rows = None
    with pytest.warns(RuntimeWarning, match="narrow. Use method='wald'"):
        curve("cif", [0.4], value_at=lambda m, j: 0.4 * m)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.Exponential])
def test_issue_2167_a_bound_next_to_1_is_not_the_estimate(dist):
    # With one cause the incidence nears 1, and so do its bounds, which are
    # far from it as a share of what is left: no warning
    x = 10 * np.random.default_rng(3).weibull(1.5, 60)
    model = _fit(x, np.array(["a"] * 60, dtype=object), dist=dist)
    for left in (1e-9, 1e-10, 1e-11):
        t = float(model.models["a"].qf(1 - left))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = model.cb(t, "a", method="lr")
            sf = model.cb(t, on="sf", method="lr")
        np.testing.assert_allclose(1 - got[::-1], sf, rtol=1e-3, atol=1e-15)
        assert 1 - got[0] > 20 * left
    # Past where it is 1 to rounding, the lower end is 1 to 0.1% too
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(model.cb([200.0, 400.0], "a", method="lr") > 0.999)


def _ended_early(seed):
    """200 units nearly all ended by an early cause."""
    rng = np.random.default_rng(seed)
    a, c = 100 * rng.weibull(1.3, 200), 3 * rng.weibull(6, 200)
    e = np.where(a < c, "wear", "early").astype(object)
    return _fit(np.minimum(a, c), e, dist=sp.Weibull)


@pytest.mark.parametrize("seed", [5, 20])
def test_issue_2167_an_incidence_that_has_levelled_off_has_its_bounds(seed):
    # The incidence is level after about 4, so its bounds are too. At 50
    # they were the estimate itself, with no warning
    model = _ended_early(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        at_50 = model.cb(50.0, "wear", method="lr")
        at_8 = model.cb(8.0, "wear", method="lr")
    np.testing.assert_allclose(at_8, at_50, rtol=1e-6)
    assert at_50[0] < 0.7 * model.cif(50.0, "wear") < at_50[1] / 1.5


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_issue_2167_the_lr_bound_at_inf_is_the_shares(expo, bound):
    # With exponential causes the incidence at inf is the cause's share of
    # the failures, whose deviance is the binomial's (the total rate and
    # the share part the likelihood)
    from scipy.optimize import brentq

    p = D_A / D
    crit = CRIT if bound == "two-sided" else float(chi2.ppf(0.9, 1))

    def off(q):
        logs = D_A * np.log(p / q) + D_B * np.log((1 - p) / (1 - q))
        return 2 * logs - crit

    ends = [brentq(off, 1e-9, p), brentq(off, p, 1 - 1e-9)]
    want = {"two-sided": ends, "lower": ends[0], "upper": ends[1]}[bound]
    for t in (np.inf, 1e6):
        got = expo.cb(t, "a", method="lr", bound=bound)
        np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_issue_2167_an_incidence_of_1_with_one_cause_has_ffs_bounds(bound):
    # 4 units: the incidence is 1 to rounding at a cumulative hazard of 40,
    # and its lower bound 0.957. It was 1, in silence
    x = 10 * np.random.default_rng(402).weibull(1.5, 4)
    model = _fit(x, np.array(["a"] * 4, dtype=object), dist=sp.Weibull)
    alpha, beta = model.models["a"].params
    t = np.array([5.0, alpha * 40 ** (1 / beta)])
    assert model.cif(t[1], "a") == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.cb(t, "a", method="lr", bound=bound)
        ff = model.cb(t, on="ff", method="lr", bound=bound)
        one = [model.cb(v, "a", method="lr", bound=bound) for v in t]
    np.testing.assert_allclose(got, ff, rtol=1e-6)
    np.testing.assert_array_equal(got, one)
    if bound == "two-sided":
        assert got[1, 0] == pytest.approx(0.957, abs=5e-4)
        assert got[1, 1] == 1


def test_issue_2167_a_certain_incidence_is_its_own_bound_in_silence():
    # With one cause every unit fails of it in the end: 1, whatever the
    # parameters; and none has at 0
    model = _fit(X, np.array(["a"] * 16, dtype=object), dist=sp.Weibull)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.cb([0.0, np.inf], "a", method="lr")
        lost = model.rmtl("a", tau=0.0, method="lr")
    np.testing.assert_array_equal(got, [[0, 0], [1, 1]])
    assert lost["lower"] == lost["upper"] == 0

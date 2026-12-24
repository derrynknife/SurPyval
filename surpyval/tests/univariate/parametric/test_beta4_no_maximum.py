"""The four-parameter Beta's likelihood is unbounded (#385).

With a shape below 1 the density is infinite at a support end, so a
maximum-likelihood fit can run that end onto the smallest (or largest)
observation, where the likelihood has no maximum; the answer then depends
on the data's units. Such a fit warns "No finite maximum" and recommends
maximum product of spacings, whose fit is finite and the same in any units.
"""

import json
import re
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import betainc
from scipy.stats import beta as beta_dist
from scipy.stats import chi2, gamma

import surpyval as sp
from surpyval.tests._helpers import PAST_TESTED
from surpyval.tests.conformance.registry import CASE_BY_NAME

NO_MAXIMUM = "No finite maximum: the Beta4 likelihood is unbounded"


def _fixture(scale=1.0):
    d = CASE_BY_NAME["Beta4"].data()
    return {**d, "x": np.asarray(d["x"], dtype=float) * scale}


def _fit(**kwargs):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = sp.Beta4.fit(**kwargs)
    return model, rec


@pytest.mark.parametrize("scale", [7.3, 1e4])
def test_a_fit_run_onto_an_observation_warns_once(scale):
    # On the fixture times 7.3 the fit ran a onto the smallest value with
    # alpha = 0.18: the likelihood keeps rising there without bound.
    model, rec = _fit(**_fixture(scale))
    found = [w for w in rec if str(w.message).startswith(NO_MAXIMUM)]
    assert len(found) == 1 and len(rec) == 1
    assert found[0].filename == __file__
    assert "how='MPS'" in str(found[0].message)
    assert model.params[0] < 1
    assert model.params[2] == pytest.approx(0.1 * scale, rel=1e-8)


def test_the_likelihood_is_unbounded_at_the_edge():
    # alpha = beta = 0.5 with the ends closing on the extremes: the
    # negative log-likelihood falls without bound.
    d = _fixture()
    data = sp.utils.surpyval_data.SurpyvalData(d["x"], d["c"], d["n"])
    lo, hi = d["x"].min(), d["x"].max()
    nll = [
        float(
            sp.Beta4._neg_ll_func(
                data, 0.5, 0.5, lo - e, hi + e, 0.0, 0.0, 1.0
            )
        )
        for e in (1e-2, 1e-4, 1e-8, 1e-12)
    ]
    assert np.all(np.diff(nll) < -2)


@pytest.mark.parametrize("scale", [1.0, 7.3, 1e-3, 1e4])
def test_mps_is_the_same_in_any_units(scale):
    ref, _ = _fit(**_fixture(), how="MPS")
    model, rec = _fit(**_fixture(scale), how="MPS")
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    got = np.asarray(model.params, dtype=float)
    got[2:] /= scale
    # to the optimiser's tolerance (about 5e-6 here)
    np.testing.assert_allclose(got, ref.params, rtol=1e-4)
    assert ref.params[2] < _fixture()["x"].min()
    assert ref.params[3] > _fixture()["x"].max()


def test_an_interior_fit_does_not_warn_of_no_maximum():
    # Shapes well above 1 and a large sample: the ends stay outside the
    # data, where the density at the extremes is finite.
    rng = np.random.default_rng(1)
    x = 2.0 + 3.0 * rng.beta(4.0, 5.0, 400)
    model, rec = _fit(x=x)
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    assert model.params[0] > 1 and model.params[1] > 1
    assert model.params[2] < x.min() and model.params[3] > x.max()


# -- bounds of a fit with no maximum (#1862) ------------------------------
#
# A fit that ran an end onto its extreme observation is not a maximum (the
# likelihood rises without bound there): there is no likelihood region to
# bound, the curvature the Wald bound reads describes no estimate, and the
# bootstrap's refits run to the edges too. Every bound method refuses on
# such a fit, whatever its method=, saying why and what to use (the
# maintainer's decision of 19 Dec 2026). A fit with both ends outside the
# data is a local maximum and keeps every bound.


def _no_maximum_fit():
    model, _ = _fit(**_fixture())
    return model


_BOUND_CALLS = {
    "param_cb": lambda m, k: m.param_cb("alpha", **k),
    "cb": lambda m, k: m.cb([0.3, 0.5], **k),
    "quantile_cb": lambda m, k: m.quantile_cb([0.1, 0.5], **k),
    "mean_cb": lambda m, k: m.mean_cb(**k),
    "mrl_cb": lambda m, k: m.mrl_cb([0.3], **k),
    "rmst_cb": lambda m, k: m.rmst_cb(0.5, **k),
    "cs_cb": lambda m, k: m.cs_cb(0.1, 0.3, **k),
}
_METHODS = {
    "default": {},
    "wald": {"method": "wald"},
    "lr": {"method": "lr"},
    "bootstrap": {"method": "bootstrap", "n_boot": 5, "random_state": 0},
    "bca": {"method": "bca", "n_boot": 5, "random_state": 0},
    "exact": {"method": "exact"},
    "parametric_bootstrap": {"method": "parametric_bootstrap"},
}


def test_the_fixture_fit_says_it_has_no_maximum():
    model, rec = _fit(**_fixture())
    assert model.maximum == "no finite maximum"
    assert [w for w in rec if str(w.message).startswith(NO_MAXIMUM)]
    # a on the smallest observation, to half the digits of the width
    assert model.params[2] == pytest.approx(0.1, abs=1e-12)


def _assert_refusal(message, name):
    # the argument, the reason and what to use instead
    assert message.startswith(f"Beta4.{name} has no bound on this fit")
    assert "method='wald', the default, 'lr', 'bootstrap' or 'bca'" in (
        message
    )
    assert "a = 0.1 on the smallest observation 0.1" in message
    assert "the likelihood is unbounded" in message
    assert "alpha below 1 makes the density infinite at a" in message
    assert "no maximum-likelihood estimate" in message
    assert "Use how='MPS'" in message
    assert "fixed={'a': ..., 'b': ...}" in message
    assert not re.search(r"#\d", message)


@pytest.mark.parametrize("how", sorted(_METHODS))
@pytest.mark.parametrize("name", sorted(_BOUND_CALLS))
def test_every_bound_refuses_where_the_fit_has_no_maximum(name, how):
    model = _no_maximum_fit()
    with pytest.raises(ValueError) as refusal:
        _BOUND_CALLS[name](model, _METHODS[how])
    _assert_refusal(str(refusal.value), name)


def test_rmst_and_an_empty_query_refuse_too():
    model = _no_maximum_fit()
    with pytest.raises(ValueError) as refusal:
        model.rmst(0.5)
    _assert_refusal(str(refusal.value), "rmst")
    for name, call in (
        ("cb", lambda: model.cb([])),
        ("quantile_cb", lambda: model.quantile_cb([])),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        _assert_refusal(str(refusal.value), name)


def test_a_plot_of_a_fit_with_no_maximum_has_no_band():
    model = _no_maximum_fit()
    assert len(model.get_plot_data()["cbs"]) == 0


def test_the_alternatives_the_refusal_names_give_finite_bounds():
    d = _fixture()
    # how='MPS', bounded by the case bootstrap (refits by MPS)
    mps, rec = _fit(**d, how="MPS")
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    assert mps._no_maximum() is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for how in ("bootstrap", "bca"):
            k = {"method": how, "n_boot": 20, "random_state": 0}
            out = np.asarray(mps.cb([0.3, 0.5], **k), dtype=float)
            assert np.isfinite(out).all() and (out[:, 0] < out[:, 1]).all()
            out = np.asarray(mps.param_cb("alpha", **k), dtype=float)
            assert np.isfinite(out).all() and out[0] < out[1]
    # the ends fixed where they are known: a two-parameter Beta on [a, b]
    known, rec = _fit(**d, fixed={"a": 0.0, "b": 1.0})
    assert known.maximum == "verified"
    assert known._no_maximum() is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for how in ("wald", "lr"):
            out = np.asarray(known.cb([0.3, 0.5], method=how), dtype=float)
            assert np.isfinite(out).all() and (out[:, 0] < out[:, 1]).all()
            for p in ("alpha", "beta"):
                out = np.asarray(known.param_cb(p, method=how), dtype=float)
                assert np.isfinite(out).all() and out[0] < out[1]


def test_a_likelihood_contour_refuses_where_the_fit_has_no_maximum():
    model = _no_maximum_fit()
    with pytest.raises(ValueError, match="this Beta4 fit has none") as no:
        model.likelihood_contour()
    assert "the likelihood is unbounded" in str(no.value)
    assert "how='MPS'" in str(no.value)


def test_an_end_whose_shape_is_held_at_1_or_more_is_not_refused():
    # Shapes held at 1: the density is finite (uniform) at the ends, which
    # sit on the extremes as the Uniform's do, a genuine maximum.
    model, _ = _fit(**_fixture(), fixed={"alpha": 1.0, "beta": 1.0})
    assert model._no_maximum() is None
    # Held below 1 the ends still run onto the extremes: refused
    model, _ = _fit(**_fixture(), fixed={"alpha": 0.5, "beta": 0.5})
    assert model._no_maximum() is not None


# -- the same fit saved without its data ------------------------------------
#
# to_dict() leaves the data out by default but keeps the covariance, which
# alone would give the Wald bounds back; the dict records that the fit had
# no maximum ("no_maximum"), and a dict written before that key says so
# through "maximum".


def _restored(model, drop=()):
    d = json.loads(json.dumps(model.to_dict()))
    for key in drop:
        del d[key]
    return sp.Parametric.from_dict(d)


def _assert_restored_refusal(message, name):
    assert message.startswith(f"Beta4.{name} has no bound on this fit")
    assert "method='wald', the default, 'lr', 'bootstrap' or 'bca'" in (
        message
    )
    assert "the likelihood is unbounded" in message
    assert "no maximum-likelihood estimate" in message
    assert "restored without its data" in message
    assert "Use a refit to the data, with how='MPS'" in message
    assert "fixed={'a': ..., 'b': ...}" in message
    assert not re.search(r"#\d", message)


@pytest.mark.parametrize("how", sorted(_METHODS))
@pytest.mark.parametrize("name", sorted(_BOUND_CALLS))
def test_a_fit_restored_without_its_data_refuses_too(name, how):
    model = _restored(_no_maximum_fit())
    assert model.data is None and model.maximum == "no finite maximum"
    with pytest.raises(ValueError) as refusal:
        _BOUND_CALLS[name](model, _METHODS[how])
    _assert_restored_refusal(str(refusal.value), name)


def test_a_restored_fit_refuses_rmst_and_from_an_older_dict():
    model = _no_maximum_fit()
    assert model.to_dict()["no_maximum"] is True
    with pytest.raises(ValueError) as refusal:
        _restored(model).rmst(0.5)
    _assert_restored_refusal(str(refusal.value), "rmst")
    # a dict written before "no_maximum": its "maximum" says so
    older = _restored(model, drop=("no_maximum",))
    with pytest.raises(ValueError) as refusal:
        older.cb([0.3, 0.5])
    _assert_restored_refusal(str(refusal.value), "cb")
    # saved again without its data, it is refused again
    again = _restored(_restored(model))
    with pytest.raises(ValueError) as refusal:
        again.mean_cb()
    _assert_restored_refusal(str(refusal.value), "mean_cb")
    # saved with its data, the data are checked, as for the fit
    full = sp.Parametric.from_dict(model.to_dict(with_data=True))
    with pytest.raises(ValueError) as refusal:
        full.cb([0.3, 0.5])
    _assert_refusal(str(refusal.value), "cb")


def test_a_restored_fit_is_refused_as_its_fit_was():
    # Shapes held below 1: the ends still run onto the extremes, and the
    # fit is refused though its maximum reads "unverified"
    held_low, _ = _fit(**_fixture(), fixed={"beta": 0.5})
    assert held_low.maximum != "no finite maximum"
    assert held_low._no_maximum() is not None
    with pytest.raises(ValueError, match="restored without its data"):
        _restored(held_low).cb([0.3, 0.5])
    # Shapes held at 1, and a fit with both ends outside the data: not
    # refused, and the stored covariance gives the fit's own Wald bound
    held, _ = _fit(**_fixture(), fixed={"alpha": 1.0, "beta": 1.0})
    interior, _ = _fit(x=_INTERIOR)
    for model in (held, interior):
        assert model.to_dict()["no_maximum"] is False
        restored = _restored(model)
        q = [float(np.median(model.data["x"]))]
        if model is held and "hess_inv" not in model.to_dict():
            # Its ends are on the extremes, where the Hessian is singular to
            # rounding, which decides whether there is a covariance at all.
            for one in (model, restored):
                with pytest.raises(ValueError, match="no parameter covar"):
                    one.cb(q)
            continue
        np.testing.assert_array_equal(
            np.asarray(restored.cb(q), dtype=float),
            np.asarray(model.cb(q), dtype=float),
        )


# 60 quantiles of 2 + 3 Beta(6, 6), rounded: a fit with both ends outside
# the data and both shapes above 2 (the regular case, Smith 1985)
_INTERIOR = np.array(
    [
        2.5613, 2.7014, 2.782, 2.8421, 2.8913, 2.9338, 2.9715, 3.0058,
        3.0374, 3.0668, 3.0946, 3.1209, 3.146, 3.1701, 3.1934, 3.2159,
        3.2378, 3.2591, 3.2799, 3.3003, 3.3203, 3.34, 3.3594, 3.3786,
        3.3976, 3.4165, 3.4352, 3.4538, 3.4723, 3.4908, 3.5092, 3.5277,
        3.5462, 3.5648, 3.5835, 3.6024, 3.6214, 3.6406, 3.66, 3.6797,
        3.6997, 3.7201, 3.7409, 3.7622, 3.7841, 3.8066, 3.8299, 3.854,
        3.8791, 3.9054, 3.9332, 3.9626, 3.9942, 4.0285, 4.0662, 4.1087,
        4.1579, 4.218, 4.2986, 4.4387,
    ]
)  # fmt: skip


def _profile_lower_alpha(x, alpha_ci):
    """The lower likelihood-ratio bound on alpha, from the closed-form
    log-likelihood: the profile over beta, a and b (each end a log gap
    from its extreme observation) by scipy, and its crossing of the
    chi-square(1) critical value by brentq."""
    from scipy.optimize import brentq, minimize
    from scipy.special import betaln
    from scipy.stats import chi2

    lo, hi = x.min(), x.max()

    def ll(alpha, beta, a, b):
        return np.sum(
            (alpha - 1) * np.log(x - a)
            + (beta - 1) * np.log(b - x)
            - (alpha + beta - 1) * np.log(b - a)
            - betaln(alpha, beta)
        )

    def rest(v):
        return np.exp(v[0]), lo - np.exp(v[1]), hi + np.exp(v[2])

    def best(f, start):
        r = minimize(
            f,
            start,
            method="Nelder-Mead",
            options=dict(xatol=1e-12, fatol=1e-13, maxiter=80000),
        )
        return minimize(f, r.x, method="BFGS", options=dict(gtol=1e-10))

    full = best(
        lambda v: -ll(np.exp(v[0]), *rest(v[1:])),
        np.log([3.0, 3.0, 0.2, 0.2]),
    )
    crit = chi2.ppf(1 - alpha_ci, 1)

    def deviance(alpha):
        prof = best(lambda v: -ll(alpha, *rest(v)), full.x[1:])
        return 2 * (prof.fun - full.fun) - crit

    return brentq(deviance, 1.2, float(np.exp(full.x[0])), xtol=1e-12)


def test_lr_bounds_of_an_interior_fit_match_an_independent_profile():
    model, rec = _fit(x=_INTERIOR)
    assert model.maximum == "verified"
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    assert model.params[2] < _INTERIOR.min()
    assert model.params[3] > _INTERIOR.max()
    assert model._no_maximum() is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lower = model.param_cb("alpha", alpha_ci=0.05, method="lr")[0]
    # 1.53818 by the profile above
    assert lower == pytest.approx(
        _profile_lower_alpha(_INTERIOR, 0.05), rel=1e-6
    )


# What every finite likelihood-ratio bound of a Beta4 says while its ends are
# not both held. The tests below are of what a bound says besides.
_GENERAL = ".* can be short of the region's extreme"


def _least_neg_ll(x, end, value, width=0.0, n=1):
    """The least negative log-likelihood of ``x`` with the end ``end``
    held at ``value``, over the shapes and the other end. With a
    ``width``, ``x`` are the starts of intervals that wide, ``n`` their
    counts."""

    def neg_ll(v):
        alpha, beta = np.exp(v[:2])
        a, b = x.min() + width - np.exp(v[2]), x.max() + np.exp(v[2])
        a, b = (value, b) if end == "a" else (a, value)
        if width:
            ends = np.clip((np.array([x, x + width]) - a) / (b - a), 0, 1)
            with np.errstate(divide="ignore"):
                ll = np.log(np.diff(betainc(alpha, beta, ends), axis=0))
        else:
            ll = beta_dist.logpdf(x, alpha, beta, loc=a, scale=b - a)
        ll = np.sum(n * ll)
        return -ll if np.isfinite(ll) else 1e10

    found = [
        minimize(
            neg_ll,
            [np.log(shape), np.log(shape), np.log(gap)],
            method="Nelder-Mead",
            options=dict(xatol=1e-10, fatol=1e-11, maxiter=20000),
        )
        for shape, gap in ((1.5, 0.03), (3.0, 0.2), (6.0, 0.5))
    ]
    return min(r.fun for r in found)


def test_an_interval_on_an_end_stops_at_the_extreme_observation():
    # The 95% region reaches the corner where an end meets its extreme
    # observation: a could not be above the smallest one, and its interval
    # was [-0.0891, inf] (b's [-inf, 2.243]).
    x = np.random.default_rng(0).beta(1.5, 3, 50)
    model, _ = _fit(x=x)
    assert model.maximum == "verified"
    crit = chi2.ppf(0.95, 1)
    for end, extreme, inner in (("a", x.min(), 1), ("b", x.max(), 0)):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            got = model.param_cb(end, alpha_ci=0.05, method="lr")
        assert got[inner] == extreme
        which = "smallest" if end == "a" else "largest"
        edge = f"on '{end}' is the {which} observation, {extreme:.6g}:"
        (said,) = [str(w.message) for w in rec if edge in str(w.message)]
        assert (
            "The likelihood is unbounded where an end of the support meets "
            "its extreme observation with a shape below 1" in said
        )
        assert "refit from another start" not in said
        outer = _least_neg_ll(x, end, got[1 - inner])
        assert 2 * (outer - model.neg_ll()) == pytest.approx(crit, abs=1e-5)


def test_an_open_interval_on_an_end_stops_at_the_extreme_observation():
    # Both sides were open: [-inf, inf]
    x = beta_dist(6, 6).ppf((np.arange(30) + 0.5) / 30)
    model, _ = _fit(x=x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert list(model.param_cb("a", method="lr")) == [-np.inf, x.min()]
        assert list(model.param_cb("b", method="lr")) == [x.max(), np.inf]
    # (the open side is: this point with a = -500 is in the 95% region)
    far = [1269722.9926, 133318.19129, -500.0, 53.051437161]
    ll = beta_dist.logpdf(x, *far[:2], loc=far[2], scale=far[3] - far[2])
    assert 2 * (-ll.sum() - model.neg_ll()) < 1.3 < chi2.ppf(0.95, 1)


def test_a_censored_time_beyond_an_end_does_not_limit_it():
    # An item still running at -1 and one found failed at 2 say nothing of
    # a support that the other data put within -0.07 and 1.05. The
    # searches took them for limits on its ends (a at most -1, where it is
    # 0.04), and found no bound in a minute.
    x = np.random.default_rng(1).beta(3, 4, 200)
    alone, _ = _fit(x=x)
    both, _ = _fit(x=np.r_[-1.0, x, 2.0], c=np.r_[1, np.zeros(200, int), -1])
    for bounds in (
        lambda m: m.param_cb("a", method="lr"),
        lambda m: m.param_cb("b", method="lr"),
        lambda m: m.quantile_cb(0.05, method="lr"),
    ):
        np.testing.assert_allclose(bounds(both), bounds(alone), rtol=1e-6)


def test_an_end_can_be_inside_the_extreme_interval():
    # 200 draws known to 0.05. An end is limited by the far side of the
    # extreme interval; the near side was taken for its limit, and the
    # bounds were 0 and 0.85, with no warning.
    draws = np.random.default_rng(100).beta(3, 4, 200)
    start, n = np.unique(np.floor(draws / 0.05), return_counts=True)
    start = start * 0.05
    model, _ = _fit(
        x=np.c_[start, start + 0.05], c=np.full(start.size, 2), n=n
    )
    crit = chi2.ppf(0.95, 1)
    for end, side, near in (("a", "upper", 0.0), ("b", "lower", 0.85)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", message=_GENERAL)
            (got,) = model.param_cb(
                end, alpha_ci=0.025, bound=side, method="lr"
            )
        assert got > near if end == "a" else got < near
        least = _least_neg_ll(start, end, got, width=0.05, n=n)
        assert 2 * (least - model.neg_ll()) == pytest.approx(crit, abs=1e-5)


def test_far_out_a_bound_is_not_read_from_rounding():
    # Where the 95% region lets an end run off to infinity (the gamma that
    # the family tends to is in it), the shapes grow until rounding decides
    # the likelihood. Noise there passed for the best fit, and an interval
    # on a 5% quantile was [0, 1]: such a point has no likelihood now.
    x = np.random.default_rng(1007).beta(2.5, 2.5, 150)
    last = np.quantile(x, 0.8)
    model, _ = _fit(x=np.minimum(x, last), c=(x > last).astype(int))
    neg_ll = model._lr_searches()._lr_problem().full_neg_ll
    assert neg_ll(model.params) == pytest.approx(model.neg_ll(), rel=1e-12)
    assert np.isnan(neg_ll(np.array([1e16, 2.7, -6e14, 0.95])))
    # b has no upper end: its profile rises at 1e6 only because the search
    # goes no further, and that is no crossing
    with pytest.warns(RuntimeWarning, match="'b' has no upper end"):
        (got,) = model.param_cb(
            "b", alpha_ci=0.025, bound="upper", method="lr"
        )
    assert got == np.inf


def test_a_function_warns_where_the_region_reaches_an_extreme_observation():
    # There the region holds points of any likelihood, and the extreme of a
    # function over it is not defined
    says = "likelihood-ratio region at this level reaches"
    reaches, _ = _fit(x=np.random.default_rng(0).beta(1.5, 3, 50))
    short_of, _ = _fit(x=np.random.default_rng(1001).beta(2.5, 2.5, 60))
    for bound in (
        lambda m: m.cb(m.qf(0.3), on="sf", method="lr"),
        lambda m: m.quantile_cb(0.05, method="lr"),
    ):
        with pytest.warns(RuntimeWarning, match=says) as rec:
            bound(reaches)
        (said,) = [str(w.message) for w in rec if says in str(w.message)]
        assert (
            "reaches 'a' on the smallest observation and 'b' on the largest "
            "observation, where the Beta4 likelihood is unbounded" in said
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", message=_GENERAL)
            bound(short_of)


def test_a_crossing_is_kept_where_another_parameter_has_run_off():
    # Late failures are censored, and b runs off to infinity (the gamma that
    # the family tends to) on the way to an ordinary lower end on a. The
    # limit that keeps rounding out of the search was met by b's shape there,
    # and took a's end for its own: -inf, where it is 4.1094.
    x = 5 + 4 * np.random.default_rng(32).beta(3, 4, 600)
    last = np.quantile(x, 0.8)
    model, _ = _fit(x=np.minimum(x, last), c=(x > last).astype(int))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=_GENERAL)
        (got,) = model.param_cb("a", alpha_ci=0.05, bound="lower", method="lr")

    # The deviance there, from the gamma's own likelihood
    def neg_ll(v):
        shape, scale = np.exp(v)
        return -(
            gamma.logpdf(x[x <= last], shape, got, scale).sum()
            + np.sum(x > last) * gamma.logsf(last, shape, got, scale)
        )

    least = minimize(
        neg_ll,
        [np.log(8.0), np.log(0.25)],
        method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-10, maxiter=5000),
    ).fun
    crit = chi2.ppf(0.90, 1)
    assert 2 * (least - model.neg_ll()) == pytest.approx(crit, rel=1e-3)


def test_a_profile_that_levels_off_has_no_end():
    # alpha runs off with a, to a gamma measured back from b, and its profile
    # levels off at 2.9, below the critical value of 3.84. It rises only at
    # the limit that keeps rounding out of the search: 9192726, silently,
    # when a search from there with the limit further out did not move.
    x = np.random.default_rng(1007).beta(2.5, 2.5, 150)
    last = np.quantile(x, 0.8)
    model, _ = _fit(x=np.minimum(x, last), c=(x > last).astype(int))

    # A point with alpha = 1e5 is inside the region, and past it nothing falls
    def neg_ll(v, alpha=1e5):
        beta, a, b = np.exp(v[0]), x.min() - np.exp(v[1]), last + np.exp(v[2])
        args = (alpha, beta, a, b - a)
        return -(
            beta_dist.logpdf(x[x <= last], *args).sum()
            + np.sum(x > last) * beta_dist.logsf(last, *args)
        )

    least = minimize(
        neg_ll,
        [np.log(50.0), np.log(5e3), np.log(2.0)],
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-9, maxiter=5000),
    ).fun
    crit = chi2.ppf(0.95, 1)
    assert 2 * (least - model.neg_ll()) < 0.8 * crit
    got, said = _side(model, "alpha", "upper", 0.025)
    assert got == np.inf and len(said) == 1
    assert "'alpha' has no upper end" in said[0]


def _side(model, name, bound, alpha_ci):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        (got,) = model.param_cb(
            name, alpha_ci=alpha_ci, bound=bound, method="lr"
        )
    said = [str(w.message) for w in rec]
    return got, [s for s in said if not _said_by_all(s)]


def _said_by_all(message):
    """The general warning, and that of a level past 99%."""
    return bool(re.match(_GENERAL, message)) or PAST_TESTED in message


def test_the_other_parameters_warn_where_the_region_reaches_an_observation():
    # The 80% region of this fit holds a on the smallest observation, where
    # the likelihood is unbounded whatever beta is: its upper bound was
    # 2.767, with no warning.
    x = np.sort(np.random.default_rng(0).beta(1.5, 3, 50))
    x = x - x[0]
    model, _ = _fit(x=x)
    got, said = _side(model, "beta", "upper", 0.2)
    assert got == pytest.approx(2.7667, abs=1e-3)
    assert len(said) == 1
    assert "reaches 'a' on the smallest observation, where" in said[0]
    assert "values of 'beta' past the upper bound returned" in said[0]
    # (it does: beta = 50 fits better than the estimate)
    far = beta_dist.logpdf(x, 0.4235, 50, loc=-1e-30, scale=x[-1] + 33.5565)
    assert -far.sum() < model.neg_ll()
    for name, bound in (("b", "lower"), ("b", "upper"), ("alpha", "upper")):
        _, said = _side(model, name, bound, 0.2)
        assert len(said) == 1 and f"values of '{name}' past the" in said[0]


def test_a_side_the_corner_leaves_alone_does_not_warn():
    # The largest time is censored: b has no observation to run onto, and a
    # on the smallest needs alpha below 1. So the ends of a's far side and of
    # alpha's upper one are the region's, and beta's is not.
    x = np.random.default_rng(33).beta(2, 3, 150)
    last = np.quantile(x, 0.9)
    model, _ = _fit(x=np.minimum(x, last), c=(x > last).astype(int))
    for alpha_ci in (0.05, 0.01):
        got, said = _side(model, "a", "upper", alpha_ci)
        assert got == x.min() and len(said) == 1
        assert _side(model, "a", "lower", alpha_ci)[1] == []
        got, said = _side(model, "alpha", "upper", alpha_ci)
        assert got > 1 and said == []
        _, said = _side(model, "beta", "upper", alpha_ci)
        assert len(said) == 1 and "values of 'beta' past the" in said[0]
        # (at 0.01 the profile of b rises above the fit too, through a)
        assert "reaches 'a' on the smallest observation, where" in said[0]


def test_a_side_open_to_infinity_is_answered():
    # b has no upper end at 99% (the gamma it runs off to is in the region).
    # The search for a crossing between the walk's last step and the edge did
    # not end: near and far of its bracket met, a double apart.
    x = np.sort(np.random.default_rng(701).beta(6, 6, 60))
    model, _ = _fit(x=x)
    got, said = _side(model, "b", "upper", 0.01)
    assert got == np.inf and len(said) == 1
    assert "'b' has no upper end" in said[0]


def test_a_fit_short_of_the_maximum_is_not_called_unbounded():
    # Times far from 0: the fit stops 0.2 of deviance short of its maximum,
    # and the profile of b rises above it there, not at an observation.
    x = 1e4 + np.sort(np.random.default_rng(709).beta(6, 5, 80))
    model, _ = _fit(x=x)
    assert model.maximum == "unverified"
    got, said = _side(model, "b", "upper", 0.2)
    assert got == np.inf and len(said) == 1
    assert "The fit is not the maximum of the likelihood" in said[0]
    assert "unbounded" not in said[0]


def test_a_fit_that_ran_off_is_not_called_unbounded():
    # b runs off to infinity, and the profile of b rises above the fit on
    # the way, 50 ranges of the data from the largest observation. The
    # bounds on functions are the region's, not "not defined".
    x = np.random.default_rng(3007).beta(6, 6, 150)
    at = np.quantile(x, 0.8)
    model, _ = _fit(x=np.minimum(x, at), c=(x > at).astype(int))
    assert model.maximum == "no finite maximum"
    got, said = _side(model, "b", "upper", 0.2)
    assert got == np.inf and len(said) == 1
    assert "The fit is not the maximum of the likelihood" in said[0]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model.quantile_cb(0.1, alpha_ci=0.1, bound="lower", method="lr")
    assert not [w for w in rec if "unbounded (" in str(w.message)]


def test_interval_censored_data_are_not_called_unbounded():
    # No time is exact, so the likelihood is bounded where an end meets an
    # extreme one: four cells, which four parameters fit exactly.
    left = np.array([0.2, 0.4, 0.6, 0.8])
    model, _ = _fit(
        x=np.column_stack([left, left + 0.2]),
        c=np.full(4, 2),
        n=np.array([4, 29, 52, 15]),
    )
    # Both profiles are level with the fit up to the edge, 0.4 and 0.8, so
    # rounding decides what is said there: nothing, that the profile rose
    # above the fit, or that no end was found short of the edge.
    for name, bound, edge in (("a", "upper", 0.4), ("b", "lower", 0.8)):
        got, said = _side(model, name, bound, 0.1)
        assert got == pytest.approx(edge, rel=1e-6)
        for message in said:
            assert "unbounded" not in message
            assert (
                "rose above the fitted" in message
                or "end short of the edge" in message
            )


@pytest.mark.parametrize(
    "seed, p, q, n, alpha_ci, want",
    [
        (9, 4, 6, 100, 0.01, 1.384630),
        (10, 3, 2, 100, 0.01, 1.027444),
        (33, 4, 6, 100, 0.05, 1.502122),
        (53, 6, 6, 60, 0.01, 1.235692),
    ],
)
def test_a_search_does_not_step_over_the_ridge(seed, p, q, n, alpha_ci, want):
    # The lower end on beta, where the least deviance with beta held is the
    # critical value (0.34's too). With the ends free to come as near an
    # observation as doubles go, the walk of beta stepped to the fits there,
    # another piece of the region or none of it: 0.495 on the first, with no
    # warning, and 0 on the others.
    model, _ = _fit(x=np.random.default_rng([33, seed]).beta(p, q, n))
    got, said = _side(model, "beta", "lower", alpha_ci / 2)
    assert got == pytest.approx(want, rel=1e-5) and said == []


def test_a_region_that_reaches_an_observation_is_said_so_on_every_bound():
    # The profile of a peaks at 3.828, below the 95% critical value of 3.841,
    # and falls without limit from there; at the last double before the
    # smallest observation it is still above the fit.
    x = 100 + 10 * np.random.default_rng([99, 8]).beta(1.5, 3, 200)
    model, _ = _fit(x=x)
    says = "observation, where the Beta4 likelihood is unbounded"
    calls = [
        lambda: model.param_cb("alpha", method="lr"),
        lambda: model.param_cb("beta", method="lr"),
        lambda: model.quantile_cb(0.1, method="lr"),
        lambda: model.mean_cb(method="lr"),
    ]
    for call in calls:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            got = np.ravel(call())
        assert np.all(np.isfinite(got)) and got[0] > 0
        assert [w for w in rec if says in str(w.message)]
    got, said = _side(model, "a", "upper", 0.025)
    assert got == x.min() and "is the smallest observation" in said[0]
    # (at 80%, a critical value of 1.642, the region ends before it)
    got, said = _side(model, "a", "upper", 0.1)
    assert got < x.min() and said == []


def test_the_ridge_is_that_of_the_best_fits_not_of_those_that_ran_off():
    # The fit has a at -220000. Those with a near the data fit better as b
    # nears the largest observation, and their deviance peaks at 2.854. The
    # walk followed the others, past 6.6: the regions at 95% and 99% were not
    # said to reach the observation, and gave an upper bound on a, 0.539 at
    # 95%, that is outside them.
    rng = np.random.default_rng([2037, 88])
    p, q = rng.uniform(1.2, 6, 2)
    x = rng.beta(p, q, int(rng.choice([40, 60, 100, 200])))
    low = np.quantile(x, 0.15)
    c = np.where(x < low, -1, 0)
    x = np.maximum(x, low)
    # (started there: from the data, rounding decides whether the fit gets
    # there or stops at a = -2.4, 0.09 of deviance short)
    model, _ = _fit(x=x, c=c, init=[2.3e6, 2.79, -2.2e5, 0.9957])
    assert model.params[2] < -1e4
    near = model.with_params([1.48, 1.0, 0.41, 0.9692775187])
    exact = c == 0
    log_l = np.log(near.df(x[exact])).sum() + np.log(near.ff(x[~exact])).sum()
    assert 2 * (-log_l - model.neg_ll()) == pytest.approx(2.854, abs=1e-2)
    got, said = _side(model, "b", "lower", 0.025)
    assert got == x.max() and "is the largest observation" in said[0]
    got, said = _side(model, "a", "upper", 0.025)
    if "rose above the fitted" in said[0]:
        # (rounding can leave the fit 3e-6 short of the limit it runs off to:
        # then the edge of a's space, the smallest observation, is given, and
        # said to be that)
        assert got == x.min() and "is the edge of its space" in said[0]
    else:
        assert got == pytest.approx(0.50626, abs=1e-3)
    assert "reaches 'b' on the largest observation, where" in said[-1]
    # (at 80% the region ends before it)
    assert _side(model, "b", "lower", 0.1)[1] == []


def test_a_bound_is_that_of_the_limit_the_best_fits_run_off_to():
    # With b held near this bound the best a is at minus infinity, a
    # reflected gamma: the shapes that doubles allow stop short of it, and
    # the side was open.
    from scipy.stats import gamma

    x = np.random.default_rng([33, 5]).beta(6, 6, 60)
    model, _ = _fit(x=x)
    got, _ = _side(model, "b", "upper", 0.1)
    least = minimize(
        lambda v: -np.sum(
            gamma.logpdf(got - x, np.exp(v[0]), scale=np.exp(v[1]))
        ),
        [np.log(((got - x.mean()) / x.std()) ** 2), -6.0],
        method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-11, maxiter=20000),
    )
    assert got == pytest.approx(22.6873, rel=1e-5)
    assert 2 * (least.fun - model.neg_ll()) == pytest.approx(
        1.642374, abs=1e-5
    )


def test_on_truncated_data_the_searches_are_as_they_were():
    # With an end on a log scale the search for a band stopped short there:
    # 0.492 for 0.470, the 95% lower bound on a survival (which takes ten
    # minutes, so it is not asked for here).
    x = np.random.default_rng([2037, 902]).beta(3, 4, 400)
    model = sp.Beta4.fit(x[x < 0.8][:120], tr=0.8)
    searches = model._lr_searches()
    problem = searches._lr_problem()
    assert problem.truncated()
    assert problem.declared_bounds() == list(sp.Beta4.bounds)
    assert problem.lost(np.array([1e12, 1e12, -1e12, 1e12])) == 0.0
    assert searches._lr_ridges() == {}
    with pytest.warns(RuntimeWarning, match="can be short of the region's"):
        low = model.param_cb("a", alpha_ci=0.025, bound="lower", method="lr")
    # (the critical value, 3.8415, is the deviance there at a likelihood
    # written separately)
    np.testing.assert_allclose(low, 0.0244779, rtol=1e-5)


def test_the_walk_to_a_ridge_goes_below_a_fit_short_of_its_maximum():
    # The likelihood rises all the way from this fit to the smallest
    # observation. The searches' likelihood gives nothing below the fit's
    # own, so the walk read a ridge of 3.34 there, and the bound was 108.16
    # with no warning but the general one.
    r = np.random.default_rng([2037, 16])
    x = 100 + 300 * r.beta(1.2, 1.4, int(r.choice([30, 60, 120, 250])))
    r.integers(4)
    t = np.quantile(x, r.choice([0.6, 0.8, 0.9]))
    model, _ = _fit(x=np.minimum(x, t), c=(x > t).astype(int))
    assert model.maximum == "unverified"
    assert model._lr_searches()._lr_ridges()[2][1] < 0
    with pytest.warns(RuntimeWarning, match="'a' on the smallest obs"):
        low = model.quantile_cb(0.1, alpha_ci=0.1, bound="lower", method="lr")
    np.testing.assert_allclose(low, 122.705, rtol=1e-4)


@pytest.mark.parametrize("name", ["alpha", "beta"])
def test_a_bound_held_by_a_ridge_is_not_given(name):
    # Both ridges (6.90 and 7.47) are above the 99% critical value, 6.63, so
    # no point of the estimate's piece of the region has an end on one. The
    # lower bounds were 0.7712 and 0.7830, with both ends there.
    x = np.random.default_rng([33, 56]).beta(2, 3, 100)
    model, _ = _fit(x=x)
    assert model.maximum == "verified"
    with pytest.warns(RuntimeWarning, match="no lower end that could be"):
        low, _ = model.param_cb(name, alpha_ci=0.01, method="lr")
    assert low == 0

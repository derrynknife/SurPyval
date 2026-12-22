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

import surpyval as sp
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

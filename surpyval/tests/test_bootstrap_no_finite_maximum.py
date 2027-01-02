"""Bootstrap refits with no finite maximum, on every bootstrap path.

A resample can leave the likelihood with no finite maximum: no failures,
one failure time that explains every row, a covariate group with no
failures. Every bootstrap that refits resamples treats such refits the
same way:

* a refit that returns with ``maximum == "no finite maximum"`` is kept,
  so that it counts toward the end of the bounds it ran to (the rule
  since #617). In ``param_cb``, where the linear predictor ran off
  (separation), each coefficient enters at the infinity on the side of
  its sign, not at the point the search stopped, the baseline parameter
  the origin moves has no value alone, and the others keep their values
  (Albert & Anderson 1984; #1683 for the Cox models, #1684 for the
  parametric and regression ones); where any other parameter ran off,
  the refit has no value of any (no limit is defined), is left out of
  each bound and counted, and past half the refits a bound refuses;
* a resample the fit refuses because its likelihood has no maximum at
  all (``NoFiniteMaximumError``) is left out, as it has no estimate;
* both are counted, in one ``BootstrapRefitWarning`` that says how many
  of how many, what was done with them and what to do, whenever there is
  at least one (not only above 2% of the refits, as before), with the
  counts on the warning;
* data whose refits all reach a verified maximum give the same bounds as
  before, and no warning.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import OPTIMUM_GTOL
from surpyval.utils.no_maximum import (
    BootstrapRefitWarning,
    NoFiniteMaximumError,
    fit_anyway,
    warn_bootstrap_refits,
)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [
        w.message
        for w in caught
        if isinstance(w.message, BootstrapRefitWarning)
    ]


# -- the resamples themselves (hand-checked) ---------------------------------


@pytest.mark.parametrize(
    "x, c",
    [
        # no failures: the likelihood keeps rising as the scale runs out
        ([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 1]),
        # one failure time that explains every row: beta runs to inf
        ([2.0, 2.0, 1.0, 1.5], [0, 0, 1, 1]),
        # only left-censored: the distribution runs down to 0
        ([1.0, 2.0, 3.0], [-1, -1, -1]),
    ],
)
def test_resamples_with_no_maximum_are_refused_as_such(x, c):
    with pytest.raises(NoFiniteMaximumError):
        sp.Weibull.fit(x, c)
    # still a ValueError, so that code catching that is unchanged
    assert issubclass(NoFiniteMaximumError, ValueError)


def test_a_one_parameter_fit_to_one_failure_has_a_maximum():
    # The exponential's maximum, d / total time = 1 / 10, exists.
    model = sp.Exponential.fit([1.0, 2.0, 3.0, 4.0], [0, 1, 1, 1])
    assert model.maximum == "verified"
    assert model.params[0] == pytest.approx(0.1)


# -- the warning -------------------------------------------------------------


def test_warning_counts_and_wording():
    _, msgs = _caught(
        warn_bootstrap_refits,
        200,
        no_maximum=1,
        no_estimate=3,
        unverified=1,
        failed=2,
    )
    assert len(msgs) == 1
    w = msgs[0]
    assert (w.n_boot, w.no_maximum, w.no_estimate, w.unverified, w.failed) == (
        200,
        1,
        3,
        1,
        2,
    )
    text = str(w)
    assert text.startswith("7 of the 200 bootstrap refits")
    assert "1 with no finite maximum, kept" in text
    assert "3 on resamples whose likelihood has no maximum at all" in text
    assert "left out" in text and "narrows the bounds" in text
    assert "1 at an unverified maximum" in text
    assert "2 failed for another reason" in text


def test_one_refit_with_no_maximum_is_reported():
    # Below the 2% that unverified refits are allowed, still reported.
    _, msgs = _caught(warn_bootstrap_refits, 1000, no_maximum=1)
    assert len(msgs) == 1 and str(msgs[0]).startswith("1 of the 1000")
    _, msgs = _caught(warn_bootstrap_refits, 1000, no_estimate=1)
    assert len(msgs) == 1
    # unverified or failed refits alone keep the 2% allowance
    _, msgs = _caught(warn_bootstrap_refits, 1000, unverified=20)
    assert msgs == []
    _, msgs = _caught(warn_bootstrap_refits, 1000, unverified=21)
    assert len(msgs) == 1


# -- univariate parametric ---------------------------------------------------

#: 3 failures among 10 units: a simulated resample often has fewer than 2
#: distinct failures, where the Weibull has no maximum.
SPARSE = ([1.0, 2.0, 3.0] + [10.0] * 7, [0, 0, 0] + [1] * 7)


def test_parametric_bounds_report_resamples_with_no_maximum():
    model = sp.Weibull.fit(*SPARSE)
    cb, msgs = _caught(
        model.cb, [2.0, 5.0], method="bootstrap", n_boot=200, random_state=1
    )
    assert len(msgs) == 1
    w = msgs[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the same warning, said again
        boot = model.bootstrap(200, random_state=1)
    # the same refits, the same counts, on the warning and the result
    assert w.no_estimate == boot.no_estimate > 0
    assert w.no_maximum == boot.no_maximum
    assert len(boot) == 200 - boot.failed
    assert str(w).startswith(
        f"{w.no_estimate + w.no_maximum + w.unverified + w.failed} of the 200"
    )
    assert boot.to_dict()["no_estimate"] == boot.no_estimate
    assert np.all(np.isfinite(cb))


def _one_by_one(monkeypatch):
    """Every refit is a fit of its own, which a test can put another for:
    not those of a Weibull worked out together."""
    from surpyval.univariate.parametric import _bootstrap

    monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)


def test_parametric_refits_refused_for_no_maximum_are_counted_apart(
    monkeypatch,
):
    _one_by_one(monkeypatch)
    model = sp.Weibull.fit([3.1, 4.7, 5.2, 6.9, 8.4, 9.0, 11.3, 12.8])
    fit = sp.Weibull.fit
    calls = {"n": 0}

    def sometimes(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] % 5 == 0:
            raise NoFiniteMaximumError("no failures")
        if calls["n"] % 7 == 0:
            raise RuntimeError("something else")
        return fit(*args, **kwargs)

    monkeypatch.setattr(model.dist, "fit", sometimes)
    _, msgs = _caught(
        model.cb, 5.0, method="bootstrap", n_boot=40, random_state=0
    )
    # calls 5, 10, ..., 40 refused for no maximum (8); 7, 14, 21, 28
    # failed otherwise (35 is a multiple of 5)
    assert len(msgs) == 1
    assert (msgs[0].no_estimate, msgs[0].failed) == (8, 4)
    assert str(msgs[0]).startswith("12 of the 40")


def test_parametric_kept_refit_with_no_maximum_is_reported_and_kept(
    monkeypatch,
):
    # One refit labelled "no finite maximum" (1 of 50, under 2%): the
    # bounds are those of the same refits unlabelled, and it is reported.
    _one_by_one(monkeypatch)
    x = [3.1, 4.7, 5.2, 6.9, 8.4, 9.0, 11.3, 12.8]
    plain = sp.Weibull.fit(x)
    before, msgs = _caught(
        plain.cb, 5.0, method="bootstrap", n_boot=50, random_state=0
    )
    assert msgs == []
    model = sp.Weibull.fit(x)
    fit = sp.Weibull.fit
    calls = {"n": 0}

    def labelled(*args, **kwargs):
        calls["n"] += 1
        out = fit(*args, **kwargs)
        if calls["n"] == 3:
            out.maximum = "no finite maximum"
        return out

    monkeypatch.setattr(model.dist, "fit", labelled)
    after, msgs = _caught(
        model.cb, 5.0, method="bootstrap", n_boot=50, random_state=0
    )
    np.testing.assert_array_equal(after, before)
    assert len(msgs) == 1 and msgs[0].no_maximum == 1
    assert "1 with no finite maximum, kept" in str(msgs[0])


def test_parametric_normal_data_bounds_unchanged_and_quiet():
    x = sp.Weibull.random(40, 10, 2, random_state=3)
    model = sp.Weibull.fit(x)
    cb, msgs = _caught(
        model.cb, [5.0, 10.0], method="bootstrap", n_boot=100, random_state=4
    )
    assert msgs == []
    fits = model._bootstrap_refits[(100, 4)][1]
    assert fits.no_maximum == fits.no_estimate == fits.failed == 0
    assert len(fits.fits) == 100


# -- competing risks (a cause's net bounds are its model's) ------------------


def test_competing_risks_cause_bounds_report_no_maximum():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    e = ["a", "b", "a", "a", "b", "a", "a", "a", "a", "a"]
    model = sp.ParametricCompetingRisks.fit(x, e, dist=sp.Weibull)
    _, msgs = _caught(
        model.cb,
        5.0,
        event="b",
        on="sf",
        method="bootstrap",
        n_boot=100,
        random_state=0,
    )
    # cause b has 2 failures among 10 units: many resamples have fewer
    # than 2 distinct b failures
    assert len(msgs) == 1 and msgs[0].no_estimate > 0


# -- regressions -------------------------------------------------------------


def _ph_sparse_group():
    # Two failures in the Z = 1 group: resamples with none there run the
    # coefficient off (no finite maximum).
    rng = np.random.default_rng(2)
    Z = np.repeat([0.0, 1.0], 20)
    t = 10 * rng.weibull(1.5, 40) * np.exp(-1.5 * Z)
    x, c = np.minimum(t, 10.0), (t > 10.0).astype(int)
    c[Z == 1] = 1
    c[np.flatnonzero(Z == 1)[:2]] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.WeibullPH.fit(x, Z, c=c)


def test_regression_separated_refits_are_kept_and_counted():
    model = _ph_sparse_group()
    (lo, hi), msgs = _caught(
        model.param_cb, "coef_0", method="bootstrap", n_boot=40, random_state=0
    )
    fits = model._bootstrap_refits[(40, 0)]
    assert len(msgs) == 1
    assert msgs[0].no_maximum == fits.draws.no_maximum > 0
    assert fits.params.shape[0] == 40  # kept
    # A resample with neither of the Z = 1 group's failures has a hazard
    # ratio running to 0: its coefficient enters at -inf, its limit, not
    # at the point its search stopped, and the lower end is open (#1684).
    runoff = [f for f in fits.draws.fits if f.maximum == "no finite maximum"]
    assert len(runoff) == msgs[0].no_maximum
    for f in runoff:
        assert f.limits[2] == -np.inf and np.isfinite(f.params[2])
        np.testing.assert_array_equal(f.limits[:2], f.params[:2])
    assert lo == -np.inf and model.params[2] < hi < np.inf
    # The functions are of the refits as returned (as the Cox curves are)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf = model.cb(
            5.0, [1.0], method="bootstrap", n_boot=40, random_state=0
        )
    assert np.all(np.isfinite(sf))


def test_a_distribution_parameter_running_off_has_no_value():
    # A Normal on rows whose windows are bounded above: as mu grows (and
    # sigma with it) the likelihood rises to a supremum it never reaches
    # (#594). No source defines a limit for a distribution's parameter on
    # a run-off, so the fit records each as having none (nan), and the
    # bootstrap bound on mu, most of whose refits run off, is refused,
    # saying what to use.
    data = dict(
        x=[8.0, 15.0], c=[0, 1], n=[1, 2], tl=[5.0, 14.0], tr=[9.5, 19.0]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Normal.fit(**data)
        assert model.maximum == "no finite maximum"
        assert set(model._runaway) == {"mu", "sigma"}
        assert all(np.isnan(v) for v in model._runaway.values())
        with pytest.warns(UserWarning, match="refused.*method='lr'"):
            mu = model.param_cb(
                "mu", method="bootstrap", n_boot=40, random_state=0
            )
        assert np.isnan(mu).all()
        # The ExpoWeibull whose profile rises with beta without end
        # (#584): mu, which moves with it, is missing too. (These lives are
        # proven to have no maximum, and refused: the fit made all the same)
        x = np.random.default_rng(5).weibull(2, 50) * 100
        with fit_anyway():
            expo = sp.ExpoWeibull.fit(x)
        assert set(expo._runaway) == {"alpha", "beta", "mu"}
        assert all(np.isnan(v) for v in expo._runaway.values())
        # A fit with a maximum records none
        assert sp.Weibull.fit(x)._runaway == {}


def test_an_end_on_an_observation_is_where_the_fit_puts_it():
    # A Beta4's end run onto the extreme observation (its likelihood is
    # unbounded there) is a limit the fit reaches, not a run-off: it is
    # not marked missing.
    from surpyval.tests.conformance.registry_cases import unit_interval_data

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Beta4.fit(**unit_interval_data())
    assert model.maximum == "no finite maximum"
    assert model._runaway == {}


def _separated():
    # No failures left in the Z = 0 group: the coefficient runs off, and
    # the baseline at Z = 0 with it; every resample does too. (The fit
    # refuses such data; with ``fit_anyway`` it gives the model that a
    # resample of data that are not refused is fitted by.)
    rng = np.random.default_rng(3)
    Z = np.repeat([0.0, 1.0], 15)[:, None]
    t = 10 * rng.weibull(1.5, 30)
    c = np.zeros(30, int)
    c[:15] = 1
    t[:15] = np.minimum(t[:15], 2.0)
    return t, Z, c


def _verdict(model):
    return {
        k: ("nan" if np.isnan(v) else v) for k, v in model._runaway.items()
    }


def test_separation_with_the_origin_outside_the_failing_group():
    # No failures in the Z = 0 group: the coefficient runs off, and with
    # it the baseline at Z = 0, the parameter the covariate's origin
    # moves (the linear predictor's own). Separation still: the
    # coefficient enters at +inf, its sign's infinity, in the model and
    # in all 40 refits (each started out on the ray); alpha at Z = 0 has
    # no value, alone, so its own bound refuses; beta keeps its values.
    t, Z, c = _separated()
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        model = sp.WeibullPH.fit(t, Z, c=c)
        assert _verdict(model) == {2: np.inf, 0: "nan"}
        lo, hi = model.param_cb(
            "coef_0", method="bootstrap", n_boot=40, random_state=0
        )
        with pytest.warns(UserWarning, match="refused.*method='lr'"):
            alpha = model.param_cb(
                "alpha", method="bootstrap", n_boot=40, random_state=0
            )
        assert np.isnan(alpha).all()
        beta = model.param_cb(
            "beta", method="bootstrap", n_boot=40, random_state=0
        )
    fits = model._bootstrap_refits[(40, 0)]
    runoff = [f for f in fits.draws.fits if f.maximum == "no finite maximum"]
    assert len(runoff) == 40
    assert all(f.limits[2] == np.inf and np.isnan(f.limits[0]) for f in runoff)
    assert lo == hi == np.inf and np.isfinite(beta).all()


def test_the_coefficient_bound_does_not_depend_on_the_covariate_origin():
    # Separation is a property of the linear predictor: the same data
    # coded Z, Z - 1, Z + 0.5 give the same bound on the coefficient
    # (the baseline at Z = 0 runs off or not with the origin, and is not
    # what decides it), and 2Z - 1 the same open end and half the
    # finite end, to within the fits' accuracy.
    rng = np.random.default_rng(2)
    Z = np.repeat([0.0, 1.0], 20)
    t = 10 * rng.weibull(1.5, 40) * np.exp(-1.5 * Z)
    x, c = np.minimum(t, 10.0), (t > 10.0).astype(int)
    c[Z == 1] = 1
    c[np.flatnonzero(Z == 1)[:2]] = 0
    kw = dict(method="bootstrap", n_boot=40, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bounds = {
            shift: sp.WeibullPH.fit(x, Z + shift, c=c).param_cb("coef_0", **kw)
            for shift in (0.0, -1.0, 0.5)
        }
        doubled = sp.WeibullPH.fit(x, 2 * Z - 1, c=c).param_cb("coef_0", **kw)
    for shift in (-1.0, 0.5):
        np.testing.assert_allclose(bounds[shift], bounds[0.0], rtol=1e-6)
    assert bounds[0.0][0] == -np.inf

    # Coded 2Z - 1 the coefficient is half the one on Z, exactly; the
    # same open end, and the finite end half Z's to within the fits'
    # accuracy. That accuracy is the stopping rule's: a fit stops where
    # each component of the gradient of -loglik / n, in the search's
    # coordinates u scaled by max(|u|, 1) (both ranges are between 1
    # and 100, so every floor is 1; coefficient_floor), is below
    # OPTIMUM_GTOL. A gradient g left at the stop puts the estimate
    # H^-1 g from the optimum, H the Hessian of -loglik in u, so the
    # coefficient is within n * gtol * sum_j |H^-1[c, j]| / max(|u_j|, 1)
    # of it. The search is on the centred covariate, alpha and beta
    # mapped linearly above 1 (bounds_convert), so H^-1 in u is the
    # covariance of the fit on the centred covariate, checked below.
    # Every refit is within that of its optimum (linearised at the
    # point fit's curvature, which the resamples share to first order),
    # so each order statistic, and the percentile end interpolated
    # between two, is too.
    def accuracy(Zc):
        point = sp.WeibullPH.fit(x, Zc, c=c)
        centred = sp.WeibullPH.fit(x, Zc - Zc.mean(), c=c)
        u = np.asarray(point.res["x"])
        np.testing.assert_allclose(
            np.asarray(centred.params) - [1.0, 1.0, 0.0], u, atol=1e-8
        )
        H_inv = np.asarray(centred.covariance())
        scale = np.maximum(np.abs(u), 1.0)
        return len(x) * OPTIMUM_GTOL * np.sum(np.abs(H_inv[-1]) / scale)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tolerance = accuracy(Z) / 2 + accuracy(2 * Z - 1)
    assert doubled[0] == -np.inf
    assert abs(doubled[1] - bounds[0.0][1] / 2) <= tolerance


def test_a_distributional_separation_on_alpha_agrees_with_the_ph_fit():
    # The same separation with the covariate on the Weibull's alpha in a
    # distributional fit: the same refits enter at its coefficient's
    # infinity, alpha (the parameter its linear predictor acts on) has no
    # value in them alone, and the bound has the open end.
    rng = np.random.default_rng(2)
    Z = np.repeat([0.0, 1.0], 20)
    t = 10 * rng.weibull(1.5, 40) * np.exp(-1.5 * Z)
    x, c = np.minimum(t, 10.0), (t > 10.0).astype(int)
    c[Z == 1] = 1
    c[np.flatnonzero(Z == 1)[:2]] = 0
    kw = dict(method="bootstrap", n_boot=40, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph = sp.WeibullPH.fit(x, Z, c=c)
        ph.param_cb("coef_0", **kw)
        dist = sp.WeibullDistributional.fit(
            x, Z[:, None], c=c, covariates={"alpha": [0]}
        )
        bound = dist.param_cb("alpha_coef_0", **kw)
    at_limit = [
        np.isinf(f.limits[2]) for f in ph._bootstrap_refits[(40, 0)].draws.fits
    ]
    dist_limit = [
        np.isinf(f.limits[2])
        for f in dist._bootstrap_refits[(40, 0)].draws.fits
    ]
    assert sum(at_limit) == sum(dist_limit) > 0
    assert np.isinf(bound).sum() == 1


def test_mixture_cure_incidence_separation_enters_at_its_limit():
    # Every unit of one group fails: the cure fraction's coefficient
    # runs off, logistic separation (Albert & Anderson 1984). It enters
    # at its sign's infinity, lfp_p (the parameter its linear predictor
    # acts on) has no value alone, and the others keep theirs.
    rng = np.random.default_rng(3)
    g = np.repeat([0.0, 1.0], 30)
    t = 5 * rng.weibull(1.5, 60)
    c = np.where(rng.random(60) < 0.6, 1, 0)
    c[g == 1] = 0
    t[c == 1] = 20.0
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        model = sp.WeibullMixtureCure.fit(t, g[:, None], c=c)
    names = model.parameter_names
    k = names.index("lfp_p_coef_0")
    assert model._runaway[k] == np.copysign(np.inf, model.params[k])
    assert np.isnan(model._runaway[names.index("lfp_p")])
    assert set(model._runaway) == {k, names.index("lfp_p")}


def test_the_verdict_does_not_depend_on_units_or_the_start():
    # The same data in other units of time, or of the covariate, and a
    # search started out on the run-off, give the same verdict.
    t, Z, c = _separated()
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        model = sp.WeibullPH.fit(t, Z, c=c)
        want = _verdict(model)
        for scale in (1e-3, 1e-6):
            assert _verdict(sp.WeibullPH.fit(t * scale, Z, c=c)) == want
        assert _verdict(sp.WeibullPH.fit(t, Z * 100, c=c)) == want
        # Started at the run-off estimate itself, on the ray, as each
        # bootstrap refit is (a point off the ray, the coefficient alone
        # moved, is another start, from which the search finds another
        # point)
        on_ray = np.array(model.params, dtype=float)
        assert _verdict(sp.WeibullPH.fit(t, Z, c=c, init=on_ray)) == want
        x = np.random.default_rng(5).weibull(2, 50) * 100
        expo = sp.ExpoWeibull.fit(x)
        far = sp.ExpoWeibull.fit(x, init=[147.7, 1e8, 3e-6])
    assert set(far._runaway) == set(expo._runaway) == {"alpha", "beta", "mu"}


def test_a_life_model_parameter_running_off_is_missing_and_counted():
    # An inverse power life model: resamples that lose the low stress's
    # failures run a and n off. They are not covariate coefficients, so
    # they have no value in those refits: left out of their bounds and
    # counted in the one warning.
    from surpyval import life_models as lm

    rng = np.random.default_rng(7)
    s = np.repeat([2.0, 4.0], 8)
    t = 10 * rng.weibull(2, 16) * (2 / s)
    c = np.zeros(16, int)
    c[:8] = 1
    c[0] = c[1] = 0
    t[2:8] = np.minimum(t[2:8], 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AcceleratedLife(sp.Weibull, lm.InversePower).fit(
            t, s[:, None], c=c
        )
    assert model.maximum == "verified"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lo, hi = model.param_cb(
            "a", method="bootstrap", n_boot=60, random_state=0
        )
    fits = model._bootstrap_refits[(60, 0)]
    runoff = [f for f in fits.draws.fits if f.maximum == "no finite maximum"]
    missing = sum(np.isnan(f.limits[2]) for f in fits.draws.fits)
    assert runoff and missing == len(runoff)
    said = [str(w.message) for w in rec if "no value of a " in str(w.message)]
    assert (
        len(said) == 1 and f"In {missing} of the refits the run-off" in said[0]
    )
    assert np.isfinite([lo, hi]).all()


def test_a_shape_coefficient_that_separates_enters_at_its_limit():
    # The Z = 1 group fails all at one time: its Weibull runs to a step,
    # its shape's coefficient to inf. The shape's coefficient separates
    # like any covariate coefficient: each named coefficient enters at
    # its sign's infinity, and a named baseline parameter its linear
    # predictor acts on has no value, alone.
    rng = np.random.default_rng(4)
    Z = np.repeat([0.0, 1.0], 20)
    t = 10 * rng.weibull(1.5, 40)
    t[Z == 1] = 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # (a fit asked for refuses such data)
        with fit_anyway():
            model = sp.WeibullDistributional.fit(t, Z[:, None])
    assert model.maximum == "no finite maximum"
    k = model.k_dist
    names = model.parameter_names
    assert model._runaway[names.index("beta_coef_0")] == np.inf
    for i, limit in model._runaway.items():
        if i >= k:
            assert limit == np.copysign(np.inf, model.params[i])
        else:
            assert np.isnan(limit)


def test_a_bound_with_most_refits_missing_a_parameter_is_refused(monkeypatch):
    # More than half the refits without a value of the parameter: the
    # interval of the others would be conditional on a resample having
    # one, so it is refused (nan, the engine's past-half rule), saying
    # what to use. Under half, they are
    # left out of its bound alone, and counted in the one warning.
    from surpyval.univariate.parametric import _bootstrap as pb

    _one_by_one(monkeypatch)

    x = [3.1, 4.7, 5.2, 6.9, 8.4, 9.0, 11.3, 12.8]
    real = pb._at_limits

    def missing_every(k):
        calls = {"n": 0}

        def at_limits(refit, point):
            calls["n"] += 1
            if calls["n"] % k == 0:
                # (as a refit with no value of a parameter is: one that
                # ran off)
                refit.maximum = "no finite maximum"
                return (point[0], float("nan"), *point[2:])
            return real(refit, point)

        return at_limits

    monkeypatch.setattr(pb, "_at_limits", missing_every(1))
    with pytest.warns(UserWarning, match="refused.*method='lr'"):
        cb = sp.Weibull.fit(x).param_cb(
            "alpha", method="bootstrap", n_boot=30, random_state=0
        )
    assert np.isnan(cb).all()
    # Exactly half (15 of 30) is not past half: no refusal
    monkeypatch.setattr(pb, "_at_limits", missing_every(2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = sp.Weibull.fit(x).param_cb(
            "alpha", method="bootstrap", n_boot=30, random_state=0
        )
    assert np.isfinite([lo, hi]).all()
    monkeypatch.setattr(pb, "_at_limits", missing_every(5))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lo, hi = sp.Weibull.fit(x).param_cb(
            "alpha", method="bootstrap", n_boot=30, random_state=0
        )
    assert np.isfinite([lo, hi]).all()
    said = [
        str(w.message) for w in rec if "no value of alpha" in str(w.message)
    ]
    assert len(said) == 1 and "In 6 of the refits the run-off" in said[0]


def _cox_sparse_group():
    # The Z = 1 group's only two failures are interval censored: resamples
    # with neither run the coefficient off (no finite maximum).
    rng = np.random.default_rng(2)
    Z = np.repeat([0.0, 1.0], 20)
    t = 10 * rng.weibull(1.5, 40) * np.exp(-1.5 * Z)
    c = np.where(t > 10, 1, 2)
    c[Z == 1] = 1
    c[np.flatnonzero(Z == 1)[:2]] = 2
    end = np.minimum(t, 10.0)
    x = np.column_stack(
        [
            np.where(c == 1, end, np.floor(t)),
            np.where(c == 1, end, 1 + np.floor(t)),
        ]
    )
    return x, Z, c


@pytest.mark.parametrize("cls", [sp.IntervalCoxPH, sp.CoxPH])
def test_cox_separated_refits_are_kept_and_counted(cls):
    x, Z, c = _cox_sparse_group()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = cls.fit(x, Z, c=c)
    (lo, hi), msgs = _caught(
        model.param_cb, "coef_0", method="bootstrap", n_boot=40, random_state=0
    )
    assert len(msgs) == 1
    assert msgs[0].no_maximum > 0 and msgs[0].no_estimate == 0
    # kept at their limit, +-inf on the side they ran to (-inf with no
    # failure left in the Z = 1 group), not at the point the search
    # stopped: the lower end is open
    draws = model._bootstrap(40, 0)
    draws = (draws[0] if isinstance(draws, tuple) else draws)[:, 0]
    runaway = msgs[0].no_maximum
    assert np.sum(np.isinf(draws)) == runaway
    assert np.all(np.abs(draws[np.isfinite(draws)]) < 5)
    assert lo == -np.inf and model.params[0] < hi
    # and the bootstrap variance is infinite, said with the count
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        se = model.standard_errors(
            method="bootstrap", n_boot=40, random_state=0
        )
    assert se[0] == np.inf
    said = [
        str(w.message) for w in caught if "infinite limit" in str(w.message)
    ]
    assert len(said) == 1 and said[0].startswith(f"{runaway} of the ")


def test_regression_resamples_refused_for_no_maximum(monkeypatch):
    x = sp.Weibull.random(30, 10, 2, random_state=1)
    Z = np.tile([0.0, 1.0], 15)
    model = sp.WeibullPH.fit(x, Z)
    fit = model.model.fit
    calls = {"n": 0}

    def sometimes(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] % 4 == 0:
            raise NoFiniteMaximumError("no failures")
        return fit(*args, **kwargs)

    monkeypatch.setattr(model.model, "fit", sometimes)
    _, msgs = _caught(
        model.cb, 5.0, [1.0], method="bootstrap", n_boot=20, random_state=0
    )
    assert len(msgs) == 1
    assert (msgs[0].no_estimate, msgs[0].failed) == (5, 0)
    assert model._bootstrap_refits[(20, 0)].params.shape[0] == 15


# -- degradation -------------------------------------------------------------


def _analysis():
    rng = np.random.default_rng(7)
    times = np.arange(1.0, 7.0)
    x, y, i = [], [], []
    for u in range(12):
        slope = np.exp(rng.normal(0.0, 0.3))
        x.append(times)
        y.append(slope * times * np.exp(rng.normal(0.0, 0.03, times.size)))
        i.append(np.full(times.size, u))
    x, y, i = map(np.concatenate, (x, y, i))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.DegradationAnalysis.fit(x, y, i, threshold=10.0)


def test_degradation_bootstrap_counts_refits_without_a_maximum(monkeypatch):
    from surpyval.degradation import degradation_analysis as da_module

    model = _analysis()
    t = np.array([6.0, 10.0])
    before, msgs = _caught(
        model.cb, t, method="bootstrap", n_boot=20, random_state=3
    )
    assert msgs == []
    fitter = da_module.DegradationAnalysis
    fit = fitter.fit
    calls = {"n": 0}

    def sometimes(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise NoFiniteMaximumError("no pseudo failures")
        out = fit(*args, **kwargs)
        if calls["n"] == 6:
            out.life_model.maximum = "no finite maximum"
        return out

    monkeypatch.setattr(fitter, "fit", sometimes)
    _, msgs = _caught(
        model.cb, t, method="bootstrap", n_boot=20, random_state=3
    )
    assert len(msgs) == 1
    assert (msgs[0].no_estimate, msgs[0].no_maximum) == (1, 1)
    assert str(msgs[0]).startswith("2 of the 20")


def test_a_degradation_resample_whose_stress_separates_is_kept():
    # Most units at the higher stress were stopped before they failed: a
    # resample can hold none that did. The regression of the lives on the
    # stress refuses such data, and its bootstrap keeps the resample at the
    # limit all the same. (Left out, they took the upper bound on the
    # survival at 8 and 12 from 1 to 0.96 and 0.004.)
    rng = np.random.default_rng(0)
    stress = np.repeat([0.0, 1.0], 7)
    rate = np.exp(rng.normal(0, 0.25, 14)) * np.where(stress == 1, 1.5, 1.0)
    unit = np.repeat(np.arange(14), 6)
    x = np.tile(np.arange(1.0, 7.0), 14)
    y = rate[unit] * x + rng.normal(0, 0.05, x.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.DegradationAnalysis.fit(
            x,
            y,
            unit,
            threshold=12.0,
            distribution=sp.Weibull,
            Z=stress[unit][:, None],
            censored_units=[9, 10, 11, 12, 13],
        )
    assert model.life_model.maximum == "verified"
    bounds, msgs = _caught(
        model.cb,
        [5.0, 8.0, 12.0],
        Z=[[1.0]],
        on="sf",
        method="bootstrap",
        n_boot=60,
        random_state=1,
    )
    assert len(msgs) == 1
    assert msgs[0].no_maximum > 0 and msgs[0].no_estimate == 0
    np.testing.assert_allclose(np.asarray(bounds)[:, 1], 1.0, atol=1e-6)


def test_destructive_noise_free_refits_warn_once():
    # Noise-free readings: every resample of them is noise free too, so
    # every refit has no finite maximum (sigma runs to 0). They used to
    # warn once each, 30 times; now once, with the count.
    t = np.repeat([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 3)
    y = np.exp(1 + 0.05 * t)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.DestructiveDegradation.fit(t, y, 10.0)
    assert model.maximum == "no finite maximum"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb([30.0], n_boot=30, random_state=0)
    msgs = [w.message for w in caught]
    assert len(msgs) == 1, [str(m) for m in msgs]
    assert isinstance(msgs[0], BootstrapRefitWarning)
    assert msgs[0].no_maximum == 30


def test_destructive_normal_data_quiet():
    rng = np.random.default_rng(1)
    x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
    y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
    model = sp.DestructiveDegradation.fit(x, y, threshold=20)
    _, msgs = _caught(model.cb, [30.0], n_boot=40, random_state=0)
    assert msgs == []


# -- goodness-of-fit bootstraps (p-values, said in the report's notes) -------


def test_univariate_goodness_of_fit_counts_no_maximum():
    from surpyval.diagnostics.univariate import bootstrap, no_maximum_note

    model = sp.Weibull.fit(*SPARSE)
    boot = bootstrap(model, 100, random_state=1)
    assert boot["no_estimate"] > 0
    assert boot["failed"] >= boot["no_estimate"]
    note = no_maximum_note(boot)
    total = boot["no_estimate"] + boot["no_maximum"]
    assert note.startswith(f"{total} of the 100 bootstrap refits had no")
    assert no_maximum_note({"n_boot": 10, "failed": 0}) is None


def test_a_weighted_fit_is_told_to_use_its_wald_bound():
    # A weighted fit refuses the likelihood ratio, so the refusal names
    # its (robust) Wald bound instead.
    t, Z, c = _separated()
    w = np.linspace(0.5, 1.5, 30)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        model = sp.WeibullPH.fit(t, Z, c=c, w=w)
        with pytest.warns(UserWarning, match="refused.*method='wald'"):
            alpha = model.param_cb(
                "alpha", method="bootstrap", n_boot=40, random_state=0
            )
    assert np.isnan(alpha).all()


@fit_anyway()
def test_an_offset_run_down_is_missing_and_one_on_the_first_failure_kept():
    # An offset LogNormal on symmetric data runs its offset down without
    # end: every parameter missing. A Weibull offset whose profile rises
    # to the first failure (#487) stops there, a limit the fit reaches:
    # not marked.
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        down = sp.LogNormal.fit(rng.normal(100, 5, 60), offset=True)
        corner = sp.Weibull.fit([55, 60, 70, 80, 95, 120, 140], offset=True)
    assert down.maximum == "no finite maximum"
    assert set(down._runaway) == {"gamma", "mu", "sigma"}
    assert all(np.isnan(v) for v in down._runaway.values())
    assert corner._runaway == {}

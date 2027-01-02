"""An offset fit whose offset runs onto the first failure has no maximum
(#487).

As the offset ``gamma`` approaches the smallest exact observation, that
observation's density term is the base density at its origin. Where that is
infinite (a Weibull, Gamma or LogLogistic shape below 1), or 0 and reached
only along a path on which the likelihood grows without bound (the
LogNormal), the likelihood has no finite maximum. The fit warns "No finite
maximum" once, returns where its search stopped, and recommends maximum
product of spacings; a density finite at its origin (the Exponential) has a
genuine maximum at ``gamma = x(1)`` and does not warn.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.optimised_fit import (
    _offset_is_out_of_sight,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.surpyval_data import SurpyvalData

#: Where it is proven that there is no peak at any offset the fit is refused
PROVEN = "proven to have no peak"
NO_MAXIMUM = "No finite maximum: the offset gamma"
# The issue's sample: the 3-parameter Weibull profile likelihood rises all
# the way to gamma = 55.
X = [55, 60, 70, 80, 95, 120, 140]


def _fit(dist, x=X, **kwargs):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = dist.fit(x, offset=True, **kwargs)
    return model, rec


def _anyway(dist, x=X, **kwargs):
    """The search on data that a fit refuses, asked for all the same (as a
    bootstrap's refits are)."""
    with fit_anyway():
        return _fit(dist, x, **kwargs)


def _refused(dist, x=X, **kwargs):
    with pytest.raises(NoFiniteMaximumError, match=PROVEN):
        dist.fit(x, offset=True, **kwargs)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.Gamma, sp.LogLogistic])
def test_an_offset_run_onto_the_first_failure_warns_once(dist):
    # Before: the Weibull warned "MLE Failed" and returned its start, the
    # Gamma "Precision was lost" at gamma = 55 with shape 0.027, and the
    # LogLogistic "MLE Failed" -- none said the likelihood is unbounded.
    _refused(dist)
    model, rec = _anyway(dist)
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith(NO_MAXIMUM)
    assert "how='MPS'" in message
    assert rec[0].filename == __file__
    # the answer is where the search stopped: on the first failure
    assert model.gamma == pytest.approx(55.0, abs=1e-5)
    assert model.gamma <= 55.0
    # with the density infinite at the origin: a shape below 1
    assert dist.df(np.array([0.0]), *model.params)[0] == np.inf


def test_the_weibull_profile_likelihood_rises_to_the_first_failure():
    # The profile over gamma has no interior maximum on this sample.
    data = np.asarray(X, dtype=float)
    profile = [
        -sp.Weibull.fit(data - g)._neg_ll for g in (0, 40, 54, 54.99, 54.9999)
    ]
    assert np.all(np.diff(profile) > 0)


def test_no_raw_numpy_warning_escapes():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", UserWarning)
            with fit_anyway():
                sp.Weibull.fit(X, offset=True)
    assert [str(w.message)[:18] for w in rec] == ["No finite maximum:"]


def test_mps_has_an_interior_offset():
    model, rec = _fit(sp.Weibull, how="MPS")
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    assert model.gamma < 55.0 - 1.0


def test_the_exponential_boundary_maximum_does_not_warn():
    # The two-parameter Exponential's MLE is gamma = x(1): its density is
    # finite at the origin, so the likelihood is bounded there.
    model, rec = _fit(sp.Exponential)
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    assert model.gamma == pytest.approx(55.0, abs=1e-4)


@pytest.mark.parametrize(
    "dist", [sp.Weibull, sp.Gamma, sp.LogNormal, sp.LogLogistic]
)
def test_an_interior_offset_fit_does_not_warn(dist):
    rng = np.random.default_rng(3)
    x = 40.0 + sp.Weibull.random(300, 60.0, 2.5, random_state=rng)
    model, rec = _fit(dist, x=x)
    assert not [w for w in rec if "finite maximum" in str(w.message)]
    assert model.gamma < x.min()


def test_a_lognormal_run_into_the_corner_warns():
    # sigma runs up as gamma closes on the first failure (Hill, 1963): the
    # LogNormal density is 0 at its origin, so the fit only gets there
    # along a path on which the likelihood grows without bound.
    fitter: object = sp.LogNormal
    data = SurpyvalData(np.asarray(X, dtype=float))
    results = {"params": np.array([-0.1, 12.4]), "gamma": 55.0 - 1e-12}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        flagged = fitter._warn_if_offset_at_limit(
            data, results, {}, False, False
        )
    assert flagged
    assert "density is zero at its origin" in str(rec[0].message)


# #599: the conformance fixture shifted by 5, with an observation at -1
# below the rest (9 to 22): a long left tail, which no offset LogNormal or
# Gamma has.
X_599 = np.array(
    [-1.0, 8.84, 9.956, 10.953, 11.903, 12.846, 13.816, 14.85, 15.997]
    + [17.347, 19.096, 21.954]
)
C_599 = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0])
N_599 = np.array([1, 1, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1])


@pytest.mark.parametrize("dist", [sp.LogNormal, sp.Gamma])
def test_599_an_offset_running_to_the_normal_limit_warns_once(
    dist, monkeypatch
):
    # The offset runs down towards -inf, the shape making up for it, and
    # the likelihood rises towards the Normal's (42.2653) only as
    # 1 / |gamma|: it never looked flat to the verification, every rung
    # of the ladder ran, and the fit ended "unverified" after 4-17 s.
    # Now the first rung that stops short of a maximum (or BFGS's watch
    # of its iterates) sees the Normal fit the data at least as well,
    # and the fit ends there.
    from surpyval.univariate.parametric.fitters import mle

    rungs = []
    run_rung = mle._run_rung

    def counted(fun, method, *args, **kwargs):
        rungs.append(method)
        return run_rung(fun, method, *args, **kwargs)

    monkeypatch.setattr(mle, "_run_rung", counted)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with fit_anyway():
            model = dist.fit(X_599, C_599, N_599, offset=True)
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith("No finite maximum: the " + dist.name)
    assert "approaches a Normal distribution" in message
    assert "surpyval.Normal" in message
    assert rec[0].filename == __file__
    assert model.maximum == "no finite maximum"
    assert set(rungs) == {"BFGS"}
    # On the way to the limit: below where it started, and no better
    # than the Normal
    assert model.gamma < -10
    normal = sp.Normal.fit(X_599, C_599, N_599)
    assert model.neg_ll() >= normal.neg_ll()


def test_599_the_profile_likelihood_falls_to_the_normal_limit():
    # The LogNormal profile over the offset rises all the way to the
    # Normal's likelihood as gamma -> -inf: no finite maximum.
    profile = [
        sp.LogNormal.fit(X_599 - g, C_599, N_599).neg_ll()
        for g in (-1.5, -10, -100, -1e3, -1e4)
    ]
    assert np.all(np.diff(profile) < 0)
    normal = sp.Normal.fit(X_599, C_599, N_599).neg_ll()
    assert profile[-1] - normal == pytest.approx(0, abs=1e-2)
    assert np.all(np.asarray(profile) > normal)


# #616: a smallest extreme value sample, on which the offset Weibull and
# LogLogistic run towards their limits (the Gumbel, the Logistic).
X_SEV = sp.Gumbel.random(30, 50.0, 5.0, random_state=np.random.default_rng(0))


@pytest.mark.parametrize(
    "dist, limit", [(sp.Weibull, sp.Gumbel), (sp.LogLogistic, sp.Logistic)]
)
def test_616_a_runaway_a_later_rung_reaches_is_found(dist, limit):
    # The first rung stopped somewhere unrelated (the Weibull's BFGS on a
    # loss of precision 1e7 below the answer), the only point the runaway
    # check looked at, and both fits ended "unverified" after the whole
    # ladder (gamma = -177 and -6.9e4). A later rung's point on the way to
    # the limit is checked now, and failing that the answer at the end:
    # nothing the search reached fits better than the limit.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model, rec = _anyway(dist, x=X_SEV)
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith("No finite maximum: the " + dist.name)
    assert f"approaches a {limit.name} distribution" in message
    assert rec[0].filename == __file__
    assert model.maximum == "no finite maximum"
    # on the way to the limit, and no better than it
    assert model.gamma < X_SEV.min() - 50
    assert model.neg_ll() >= limit.fit(X_SEV).neg_ll() - 1e-9


def test_616_an_interior_offset_fit_does_not_warn_after_the_first_rung():
    # The checks after the first rung only look at a point moving towards
    # the limit and no better than it: a Weibull sample with an interior
    # offset ends verified as before.
    rng = np.random.default_rng(3)
    x = 40.0 + sp.Weibull.random(30, 60.0, 4.0, random_state=rng)
    model, rec = _fit(sp.Weibull, x=x)
    assert not rec
    assert model.maximum == "local maximum"


@pytest.mark.parametrize(
    "dist, limit",
    [
        (sp.LogNormal, sp.Normal),
        (sp.Gamma, sp.Normal),
        (sp.LogLogistic, sp.Logistic),
    ],
)
def test_616_offset_mps_running_to_the_limit_warns_once(dist, limit):
    # Maximum product of spacings on the #599 data: the LogNormal took
    # 32 s and warned "MPS FAILED", the Gamma leaked seven autograd
    # "Output seems independent of input" warnings, and the LogLogistic
    # raised TypeError('first operand must be array'). The objective was
    # NaN at every point (a truncation at 0 that the -1 lies below); with
    # that gone, the spacings have no finite maximum either: the profile
    # over gamma falls towards the limit's.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", UserWarning)
            model = dist.fit(X_599, C_599, N_599, offset=True, how="MPS")
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith(
        f"No finite maximum: the {dist.name}'s product of spacings"
    )
    assert f"surpyval.{limit.name}" in message
    assert rec[0].filename == __file__
    # On the way to the limit, and no better than it (where BFGS stops
    # short there the fit stops with it; where it does not, at the end)
    assert model.gamma < X_599.min() - 10
    spaced = limit.fit(X_599, C_599, N_599, how="MPS")
    assert model.res.fun >= spaced.res.fun


def test_616_offset_mps_weibull_finds_its_optimum():
    # The Weibull's start was its probability-plot shape and scale (1.5e4,
    # 8.5e4) under a replaced offset, where every spacing is 0: the
    # objective was infinite at the start and the fit returned it with
    # "MPS FAILED". From a start on the data shifted by that offset, it
    # finds the optimum below the Gumbel limit's objective.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X_599, C_599, N_599, offset=True, how="MPS")
    gumbel = sp.Gumbel.fit(X_599, C_599, N_599, how="MPS")
    assert model.res.success
    assert model.res.fun < gumbel.res.fun


def _count_evaluations(monkeypatch):
    """A list whose length is the number of likelihood evaluations."""
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    calls = []
    neg_ll = ParametricFitter._neg_ll_func

    def counted(self, *args, **kwargs):
        calls.append(1)
        return neg_ll(self, *args, **kwargs)

    monkeypatch.setattr(ParametricFitter, "_neg_ll_func", counted)
    return calls


# A Weibull of shape 0.8 offset by 5: no interior maximum
X_SHAPE_08 = 5 + sp.Weibull.random(
    30, 10, 0.8, random_state=np.random.default_rng(0)
)


@pytest.mark.parametrize("x", [X, X_SHAPE_08], ids=["487", "shape-0.8"])
@pytest.mark.parametrize("dist", [sp.Weibull, sp.Gamma, sp.LogLogistic])
def test_622_a_run_into_the_first_failure_ends_quickly(dist, x, monkeypatch):
    # The first search stops on its way onto the first failure with a
    # shape below 1 (BFGS's line search fails on the steepening rise), or
    # there. The rest of the ladder then took it into the corner: 4,700
    # to 15,000 likelihood evaluations and 2-6 s, ending "No finite
    # maximum", "unverified" or "MLE Failed" as the last rung happened to
    # stop. Now the search ends there, with one warning.
    calls = _count_evaluations(monkeypatch)
    model, rec = _anyway(dist, x=x)
    assert len(calls) < 500
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    assert str(rec[0].message).startswith(NO_MAXIMUM)
    assert "how='MPS'" in str(rec[0].message)
    assert rec[0].filename == __file__
    assert model.maximum == "no finite maximum"
    assert model.gamma == pytest.approx(np.min(x), abs=1e-6)


def _lead_sample(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.choice([15, 30, 100]))
    gamma = float(rng.uniform(0, 50))
    beta = float(rng.uniform(0.8, 4))
    return gamma + sp.Weibull.random(n, 10, beta, random_state=rng)


@pytest.mark.parametrize("seed", [21, 27])
def test_622_a_later_rung_run_into_the_first_failure_ends_there(
    seed, monkeypatch
):
    # Fifteen points from a Weibull of shape 1.2 (3.1) offset by 15.7
    # (30.3): the first rung stops near the first failure with a shape
    # just above 1, and a later one runs onto it. The ladder went on to
    # Nelder-Mead and Powell (5,400 and 15,500 evaluations) and ended
    # "unverified", or "MLE Failed" returning its start.
    x = _lead_sample(seed)
    calls = _count_evaluations(monkeypatch)
    model, rec = _anyway(sp.Weibull, x=x)
    assert len(calls) < 1500
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    assert str(rec[0].message).startswith(NO_MAXIMUM)
    assert model.maximum == "no finite maximum"
    assert model.gamma == pytest.approx(np.min(x), abs=1e-6)


def _location_sample(family, seed):
    """A sample of 15, 30 or 100 from a location-scale ``family`` (the
    limits of the offset families) at 50, its scale 2 to 10: a symmetric
    or left skewed sample, on which an offset fit can run to the limit."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([15, 30, 100]))
    scale = float(rng.uniform(2, 10))
    return family.random(n, 50.0, scale, random_state=rng)


@pytest.mark.parametrize("seed", [1, 13, 27])
def test_627_a_left_skewed_loglogistic_runs_to_the_logistic_quickly(
    seed, monkeypatch
):
    # Smallest extreme value samples (left skewed): the offset LogLogistic
    # runs to the Logistic. Newton's test reads rounding that far out, so
    # the runaway was only called at the end of the ladder (after 1,800,
    # 1,100 and 3,100 evaluations on these; the first search of seed 13
    # and 27 overshot to where the likelihood is not finite, and TNC ran
    # its 1,000 from the start). Now the rung that reaches the run ends
    # the search, after a profile over the offset finds nothing on the way
    # fitting better than the limit.
    x = _location_sample(sp.Gumbel, seed)
    calls = _count_evaluations(monkeypatch)
    model, rec = _anyway(sp.LogLogistic, x=x)
    assert len(calls) < 600
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith("No finite maximum: the LogLogistic")
    assert "approaches a Logistic distribution" in message
    assert model.maximum == "no finite maximum"
    assert model.gamma < x.min() - 1e4
    assert model.neg_ll() >= sp.Logistic.fit(x).neg_ll() - 1e-9


@pytest.mark.parametrize("dist", [sp.LogNormal, sp.Gamma])
def test_627_a_flat_maximum_just_above_the_normal_is_not_a_runaway(dist):
    # Thirty points from a Normal: the profile likelihood over the offset
    # has a very flat maximum near gamma = -150, 0.012 above the Normal
    # limit's log-likelihood. The search stopped on the way, its profile
    # flat to the verification's tolerance, and was called a runaway
    # ("No finite maximum") though it already fitted better than the
    # limit. Now a point better than the limit is not a runaway, and the
    # fit ends at the maximum.
    x = _location_sample(sp.Normal, 6)
    model, rec = _fit(dist, x=x)
    assert not rec, [str(w.message)[:60] for w in rec]
    assert model.maximum == "local maximum"
    normal = sp.Normal.fit(x).neg_ll()
    assert model.neg_ll() < normal - 0.01
    assert -300 < model.gamma < x.min()


def test_627_a_runaway_still_runs_where_nothing_beats_the_limit():
    # The same family of samples where the profile rises all the way to
    # the Normal: still "No finite maximum", towards the Normal.
    x = _location_sample(sp.Normal, 0)
    model, rec = _anyway(sp.LogNormal, x=x)
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    assert "approaches a Normal distribution" in str(rec[0].message)
    assert model.maximum == "no finite maximum"


def test_a_maximum_that_the_search_has_not_reached_is_looked_for():
    # Fifteen points from a Normal: the search stopped on its way, at an
    # offset of -19, where it fits worse than the Normal, and was called a
    # runaway. Its maximum is near -222, 0.0016 better than the Normal
    # (the profile over the offset, in closed form).
    x = np.random.default_rng([20261225, 620, 8])
    x = x.normal(100, 5, int(x.choice([15, 40, 150])))

    def profile(gamma):
        logs = np.log(x - gamma)
        spread = np.log(2 * np.pi * np.e * logs.var())
        return logs.sum() + x.size * spread / 2

    best = min(profile(g) for g in np.linspace(-400, -100, 61))
    assert best < sp.Normal.fit(x).neg_ll() - 0.0015
    model, rec = _fit(sp.LogNormal, x=x)
    assert not rec, [str(w.message)[:60] for w in rec]
    assert model.maximum == "local maximum"
    assert model.neg_ll() < best + 1e-6


def test_627_the_comparison_with_the_limit_has_a_tolerance():
    # A point within rounding of the limit (1.8e-7 better, where the
    # family is computed far out) is on the way to it; one clearly
    # better is not.
    from surpyval.univariate.parametric.fitters import mle

    def judge(here, limit):
        return mle._Judge(
            lambda x, *args: here,
            None,
            None,
            (True, False, False, True),
            np.array([0.0]),
            0.0,
            1.0,
            (lambda u: np.asarray(u, dtype=float),),
            {},
            [],
            lambda: limit,
        )

    below = np.array([-5.0])
    assert judge(100.0, 100.0 + 1.8e-7).toward_limit(below)
    assert not judge(100.0, 100.0 + 1.8e-7).beats_limit(below)
    assert judge(100.0, 100.01).beats_limit(below)
    assert not judge(100.0, 100.01).toward_limit(below)
    # not moved down from the start: neither
    assert not judge(100.0, 100.0).toward_limit(np.array([1.0]))


def test_630_offset_mps_without_a_limit_family_fails_fast(monkeypatch):
    # An offset ExpoWeibull on the #599 data: its spacings run off with no
    # limit family to compare with. BFGS diverged and Newton-CG took 32 s
    # of a 34 s fit before "MPS FAILED"; a diverged BFGS goes to the
    # derivative-free rung now, and the same answer comes back.
    #
    # Whether BFGS diverges or loses precision at a finite point on the
    # way (offset -6e4) depends on how numpy rounds: it diverged with this
    # machine's AVX-512 kernels and stopped with the AVX2 ones of CI's
    # runners (seen on 3.11, numpy 2.4 / scipy 1.17), where Newton-CG
    # then took 19 of 21 s. A finite stop now goes to the derivative-free
    # rung too, which shows the run-off. The two paths end at different
    # points of the run-off, where the objective is flat (within 1e-5),
    # one "MPS FAILED" (the rung hit its evaluation cap from the cold
    # start) and the other "No finite maximum"; either says there is no
    # answer and points to how='MLE'. What is checked is that it fails
    # fast (no Newton-CG, the rung that took the time) with one warning.
    from surpyval.univariate.parametric import fitters

    methods = []
    newton = fitters.minimize_with_gradient

    def counted(*args, **kwargs):
        methods.append(kwargs.get("method"))
        return newton(*args, **kwargs)

    monkeypatch.setattr(fitters, "minimize_with_gradient", counted)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = sp.ExpoWeibull.fit(X_599, C_599, N_599, offset=True, how="MPS")
    assert "Newton-CG" not in methods
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith(
        ("MPS FAILED: the maximum product", "No finite maximum: the Expo")
    ), message
    assert "how='MLE'" in message
    assert rec[0].filename == __file__
    assert model.res.fun == pytest.approx(2.55435, abs=1e-5)


def test_630_an_mps_success_on_a_flat_objective_is_checked():
    # The offset LogLogistic on the #599 rows (no counts): BFGS reported
    # success with the offset run down to -1.5e5, on the flat objective on
    # the way to the Logistic, and the fit ended there in silence.
    #
    # Whether BFGS reports success on the flat stretch or diverges past it
    # depends on how numpy rounds: with 3.11's numpy 2.4 / scipy 1.17 and
    # AVX-512 kernels it diverged, and the derivative-free rung (from the
    # cold start, as after any divergence) stopped at its evaluation cap
    # further out, offset -2e7. Either way the fit must say that there is
    # no finite maximum, which is what this checks.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model = sp.LogLogistic.fit(X_599, offset=True, how="MPS")
    assert model.res.success or model.res.optimizer == "Nelder-Mead"
    assert len(rec) == 1, [str(w.message)[:60] for w in rec]
    message = str(rec[0].message)
    assert message.startswith("No finite maximum: the LogLogistic's")
    assert "surpyval.Logistic" in message


def test_630_ordinary_mps_fits_are_verified_and_silent():
    x = 40.0 + sp.Weibull.random(30, 60.0, 4.0, random_state=3)
    for kwargs in ({}, {"offset": True}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sp.Weibull.fit(x, how="MPS", **kwargs)


@pytest.mark.parametrize("form", ["lfp", "zi"])
def test_issue_2043_no_spacings_for_a_share_or_zeros(form):
    # how='MPS' takes neither, so neither the fit's warning nor the
    # likelihood-ratio refusal may send there
    x = 5 + 10 * np.random.default_rng(1).weibull(0.6, 12)
    c = np.zeros(12)
    if form == "lfp":
        x, c = np.r_[x, np.full(5, x.max())], np.r_[c, np.ones(5)]
    else:
        x, c = np.r_[np.zeros(3), x], np.zeros(15)
    kwargs = {"c": c, "offset": True, form: True}
    with pytest.raises(ValueError, match="only be made with MLE"):
        sp.Weibull.fit(x, how="MPS", **kwargs)
    with pytest.warns(UserWarning) as rec:
        fit = sp.Weibull.fit(x, **kwargs)
    with pytest.raises(ValueError, match="unbounded") as no:
        fit.param_cb("beta", method="lr")
    assert "No finite maximum" in str(rec[0].message)
    assert "fixed={'gamma': value}" in str(rec[0].message)
    assert "fixed={'gamma': value}" in str(no.value)
    assert not any("MPS" in str(w.message) for w in rec)
    assert "MPS" not in str(no.value)
    # which does
    held = sp.Weibull.fit(x, fixed={"gamma": 4.9}, **kwargs)
    assert np.all(np.isfinite(held.param_cb("beta", method="lr")))


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Gamma"])
def test_issue_2043_the_zeros_do_not_hide_an_unbounded_likelihood(name):
    # The offset was compared with the smallest observation, a zero: the
    # fit said it was not verified, and could give the search's start.
    dist = getattr(sp, name)
    lives = [5.0, 5.01, 5.3, 6.0, 7.5, 11.0, 20.0, 60.0, 150.0]
    with pytest.warns(UserWarning, match="No finite maximum") as rec:
        model = dist.fit([0.0] * 3 + lives, offset=True, zi=True)
    assert "the smallest observation other than 0, 5 (" in str(rec[0].message)
    assert model.maximum == "no finite maximum"
    assert model.gamma == pytest.approx(5.0, abs=1e-6)
    assert model.f0 == pytest.approx(0.25, abs=1e-6)
    # Failures below 0, where the offset is negative, are failures too
    with pytest.warns(UserWarning, match="No finite maximum") as rec:
        model = dist.fit(
            [0.0] * 3 + [x - 8.0 for x in lives], offset=True, zi=True
        )
    assert "other than 0, -3 (" in str(rec[0].message)
    assert model.gamma == pytest.approx(-3.0, abs=1e-6)


def test_issue_2043_an_ordinary_zero_inflated_offset_fit_is_verified():
    lives = [12.0, 15, 17, 18, 21, 22, 25, 26, 28, 30, 33]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit([0.0] * 3 + lives, offset=True, zi=True)
        plain = sp.Weibull.fit(lives, offset=True)
    assert model.maximum == "local maximum"
    assert model.gamma == pytest.approx(plain.gamma, rel=1e-4)


@pytest.mark.parametrize("dist", [sp.Exponential, sp.Rayleigh])
@pytest.mark.parametrize("kind", ["exact", "censored", "truncated", "mixed"])
def test_2043_an_offset_fits_verdict_does_not_depend_on_where_0_is(dist, kind):
    # With an offset the family starts at the offset. Values that were all
    # below 0 were read as left censored, and the fit, at its maximum, said
    # that it had none.
    x = 0.01 + np.round(4 * np.random.default_rng(4).weibull(1.5, 30), 3)
    rows = {}
    if kind == "censored":
        rows["c"], x = (x > 5).astype(int), np.minimum(x, 5)
    elif kind == "truncated":
        rows["tl"] = np.full(30, -0.2)
    elif kind == "mixed":
        rows["c"] = np.where(np.arange(30) % 2, 1, -1)
    fits = []
    for shift in (0.0, -45.0):
        moved = {k: v + shift if k == "tl" else v for k, v in rows.items()}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fits.append(dist.fit(x + shift, offset=True, **moved))
    # (a Rayleigh with late entry has no proof)
    open_ = dist is sp.Rayleigh and kind == "truncated"
    says = "not proven" if open_ else "verified"
    assert [m.maximum for m in fits] == [says] * 2
    assert fits[1].gamma + 45 == pytest.approx(fits[0].gamma, abs=1e-4)


@pytest.mark.parametrize("dist", [sp.Exponential, sp.Rayleigh])
def test_2043_data_that_bound_no_failure_still_have_no_maximum(dist):
    x = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    for shift in (0.0, -20.0):
        for c in (-1, 1):
            with pytest.raises(ValueError, match="no maximum|only right"):
                dist.fit(x + shift, c=[c] * 5, offset=True)
    # (and without an offset, from the bottom of the window)
    with pytest.warns(UserWarning, match="bounds a failure from below"):
        model = dist.fit(xl=[0.5] * 5, xr=x, tl=0.5)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("shift", [0.0, 30.0, -30.0])
def test_2043_an_offset_out_of_sight_of_the_data_is_no_maximum(shift):
    # The likelihood rises all the way to a constant chance of failure (of
    # 3 / 5 for the first rows) as gamma runs to -inf. Where the search got
    # to -1e16, x - gamma had lost the data's digits, and what it saw flat
    # was a verified maximum, in silence. (Where it stops short of that, by
    # chance, the fit is "unverified", and warns too.)
    for x, c in (
        ([3.0, 6, 9, 10, 12], [-1, 1, -1, -1, 1]),
        *(_mixed(seed) for seed in (2063, 1068, 3006, 3110, 3179)),
    ):
        with pytest.warns(UserWarning, match="axim"):
            model = sp.Rayleigh.fit(np.array(x) + shift, c=c, offset=True)
        out = _offset_is_out_of_sight(np.array(x) + shift, model.gamma)
        assert model.maximum in ("no finite maximum", "unverified")
        assert model.maximum == "no finite maximum" or not out


def test_2043_which_offsets_are_out_of_sight():
    x = np.array([3.0, 6.0, 12.0])
    for shift in (0.0, -30.0, 1e6):
        assert _offset_is_out_of_sight(x + shift, -9.8e15)
        assert not _offset_is_out_of_sight(x + shift, shift - 1e10)
        assert not _offset_is_out_of_sight(x + shift, shift + 2.9)
    # Values with few digits of their own, and an offset beside them
    far = 1.7e18 + 256.0 * np.array([0.0, 400.0, 1000.0])
    assert not _offset_is_out_of_sight(far, 1.7e18 - 256.0)
    # An interval's infinite end, and values with no range
    ends = np.array([[1.0, np.inf], [2.0, 4.0]])
    assert _offset_is_out_of_sight(ends, -1e16)
    assert not _offset_is_out_of_sight([5.0, 5.0], -1e16)


def _mixed(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 14))
    x = np.round(rng.weibull(1.5, n) * 10 + 0.01, 2)
    return x, np.where(rng.random(n) < rng.uniform(0.2, 0.8), 1, -1)


def test_2043_values_far_from_0_keep_their_offsets_maximum():
    # A range of about 1000 spacings of the values themselves: the offset
    # is beside them, and has as many digits as they have
    x = 1.7e18 + 256.0 * np.round(
        1000 * np.random.default_rng(0).exponential(1.0, 40)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Exponential.fit(x, offset=True)
    assert x.min() - model.gamma < np.ptp(x)
    assert model.maximum != "no finite maximum"

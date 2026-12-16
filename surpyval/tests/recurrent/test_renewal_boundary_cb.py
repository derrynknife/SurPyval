"""Confidence bounds of a renewal model whose restoration parameter is on
the edge of its range (#461, #1634).

A Kijima ``q`` driven to 0, or an ARA / ARI ``rho`` to 1, has no Wald
interval: the likelihood is not regular there and the restoration
parameter has no variance, so its Wald bound is ``nan`` with a warning
that says to use ``method="lr"`` (it used to return the profile interval
silently, #1634). Its ``method="lr"`` interval is the profile-likelihood
one -- the values the likelihood-ratio test does not reject, the
restricted model refitted at each, as ``repair_test`` refits it -- which
is one-sided, from the edge; the other parameters' Wald intervals are
those of the model held on the edge.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.recurrent import ARA, ARI, GeneralizedRenewal
from surpyval.tests._helpers import fresh_conformance_fit, no_warnings
from surpyval.tests.conformance.registry import CASES, fitted

X = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2])
C = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1])
I = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])


@pytest.mark.parametrize(
    "fitter, name, edge", [(GeneralizedRenewal, "q", 0.0), (ARA, "rho", 1.0)]
)
def test_restoration_on_its_edge_has_a_profile_interval(fitter, name, edge):
    model = fitter.fit(X, I, C)
    assert abs(model.params[0] - edge) < 1e-6
    two = no_warnings(model.param_cb, name, method="lr")
    assert np.all(np.isfinite(two))
    # One-sided, from the edge.
    far = 1 if edge == 0.0 else 0
    assert two[1 - far] == edge and two[far] != edge
    # Its far end is where twice the drop of the profile log-likelihood
    # is the chi-squared(1) 95% point.
    restricted, _ = model._restricted_maximum(two[far], [model._mle[1:]])
    drop = 2 * (model.log_likelihood + restricted)
    assert drop == pytest.approx(chi2.ppf(0.95, 1), abs=1e-5)
    # A one-sided bound is the end of the two-sided bound at twice the
    # level; towards the edge it is the edge itself.
    toward, away = ("lower", "upper") if edge == 0.0 else ("upper", "lower")
    two_10 = no_warnings(model.param_cb, name, alpha_ci=0.1, method="lr")
    assert no_warnings(model.param_cb, name, bound=toward, method="lr") == [
        edge
    ]
    np.testing.assert_allclose(
        no_warnings(model.param_cb, name, bound=away, method="lr"),
        [two_10[far]],
        rtol=1e-6,
    )
    # A higher level is wider.
    assert abs(two[far] - edge) > abs(two_10[far] - edge)
    wide = no_warnings(model.param_cb, name, alpha_ci=0.01, method="lr")
    assert abs(wide[far] - edge) > abs(two[far] - edge)


def test_others_are_the_wald_bounds_of_the_model_on_the_edge():
    # With q = 0 the generalized renewal process is the renewal process:
    # its alpha and beta are the Weibull fit to the times between
    # failures, and their covariance that fit's. (The Hessian across the
    # edge gave alpha a standard error of 0.509 here, and -10.6 as a
    # variance on the conformance fixture.)
    model = GeneralizedRenewal.fit(X, I, C)
    gaps, cens = [], []
    for item in np.unique(I):
        gaps += list(np.diff(np.r_[0.0, X[I == item]]))
        cens += list(C[I == item])
    weibull = sp.Weibull.fit(np.array(gaps), c=np.array(cens))
    np.testing.assert_allclose(model.params[1:], weibull.params, rtol=1e-5)
    cov = model.covariance()
    assert np.isnan(cov[0]).all() and np.isnan(cov[:, 0]).all()
    np.testing.assert_allclose(cov[1:, 1:], weibull.hess_inv, rtol=2e-3)
    for k, name in enumerate(("alpha", "beta"), start=1):
        bounds = no_warnings(model.param_cb, name)
        assert bounds[0] < model.params[k] < bounds[1]


@pytest.mark.parametrize("name", ["GeneralizedRenewal", "ARA", "ARI"])
def test_conformance_fixtures_have_bounds_for_every_parameter(name):
    # The pinned cases: q = 2.7e-16, rho = 1 - 3e-16 and rho = 1.0, whose
    # param_cb was nan with a warning for the restoration parameter and
    # for alpha.
    model = fitted([c for c in CASES if c.name == name][0])
    for k, (parameter, value) in enumerate(
        zip(model.parameter_names, model.params)
    ):
        how = "lr" if k == 0 else "wald"
        bounds = no_warnings(model.param_cb, parameter, method=how)
        assert np.all(np.isfinite(bounds))
        assert bounds[0] <= value <= bounds[1]


def test_repr_prints_the_profile_interval_and_says_so():
    model = GeneralizedRenewal.fit(X, I, C)
    text = repr(model)
    assert "profile-likelihood one, from the" in text
    line = [r for r in text.splitlines() if r.strip().startswith("q ")][0]
    assert line.split()[-3:] == ["nan", "0", "0.09235"]
    table = model.summary()
    np.testing.assert_allclose(
        table.loc["q", ["lower 95%", "upper 95%"]].to_numpy(float),
        model.param_cb("q", method="lr"),
    )


def test_interior_restoration_keeps_its_wald_interval():
    # Off the edge nothing changes: the Wald interval on the log scale,
    # from the Hessian over every parameter (repair_test's example, q =
    # 2.63).
    rng = np.random.default_rng(8)
    rows = []
    for k in range(8):
        T = rng.uniform(6000, 12000)
        N = rng.poisson(2e-4 * T**1.35)
        ts = np.sort(T * rng.random(N) ** (1 / 1.35))
        rows += [(h, k, 0) for h in ts] + [(T, k, 1)]
    x, i, c = map(np.array, zip(*rows))
    model = GeneralizedRenewal.fit(x, i, c)
    assert model.params[0] > 1  # inside its range
    cov = model.covariance()
    np.testing.assert_allclose(cov, full_hessian_inverse(model), rtol=1e-12)
    var = cov[0, 0]
    q = model.params[0]
    want = q * np.exp(np.array([-1, 1]) * 1.959963984540054 * np.sqrt(var) / q)
    np.testing.assert_allclose(
        no_warnings(model.param_cb, "q"), want, rtol=1e-8
    )


def full_hessian_inverse(model):
    from surpyval.utils.linalg import scale_free_hessian

    return np.linalg.inv(scale_free_hessian(model._neg_ll, model._mle))


# ---------------------------------------------------------------------------
# #411: the conformance fixture's fit, ``q`` at 2.7e-16.
# ---------------------------------------------------------------------------


# -- #411: a Wald bound that does not exist warns and is nan ----------------
def test_param_cb_at_a_restoration_boundary_is_one_sided():
    # GeneralizedRenewal's fixture fit puts q at 2.7e-16, where the inverse
    # Hessian's diagonal is negative: param_cb was [nan, nan] with only
    # numpy's raw "invalid value encountered in sqrt". Since #461 q gets
    # its one-sided profile-likelihood interval from the boundary, and
    # alpha the Wald interval of the model held there, without a warning.
    model = fresh_conformance_fit("GeneralizedRenewal")
    with np.errstate(all="raise"):
        q = no_warnings(model.param_cb, "q", method="lr")
        alpha = no_warnings(model.param_cb, "alpha")
    assert q[0] == 0 and 0 < q[1] < 1
    assert np.all(np.isfinite(alpha)) and alpha[0] < alpha[1]


@pytest.mark.parametrize(
    "fitter, name", [(GeneralizedRenewal, "q"), (ARA, "rho")]
)
def test_restoration_one_sided_beyond_one_half_is_the_far_side(fitter, name):
    # A one-sided bound at alpha_ci above one half is the other side's at
    # 1 - alpha_ci, as every likelihood-ratio bound has it (and the Wald
    # bounds); it was the estimate (the edge, for a fit on its edge).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(X, I, C)
        for side, other in (("lower", "upper"), ("upper", "lower")):
            far = model.param_cb(name, alpha_ci=0.6, bound=side, method="lr")
            near = model.param_cb(name, alpha_ci=0.4, bound=other, method="lr")
            np.testing.assert_array_equal(far, near)


@pytest.mark.parametrize(
    "fitter, name", [(GeneralizedRenewal, "q"), (ARA, "rho")]
)
def test_wald_on_the_edge_is_nan_and_says_to_use_lr(fitter, name):
    # The delta method needs the variance, which a restoration parameter
    # on the edge of its range does not have (the likelihood is not
    # regular there): the Wald bound is nan with a warning naming
    # method='lr'. It used to be the profile interval, given silently
    # under method='wald' (#1634).
    model = fitter.fit(X, I, C)
    for bound, size in (("two-sided", 2), ("lower", 1), ("upper", 1)):
        with pytest.warns(RuntimeWarning, match="boundary") as got:
            out = model.param_cb(name, bound=bound)
        assert "method='lr'" in str(got[0].message)
        assert out.shape == (size,) and np.isnan(out).all()


def _kijima_ii_on_its_edge():
    from surpyval.tests.conformance.registry_fixtures import recurrent_data

    d = recurrent_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedRenewal.fit(d["x"], d["i"], d["c"], kijima="ii")
    assert model.params[0] < 1e-6
    return model


#: The first crossing of the 95% quantile by the Kijima-II q's profile on
#: the conformance data, from the estimate at 0. The profile is not
#: monotone: its deviance is 1.42 at q = 0.05, 3.84 at 0.1406, 8.21 at 0.5,
#: 5.32 at 2, 2.59 at 20 and 2.25 at 100 (an independent Nelder-Mead
#: profile, 20 starts each).
KIJIMA_II_Q_UPPER = 0.14065382


def test_kijima_ii_q_on_its_edge_stops_at_the_first_crossing():
    model = _kijima_ii_on_its_edge()
    lower, upper = model.param_cb("q", method="lr")
    assert lower == 0.0
    assert upper == pytest.approx(KIJIMA_II_Q_UPPER, rel=1e-6)
    restricted, _ = model._restricted_maximum(upper, [model._mle[1:]])
    drop = 2 * (model.log_likelihood + restricted)
    assert drop == pytest.approx(chi2.ppf(0.95, 1), abs=1e-5)


def test_kijima_ii_q_on_its_edge_by_profile_bounds():
    # param_cb takes an edge restoration parameter's interval from
    # profile_bounds, over the region at the fit's own q (#1805). Here the
    # region is built at q = 0 exactly, the edge the fit reached: the fit's
    # own q (2.8e-16 here) depends on the platform's rounding, and before
    # #1690 the walk from it read the profile right at some such values
    # (1e-12) and wrong at others (0, 1e-16, 1e-9), so the engine is held
    # to the answer from the edge itself as well.
    from surpyval._likelihood_ratio.profile import profile_bounds
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    model = _kijima_ii_on_its_edge()
    params = np.array(model._mle, dtype=float)
    params[0] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cov = model.covariance()
    region = LikelihoodRegion(
        lambda theta: float(model._neg_ll(theta)),
        params,
        list(model.parameter_names),
        model._parameter_bounds(),
        set(),
        cov,
    )
    out = profile_bounds(region, "q", 0.05, "two-sided")
    assert out[0] == 0.0
    assert out[1] == pytest.approx(KIJIMA_II_Q_UPPER, rel=1e-6)


def test_kijima_ii_q_on_its_edge_open_side_is_warned():
    # At a level the profile never reaches (its deviance levels off near
    # 2.25 as q grows; the critical value at alpha_ci = 1e-10 is 41.8),
    # the far side is the end of the range, inf, with the engine's warning
    # that the side is open. The edge's own search gave inf silently.
    model = _kijima_ii_on_its_edge()
    with pytest.warns(RuntimeWarning, match="no upper end"):
        out = model.param_cb("q", method="lr", alpha_ci=1e-10)
    assert out[0] == 0.0 and out[1] == np.inf


#: ARI on the docstring data, rho = 1: the 95% profile-likelihood lower
#: bound on alpha, from an L-BFGS-B profile of the test's own (rho in
#: [0, 1], beta free, 30 starts) solved by brentq to 1e-8: the deviance
#: there is 3.8414588, and at 0.973 (what the profile search gave before
#: #1697) it is 0.78.
ARI_ALPHA_LOWER = 0.6349311


def test_lr_on_a_lifetime_parameter_of_an_edge_fit():
    # The profile maximises over the restoration parameter held on the
    # edge of its range (#1697): ARI's alpha lower bound is the first
    # crossing, and the others' ends are on the quantile.
    model = ARI.fit(X, I, C)
    assert model._edge_value() == 1.0
    lower, upper = model.param_cb("alpha", method="lr")
    assert lower == pytest.approx(ARI_ALPHA_LOWER, rel=1e-5)
    assert lower < model.params[1] < upper
    for fitter in (GeneralizedRenewal, ARA, ARI):
        model = fitter.fit(X, I, C)
        assert model._edge_value() is not None
        for name in model.parameter_names[1:]:
            ends = no_warnings(model.param_cb, name, method="lr")
            assert ends[0] < model.params[model.parameter_names.index(name)]
            assert np.all(np.isfinite(ends))


#: The Kijima-II fit on the conformance data (q = 0): the 90% two-sided
#: likelihood-ratio lower bound on alpha, the crossing of an independent
#: L-BFGS-B profile (q in [0, inf), beta free, 18 starts; deviance 4.58
#: at 10, 3.20 at 11, 1.45 at 12, 0.39 at 13) solved by brentq to 1e-9.
KIJIMA_II_ALPHA_LOWER_90 = 11.2462352


def test_kijima_ii_alpha_lower_bound_on_an_edge_fit():
    # (#1733: the search read alpha's profile as too flat to solve beyond
    # its walk, nan, with q on its edge; fixed by #1740)
    model = _kijima_ii_on_its_edge()
    lower = model.param_cb("alpha", 0.1, method="lr")[0]
    assert lower == pytest.approx(KIJIMA_II_ALPHA_LOWER_90, rel=1e-5)


#: The upper end of the same 90% interval: the crossing of the same kind
#: of independent profile (L-BFGS-B over log q in [-40, 120] and beta,
#: 104 starts, and q = 0 with 5 starts; deviance 2.7099 at 17.92, 5.01 at
#: 20) solved by brentq to 1e-10: 17.91600655502974.
KIJIMA_II_ALPHA_UPPER_90 = 17.91600656

#: A point of the second, disconnected piece of the 90% likelihood-ratio
#: set on alpha (#1739): with alpha = 4.28, q = exp(120) and beta =
#: 0.99547584 the deviance is 1.7183, below chi2_1(0.9) = 2.7055. It is
#: the least deviance at alpha = 4.28 found by the profile above (the
#: optimum on the edge log q = 120: the branch is q -> inf, beta -> 1).
#: The same profile is 3.3157 at alpha = 8 and 2.6574 at 2.8: the set is
#: about [2.8, 6.9] and [11.25, 17.92].
KIJIMA_II_SECOND_PIECE = (np.exp(120.0), 4.28, 0.99547584)

#: A point of the same piece at a modest q: with alpha = 4.28, q = exp(5)
#: (about 148) and beta = 0.90004 the deviance is 2.2024, also below
#: chi2_1(0.9). The piece is entered from q of about 15; only its minimum
#: (1.70 in the limit) is reached as q grows without bound.
KIJIMA_II_SECOND_PIECE_MODEST_Q = (np.exp(5.0), 4.28, 0.90004)


def test_kijima_ii_alpha_bound_is_the_estimates_piece_of_a_disconnected_set():
    # (#1739, a documented limit: DECISIONS, "Disconnected
    # likelihood-ratio sets") The profile has a second minimum as q grows
    # without bound. The bound is the piece of the set that holds the
    # estimate, found by the first crossing on each side, as R's profile /
    # confint report it; values in the other piece are not rejected by
    # the test but lie outside the interval.
    from surpyval.tests.conformance.registry_fixtures import recurrent_data
    from surpyval.utils.recurrent_utils import handle_xicn

    model = _kijima_ii_on_its_edge()
    lower, upper = model.param_cb("alpha", 0.1, method="lr")
    assert lower == pytest.approx(KIJIMA_II_ALPHA_LOWER_90, rel=1e-5)
    assert upper == pytest.approx(KIJIMA_II_ALPHA_UPPER_90, rel=1e-5)
    d = recurrent_data()
    neg_ll = GeneralizedRenewal.create_negll_func(
        handle_xicn(d["x"], d["i"], d["c"]), sp.Weibull, kijima="ii"
    )
    best = neg_ll(np.asarray(model.params, dtype=float))
    for point in (KIJIMA_II_SECOND_PIECE, KIJIMA_II_SECOND_PIECE_MODEST_Q):
        deviance = 2 * (neg_ll(np.array(point)) - best)
        assert deviance < chi2.ppf(0.9, 1)
    assert not lower <= KIJIMA_II_SECOND_PIECE[1] <= upper

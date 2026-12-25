"""Bounds on the time to a unit's next failure (``next_failure_qf_cb``,
``next_failure_mean_cb``) and the one call of its answers
(``next_failure``), for the Poisson processes and Jelinski-Moranda.

The references are worked out here: an HPP's exact bounds from Garwood's
chi-square quantiles, the delta method on a Crow-AMSAA process written
out (its gradient by hand, or by mpmath), and the edges where a mean
turns infinite from the parameters' own bounds."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2, norm

from surpyval.recurrent import (
    HPP,
    CrowAMSAA,
    GoelOkumoto,
    JelinskiMoranda,
    MusaOkumoto,
)

mp = pytest.importorskip("mpmath")

#: Crow's (1974) example: eleven failures, the test ended at 2000 hours
CROW_X = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
CROW_C = [0] * 10 + [1]


@pytest.fixture(scope="module")
def crow():
    return CrowAMSAA.fit(CROW_X, c=CROW_C)


@pytest.fixture(scope="module")
def growth():
    weeks = np.arange(8.0)
    x = np.column_stack([weeks, weeks + 1])
    return GoelOkumoto.fit(x, c=[2] * 8, n=[12, 9, 8, 5, 4, 4, 2, 1])


@pytest.fixture(scope="module")
def slow():
    """A Musa-Okumoto fit whose theta is so uncertain that some regions
    of the parameters reach theta = 1, where the mean is infinite."""
    truth = MusaOkumoto.from_params([0.5, 0.7])
    d = truth.time_terminated_simulation_data(60.0, items=2, random_state=11)
    return MusaOkumoto.fit(d.x, d.i, d.c)


def test_an_hpp_s_exact_bounds_are_garwood_s():
    """Ten failures in 2000 hours, the test ended at a time fixed in
    advance: the rate's bounds are chi2(alpha; 2N) / 2T and chi2(1 -
    alpha; 2N + 2) / 2T, the mean's their reciprocals, a quantile's
    -log(1 - p) times those."""
    model = HPP.fit(CROW_X, c=CROW_C)
    N, T, alpha = 10, 2000.0, 0.1
    low = chi2.ppf(alpha / 2, 2 * N) / (2 * T)
    high = chi2.ppf(1 - alpha / 2, 2 * N + 2) / (2 * T)
    mean = model.next_failure_mean_cb(alpha_ci=alpha, method="exact")
    np.testing.assert_allclose(mean, [[1 / high, 1 / low]], rtol=1e-12)
    h = -np.log1p(-0.5)
    qf = model.next_failure_qf_cb(0.5, alpha_ci=alpha, method="exact")
    np.testing.assert_allclose(qf, [[h / high, h / low]], rtol=1e-12)
    # one side: at alpha, not alpha / 2
    lower = model.next_failure_mean_cb(
        alpha_ci=alpha, bound="lower", method="exact"
    )
    upper_rate = chi2.ppf(1 - alpha, 2 * N + 2) / (2 * T)
    np.testing.assert_allclose(lower, [1 / upper_rate], rtol=1e-12)


def _crow_log_gained_se(model, start, x):
    """The delta method's standard error of log(L(t + x) - L(t)) for
    L(t) = (t / alpha)^beta, by its gradient written out:
    d/d alpha = -beta / alpha, d/d beta = -log alpha + ((t + x)^beta
    log(t + x) - t^beta log t) / ((t + x)^beta - t^beta)."""
    alpha, beta = model.params
    a, b = (start + x) ** beta, start**beta
    grad = np.array(
        [
            -beta / alpha,
            -np.log(alpha)
            + (a * np.log(start + x) - b * np.log(start)) / (a - b),
        ]
    )
    return float(np.sqrt(grad @ model.covariance() @ grad))


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
def test_the_wald_quantile_bounds_invert_the_delta_method(crow, p):
    """The lower bound on the time is where the delta method's upper
    bound on the failures expected ahead reaches -log(1 - p), the upper
    bound where its lower bound does; found here with the gradient
    written out and brentq."""
    alpha_ci, start = 0.1, 2000.0
    z = norm.ppf(1 - alpha_ci / 2)
    alpha, beta = crow.params
    h = -np.log1p(-p)

    def gained(x):
        return ((start + x) / alpha) ** beta - (start / alpha) ** beta

    def side(sign):
        def gap(x):
            se = _crow_log_gained_se(crow, start, x)
            return np.log(gained(x)) + sign * z * se - np.log(h)

        return brentq(gap, 1e-6, 1e6, xtol=1e-14, rtol=1e-14)

    expected = [side(1.0), side(-1.0)]
    got = crow.next_failure_qf_cb(p, alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, [expected], rtol=1e-7)


def test_the_wald_mean_bounds_are_the_delta_method_on_its_log(crow):
    """The mean of the time to the next failure, (alpha / beta) e^u
    Gamma(1 / beta, u), u = (t / alpha)^beta, in mpmath; its log's
    gradient by mpmath's differences."""
    start, alpha_ci = 2000.0, 0.1

    def log_mean(alpha, beta):
        u = (start / alpha) ** beta
        return mp.log(alpha / beta * mp.exp(u) * mp.gammainc(1 / beta, u))

    with mp.workdps(30):
        a, b = (mp.mpf(v) for v in crow.params)
        centre = float(log_mean(a, b))
        grad = np.array(
            [
                float(mp.diff(lambda v: log_mean(v, b), a)),
                float(mp.diff(lambda v: log_mean(a, v), b)),
            ]
        )
    se = float(np.sqrt(grad @ crow.covariance() @ grad))
    z = norm.ppf(1 - alpha_ci / 2)
    expected = np.exp(centre + np.array([-1.0, 1.0]) * z * se)
    got = crow.next_failure_mean_cb(alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, [expected], rtol=1e-7)
    assert crow.next_failure_mean()[0] == pytest.approx(np.exp(centre))


def test_two_sides_at_alpha_are_one_side_each_at_half_of_it(crow):
    both = crow.next_failure_qf_cb([0.2, 0.7], alpha_ci=0.2)
    lower = crow.next_failure_qf_cb([0.2, 0.7], alpha_ci=0.1, bound="lower")
    upper = crow.next_failure_qf_cb([0.2, 0.7], alpha_ci=0.1, bound="upper")
    np.testing.assert_allclose(both[..., 0], lower, rtol=1e-12)
    np.testing.assert_allclose(both[..., 1], upper, rtol=1e-12)
    point = crow.next_failure_qf([0.2, 0.7])
    assert np.all(lower < point) and np.all(point < upper)
    mean = crow.next_failure_mean_cb(alpha_ci=0.2)
    assert mean[0, 0] == pytest.approx(
        crow.next_failure_mean_cb(alpha_ci=0.1, bound="lower")[0], rel=1e-12
    )


def test_a_quantile_bound_is_where_the_reliability_bound_is_1_minus_p(
    growth,
):
    """By the delta method and by the likelihood ratio: each side of the
    time is the time at which next_failure_sf_cb's bound on that side is
    1 - p (a lower bound on the time is one on the reliability)."""
    for method in ("wald", "lr"):
        for side in ("lower", "upper"):
            time = growth.next_failure_qf_cb(
                0.5, age=[8.0], bound=side, method=method
            )[0]
            sf = growth.next_failure_sf_cb(
                time, age=[8.0], bound=side, method=method
            )[0]
            assert sf == pytest.approx(0.5, abs=1e-6), (method, side)


def test_a_quantile_some_parameters_never_reach_has_an_upper_bound_of_inf():
    """A 90% chance of a further failure from the end of a test of a
    Goel-Okumoto process (25 failures by 40): at the estimate the faults
    left give it (1.3% of no further failure), but the data allow so few
    left that it is never reached. Each kind of bound keeps those
    parameters, or refits, as a time of inf: none is left out."""
    truth = GoelOkumoto.from_params([30.0, 0.05])
    d = truth.time_terminated_simulation_data(40.0, random_state=5)
    model = GoelOkumoto.fit(d.x, d.i, d.c)
    point = model.next_failure_qf(0.9)[0]
    assert np.isfinite(point)
    for method, kw in (
        ("wald", {}),
        ("lr", {}),
        ("parametric_bootstrap", {"n_boot": 200, "random_state": 7}),
    ):
        low, high = model.next_failure_qf_cb(0.9, method=method, **kw)[0]
        assert np.isinf(high), method
        assert 0 < low < point, method
    # Wald: inf exactly where the delta method's lower bound on the faults
    # left (the limit far ahead of its bound on the failures to come)
    # stays below -log(1 - 0.9)
    left = model.remaining_faults_cb(40.0, alpha_ci=0.025, bound="lower")
    assert left < -np.log1p(-0.9)


def test_p_of_0_and_1_and_outside(crow):
    got = crow.next_failure_qf_cb([0.0, 1.0], alpha_ci=0.1)
    np.testing.assert_array_equal(got, [[[0.0, 0.0], [np.inf, np.inf]]])
    with pytest.warns(UserWarning):
        outside = crow.next_failure_qf_cb([1.5], alpha_ci=0.1)
    assert np.all(np.isnan(outside))


def test_the_mean_of_a_finite_count_is_inf_at_every_parameter(growth):
    for method in ("wald", "lr"):
        np.testing.assert_array_equal(
            growth.next_failure_mean_cb(age=[8.0], method=method),
            [[np.inf, np.inf]],
        )


def test_the_wald_mean_turns_inf_where_its_region_reaches_theta_1(slow):
    """Musa-Okumoto's mean is infinite from theta = 1 on. The Wald upper
    bound is inf exactly where theta's own Wald upper bound, at the same
    side and level, is 1 or more; the levels are chosen on either side of
    the one at which it is 1."""
    theta, se = slow.params[1], np.sqrt(slow.covariance()[1, 1])
    edge = norm.sf((1.0 - theta) / se)  # the one-sided level reaching 1
    for alpha_ci, reaches in ((1.2 * edge, False), (0.8 * edge, True)):
        upper = slow.next_failure_mean_cb(
            age=[60.0], alpha_ci=alpha_ci, bound="upper"
        )[0]
        assert np.isinf(upper) == reaches, alpha_ci
        assert (
            slow.param_cb("theta", alpha_ci=alpha_ci, bound="upper")[0] >= 1
        ) == reaches


def test_the_lr_mean_turns_inf_where_its_region_reaches_theta_1(slow):
    seen = set()
    for alpha_ci in (0.4, 0.2):
        upper = slow.next_failure_mean_cb(
            age=[60.0], alpha_ci=alpha_ci, bound="upper", method="lr"
        )[0]
        theta = slow.param_cb(
            "theta", alpha_ci=alpha_ci, bound="upper", method="lr"
        )[0]
        assert np.isinf(upper) == (theta >= 1), alpha_ci
        seen.add(bool(np.isinf(upper)))
    # (the levels show both)
    assert seen == {True, False}


def test_a_mean_infinite_at_the_estimate_only_has_no_wald_bound():
    """A Cox-Lewis fit with a falling intensity: its mean is infinite at
    the estimate, finite at a slope of 0 or more. The delta method has
    nothing to work from: nan, with a warning naming method='lr', whose
    bounds there are the least mean over the region and inf."""
    truth = CrowAMSAA.from_params([5.0, 0.6])
    d = truth.time_terminated_simulation_data(60.0, items=3, random_state=3)
    from surpyval.recurrent import CoxLewis

    model = CoxLewis.fit(d.x, d.i, d.c)
    assert model.params[1] < 0
    with pytest.warns(RuntimeWarning, match="method='lr'"):
        got = model.next_failure_mean_cb(age=[60.0])
    assert np.all(np.isnan(got))
    lr = model.next_failure_mean_cb(age=[60.0], method="lr")
    assert 0 < lr[0, 0] < np.inf and np.isinf(lr[0, 1])


def test_jelinski_moranda_s_mean_bounds_are_its_mtbf_cb():
    x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    model = JelinskiMoranda.fit(x)
    for method in ("lr", "wald"):
        assert model.next_failure_mean_cb(
            alpha_ci=0.1, method=method
        ) == pytest.approx(model.mtbf_cb(alpha_ci=0.1, method=method))


def test_the_one_call_holds_the_separate_answers(growth):
    (unit,) = growth.next_failure(
        age=[8.0], within=1.0, quantiles=[0.1, 0.5], alpha_ci=0.1
    )
    assert unit["age"] == 8.0
    assert unit["p_within"] == pytest.approx(
        1 - growth.next_failure_sf(1.0, age=[8.0])[0]
    )
    sf = growth.next_failure_sf_cb(1.0, age=[8.0], alpha_ci=0.1)[0]
    assert unit["p_within_bound"] == pytest.approx([1 - sf[1], 1 - sf[0]])
    qf = growth.next_failure_qf_cb([0.1, 0.5], age=[8.0], alpha_ci=0.1)[0]
    assert unit["quantile_bounds"][0.1] == pytest.approx(list(qf[0]))
    assert unit["quantile_bounds"][0.5] == pytest.approx(list(qf[1]))
    assert unit["quantiles"][0.5] == pytest.approx(
        growth.next_failure_qf(0.5, age=[8.0])[0]
    )
    assert unit["mean"] == np.inf and unit["mean_bound"] == [np.inf] * 2
    assert unit["p_no_further_failure"] == pytest.approx(
        growth.next_failure_none(age=[8.0])[0]
    )
    # the cautious side: a lower bound on the times, an upper one on the
    # chance of failing
    (low,) = growth.next_failure(
        age=[8.0], within=1.0, quantiles=[0.5], alpha_ci=0.1, bound="lower"
    )
    assert low["bound"] == "lower" and low["alpha_ci"] == 0.1
    assert low["quantile_bounds"][0.5] < low["quantiles"][0.5]
    assert low["p_within_bound"] > low["p_within"]
    assert low["quantile_bounds"][0.5] == pytest.approx(
        growth.next_failure_qf_cb(0.5, age=[8.0], alpha_ci=0.1, bound="lower")[
            0
        ]
    )


def test_the_one_call_names_the_fitted_items():
    d = CrowAMSAA.from_params([5.0, 1.3]).time_terminated_simulation_data(
        50.0, items=3, random_state=2
    )
    model = CrowAMSAA.fit(d.x, d.i, d.c)
    answers = model.next_failure()
    assert [a["item"] for a in answers] == sorted(set(np.asarray(d.i)))
    assert [a["age"] for a in answers] == [50.0] * 3
    assert all(a["within"] is None and a["p_within"] is None for a in answers)


def test_a_model_from_params_gives_no_bound():
    (unit,) = GoelOkumoto.from_params([30.0, 0.01]).next_failure(
        age=[200.0], within=50.0
    )
    assert unit["quantile_bounds"] == {0.1: None, 0.5: None, 0.9: None}
    assert unit["mean_bound"] is None and unit["p_within_bound"] is None
    assert unit["p_within"] == pytest.approx(
        1 - np.exp(-30 * (np.exp(-2.0) - np.exp(-2.5)))
    )


def test_jelinski_moranda_s_one_call():
    """An exponential gap at the rate phi (N - n): each quantile is
    -log(1 - p) times the mean, and so are its bounds (mtbf_cb's)."""
    x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    model = JelinskiMoranda.fit(x)
    out = model.next_failure(within=10.0, alpha_ci=0.1)
    mtbf = model.mtbf_cb(alpha_ci=0.1)
    assert out["mean"] == pytest.approx(model.mtbf())
    assert out["mean_bound"] == pytest.approx(list(mtbf))
    assert model.next_failure_mean_cb(alpha_ci=0.1) == pytest.approx(mtbf)
    for p in (0.1, 0.5, 0.9):
        h = -np.log1p(-p)
        assert out["quantiles"][p] == pytest.approx(h * model.mtbf())
        assert out["quantile_bounds"][p] == pytest.approx(list(h * mtbf))
    assert out["p_within"] == pytest.approx(1 - np.exp(-10.0 / model.mtbf()))
    assert out["p_within_bound"] == pytest.approx(
        [1 - np.exp(-10.0 / mtbf[1]), 1 - np.exp(-10.0 / mtbf[0])]
    )
    assert out["p_no_further_failure"] == 0.0

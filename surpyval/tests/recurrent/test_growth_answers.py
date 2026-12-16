"""The answers asked of a fitted growth model (``remaining_faults``,
``next_failure_sf_cb``, ``time_to_intensity``, ``time_to_reliability``
and their bounds), on every fitted Poisson process.

Each answer against its closed form, the bounds against the bounds they
are made from, and the refusals' words. The bounds' coverage is studied
in ``calibration/test_coverage_growth_answers.py``.
"""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from surpyval.recurrent import (
    HPP,
    ChangePoint,
    CoxLewis,
    CrowAMSAA,
    Duane,
    EffortClock,
    EffortTable,
    GoelOkumoto,
    InflectionS,
    MusaOkumoto,
    WeibullEffort,
    YamadaDelayedS,
)
from surpyval.recurrent.parametric.growth_answers import (
    NeverReached,
    last_time_above,
)

WEEKS = np.column_stack([np.arange(8.0), np.arange(1.0, 9.0)])
COUNTS = [12, 9, 8, 5, 4, 4, 2, 1]


@pytest.fixture(scope="module")
def fitted():
    return GoelOkumoto.fit(WEEKS, c=[2] * 8, n=COUNTS)


# -- remaining faults -------------------------------------------------------
def test_remaining_faults_closed_forms():
    t = np.array([0.0, 5.0, 20.0, 80.0])
    a, b, psi = 100.0, 0.05, 3.0
    np.testing.assert_allclose(
        GoelOkumoto.from_params([a, b]).remaining_faults(t),
        a * np.exp(-b * t),
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        YamadaDelayedS.from_params([a, b]).remaining_faults(t),
        a * (1 + b * t) * np.exp(-b * t),
        rtol=1e-13,
    )
    decay = np.exp(-b * t)
    np.testing.assert_allclose(
        InflectionS.from_params([a, b, psi]).remaining_faults(t),
        a * (1 + psi) * decay / (1 + psi * decay),
        rtol=1e-13,
    )
    # a falling Cox-Lewis intensity levels off at exp(alpha) / -beta
    np.testing.assert_allclose(
        CoxLewis.from_params([1.0, -0.1]).remaining_faults(t),
        np.exp(1.0 - 0.1 * t) / 0.1,
        rtol=1e-13,
    )
    assert GoelOkumoto.from_params([a, b]).remaining_faults(5.0).shape == ()


@pytest.mark.parametrize(
    "model",
    [
        MusaOkumoto.from_params([2.0, 0.05]),
        CrowAMSAA.from_params([10.0, 0.6]),
        Duane.from_params([0.6, 2.0]),
        HPP.from_params([0.3]),
        CoxLewis.from_params([0.0, 0.1]),
    ],
)
def test_remaining_faults_refused_without_a_total(model):
    for call in (model.remaining_faults, model.remaining_faults_cb):
        with pytest.raises(ValueError) as error:
            call(10.0)
        message = str(error.value)
        assert "needs a model with a finite number of faults" in message
        assert model.dist.name in message
        assert "expects failures without limit" in message
        assert "GoelOkumoto, YamadaDelayedS or InflectionS" in message
        assert "cif(t2) - cif(t1)" in message


def test_remaining_faults_cb_is_the_delta_method_on_the_log(fitted):
    a, b = fitted.params
    t = np.array([4.0, 8.0, 12.0])
    left = a * np.exp(-b * t)
    np.testing.assert_allclose(fitted.remaining_faults(t), left, rtol=1e-12)
    cov = fitted.covariance()
    # the gradient of log(a exp(-b t)) is (1 / a, -t)
    grad = np.column_stack([np.full(3, 1 / a), -t])
    se_log = np.sqrt(np.einsum("ij,jk,ik->i", grad, cov, grad))
    z = norm.ppf(0.975)
    expected = np.column_stack(
        [left * np.exp(-z * se_log), left * np.exp(z * se_log)]
    )
    np.testing.assert_allclose(
        fitted.remaining_faults_cb(t), expected, rtol=1e-6
    )
    one = norm.ppf(0.9)
    np.testing.assert_allclose(
        fitted.remaining_faults_cb(t, alpha_ci=0.1, bound="upper"),
        left * np.exp(one * se_log),
        rtol=1e-6,
    )
    assert fitted.remaining_faults_cb(8.0).shape == (2,)
    with pytest.raises(ValueError, match="alpha_ci"):
        fitted.remaining_faults_cb(8.0, alpha_ci=2)
    with pytest.raises(ValueError, match="bound"):
        fitted.remaining_faults_cb(8.0, bound="both")


def test_bounds_need_a_fit():
    model = GoelOkumoto.from_params([100.0, 0.05])
    for call in (
        lambda: model.remaining_faults_cb(10.0),
        lambda: model.next_failure_sf_cb(1.0, age=[10.0]),
        lambda: model.time_to_intensity_cb(0.5),
        lambda: model.time_to_reliability_cb(0.9, 1.0),
    ):
        with pytest.raises(ValueError):
            call()


# -- reliability over a mission ----------------------------------------------
def test_next_failure_sf_is_the_mission_reliability():
    model = GoelOkumoto.from_params([100.0, 0.05])
    t, x = np.array([10.0, 60.0]), np.array([1.0, 5.0, 20.0])
    gained = 100.0 * np.exp(-0.05 * t[:, None]) * -np.expm1(-0.05 * x)
    np.testing.assert_allclose(
        model.next_failure_sf(x, age=t), np.exp(-gained), rtol=1e-13
    )


def test_next_failure_sf_cb(fitted):
    x = np.array([0.5, 1.0, 4.0])
    ages = [8.0, 10.0]
    point = fitted.next_failure_sf(x, age=ages)
    cb = fitted.next_failure_sf_cb(x, age=ages)
    assert cb.shape == (2, 3, 2)
    assert np.all(cb[..., 0] < point) and np.all(point < cb[..., 1])
    assert np.all((cb > 0) & (cb < 1))
    # the delta method on the log of the failures expected in the mission
    a, b = fitted.params
    cov = fitted.covariance()
    z = norm.ppf(0.975)
    for k, t in enumerate(ages):
        gained = a * np.exp(-b * t) * -np.expm1(-b * x)
        grad = np.column_stack(
            [
                np.full(3, 1 / a),
                -t + x * np.exp(-b * x) / -np.expm1(-b * x),
            ]
        )
        se_log = np.sqrt(np.einsum("ij,jk,ik->i", grad, cov, grad))
        np.testing.assert_allclose(
            cb[k, :, 0], np.exp(-gained * np.exp(z * se_log)), rtol=1e-6
        )
        np.testing.assert_allclose(
            cb[k, :, 1], np.exp(-gained * np.exp(-z * se_log)), rtol=1e-6
        )
    # the shapes of next_failure_sf, and the one-sided bounds
    assert fitted.next_failure_sf_cb(0.5, age=ages).shape == (2, 2)
    lower = fitted.next_failure_sf_cb(
        x, age=ages, alpha_ci=0.025, bound="lower"
    )
    np.testing.assert_allclose(lower, cb[..., 0], rtol=1e-12)
    assert fitted.next_failure_sf_cb(0.5, age=ages, bound="upper").shape == (
        2,
    )
    with pytest.raises(ValueError, match="cannot be negative"):
        fitted.next_failure_sf_cb(-1.0, age=ages)


def test_next_failure_sf_cb_defaults_to_the_end_of_the_test():
    d = GoelOkumoto.from_params([60.0, 0.04]).time_terminated_simulation_data(
        80.0, items=3, random_state=5
    )
    model = GoelOkumoto.fit(d.x, d.i, d.c)
    np.testing.assert_array_equal(
        model.next_failure_sf_cb(5.0),
        model.next_failure_sf_cb(5.0, age=[80.0, 80.0, 80.0]),
    )


# -- testing to a target ------------------------------------------------------
def test_time_to_intensity_closed_forms():
    a, b = 100.0, 0.05
    assert GoelOkumoto.from_params([a, b]).time_to_intensity(
        0.5
    ) == pytest.approx(np.log(a * b / 0.5) / b, rel=1e-10)
    lambda0, theta = 2.0, 0.05
    assert MusaOkumoto.from_params([lambda0, theta]).time_to_intensity(
        0.05
    ) == pytest.approx((lambda0 / 0.05 - 1) / (lambda0 * theta), rel=1e-10)
    alpha, beta = 10.0, 0.6
    assert CrowAMSAA.from_params([alpha, beta]).time_to_intensity(
        0.05
    ) == pytest.approx(
        (0.05 * alpha**beta / beta) ** (1 / (beta - 1)), rel=1e-10
    )
    assert CoxLewis.from_params([0.0, -0.1]).time_to_intensity(
        0.05
    ) == pytest.approx(np.log(0.05) / -0.1, rel=1e-10)


@pytest.mark.parametrize(
    "model, peak",
    [
        (YamadaDelayedS.from_params([100.0, 0.1]), 10.0),
        (InflectionS.from_params([100.0, 0.1, 4.0]), np.log(4.0) / 0.1),
    ],
)
def test_time_to_intensity_is_on_the_way_down(model, peak):
    # An S-shaped intensity passes a level twice: the answer is the
    # second time, after the peak.
    target = 0.5 * float(model.iif(peak))
    t = model.time_to_intensity(target)
    assert t > peak
    assert float(model.iif(t)) == pytest.approx(target, rel=1e-10)
    assert np.all(model.iif(t * np.array([1.01, 2.0, 10.0])) < target)
    # a level above the peak is never exceeded
    assert model.time_to_intensity(2.0 * float(model.iif(peak))) == 0.0


def test_time_to_reliability_closed_forms():
    a, b, x, target = 100.0, 0.05, 10.0, 0.9
    model = GoelOkumoto.from_params([a, b])
    t = model.time_to_reliability(target, x)
    assert t == pytest.approx(
        np.log(a * -np.expm1(-b * x) / -np.log(target)) / b, rel=1e-10
    )
    assert model.next_failure_sf(x, age=[t])[0] == pytest.approx(target)
    lambda0, theta = 2.0, 0.05
    k = lambda0 * theta
    musa = MusaOkumoto.from_params([lambda0, theta])
    assert musa.time_to_reliability(target, 1.0) == pytest.approx(
        (k * 1.0 / np.expm1(-theta * np.log(target)) - 1) / k, rel=1e-10
    )
    # met from the start
    assert model.time_to_reliability(1e-30, 1.0) == 0.0


@pytest.mark.parametrize(
    "model, how",
    [
        (HPP.from_params([0.3]), "does not come down that far"),
        (CrowAMSAA.from_params([10.0, 1.5]), "is rising"),
        (CoxLewis.from_params([0.0, 0.1]), "does not come down that far"),
    ],
)
def test_a_target_never_reached_is_refused(model, how):
    with pytest.raises(ValueError) as error:
        model.time_to_intensity(0.05)
    message = str(error.value)
    assert f"The fitted {model.dist.name} model never reaches" in message
    assert "an intensity = 0.05" in message and how in message
    assert "Testing longer will not get there" in message
    assert "trend_test()" in message
    with pytest.raises(ValueError, match="a reliability over a mission of 1"):
        model.time_to_reliability(0.9, 1.0)
    # a constant rate below the target has met it from the start
    assert HPP.from_params([0.3]).time_to_intensity(0.5) == 0.0


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, "fast", None])
def test_targets_are_checked(bad):
    model = GoelOkumoto.from_params([100.0, 0.05])
    with pytest.raises(ValueError, match="target must be a number above 0"):
        model.time_to_intensity(bad)
    with pytest.raises(ValueError, match="target must be a number above 0"):
        model.time_to_reliability(bad, 1.0)
    with pytest.raises(ValueError, match="mission's length"):
        model.time_to_reliability(0.9, bad)


def test_reliability_target_is_below_one():
    model = GoelOkumoto.from_params([100.0, 0.05])
    with pytest.raises(ValueError, match="above 0 and below 1"):
        model.time_to_reliability(1.0, 1.0)


def test_time_bounds_invert_the_curve_bounds(fitted):
    target = 0.5
    t = fitted.time_to_intensity(target)
    lower, upper = fitted.time_to_intensity_cb(target)
    assert lower < t < upper
    # at each end, the intensity's bound of that side is the target
    assert fitted.iif_cb(lower, 0.025, "lower") == pytest.approx(
        target, rel=1e-8
    )
    assert fitted.iif_cb(upper, 0.025, "upper") == pytest.approx(
        target, rel=1e-8
    )
    assert fitted.time_to_intensity_cb(target, 0.025, "upper") == upper
    assert fitted.time_to_intensity_cb(target, 0.025, "lower") == lower
    wide = fitted.time_to_intensity_cb(target, alpha_ci=0.01)
    assert wide[0] < lower and wide[1] > upper

    t = fitted.time_to_reliability(0.9, 0.5)
    lower, upper = fitted.time_to_reliability_cb(0.9, 0.5)
    assert lower < t < upper
    # the reliability's lower bound reaches the target at the upper time
    assert fitted.next_failure_sf_cb(
        0.5, age=[upper], alpha_ci=0.025, bound="lower"
    )[0] == pytest.approx(0.9, rel=1e-8)
    assert fitted.next_failure_sf_cb(
        0.5, age=[lower], alpha_ci=0.025, bound="upper"
    )[0] == pytest.approx(0.9, rel=1e-8)


def test_an_upper_time_bound_can_be_infinite(fitted):
    # The upper bound of a Goel-Okumoto intensity is a b exp(-b t + z
    # se(t)), and far out se(t) is t se(b): it comes down only where b
    # is more than z of its standard errors above 0. At a level past
    # that, the data do not rule out that the target is never reached.
    b, se_b = fitted.params[1], fitted.standard_errors()[1]
    ratio = b / se_b
    falls = 2 * norm.sf(0.8 * ratio)
    never = 2 * norm.sf(1.2 * ratio)
    assert np.isfinite(fitted.time_to_intensity_cb(0.5, alpha_ci=falls)[1])
    lower, upper = fitted.time_to_intensity_cb(0.5, alpha_ci=never)
    assert np.isfinite(lower) and upper == np.inf
    assert fitted.time_to_intensity_cb(0.5, never / 2, "upper") == np.inf
    assert fitted.time_to_reliability_cb(0.9, 0.5, alpha_ci=never)[1] == np.inf


def test_last_time_above():
    def falling(t):
        return 8.0 * np.exp(-0.5 * np.asarray(t))

    assert last_time_above(falling, 1.0, 1.0) == pytest.approx(
        2 * np.log(8.0), rel=1e-12
    )
    # whatever the scale it is given
    for scale in (1e-3, 1e3):
        assert last_time_above(falling, 1.0, scale) == pytest.approx(
            2 * np.log(8.0), rel=1e-10
        )
    assert last_time_above(falling, 10.0, 1.0) == 0.0
    with pytest.raises(NeverReached, match="still above"):
        last_time_above(lambda t: 2.0 + 0 * np.asarray(t), 1.0, 1.0)
    with pytest.raises(NeverReached, match="rising"):
        last_time_above(lambda t: np.asarray(t) ** 0.5, 1.0, 1.0)
    # below the level now but rising
    with pytest.raises(NeverReached, match="rising"):
        last_time_above(lambda t: 1e-30 * np.asarray(t), 1.0, 1.0)


def test_answers_do_not_depend_on_the_unit_of_time(fitted):
    scaled = GoelOkumoto.fit(WEEKS * 168.0, c=[2] * 8, n=COUNTS)
    assert scaled.time_to_intensity(0.5 / 168.0) == pytest.approx(
        168.0 * fitted.time_to_intensity(0.5), rel=1e-4
    )
    np.testing.assert_allclose(
        scaled.time_to_reliability_cb(0.9, 84.0),
        168.0 * fitted.time_to_reliability_cb(0.9, 0.5),
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        scaled.remaining_faults_cb(8.0 * 168.0),
        fitted.remaining_faults_cb(8.0),
        rtol=1e-3,
    )


def test_expected_failures_far_out_keep_their_digits(fitted):
    # At b t = 60 the two counts of a mission are equal in doubles; the
    # log of their difference is then summed from the intensity, and is
    # the closed form log(a) - b t + log(1 - exp(-b x)) all the same.
    a, b = fitted.params
    start = np.array([1.0, 30.0, 60.0, 500.0]) / b
    for mission in (0.01 / b, 1.0 / b, 300.0 / b):
        x = np.full(4, mission)
        exact = np.log(a) - b * start + np.log(-np.expm1(-b * x))
        np.testing.assert_allclose(
            fitted._log_gained(start, x)(fitted.params), exact, rtol=1e-9
        )


# -- on another clock ---------------------------------------------------------
# Testing effort that eased off (hours in each third of a test to 60): the
# intensity of a model on it jumps where a period ends (at 20, 40, 60).
EFFORT = ([20.0, 40.0, 60.0], [200.0, 240.0, 160.0])


def _fit_growth(fitter):
    """``fitter`` fitted to the three systems under test to 60."""
    x, i, c = [], [], []
    for k, times in enumerate(GROWTH):
        x += [*times, 60.0]
        i += [k + 1] * (len(times) + 1)
        c += [0] * len(times) + [1]
    return fitter.fit(np.array(x), np.array(i), c=np.array(c))


@pytest.fixture(scope="module")
def on_effort():
    return _fit_growth(EffortClock(GoelOkumoto, EFFORT))


def test_a_mission_across_a_change_of_clock_speed_is_exact(on_effort):
    # Goel-Okumoto on a clock u: Lambda(t) = a (1 - exp(-b u(t))), so a
    # mission from s to s + x gains a exp(-b u(s)) (1 - exp(-b (u(s + x)
    # - u(s)))). Summed from the intensity across a jump in the clock's
    # speed, a quadrature rule was out by a share of the jump (0.8% at a
    # mission from 38.64 to 40.64); on the base model's clock it is the
    # closed form.
    start = np.array([19.3, 38.64, 39.6, 55.0, 59.2])
    x = np.full(start.size, 2.0)
    effort = EffortTable(*EFFORT)
    at_change = _fit_growth(ChangePoint(GoelOkumoto, tau=39.0))
    ratio = at_change.params[2]
    for model, clock in (
        (on_effort, effort.cumulative),
        (
            at_change,
            lambda t: np.where(t > 39.0, 39.0 + ratio * (t - 39.0), t),
        ),
    ):
        a, b = model.params[:2]
        u, span = clock(start), clock(start + x) - clock(start)
        exact = np.log(a) - b * u + np.log(-np.expm1(-b * span))
        np.testing.assert_allclose(
            model._log_gained(start, x)(model.params), exact, rtol=1e-12
        )
    # An effort curve far out: the effort in the mission is under 1e-39
    # of all spent (a difference of two totals would be 0), and keeps
    # its digits.
    curve = WeibullEffort(700.0, 1e-3, 2.0)
    model = _fit_growth(EffortClock(GoelOkumoto, curve))
    a, b = model.params
    start, x = np.array([50.0, 300.0]), np.array([2.0, 2.0])
    spent = (
        700.0 * np.exp(-1e-3 * start**2) * -np.expm1(-1e-3 * 4 * (start + 1))
    )
    exact = (
        np.log(a) - b * curve.cumulative(start) + np.log(-np.expm1(-b * spent))
    )
    np.testing.assert_allclose(
        model._log_gained(start, x)(model.params), exact, rtol=1e-9
    )


def test_time_to_reliability_on_an_effort_clock(on_effort):
    # The time from which a mission of 2 runs without a failure with
    # probability 0.9: that mission (38.64 to 40.64) crosses the end of
    # the second period. Against an independent inversion of the closed
    # form, and the bound closes onto it as alpha_ci -> 1 (it closed onto
    # 38.5917, the quadrature's crossing, before).
    a, b = on_effort.params
    effort = EffortTable(*EFFORT)

    def gained(t):
        span = effort.cumulative(t + 2.0) - effort.cumulative(t)
        return a * np.exp(-b * effort.cumulative(t)) * -np.expm1(-b * span)

    t = on_effort.time_to_reliability(0.9, 2.0)
    expected = brentq(
        lambda s: gained(s) + np.log(0.9), 30.0, 50.0, xtol=1e-14
    )
    assert t == pytest.approx(expected, rel=1e-10)
    assert 38.0 < t < 40.0
    np.testing.assert_allclose(
        on_effort.time_to_reliability_cb(0.9, 2.0, alpha_ci=1 - 1e-6),
        [t, t],
        rtol=1e-6,
    )
    # at each end, the reliability's bound of that side is the target
    lower, upper = on_effort.time_to_reliability_cb(0.9, 2.0)
    assert lower < t < upper
    assert on_effort.next_failure_sf_cb(
        2.0, age=[upper], alpha_ci=0.025, bound="lower"
    )[0] == pytest.approx(0.9, rel=1e-8)
    assert on_effort.next_failure_sf_cb(
        2.0, age=[lower], alpha_ci=0.025, bound="upper"
    )[0] == pytest.approx(0.9, rel=1e-8)


def test_bounds_where_the_effort_has_levelled_off():
    # An effort curve that levels off: far out the clock has all but
    # stopped, no failures are expected, and the bounds are those of no
    # failures (they were nan, which the search for a target time read as
    # above it: bounds of [inf, inf] about a finite time).
    model = _fit_growth(
        EffortClock(GoelOkumoto, WeibullEffort(700.0, 1e-3, 2.0))
    )
    np.testing.assert_array_equal(
        model.next_failure_sf_cb(2.0, age=[1000.0, 1e5]), [[1.0, 1.0]] * 2
    )
    for answer, args in (
        ("time_to_intensity", (0.05,)),
        ("time_to_reliability", (0.9, 2.0)),
    ):
        t = getattr(model, answer)(*args)
        cb = getattr(model, f"{answer}_cb")
        np.testing.assert_allclose(
            cb(*args, alpha_ci=1 - 1e-6), [t, t], rtol=1e-6
        )
        lower, upper = cb(*args)
        assert lower < t < upper < np.inf


# -- method= on the answers' bounds (#1823) ---------------------------------
# Three systems observed to 60 (13 events), and a falling process fitted
# to three systems under test to 60 (the conformance suite's fixtures).
SYSTEMS_X = np.array(
    [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 5, 18, 30, 50, 60.0]
)
SYSTEMS_I = np.array([1] * 6 + [2] * 5 + [3] * 5)
SYSTEMS_C = np.zeros(16, int)
SYSTEMS_C[[5, 10, 15]] = 1
GROWTH = (
    [2.1, 5.9, 9.3, 12.7, 16.1, 19.9, 24.3, 30.4, 42.3],
    [2.3, 6.3, 9.9, 13.5, 16.3, 20.3, 25.2, 32.3],
    [1.4, 5.4, 8.9, 12.4, 15.9, 19.8, 23.4, 29.2],
)


@pytest.fixture(scope="module")
def growth():
    x, i, c = [], [], []
    for k, times in enumerate(GROWTH):
        x += [*times, 60.0]
        i += [k + 1] * (len(times) + 1)
        c += [0] * len(times) + [1]
    return GoelOkumoto.fit(np.array(x), np.array(i), c=np.array(c))


def test_the_default_wald_bounds_are_unchanged(fitted):
    # Recorded from origin/dev before method= was added (#1823), on
    # arm64: the default stays the delta method. The fit is a
    # Nelder-Mead search whose path follows the last bits of exp and log,
    # which differ between C libraries, so it stops about 5e-9 relative
    # away on x86-64 Linux (a: 50.017249857886505 on arm64,
    # 50.01724988616669 there; both 2.4e-5 short of the maximum, within
    # the search's tolerance), and these answers move by up to 1e-8
    # relative. Given the same parameters the two platforms agree to
    # 3e-12. The pins are to rtol=1e-6, a hundredfold above that and far
    # below any change in the bound itself (a different z, variance or
    # transform moves them by more than 1e-4 relative). On one platform
    # the default and method="wald" are the same computation, so those
    # are equal to the bit.
    ee = {
        "two-sided": [
            [33.598218419571566, 60.26921259692471],
            [1.1902996171401792, 9.875663665192498],
        ],
        "lower": [35.21411234006551, 1.4109918417658032],
        "upper": [57.50359825208939, 8.331018175819409],
    }
    sf = {
        "two-sided": [
            [
                [0.04532274799884481, 0.23373335877153206],
                [0.0027320618692347125, 0.07041792007487874],
            ],
            [
                [0.2018997561940994, 0.754278266895457],
                [0.0458775068962505, 0.6005860248298429],
            ],
        ],
        "lower": [
            [0.05438567913041308, 0.003945321765729169],
            [0.24867745298088698, 0.06947408418204748],
        ],
        "upper": [
            [0.213401661111664, 0.059044967580261405],
            [0.7230902815222702, 0.5547783314389757],
        ],
    }
    ti = {
        "two-sided": [8.530174202084787, 20.99380064830755],
        "lower": 8.892409184941517,
        "upper": 18.418436236045032,
    }
    tr = {
        "two-sided": [10.31227872583663, 26.761191128204015],
        "lower": 10.783653081025069,
        "upper": 23.346159906538276,
    }
    for bound in ("two-sided", "lower", "upper"):
        default = fitted.expected_events_cb(
            [0.0, 8.0], [8.0, 12.0], bound=bound
        )
        np.testing.assert_allclose(default, ee[bound], rtol=1e-6)
        np.testing.assert_allclose(
            fitted.next_failure_sf_cb([0.5, 1.0], age=[4.0, 8.0], bound=bound),
            sf[bound],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            fitted.time_to_intensity_cb(0.5, bound=bound),
            ti[bound],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            fitted.time_to_reliability_cb(0.9, 0.5, bound=bound),
            tr[bound],
            rtol=1e-6,
        )
        np.testing.assert_array_equal(
            fitted.expected_events_cb(
                [0.0, 8.0], [8.0, 12.0], bound=bound, method="wald"
            ),
            default,
        )


def _hpp_rate_region(n, T, crit):
    # The rate's likelihood-ratio interval from n events in a total time
    # T observed: N log(l / l_hat) - (l - l_hat) T >= -crit / 2.
    from scipy.optimize import brentq

    rate = n / T

    def gap(lam):
        return n * np.log(lam / rate) - (lam - rate) * T + crit / 2.0

    return brentq(gap, 1e-12 * rate, rate), brentq(gap, rate, 100.0 * rate)


def test_lr_bounds_on_an_hpp_are_the_rate_intervals_ends():
    # Every answer is monotone in the rate: the extreme over the region
    # is the answer at an end of the rate's interval.
    from scipy.stats import chi2

    model = HPP.fit(SYSTEMS_X, SYSTEMS_I, c=SYSTEMS_C)
    n, T = 13.0, 180.0
    assert model.params[0] == pytest.approx(n / T, rel=1e-6)
    lo, hi = _hpp_rate_region(n, T, chi2.ppf(0.95, 1))
    np.testing.assert_allclose(
        model.expected_events_cb([0.0, 60.0], [10.0, 90.0], method="lr"),
        [[10 * lo, 10 * hi], [30 * lo, 30 * hi]],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        model.next_failure_sf_cb([2.0, 5.0], age=[60.0], method="lr"),
        [
            [
                [np.exp(-2 * hi), np.exp(-2 * lo)],
                [np.exp(-5 * hi), np.exp(-5 * lo)],
            ]
        ],
        rtol=1e-6,
    )
    # one-sided at alpha: z^2(1 - alpha), chi2_1(1 - 2 alpha)
    lo1, hi1 = _hpp_rate_region(n, T, chi2.ppf(0.90, 1))
    assert model.expected_events_cb(
        0.0, 10.0, alpha_ci=0.05, bound="lower", method="lr"
    ) == pytest.approx(10 * lo1, rel=1e-6)
    np.testing.assert_allclose(
        model.next_failure_sf_cb(
            2.0, age=[60.0], alpha_ci=0.05, bound="lower", method="lr"
        ),
        [np.exp(-2 * hi1)],
        rtol=1e-6,
    )
    # a stretch of length 0 expects no events whatever the parameters
    np.testing.assert_array_equal(
        model.expected_events_cb(10.0, 10.0, method="lr"), [0.0, 0.0]
    )


def _growth_systems():
    x, i, c = [], [], []
    for k, times in enumerate(GROWTH):
        x += [*times, 60.0]
        i += [k + 1] * (len(times) + 1)
        c += [0] * len(times) + [1]
    return np.array(x), np.array(i), np.array(c)


def test_lr_time_to_intensity_is_the_extreme_over_the_region(growth):
    # The extreme of the time itself over the region: for Goel-Okumoto
    # the closed form log(a b / target) / b, profiled by the engine.
    from surpyval._likelihood_ratio.profile import profile_bounds
    from surpyval.recurrent.parametric import _bounds

    target = 0.05

    def log_time(theta):
        a, b = theta
        return float(np.log(np.log(a * b / target) / b))

    lower, upper = growth.time_to_intensity_cb(target, method="lr")
    assert lower < growth.time_to_intensity(target) < upper
    extreme = np.exp(
        profile_bounds(_bounds.lr_region(growth), log_time, 0.05, "two-sided")
    )
    np.testing.assert_allclose([lower, upper], extreme, rtol=1e-6)


@pytest.mark.parametrize("family", [GoelOkumoto, CoxLewis])
def test_lr_time_to_intensity_meets_the_intensity_bound(family):
    # Cross-check: where the curve falls, each side's likelihood-ratio
    # bound on the intensity is the target at that side's time.
    model = family.fit(*_growth_systems()[:2], c=_growth_systems()[2])
    target = 0.05
    lower, upper = model.time_to_intensity_cb(target, method="lr")
    assert np.isfinite(upper)
    cb = model.iif_cb([lower, upper], method="lr")
    assert cb[0, 0] == pytest.approx(target, rel=1e-5)
    assert cb[1, 1] == pytest.approx(target, rel=1e-5)


def test_lr_time_to_target_one_sided_bounds(growth):
    # one-sided at alpha is an end of two-sided at 2 alpha
    assert growth.time_to_intensity_cb(
        0.05, 0.05, "lower", method="lr"
    ) == pytest.approx(
        growth.time_to_intensity_cb(0.05, 0.1, method="lr")[0], rel=1e-9
    )
    # and a level past one half mirrors the other side: the lower bound
    # at 0.8 is the upper at 0.2
    for call in (
        lambda a, s: growth.time_to_intensity_cb(0.05, a, s, method="lr"),
        lambda a, s: growth.time_to_reliability_cb(
            0.9, 2.0, a, s, method="lr"
        ),
    ):
        assert call(0.8, "lower") == pytest.approx(
            call(0.2, "upper"), rel=1e-9
        )


def test_lr_time_to_reliability_meets_the_mission_bounds(growth):
    lower, upper = growth.time_to_reliability_cb(0.9, 2.0, method="lr")
    assert lower < growth.time_to_reliability(0.9, 2.0) < upper
    gained = growth.expected_events_cb(
        [lower, upper], [lower + 2.0, upper + 2.0], method="lr"
    )
    assert gained[0, 0] == pytest.approx(-np.log(0.9), rel=1e-5)
    assert gained[1, 1] == pytest.approx(-np.log(0.9), rel=1e-5)


def test_lr_time_to_a_target_met_from_the_start(growth):
    # The fit's intensity starts below 0.9 (a b): a time of 0, and its
    # bounds 0, as the Wald bounds are.
    assert growth.time_to_intensity(0.9) == 0.0
    np.testing.assert_array_equal(
        growth.time_to_intensity_cb(0.9, method="lr"), [0.0, 0.0]
    )
    # Just above the fit's start: 0 at the estimate, and the upper bound
    # the greatest time over the region, a b exp(-b t) = target
    from surpyval._likelihood_ratio.profile import profile_bounds
    from surpyval.recurrent.parametric import _bounds

    target = 1.02 * float(growth.iif(0.0))

    def time(theta):
        a, b = theta
        return max(float(np.log(a * b / target) / b), 0.0)

    lower, upper = growth.time_to_intensity_cb(target, method="lr")
    assert lower == 0.0 and upper > 0.0
    best = profile_bounds(_bounds.lr_region(growth), time, 0.05, "two-sided")
    assert upper == pytest.approx(float(best[1]), rel=1e-6)


@pytest.mark.parametrize(
    "method", ["bootstrap", "bca", "parametric_bootstrap"]
)
def test_bootstrap_bounds_are_seeded(growth, method):
    kw = {"method": method, "n_boot": 60, "random_state": 7}
    calls = (
        lambda: growth.expected_events_cb(60.0, 80.0, **kw),
        lambda: growth.next_failure_sf_cb(5.0, age=[60.0], **kw),
        lambda: growth.time_to_intensity_cb(0.05, **kw),
        lambda: growth.time_to_reliability_cb(0.9, 2.0, **kw),
    )
    for call in calls:
        first = np.asarray(call())
        assert np.all(np.isfinite(first)) and first[..., 0] <= first[..., 1]
        np.testing.assert_array_equal(first, call())


def test_bootstrap_time_is_the_refits_own_time(growth):
    # The percentile interval of the refits' times to the target, each
    # worked out on its refit: the engine's draws, read here directly.
    from surpyval._bootstrap import bootstrap_draws, percentile_interval
    from surpyval.recurrent.parametric import _bounds

    draws = bootstrap_draws(
        _bounds.resampling(growth, growth.dist.fit),
        lambda fit: np.array([fit.time_to_intensity(0.05)]),
        60,
        7,
    )
    np.testing.assert_allclose(
        growth.time_to_intensity_cb(
            0.05, method="bootstrap", n_boot=60, random_state=7
        ),
        percentile_interval(draws.values.reshape(60, -1), 0.05)[0],
        rtol=1e-12,
    )


def test_a_refit_that_never_reaches_the_target_counts_as_inf():
    # A Cox-Lewis intensity exp(alpha + beta t) falling slowly: refits of
    # data simulated from it with beta >= 0 never come down, and enter
    # the interval at inf rather than being left out.
    truth = CoxLewis.from_params([np.log(0.5), -0.01])
    d = truth.time_terminated_simulation_data(60.0, random_state=4)
    model = CoxLewis.fit(d.x, c=d.c)
    cb = model.time_to_intensity_cb(
        0.2, method="parametric_bootstrap", n_boot=100, random_state=1
    )
    assert np.isfinite(cb[0]) and cb[1] == np.inf
    # as the likelihood ratio, whose region holds a rising intensity
    assert model.time_to_intensity_cb(0.2, method="lr")[1] == np.inf


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_one_system_refuses_the_case_bootstrap_by_name(fitted, method):
    for call in (
        lambda: fitted.expected_events_cb(8, 12, method=method),
        lambda: fitted.next_failure_sf_cb(0.5, age=[8.0], method=method),
        lambda: fitted.time_to_intensity_cb(0.5, method=method),
        lambda: fitted.time_to_reliability_cb(0.9, 0.5, method=method),
    ):
        with pytest.raises(ValueError, match="one system") as error:
            call()
        # (counts in periods: no parametric bootstrap either)
        assert "Use method='wald' or method='lr'" in str(error.value)


def test_a_model_from_parameters_refuses_what_needs_the_data():
    model = GoelOkumoto.from_params([100.0, 0.05])
    for method in ("wald", "lr", "parametric_bootstrap"):
        with pytest.raises(ValueError, match="from_params"):
            model.time_to_intensity_cb(0.5, method=method)
        with pytest.raises(ValueError, match="from_params"):
            model.expected_events_cb(0, 10, method=method)

"""Sensitivity (go/no-go) tests: the probit and logit fits, the up-and-down
(Bruceton) test with Dixon and Mood's estimates, and Neyer's D-optimal
test, checked against published worked examples."""

import json
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import optimize, stats

import surpyval
from surpyval.test_planning import (
    DixonMoodEstimate,
    NeyerLevel,
    dixon_mood,
    neyer_next_level,
    sensitivity_fit,
    up_and_down_next_level,
)
from surpyval.test_planning.sensitivity import _d_optimal_k, _information

# Neyer (1994), Table 1: the test with guesses 0.6 to 1.4 for the mean and
# 0.1 for the spread, as reproduced by Roediger's R package gonogo
# (arXiv:2011.11177, Table 12): the stresses tested (rounded to 0.01),
# the responses, and the unrounded stresses the procedure gave for each.
NEYER_X = [1.0, 1.2, 1.4, 1.8, 2.6, 4.2, 3.4, 3.8, 4.0, 4.1,
           4.28, 4.52, 5.55, 5.24, 6.37, 6.08, 7.38, 7.09, 6.89, 6.74]  # fmt: skip # noqa: E501
NEYER_Y = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1]
NEYER_LEVEL = [1.0, 1.2, 1.4, 1.8, 2.6, 4.2, 3.4, 3.8, 4.0, 4.1,
               4.280593, 4.522707, 5.546771, 5.243292, 6.371975, 6.080515,
               7.384476, 7.094232, 6.893254, 6.736082]  # fmt: skip
# gonogo's block of each step: B0 start, B1 up, B3 bisect, B4 overlap,
# II the D-optimal steps on the fit.
NEYER_RULE = ["start"] + ["up"] * 5 + ["bisect"] * 4 + ["overlap"]
NEYER_RULE += ["D-optimal"] * 9

# Wu and Tian (2014), Table 1, as gonogo reproduces it (arXiv:2011.11177,
# Table 9): 30 go/no-go tests, whose probit fit gonogo reports as
# mu = 10.1707909, sigma = 0.9344091 (from R's glm).
WU_TIAN_X = [5.5, 16.5, 11.0, 13.8, 10.1, 14.7, 10.4, 11.7, 9.7, 7.3, 7.8,
             8.1, 12.2, 8.5, 11.8, 11.7121, 11.4083, 11.1558, 12.4633,
             12.2761, 12.1107, 11.9628, 11.8291, 11.7072, 11.5952, 11.4917,
             11.3955, 11.3057, 11.2214, 11.1421]  # fmt: skip
WU_TIAN_Y = [0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1,
             1, 1, 1, 1, 1, 1, 1, 1, 1]  # fmt: skip

# The two worked examples of the up-and-down analysis (Wikipedia,
# "Bruceton analysis"), step 0.2. The first as tabulated (responses and
# non-responses at each stress), the second as tested, in order.
EXAMPLE_1 = {
    "stress": [4.0, 3.8, 3.8, 3.6, 3.6, 3.4, 3.4, 3.2, 3.2, 3.0],
    "response": [1, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    "n": [1, 2, 1, 9, 2, 7, 10, 1, 7, 1],
}
EXAMPLE_2 = [
    (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 0),
    (3.8, 1), (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 1),
    (3.2, 0), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 1),
    (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 0), (3.8, 1),
    (3.6, 1), (3.4, 0), (3.6, 1), (3.4, 0), (3.6, 1),
]  # fmt: skip


def _probit_nll(params, x, y, family="normal"):
    """The negative log-likelihood of go/no-go data, written out here."""
    mu, log_sigma = params
    k = (np.asarray(x) - mu) / np.exp(log_sigma)
    dist = stats.norm if family == "normal" else stats.logistic
    y = np.asarray(y)
    return -(dist.logcdf(k[y == 1]).sum() + dist.logsf(k[y == 0]).sum())


# ---------------------------------------------------------------- the fit


def test_probit_fit_matches_r_glm_on_wu_and_tian():
    model = sensitivity_fit(WU_TIAN_X, WU_TIAN_Y)
    assert model.dist.name == "Normal"
    # R's glm stops at a relative change in deviance of 1e-8, which
    # leaves its sigma some 3e-6 from the maximum: the fit here is at
    # least as likely as R's.
    np.testing.assert_allclose(
        model.params, [10.1707909, 0.9344091], rtol=1e-5
    )
    ours = _probit_nll(
        [model.params[0], np.log(model.params[1])], WU_TIAN_X, WU_TIAN_Y
    )
    r = _probit_nll([10.1707909, np.log(0.9344091)], WU_TIAN_X, WU_TIAN_Y)
    assert ours <= r


@pytest.mark.parametrize(
    "distribution, family, log",
    [
        (surpyval.Normal, "normal", False),
        (surpyval.Logistic, "logistic", False),
        (surpyval.LogNormal, "normal", True),
    ],
)
def test_fit_is_the_maximum_of_the_go_no_go_likelihood(
    distribution, family, log
):
    x = np.asarray(WU_TIAN_X)
    z = np.log(x) if log else x
    model = sensitivity_fit(x, WU_TIAN_Y, distribution=distribution)
    found = optimize.minimize(
        _probit_nll,
        [np.mean(z), np.log(np.std(z))],
        args=(z, WU_TIAN_Y, family),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
    )
    np.testing.assert_allclose(
        model.params, [found.x[0], np.exp(found.x[1])], rtol=1e-5
    )


def test_fit_gives_the_share_responding_and_its_bounds():
    model = sensitivity_fit(WU_TIAN_X, WU_TIAN_Y)
    mu, sigma = model.params
    assert model.ff(mu) == pytest.approx(0.5)
    assert model.qf(0.999) == pytest.approx(mu + stats.norm.ppf(0.999) * sigma)
    for method in ("wald", "lr"):
        lower, upper = model.quantile_cb(0.999, method=method)
        assert lower < model.qf(0.999) < upper
        lower, upper = model.param_cb("sigma", method=method)
        assert lower < sigma < upper
    band = model.cb([9.0, 11.0], on="ff", method="lr")
    assert np.all(band[:, 0] < model.ff([9.0, 11.0]))
    assert np.all(model.ff([9.0, 11.0]) < band[:, 1])
    with pytest.raises(ValueError, match="method='wald'"):
        model.quantile_cb(0.5, method="bootstrap", random_state=1)


def test_the_bootstrap_is_refused_for_a_sequential_design():
    # A sensitivity test chooses each stress from the earlier responses
    # (up-and-down, Neyer), so a resample of its units is not a run of the
    # test: every bootstrap bound, BCa included, and bootstrap() refuse,
    # saying why and naming the likelihood's bounds, which hold. The
    # refusal is kept through a rescale of time and a round trip.
    model = sensitivity_fit(WU_TIAN_X, WU_TIAN_Y)
    calls = [
        lambda m: m.quantile_cb(0.5, method="bootstrap"),
        lambda m: m.param_cb("sigma", method="bootstrap"),
        lambda m: m.param_cb("mu", method="bca"),
        lambda m: m.cb(10.0, on="ff", method="bootstrap"),
    ]
    restored = surpyval.from_dict(model.to_dict(with_data=True))
    for m in (model, restored, model.rescale_time(2.0)):
        for call in calls:
            with pytest.raises(ValueError) as info:
                call(m)
            message = str(info.value)
            assert "a sensitivity test may choose each stress" in message
            assert "Use method='lr' or method='wald'." in message
    with pytest.raises(
        ValueError, match="bootstrap\\(\\) is refused on this fit"
    ):
        model.bootstrap(20, 1)
    # The same thresholds fitted directly (stresses fixed in advance) keep
    # the bootstrap.
    direct = surpyval.Normal.fit(
        xl=np.where(np.asarray(WU_TIAN_Y) == 1, -np.inf, WU_TIAN_X),
        xr=np.where(np.asarray(WU_TIAN_Y) == 1, WU_TIAN_X, np.inf),
    )
    assert direct._bootstrap_refusal is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = direct.quantile_cb(
            0.5, method="bootstrap", n_boot=50, random_state=1
        )
    assert lo < direct.qf(0.5) < hi


def test_fit_with_one_response_below_a_non_response():
    # The eleventh step of Neyer's Table 1: one response, overlapped by
    # a non-response, so the fit has a maximum.
    model = sensitivity_fit(NEYER_X[:11], NEYER_Y[:11])
    found = optimize.minimize(
        _probit_nll,
        [4.3, np.log(0.2)],
        args=(NEYER_X[:11], NEYER_Y[:11]),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
    )
    np.testing.assert_allclose(
        model.params, [found.x[0], np.exp(found.x[1])], rtol=1e-5
    )


def test_counts_order_and_response_types():
    x = [1.0, 2.0, 2.0, 3.0, 3.0, 4.0]
    y = [0, 0, 1, 0, 1, 1]
    n = [3, 2, 1, 1, 2, 3]
    by_counts = sensitivity_fit(x, y, n=n)
    repeated = sensitivity_fit(np.repeat(x, n), np.repeat(y, n))
    np.testing.assert_allclose(by_counts.params, repeated.params, rtol=1e-6)
    order = [5, 2, 0, 4, 1, 3]
    reordered = sensitivity_fit(
        np.take(x, order), np.take(y, order), n=np.take(n, order)
    )
    np.testing.assert_allclose(reordered.params, by_counts.params, rtol=1e-6)
    as_bool = sensitivity_fit(x, np.asarray(y, dtype=bool), n=n)
    np.testing.assert_allclose(as_bool.params, by_counts.params)


@pytest.mark.parametrize(
    "x, y, match",
    [
        ([1, 2, 3, 4], [0, 0, 1, 1], "every response"),
        ([1, 2, 3, 4], [1, 1, 1, 1], "every unit responded"),
        ([1, 2, 3, 4], [0, 0, 0, 0], "every unit did not respond"),
        ([1, 2, 2, 3], [0, 0, 1, 1], "meet only at the stress 2"),
        ([1, 2, 3, 4], [1, 1, 0, 0], "not more frequent"),
    ],
)
def test_fit_refuses_data_with_no_maximum(x, y, match):
    with pytest.raises(ValueError, match=match) as error:
        sensitivity_fit(x, y)
    assert "neyer_next_level" in str(error.value)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"stress": [1, 2], "response": [1]}, "one entry per test"),
        ({"stress": [1, np.nan], "response": [1, 0]}, "finite"),
        ({"stress": [1, 2], "response": [1, 2]}, "response must be 1"),
        ({"stress": [1, 2], "response": ["go", "no"]}, "response must"),
        ({"stress": [1, 2], "response": [1, 0], "n": [1, 0]}, "n must"),
        ({"stress": [1, 2], "response": [1, 0], "n": [1.5, 1]}, "n must"),
        (
            {
                "stress": [0, 2],
                "response": [1, 0],
                "distribution": surpyval.LogNormal,
            },
            "positive",
        ),
        (
            {
                "stress": [1, 2],
                "response": [1, 0],
                "distribution": surpyval.Weibull,
            },
            "distribution must be one of",
        ),
    ],
)
def test_fit_checks_its_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sensitivity_fit(**kwargs)


def test_left_and_right_censored_rows_with_overlap_are_identifiable():
    # One distinct left censored value, a right censored one above it:
    # the probit fit's maximum exists (the parametric fitters used to
    # refuse it as unidentifiable).
    x = [1.0, 2.0, 3.0, 4.0]
    c = [1, 1, -1, 1]
    model = surpyval.Normal.fit(x, c)
    assert model.maximum == "verified"
    # An exact failure below a right censored value too: no one failure
    # time explains both.
    model = surpyval.Normal.fit(x, [1, 0, 1, 1])
    assert model.maximum == "verified"
    # Without the overlap it is still refused.
    with pytest.raises(ValueError, match="has no maximum"):
        surpyval.Normal.fit(x, [1, 1, 1, -1])


# ---------------------------------------------------------- up-and-down


def test_example_2_follows_the_up_and_down_rule():
    stress = [s for s, _ in EXAMPLE_2]
    response = [r for _, r in EXAMPLE_2]
    for i in range(len(stress)):
        level = up_and_down_next_level(stress[:i], response[:i], 3.6, 0.2)
        assert level == pytest.approx(stress[i], abs=1e-12)


def test_up_and_down_on_log_stress():
    step = np.log(1.25)
    log = surpyval.LogNormal
    assert up_and_down_next_level([], [], 10.0, step, log) == 10.0
    assert up_and_down_next_level([10.0], [1], 10.0, step, log) == (
        pytest.approx(8.0)
    )
    assert up_and_down_next_level([10.0], [0], 10.0, step, log) == (
        pytest.approx(12.5)
    )


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (([], [], 1.0, 0.0), {}, "step must be positive"),
        (([], [], np.inf, 0.1), {}, "start must be a finite"),
        (([], [], -1.0, 0.1), {"distribution": surpyval.LogNormal}, "start"),
        (
            ([], [], 1.0, 0.1),
            {"distribution": surpyval.Logistic},
            "surpyval.Normal, surpyval.LogNormal",
        ),
    ],
)
def test_up_and_down_checks_its_arguments(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        up_and_down_next_level(*args, **kwargs)


def _dixon_mood_exact(levels, counts, d, use_responses):
    """Dixon and Mood's m and s in exact arithmetic, from the levels and
    counts of the outcome used."""
    d = Fraction(d)
    y0 = min(levels)
    i = [round((Fraction(v) - y0) / d) for v in levels]
    N = sum(counts)
    A = sum(a * b for a, b in zip(i, counts))
    B = sum(a * a * b for a, b in zip(i, counts))
    sign = Fraction(-1, 2) if use_responses else Fraction(1, 2)
    m = Fraction(y0) + d * (Fraction(A, N) + sign)
    spread = Fraction(N * B - A * A, N * N)
    s = Fraction("1.620") * d * (spread + Fraction("0.029"))
    return m, s, N, A, B


def test_dixon_mood_example_1():
    est = dixon_mood(**EXAMPLE_1)
    m, s, N, A, B = _dixon_mood_exact(
        [Fraction("4.0"), Fraction("3.8"), Fraction("3.6"), Fraction("3.4"),
         Fraction("3.2")],
        [1, 2, 9, 7, 1],
        Fraction("0.2"),
        True,
    )  # fmt: skip
    assert (est.outcome, est.N, est.A, est.B) == ("response", N, A, B)
    assert est.mu == pytest.approx(float(m), abs=1e-12)
    assert est.sigma == pytest.approx(float(s), abs=1e-12)
    # The published 50% level.
    assert round(est.mu, 2) == 3.45
    assert est.y0 == pytest.approx(3.2) and est.step == pytest.approx(0.2)
    assert est.spread == pytest.approx(0.7875)


def test_dixon_mood_example_2_from_the_tests_as_run():
    stress = [s for s, _ in EXAMPLE_2]
    response = [r for _, r in EXAMPLE_2]
    with pytest.warns(UserWarning, match=r"0\.184 is below 0\.3") as record:
        est = dixon_mood(stress, response)
    assert len(record) == 1
    m, s, N, A, B = _dixon_mood_exact(
        [Fraction("3.6"), Fraction("3.4"), Fraction("3.2")],
        [2, 13, 1],
        Fraction("0.2"),
        False,
    )
    assert (est.outcome, est.N, est.A, est.B) == ("non-response", N, A, B)
    assert est.mu == pytest.approx(float(m), abs=1e-12)
    assert est.sigma == pytest.approx(float(s), abs=1e-12)
    assert round(est.mu, 2) == 3.51
    # Tabulated, the same.
    with pytest.warns(UserWarning):
        tabulated = dixon_mood(
            [3.8, 3.6, 3.6, 3.4, 3.4, 3.2],
            [1, 1, 0, 1, 0, 0],
            n=[2, 14, 2, 1, 13, 1],
        )
    assert tabulated == est


def test_dixon_mood_matches_the_upndown_formula():
    # R package upndown's dixonmood (the mean of the less frequent
    # outcome's doses plus half a step, minus it for responses), on the
    # dose sequence of its documented example (Van Elstraete et al. 2008).
    doses = (
        list(range(4, 8)) + list(range(6, 14)) + list(range(12, 20))
        + list(range(18, 22)) + [20] + list(range(19, 24)) + [22]
        + list(range(21, 24)) + list(range(22, 18, -1))
        + list(range(20, 24)) + list(range(22, 25)) + [23, 22, 23]
        + list(range(22, 26)) + list(range(24, 21, -1)) + [23, 24] * 2
        + [23, 22]
    )  # fmt: skip
    responses = [int(b < a) for a, b in zip(doses, doses[1:])] + [0]
    chosen = 1 if sum(responses) / len(responses) < 0.5 else 0
    track = [Fraction(x) for x, r in zip(doses, responses) if r == chosen]
    expected = sum(track) / len(track) + (Fraction(1, 2) - chosen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = dixon_mood(doses, responses)
    assert est.mu == pytest.approx(float(expected), abs=1e-12)


def test_dixon_mood_on_log_stress_is_dixon_mood_of_the_logs():
    stress = np.exp(np.asarray(EXAMPLE_1["stress"]))
    est = dixon_mood(
        stress,
        EXAMPLE_1["response"],
        n=EXAMPLE_1["n"],
        distribution=surpyval.LogNormal,
    )
    plain = dixon_mood(**EXAMPLE_1)
    assert est.distribution == "LogNormal"
    assert est.mu == pytest.approx(plain.mu)
    assert est.sigma == pytest.approx(plain.sigma)
    assert est.qf(0.5) == pytest.approx(np.exp(plain.mu))
    assert est.ff(np.exp(plain.mu)) == pytest.approx(0.5)


def test_dixon_mood_counts_order_and_step():
    stress = [s for s, _ in EXAMPLE_2]
    response = [r for _, r in EXAMPLE_2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = dixon_mood(stress, response)
        backwards = dixon_mood(stress[::-1], response[::-1])
        stepped = dixon_mood(stress, response, step=0.1)
    assert backwards == est
    # A finer grid than the one tested renumbers the levels; the mean is
    # still that of the outcome's levels plus half a step.
    assert stepped.mu == pytest.approx(est.mu - 0.05)
    assert stepped.step == 0.1


def test_dixon_mood_quantities_and_results():
    est = dixon_mood(**EXAMPLE_1)
    assert isinstance(est, DixonMoodEstimate)
    np.testing.assert_allclose(est.params, [est.mu, est.sigma])
    assert est.qf(0.5) == pytest.approx(est.mu)
    assert est.ff(est.qf(0.9)) == pytest.approx(0.9)
    d = est.to_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["result"] == "DixonMoodEstimate" and d["N"] == 20
    assert "Mean         : 3.45" in repr(est)
    with pytest.raises(ValueError, match="sensitivity_fit"):
        est.quantile_cb(0.5)


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (([1.0, 2.0], [1, 1]), {}, "both responses and non-responses"),
        (([1.0, 1.0], [1, 0]), {}, "give step="),
        (([1.0, 1.3, 2.0], [1, 0, 1]), {}, "not on one grid"),
        (([1.0, 2.0], [1, 0]), {"step": -1.0}, "step must be positive"),
        (
            ([1.0, 2.0], [1, 0]),
            {"distribution": surpyval.Logistic},
            "distribution must be one of",
        ),
    ],
)
def test_dixon_mood_checks_its_arguments(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        dixon_mood(*args, **kwargs)


# ---------------------------------------------------------------- Neyer


def test_neyer_reproduces_table_1():
    for i, (expected, rule) in enumerate(zip(NEYER_LEVEL, NEYER_RULE)):
        step = neyer_next_level(NEYER_X[:i], NEYER_Y[:i], 0.6, 1.4, 0.1)
        assert step.rule == rule, i
        if rule in ("start", "up", "bisect"):
            assert step.part == 1
            assert step.level == pytest.approx(expected, abs=1e-12)
        elif rule == "overlap":
            # No fit: the published value's six decimals.
            assert step.part == 2
            assert step.level == pytest.approx(expected, abs=1e-6)
        else:
            # On the probit fit, which R's glm finds to a relative change
            # in deviance of 1e-8: the published stresses agree within
            # 2.2e-5 (about 4e-6 relatively).
            assert step.part == 3
            assert step.level == pytest.approx(expected, abs=5e-5)


def test_neyer_part_2_reduces_the_spread_guess():
    step = neyer_next_level(NEYER_X[:10], NEYER_Y[:10], 0.6, 1.4, 0.1)
    assert step.sigma_guess == pytest.approx(0.08)
    assert step.mu == pytest.approx(4.15) and step.sigma == 0.1
    # Each part 2 test reduces it again (and a gap wider than the reduced
    # guess is bisected again): keep the outcomes from overlapping and
    # follow the guess.
    x, y = [2.0, 1.0, 1.5], [1, 0, 0]
    guess, overlaps = 0.5, 0
    for _ in range(8):
        step = neyer_next_level(x, y, 1.0, 3.0, 0.5)
        if step.rule == "overlap":
            assert step.sigma == pytest.approx(guess)
            guess *= 0.8
            overlaps += 1
        else:
            assert step.rule == "bisect"
        assert step.sigma_guess == pytest.approx(guess)
        lowest_go = min(v for v, r in zip(x, y) if r == 1)
        x.append(step.level)
        y.append(int(step.level >= lowest_go))
    assert overlaps >= 3


def test_neyer_down_after_responses():
    step = neyer_next_level([1.0], [1], 0.6, 1.4, 0.1)
    assert (step.rule, step.level) == ("down", pytest.approx(0.8))
    step = neyer_next_level([1.0, 0.8], [1, 1], 0.6, 1.4, 0.1)
    assert step.level == pytest.approx(0.6)


@pytest.mark.parametrize(
    "family, k", [("normal", 1.1381), ("logistic", 1.5434)]
)
def test_d_optimal_stress_of_the_two_point_design(family, k):
    # The D-optimal design for the location and scale puts half the
    # tests at mu - k sigma and half at mu + k sigma (k = 1.138 for the
    # probit, Neyer 1994; logit(0.824) = 1.543 for the logit), so its
    # next D-optimal test is at one of them.
    b = _information(np.array([-k, k]), np.array([1, 1]), 0.0, 1.0, family)
    assert abs(_d_optimal_k(b, family)) == pytest.approx(k, abs=2e-3)


def test_neyer_does_not_depend_on_the_unit():
    scale, shift = 37.0, -5.0
    x = scale * np.asarray(NEYER_X) + shift
    for i in (5, 10, 11, 15, 20):
        plain = neyer_next_level(NEYER_X[:i], NEYER_Y[:i], 0.6, 1.4, 0.1)
        moved = neyer_next_level(
            x[:i], NEYER_Y[:i], 0.6 * scale + shift, 1.4 * scale + shift,
            0.1 * scale,
        )  # fmt: skip
        assert moved.rule == plain.rule
        assert moved.level == pytest.approx(
            plain.level * scale + shift, rel=1e-6
        )


@pytest.mark.parametrize(
    "plain, logged",
    [
        (surpyval.Normal, surpyval.LogNormal),
        (surpyval.Logistic, surpyval.LogLogistic),
    ],
)
def test_neyer_on_log_stress_is_neyer_on_the_logs(plain, logged):
    for i in (0, 3, 10, 11, 16):
        on_logs = neyer_next_level(
            NEYER_X[:i], NEYER_Y[:i], 0.6, 1.4, 0.1, distribution=plain
        )
        on_stress = neyer_next_level(
            np.exp(NEYER_X[:i]),
            NEYER_Y[:i],
            np.exp(0.6),
            np.exp(1.4),
            0.1,
            distribution=logged,
        )
        assert on_stress.level == pytest.approx(
            np.exp(on_logs.level), rel=1e-6
        )


def test_neyer_counts_equal_repetition():
    x = NEYER_X[:16]
    y = NEYER_Y[:16]
    n = [1] * 15 + [3]
    by_counts = neyer_next_level(x, y, 0.6, 1.4, 0.1, n=n)
    repeated = neyer_next_level(x + [x[-1]] * 2, y + [y[-1]] * 2, 0.6, 1.4,
                                0.1)  # fmt: skip
    assert by_counts.level == pytest.approx(repeated.level, rel=1e-6)


def test_neyer_with_responses_falling_with_stress():
    # Overlapped, but responses at the lower stresses: no fit, so the
    # step is designed for the lowest stress and the range.
    step = neyer_next_level([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 0], 0.0, 5.0, 1)
    assert (step.part, step.mu, step.sigma) == (3, 1.0, 3.0)
    assert np.isfinite(step.level)


def test_neyer_result():
    step = neyer_next_level(NEYER_X, NEYER_Y, 0.6, 1.4, 0.1)
    assert isinstance(step, NeyerLevel)
    d = step.to_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["result"] == "NeyerLevel" and d["part"] == 3
    assert "Part        : 3 (D-optimal)" in repr(step)
    first = neyer_next_level([], [], 0.6, 1.4, 0.1).to_dict()
    assert first["mu"] is None and first["level"] == 1.0


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (([], [], 1.4, 0.6, 0.1), {}, "mu_min must be below mu_max"),
        (([], [], 0.6, 1.4, 0.0), {}, "sigma_guess must be positive"),
        (([], [], np.nan, 1.4, 0.1), {}, "mu_min must be a finite"),
        (
            ([], [], 0.0, 1.4, 0.1),
            {"distribution": surpyval.LogNormal},
            "mu_min must be a positive",
        ),
        (
            ([], [], 0.6, 1.4, 0.1),
            {"distribution": surpyval.Exponential},
            "distribution must be one of",
        ),
    ],
)
def test_neyer_checks_its_arguments(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        neyer_next_level(*args, **kwargs)

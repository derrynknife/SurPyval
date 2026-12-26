"""Coverage of the intervals of a life that ages with the time since a
service, the bias of its rate, and the size of its two tests.

The truth: ``N = 200`` machines, each greased at an interval of its own
(60, 120, 240 or 480 hours, each grease up to 15% early or late), whose
effective age at failure is Weibull with scale 3000 and shape 2.5; a time
``s`` after a grease a machine ages ``exp(0.003 s)`` times as fast as just
after it. Each is followed for a uniform (800, 4000) hours.

Checked over 400 replicates, Wald and likelihood ratio: ``param_cb`` of
every parameter; the survival at 1500 hours and the B10 life of a machine
greased every 240 hours; how many times as long one greased every 120 hours
lasts as one greased every 480 (the ratio of the means by Wald, of the B10
lives by both); the rate of ageing 240 hours after a grease; and the mean life
of a machine greased every 240 hours. And the mean of ``b`` against its truth.

The size of ``rate_lr_test`` and ``rate_score_test`` at 5% is checked over
400 more replicates of the same machines with ``b = 0``, and that of the
score test over 1000 whose life no Weibull fits (three in ten early
failures), where it is meant to hold and the other isn't.

What a low ``rate_share`` is worth is measured too, and quoted by the fit's
warning of it: 150 items on one schedule (a service every 800 hours, one or
two in a life), no effect of servicing at all, and a life that isn't the
Weibull that is fitted: log-normal, or a mixture of early and late
failures. How often ``rate_lr_test`` finds an effect at 5%, over 400
replicates of each.

The seed, replicates, sizes and slack (0.01, the suite's rule) were fixed
before any run.
"""

import os
import warnings

import numpy as np

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    check_rate,
    process_pool,
    smoke_reps,
)
from surpyval.univariate._service_data import ServiceData, free_shape_score

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_function_bounds.py",
    "surpyval/_likelihood_ratio/",
    "surpyval/univariate/service_ageing.py",
    "surpyval/univariate/_service_ageing_bounds.py",
    "surpyval/univariate/_service_data.py",
    "surpyval/univariate/_service_mean.py",
    "surpyval/univariate/_service_rate.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_coverage_and_bias_of_the_rate",
        "WeibullServiceAgeing",
        (
            "param_cb",
            "cb_at_interval",
            "quantile_cb_at_interval",
            "mean_cb_at_interval",
            "interval_effect_cb",
            "ageing_rate_cb",
        ),
        "wald",
    ),
    covers(
        "test_coverage_and_bias_of_the_rate",
        "WeibullServiceAgeing",
        (
            "param_cb",
            "cb_at_interval",
            "quantile_cb_at_interval",
            "mean_cb_at_interval",
            "ageing_rate_cb",
        ),
        "lr",
    ),
    covers(
        "test_coverage_and_bias_of_the_rate",
        "WeibullServiceAgeing",
        "interval_effect_cb",
        "lr",
        "the ratio of two B10 lives",
    ),
)

N = 200
REPS = smoke_reps(400)
REPS_NULL = smoke_reps(400)
REPS_WRONG = smoke_reps(1000)
SEED = 612503
TRUTH = np.array([3000.0, 2.5, 0.003])
GAPS = (60.0, 120.0, 240.0, 480.0)


def _greased(model, lives, rng):
    """``(x, services, c)`` of machines with the effective ages at failure
    ``lives``."""
    end = rng.uniform(800.0, 4000.0, lives.size)
    x, services = np.empty(lives.size), []
    b = model.params[-1]
    for j, v in enumerate(lives):
        gaps = rng.choice(GAPS) * rng.uniform(0.85, 1.15, 90)
        times = np.cumsum(gaps)
        added = gaps if b == 0 else np.expm1(b * gaps) / b
        reached = np.concatenate([[0.0], np.cumsum(added)])
        k = int(np.searchsorted(reached, v)) - 1
        rest = v - reached[k]
        s = rest if b == 0 else np.log1p(b * rest) / b
        x[j] = np.concatenate([[0.0], times])[k] + s
        services.append(times)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    return x, [t[t < e] for t, e in zip(services, x)], c


def _truth():
    return sp.WeibullServiceAgeing.from_params(TRUTH)


def _one(r):
    rng = np.random.default_rng([SEED, 1, r])
    true = _truth()
    lives = TRUTH[0] * rng.weibull(TRUTH[1], N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullServiceAgeing.fit(*_greased(true, lives, rng))
        out = {}
        for how in ("wald", "lr"):
            rows = [
                model.param_cb(q, method=how) for q in model.parameter_names
            ]
            rows.append(model.cb_at_interval(1500.0, 240.0, method=how))
            rows.append(model.quantile_cb_at_interval(0.1, 240.0, method=how))
            rows.append(
                model.interval_effect_cb(120.0, 480.0, p=0.1, method=how)
            )
            rows.append(model.ageing_rate_cb(240.0, method=how))
            rows.append(model.mean_cb_at_interval(240.0, method=how))
            if how == "wald":
                rows.append(model.interval_effect_cb(120.0, 480.0))
            out[how] = np.array(rows)
    return model.params[-1], out, model.standard_errors()[-1]


def test_coverage_and_bias_of_the_rate():
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        out = list(pool.map(_one, range(REPS)))
    true = _truth()
    names = [
        "alpha",
        "beta",
        "b",
        "sf(1500), every 240",
        "B10, every 240",
        "B10 every 120 / every 480",
        "rate at 240",
        "mean, every 240",
        "mean every 120 / every 480",
    ]
    values = np.array(
        [
            *TRUTH,
            true.sf_at_interval(1500.0, 240.0),
            true.qf_at_interval(0.1, 240.0),
            true.interval_effect(120.0, 480.0, p=0.1),
            true.ageing_rate(240.0),
            true.mean_at_interval(240.0),
            true.interval_effect(120.0, 480.0),
        ]
    )
    check_bias(
        np.array([o[0] for o in out]),
        TRUTH[2],
        "WeibullServiceAgeing b",
        standard_errors=np.array([o[2] for o in out]),
    )
    for how in ("wald", "lr"):
        cb = np.array([o[1][how] for o in out])
        for j in range(cb.shape[1]):
            check_coverage(
                cb[:, j : j + 1, 0],
                cb[:, j : j + 1, 1],
                values[j],
                0.95,
                f"WeibullServiceAgeing {names[j]} {how}",
            )


def _one_null(r):
    rng = np.random.default_rng([SEED, 2, r])
    flat = sp.WeibullServiceAgeing.from_params([*TRUTH[:2], 0.0])
    lives = TRUTH[0] * rng.weibull(TRUTH[1], N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullServiceAgeing.fit(*_greased(flat, lives, rng))
    return (
        model.rate_lr_test()["p_value"] < 0.05,
        model.rate_score_test()["p_value"] < 0.05,
    )


def _one_wrong(r):
    rng = np.random.default_rng([SEED, 3, r])
    flat = sp.WeibullServiceAgeing.from_params([*TRUTH[:2], 0.0])
    lives = np.where(
        rng.random(N) < 0.3,
        900 * rng.weibull(1.5, N),
        3900 * rng.weibull(5.0, N),
    )
    d = ServiceData(*_greased(flat, lives, rng))
    score, var = free_shape_score(d, 1.0)
    return bool(score**2 / var > 3.841458820694124)


def test_size_of_the_tests():
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        null = np.array(list(pool.map(_one_null, range(REPS_NULL))))
        wrong = np.array(list(pool.map(_one_wrong, range(REPS_WRONG))))
    check_rate(null[:, 0].sum(), REPS_NULL, 0.05, "rate_lr_test size", 0.01)
    check_rate(null[:, 1].sum(), REPS_NULL, 0.05, "rate_score_test size", 0.01)
    check_rate(
        wrong.sum(),
        REPS_WRONG,
        0.05,
        "rate_score_test size, another life",
        0.01,
    )


#: How often the trial below found an effect that isn't there, by the life.
#: The warning of a low share quotes them.
FALSE_EFFECTS = {"log-normal": 0.23, "mixture": 0.58}


def _one_schedule(life, r):
    rng = np.random.default_rng([SEED, 4 + (life == "mixture"), r])
    if life == "mixture":
        x = np.where(
            rng.random(150) < 0.3,
            300 * rng.weibull(1.5, 150),
            1300 * rng.weibull(5.0, 150),
        )
    else:
        x = 900 * np.exp(0.5 * rng.normal(size=150))
    end = rng.uniform(600.0, 2000.0, 150)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullServiceAgeing.fit(
            x, [np.arange(800.0, t, 800.0) for t in x], c
        )
    return model.rate_lr_test()["p_value"] < 0.05, model.rate_share


def test_false_effects_where_the_share_is_low():
    reps = smoke_reps(400)
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        for life, rate in FALSE_EFFECTS.items():
            out = np.array(
                list(pool.map(_one_schedule, [life] * reps, range(reps)))
            )
            assert out[:, 1].max() < 0.8
            check_rate(
                out[:, 0].sum(),
                reps,
                rate,
                f"false effects, {life} life",
            )

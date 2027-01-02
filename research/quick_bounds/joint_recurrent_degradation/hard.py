"""Harder data, seeds fixed first: from the slowest tests, and small samples."""

import warnings

warnings.simplefilter("ignore")
import numpy as np
from functools import lru_cache
import surpyval as sp
from surpyval.recurrent import (
    CrowAMSAA,
    CoxLewis,
    GeneralizedRenewal,
    ARA,
    ProportionalIntensityRenewal,
)
from surpyval.tests.recurrent.test_renewal_next_failure_bounds import _kijima
import surpyval.tests.degradation.test_induced_cb as ic


@lru_cache(None)
def model(key):
    if key == "kijima i, q inf":
        return GeneralizedRenewal.fit(
            *_kijima("i", [5, 19], 3, 8, 8.0, 1.3, 0.4)
        )
    if key == "kijima ii, q inf":
        return GeneralizedRenewal.fit(
            *_kijima("ii", [6, 3], 5, 4, 8.0, 1.3, 0.5), kijima="ii"
        )
    if key in (
        "linear",
        "common_intercept",
        "small_noise",
        "quadratic_falling",
    ):
        f = getattr(ic, key)
        f = getattr(f, "__wrapped__", None) or f._get_wrapped_function()
        m = f()
        return m[0] if isinstance(m, tuple) else m
    if key.startswith("crow"):
        r = np.random.default_rng([2521, int(key[4:])])
        t = (
            np.sort(
                r.uniform(0, 1, int(r.integers(3, 7)))
                ** (1 / r.choice([0.5, 1.5]))
            )
            * 100
        )
        return CrowAMSAA.fit(t)
    if key.startswith("cox"):
        r = np.random.default_rng([2522, int(key[3:])])
        return CoxLewis.fit(np.sort(r.uniform(0, 100, 5)))
    if key.startswith("ara"):
        r = np.random.default_rng([2523, int(key[3:])])
        n = 6
        x = np.concatenate(
            [np.cumsum(8 * r.weibull(2.0, n)) for _ in range(4)]
        )
        return ARA.fit(x, np.repeat(np.arange(4), n))
    if key.startswith("frail"):
        r = np.random.default_rng([2524, int(key[5:])])
        x, i = [], []
        for u in range(6):
            t = np.sort(
                r.uniform(0, 50, max(1, r.poisson(3 * r.gamma(1.5, 1 / 1.5))))
            )
            x += t.tolist()
            i += [u] * len(t)
        return CrowAMSAA.fit(np.array(x), np.array(i), frailty="gamma")


H = [
    ("kijima i, q inf", "next_failure_qf_cb", (0.5,)),
    ("kijima ii, q inf", "next_failure_qf_cb", (0.5,)),
    ("kijima ii, q inf", "param_cb", ("q",)),
    ("quadratic_falling", "induced_cb", (900.0,)),
    ("common_intercept", "induced_cb", (1200.0,)),
    ("linear", "induced_cb", (1200.0,)),
    ("crow1", "param_cb", ("alpha",)),
    ("crow2", "param_cb", ("beta",)),
    ("cox1", "param_cb", ("beta",)),
    ("ara1", "param_cb", ("rho",)),
    ("ara2", "next_failure_sf_cb", (5.0,)),
    ("ara3", "param_cb", ("alpha",)),
    ("frail1", "param_cb", ("theta",)),
    ("frail2", "param_cb", ("beta",)),
    ("frail3", "cif_cb", (30.0,)),
]

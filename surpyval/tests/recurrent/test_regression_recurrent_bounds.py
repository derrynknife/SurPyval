"""The likelihood-ratio and bootstrap bounds of the proportional-intensity
and cause-specific recurrence models (#1634, part 3).

- The likelihood ratio against closed forms, with an HPP baseline: a
  binary covariate's coefficient (the rate profiled out in closed form),
  the rate of a covariate group, and the total over event types (for
  HPP causes the total's set is that of the pooled HPP).
- The bootstrap against the model refitted to the same resamples of the
  systems, drawn here as the engine draws them; one system refuses it
  (D2), and a restored model says to refit.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2

from surpyval.recurrent import (
    HPP,
    CauseSpecificNHPP,
    CauseSpecificProportionalIntensity,
    ProportionalIntensityHPP,
)
from surpyval.recurrent.parametric._no_best_fit import run_offs_kept

CRIT = chi2.ppf(0.95, 1)

# Two systems to 20: Z = 0 with 4 events, Z = 1 with 5.
PI_X = [3, 8, 12, 15, 20, 4, 6, 9, 11, 13, 20]
PI_I = [1] * 5 + [2] * 6
PI_C = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]
PI_Z = [[0.0]] * 5 + [[1.0]] * 6

# Four systems to 60 with two event types and a covariate (CS-PI's
# docstring data).
CS_X = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
CS_I = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
CS_C = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
CS_E = ["a", "b", None, "a", None, "a", "a", "b", "a", None]
CS_E += ["a", "a", "b", None]
CS_Z = [0] * 5 + [1] * 9


def _hpp_rate_roots(n, T):
    """The 95% likelihood-ratio interval of an HPP rate from n events in
    exposure T: the roots of 2[n log(r_hat / r) - (r_hat - r) T]."""
    r_hat = n / T

    def deviance(r):
        return 2 * (n * np.log(r_hat / r) - (r_hat - r) * T) - CRIT

    return (
        brentq(deviance, 1e-9, r_hat, xtol=1e-14),
        brentq(deviance, r_hat, 10.0, xtol=1e-14),
    )


def test_pi_coefficient_and_group_rate_are_the_closed_forms():
    model = ProportionalIntensityHPP.fit(PI_X, PI_Z, PI_I, PI_C)
    n0, T0, n1, T1 = 4, 20.0, 5, 20.0
    np.testing.assert_allclose(
        model._mle, [n0 / T0, np.log((n1 / T1) / (n0 / T0))], rtol=1e-6
    )

    # The coefficient, the rate at its maximum given it: lambda(b) =
    # N / (T0 + T1 e^b)
    def profile(b):
        lam = (n0 + n1) / (T0 + T1 * np.exp(b))
        return (n0 + n1) * np.log(lam) + n1 * b - (n0 + n1)

    b_hat = np.log((n1 / T1) / (n0 / T0))
    want = [
        brentq(lambda b: 2 * (profile(b_hat) - profile(b)) - CRIT, -5, b_hat),
        brentq(lambda b: 2 * (profile(b_hat) - profile(b)) - CRIT, b_hat, 5),
    ]
    np.testing.assert_allclose(
        model.param_cb("coef_0", method="lr"), want, rtol=1e-6
    )
    # The rate of the group Z = 1 is its own HPP's (the model is
    # saturated in the two groups); the CIF x times it.
    rate = _hpp_rate_roots(n1, T1)
    np.testing.assert_allclose(
        model.iif_cb(10.0, [1.0], method="lr"), rate, rtol=1e-6
    )
    np.testing.assert_allclose(
        model.cif_cb([0.0, 10.0], [1.0], method="lr"),
        [[0.0, 0.0], [10 * rate[0], 10 * rate[1]]],
        rtol=1e-6,
    )
    # Each time with its own row of Z, as the predictions pair them: the
    # group Z = 0's is its own HPP's too.
    np.testing.assert_allclose(
        model.iif_cb([10.0, 10.0], [[0.0], [1.0]], method="lr"),
        [_hpp_rate_roots(n0, T0), rate],
        rtol=1e-6,
    )


def test_cause_specific_total_is_the_pooled_hpp():
    # HPP causes: the total intensity's likelihood-ratio set over both
    # causes' rates is the pooled HPP's (9 events in 120 hours); a cause's
    # is its own (5 events of type a).
    x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
    i = [1] * 6 + [2] * 5
    c = [0] * 5 + [1] + [0] * 4 + [1]
    e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
    model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e, dist=HPP)
    total = _hpp_rate_roots(9, 120.0)
    np.testing.assert_allclose(
        model.total_iif_cb(30.0, method="lr"), total, rtol=1e-6
    )
    np.testing.assert_allclose(
        model.total_mtbf_cb(30.0, method="lr"),
        [1 / total[1], 1 / total[0]],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        model.iif_cb(30.0, "a", method="lr"),
        _hpp_rate_roots(5, 120.0),
        rtol=1e-6,
    )


def test_cause_specific_pi_total_is_the_pooled_group():
    # HPP baselines and a binary covariate: the total intensity of the
    # group Z = 1 (systems 3 and 4: 7 events of either type in 120 hours)
    # is that group's pooled HPP's.
    model = CauseSpecificProportionalIntensity.fit(
        CS_X, CS_Z, i=CS_I, c=CS_C, e=CS_E, baseline=HPP
    )
    np.testing.assert_allclose(
        model.total_iif_cb(30.0, [1.0], method="lr"),
        _hpp_rate_roots(7, 120.0),
        rtol=1e-6,
    )
    # Paired rows: the group Z = 0 (systems 1 and 2: 3 events in 120
    # hours) at the first time, Z = 1 at the second.
    np.testing.assert_allclose(
        model.total_iif_cb([30.0, 30.0], [[0.0], [1.0]], method="lr"),
        [_hpp_rate_roots(3, 120.0), _hpp_rate_roots(7, 120.0)],
        rtol=1e-6,
    )


def _draws(n_systems, n_boot, seed):
    from surpyval.utils.rng import as_generator

    rng = as_generator(seed)
    return [rng.integers(0, n_systems, size=n_systems) for _ in range(n_boot)]


def _rows(i, drawn):
    """The rows of the drawn systems (coded 0 to K - 1 in the order of
    their ids), and each row's copy."""
    ids = np.unique(i)
    rows = [np.flatnonzero(np.asarray(i) == ids[k]) for k in drawn]
    return (
        np.concatenate(rows),
        np.concatenate([np.full(r.size, j) for j, r in enumerate(rows)]),
    )


def test_pi_bootstrap_refits_the_resampled_systems():
    # Three systems, Z = 0, 1, 1. A resample of the two Z = 1 systems has
    # its covariate constant, not 0: the baseline absorbs its effect, so
    # the refit is left out and counted. A resample of the Z = 0 system
    # alone has the column all 0: the coefficient is absent from its
    # likelihood, so the refit is kept for the rate and the coefficient
    # is missing from it, counted.
    from surpyval._bootstrap import percentile_interval

    x = np.array(PI_X + [2, 7, 14, 18, 20])
    i = np.array(PI_I + [3] * 5)
    c = np.array(PI_C + [0, 0, 0, 0, 1])
    Z = np.array(PI_Z + [[1.0]] * 5)
    model = ProportionalIntensityHPP.fit(x, Z, i, c)
    rates, coefs, ones, zeros = [], [], 0, 0
    for drawn in _draws(3, 100, 9):
        if np.all(drawn > 0):
            ones += 1
            continue
        rows, ids = _rows(i, drawn)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = ProportionalIntensityHPP.fit(
                x[rows], Z[rows], ids, c[rows]
            )
        rates.append(refit._mle[0])
        if np.all(drawn == 0):
            zeros += 1
        else:
            coefs.append(refit._mle[1])
    assert ones > 0 and zeros > 0
    kw = {"method": "bootstrap", "n_boot": 100, "random_state": 9}
    with pytest.warns(UserWarning, match=f"{ones} failed"):
        got = model.param_cb("lambda", **kw)
    np.testing.assert_allclose(
        got, percentile_interval(np.array(rates), 0.05), rtol=1e-6
    )
    with pytest.warns(UserWarning, match=f"{zeros} of the {100 - ones} boot"):
        got = model.param_cb("coef_0", **kw)
    np.testing.assert_allclose(
        got, percentile_interval(np.array(coefs), 0.05), rtol=1e-6
    )
    # The rate at Z = 1 is not defined by a refit without the
    # coefficient; at Z = 0 it is
    at = {0.0: [], 1.0: []}
    for drawn in _draws(3, 100, 9):
        if np.all(drawn > 0):
            continue
        rows, ids = _rows(i, drawn)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = ProportionalIntensityHPP.fit(
                x[rows], Z[rows], ids, c[rows]
            )
        for z in at:
            if z == 0.0 or not np.all(drawn == 0):
                at[z].append(float(refit.iif(10.0, [z])))
    for z, values in at.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = model.iif_cb(10.0, [z], **kw)
        np.testing.assert_allclose(
            got, percentile_interval(np.array(values), 0.05), rtol=1e-6
        )


def test_pi_bootstrap_of_a_coefficient_aliased_in_the_fit_is_nan():
    x, i, c = np.array(PI_X), np.array(PI_I), np.array(PI_C)
    Z = np.column_stack([np.array(PI_Z), 2 * np.array(PI_Z)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ProportionalIntensityHPP.fit(x, Z, i, c)
    for method in ("lr", "bootstrap", "bca"):
        got = model.param_cb("coef_1", method=method, n_boot=5)
        assert got.shape == (2,) and np.all(np.isnan(got))


def test_pi_tvc_bootstrap_refits_the_resampled_rows():
    from surpyval._bootstrap import percentile_interval

    i = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    xl = np.array([0, 10, 0, 8, 0, 12, 0, 5.0])
    xr = np.array([10, 20, 8, 20, 12, 20, 5, 20.0])
    c = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    Z = np.array([[0.0], [1.0], [0.0], [1.0], [1.0], [0.0], [1.0], [0.0]])
    model = ProportionalIntensityHPP.fit_tvc(i, xl, xr, c, Z)
    rates = []
    for drawn in _draws(4, 20, 2):
        rows, ids = _rows(i, drawn)
        # (in 4 of the 20 no event has one of the values of Z: a fit to
        # them is refused, and the bootstrap counts where it runs off to)
        with run_offs_kept():
            refit = ProportionalIntensityHPP.fit_tvc(
                ids, xl[rows], xr[rows], c[rows], Z[rows]
            )
        rates.append(refit._mle[0])
    got = model.param_cb(
        "lambda", method="bootstrap", n_boot=20, random_state=2
    )
    np.testing.assert_allclose(
        got, percentile_interval(np.array(rates), 0.05), rtol=1e-6
    )


def test_cause_specific_pi_total_bootstrap_refits_the_whole_model():
    # Systems 1-2 have Z = 0, 3-4 Z = 1. A resample of Z = 1 systems alone
    # is left out (its covariate constant, not 0); one of Z = 0 systems
    # alone has no coefficient, so it defines the total at Z = 0 and not
    # at Z = 1. A type with no event in a resample adds 0. In 5 a type has
    # none at one Z: a fit to them is refused, and the bootstrap counts
    # where it runs off to.
    from surpyval._bootstrap import percentile_interval

    model = CauseSpecificProportionalIntensity.fit(
        CS_X, CS_Z, i=CS_I, c=CS_C, e=CS_E, baseline=HPP
    )
    x, i, c = map(np.asarray, (CS_X, CS_I, CS_C))
    e, Z = np.asarray(CS_E, dtype=object), np.asarray(CS_Z)
    totals = {0.0: [], 1.0: []}
    for drawn in _draws(4, 25, 4):
        if np.all(drawn >= 2):
            continue
        rows, ids = _rows(i, drawn)
        with warnings.catch_warnings(), run_offs_kept():
            warnings.simplefilter("ignore")
            refit = CauseSpecificProportionalIntensity.fit(
                x[rows], Z[rows], i=ids, c=c[rows], e=e[rows], baseline=HPP
            )
        for z in totals:
            if z == 0.0 or np.any(drawn >= 2):
                totals[z].append(float(refit.total_iif(30.0, [z])))
    for z, values in totals.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = model.total_iif_cb(
                30.0, [z], method="bootstrap", n_boot=25, random_state=4
            )
        np.testing.assert_allclose(
            got, percentile_interval(np.array(values), 0.05), rtol=1e-6
        )


def test_cause_specific_total_bootstrap_is_the_resampled_pooled_rate():
    # HPP causes, three systems to 60: each refit's total intensity is
    # its resample's events over its exposure (a type it has no event of
    # adds 0, its rate's estimate)
    from surpyval._bootstrap import percentile_interval

    x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 30, 60]
    i = [1] * 6 + [2] * 5 + [3] * 2
    c = [0] * 5 + [1] + [0] * 4 + [1] + [0, 1]
    e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None, "b", None]
    model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e, dist=HPP)
    events = np.array([5, 4, 1])
    rates = [events[d].sum() / 180.0 for d in _draws(3, 40, 6)]
    np.testing.assert_allclose(
        model.total_iif_cb(
            30.0, method="bootstrap", n_boot=40, random_state=6
        ),
        percentile_interval(np.array(rates), 0.05),
        rtol=1e-6,
    )


@pytest.mark.parametrize("how", ["bootstrap", "bca"])
def test_one_system_refuses_the_bootstrap(how):
    pi = ProportionalIntensityHPP.fit(
        [3, 8, 12, 20.0], [[1.0]] * 4, c=[0, 0, 0, 1]
    )
    cs = CauseSpecificNHPP.fit(
        [3, 9, 20, 35, 60.0], c=[0, 0, 0, 0, 1], e=["a", "b", "a", "b", None]
    )
    for call in (
        lambda: pi.param_cb("lambda", method=how),
        lambda: pi.cif_cb(10.0, [1.0], method=how),
        lambda: cs.total_cif_cb(10.0, method=how),
        lambda: cs.cif_cb(10.0, "a", method=how),
    ):
        with pytest.raises(ValueError, match="one system") as e:
            call()
        assert "method='lr'" in str(e.value)


def test_restored_models_say_to_refit():
    pi = ProportionalIntensityHPP.fit(PI_X, PI_Z, PI_I, PI_C)
    cs = CauseSpecificProportionalIntensity.fit(
        CS_X, CS_Z, i=CS_I, c=CS_C, e=CS_E, baseline=HPP
    )
    for model, call in (
        (pi, lambda m: m.param_cb("lambda", method="lr")),
        (pi, lambda m: m.cif_cb(10.0, [1.0], method="bootstrap")),
        (cs, lambda m: m.total_cif_cb(10.0, [1.0], method="lr")),
    ):
        restored = type(model).from_dict(model.to_dict())
        with pytest.raises(ValueError, match="from_dict"):
            call(restored)

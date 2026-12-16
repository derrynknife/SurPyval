"""``release_time`` and ``release_time_cb``: the cheapest time to stop
testing (Okumoto and Goel 1980), on a fitted Poisson process.

The optimum against its closed form for Goel-Okumoto, the cost against
the sum written out, the reliability-constrained case, the band of
near-best times, the bounds and the refusals. The bounds' coverage is in
``calibration/test_coverage_growth_answers.py``.
"""

import warnings

import numpy as np
import pytest

import surpyval
from surpyval.recurrent import (
    HPP,
    CrowAMSAA,
    GoelOkumoto,
    MusaOkumoto,
    YamadaDelayedS,
)

A, B = 100.0, 0.05
C1, C2, C3 = 10.0, 500.0, 50.0  # fix, field, a day of testing


@pytest.fixture(scope="module")
def fitted():
    d = GoelOkumoto.from_params([A, B]).time_terminated_simulation_data(
        60.0, random_state=1
    )
    return GoelOkumoto.fit(d.x, c=d.c)


def _cost(t, life=np.inf):
    found = A * -np.expm1(-B * t)
    total = A * -np.expm1(-B * life)
    return C1 * found + C2 * (total - found) + C3 * t


def test_goel_okumoto_optimum_is_the_closed_form():
    model = GoelOkumoto.from_params([A, B])
    plan = model.release_time(C3, C1, C2)
    best = np.log(A * B * (C2 - C1) / C3) / B
    assert plan["time"] == pytest.approx(best, rel=1e-10)
    assert plan["cost"] == pytest.approx(_cost(best), rel=1e-12)
    assert plan["binding"] == "cost"
    assert plan["cost_time"] == plan["time"]
    assert plan["least_cost"] == plan["cost"]
    assert plan["reliability_time"] is None
    # the intensity there is the level at which testing stops paying
    assert float(model.iif(plan["time"])) == pytest.approx(
        C3 / (C2 - C1), rel=1e-10
    )
    # and it is the cheapest day
    days = np.linspace(0.0, 300.0, 3001)
    assert np.all(_cost(days) >= plan["cost"] - 1e-9)


def test_the_band_is_the_days_within_the_share_of_the_least_cost():
    model = GoelOkumoto.from_params([A, B])
    for within in (0.01, 0.1):
        plan = model.release_time(C3, C1, C2, within=within)
        lower, upper = plan["band"]
        assert lower < plan["time"] < upper
        ceiling = plan["cost"] * (1 + within)
        assert _cost(lower) == pytest.approx(ceiling, rel=1e-9)
        assert _cost(upper) == pytest.approx(ceiling, rel=1e-9)
        inside = np.linspace(lower, upper, 50)
        assert np.all(_cost(inside) <= ceiling * (1 + 1e-12))


def test_a_life_ends_the_field_cost():
    model = GoelOkumoto.from_params([A, B])
    plan = model.release_time(C3, C1, C2, life=100.0)
    # the optimum does not move (the faults found after the life cost
    # nothing either way), and the cost counts the field to day 100
    assert plan["time"] == pytest.approx(
        np.log(A * B * (C2 - C1) / C3) / B, rel=1e-10
    )
    assert plan["cost"] == pytest.approx(
        _cost(plan["time"], life=100.0), rel=1e-12
    )
    # testing that would still pay at the end of the life stops there
    short = model.release_time(0.5, C1, C2, life=60.0)
    assert short["time"] == 60.0 and short["binding"] == "life"
    assert short["band"][1] == 60.0


def test_testing_that_never_pays_releases_at_once():
    model = GoelOkumoto.from_params([A, B])
    # a day of testing costs more than the faults it could find: the
    # intensity starts at a b = 5, under 5000 / 490
    plan = model.release_time(5000.0, C1, C2)
    assert plan["time"] == 0.0 and plan["cost"] == C2 * A
    assert plan["band"][0] == 0.0


def test_s_shaped_curve_releases_on_the_way_down():
    model = YamadaDelayedS.from_params([A, 0.1])
    plan = model.release_time(C3, C1, C2)
    assert plan["time"] > 10.0  # past the peak of the intensity
    assert float(model.iif(plan["time"])) == pytest.approx(
        C3 / (C2 - C1), rel=1e-10
    )
    days = np.linspace(0.0, 300.0, 3001)
    cost = C1 * model.cif(days) + C2 * (A - model.cif(days)) + C3 * days
    assert np.all(cost >= plan["cost"] - 1e-9)


def test_reliability_target_delays_the_release():
    model = GoelOkumoto.from_params([A, B])
    free = model.release_time(C3, C1, C2)
    plan = model.release_time(C3, C1, C2, reliability=0.95, mission=10.0)
    met = model.time_to_reliability(0.95, 10.0)
    assert met > free["time"]
    assert plan["time"] == met and plan["binding"] == "reliability"
    assert plan["reliability_time"] == met
    assert plan["cost_time"] == free["time"]
    assert plan["cost"] == pytest.approx(_cost(met), rel=1e-12)
    assert plan["cost"] > plan["least_cost"] == free["cost"]
    # a target met before the cheapest day changes nothing
    easy = model.release_time(C3, C1, C2, reliability=0.2, mission=10.0)
    assert easy["time"] == free["time"] and easy["binding"] == "cost"
    assert easy["reliability_time"] < free["time"]


def test_infinite_failure_model_needs_a_life():
    model = MusaOkumoto.from_params([2.0, 0.05])
    with pytest.raises(ValueError) as error:
        model.release_time(C3, C1, C2)
    assert "expects failures without limit" in str(error.value)
    assert "give life=" in str(error.value)
    plan = model.release_time(C3, C1, C2, life=2000.0)
    # lambda0 / (1 + lambda0 theta T) = c3 / (c2 - c1)
    level = C3 / (C2 - C1)
    assert plan["time"] == pytest.approx(
        (2.0 / level - 1) / (2.0 * 0.05), rel=1e-10
    )


@pytest.mark.parametrize(
    "model, how",
    [
        (HPP.from_params([0.3]), "does not fall"),
        (CrowAMSAA.from_params([10.0, 1.5]), "is rising"),
    ],
)
def test_no_growth_has_no_release_time(model, how):
    with pytest.raises(ValueError) as error:
        model.release_time(C3, C1, C2, life=500.0)
    message = str(error.value)
    assert f"The fitted {model.dist.name} model has no best release" in message
    assert how in message and "0.102041" in message
    assert "more testing always pays" in message
    assert "trend_test()" in message


def test_costs_are_checked():
    model = GoelOkumoto.from_params([A, B])
    with pytest.raises(ValueError) as error:
        model.release_time(C3, 500.0, 10.0)
    assert "field_cost (10) is not above fix_cost (500)" in str(error.value)
    assert "no best release time" in str(error.value)
    with pytest.raises(ValueError, match="field_cost .* not above"):
        model.release_time(C3, 10.0, 10.0)
    with pytest.raises(ValueError, match="test_cost must be a number above 0"):
        model.release_time(0.0, C1, C2)
    with pytest.raises(
        ValueError, match="fix_cost must be a cost of at least"
    ):
        model.release_time(C3, -1.0, C2)
    with pytest.raises(ValueError, match="reliability and mission go"):
        model.release_time(C3, C1, C2, reliability=0.9)
    with pytest.raises(ValueError, match="reliability and mission go"):
        model.release_time(C3, C1, C2, mission=5.0)
    with pytest.raises(ValueError, match="reliability must be"):
        model.release_time(C3, C1, C2, reliability=1.5, mission=5.0)
    with pytest.raises(ValueError, match="within must be"):
        model.release_time(C3, C1, C2, within=0.0)
    with pytest.raises(ValueError, match="life must be"):
        model.release_time(C3, C1, C2, life=-5.0)


def test_wald_bounds_are_the_delta_method_on_the_log(fitted):
    a, b = fitted.params
    best = np.log(a * b * (C2 - C1) / C3) / b
    assert fitted.release_time(C3, C1, C2)["time"] == pytest.approx(best)
    # d T / d a = 1 / (a b); d T / d b = (1 - b T) / b**2
    grad = np.array([1 / (a * b), (1 - b * best) / b**2])
    se = np.sqrt(grad @ fitted.covariance() @ grad)
    z = 1.959963984540054
    expected = best * np.exp(np.array([-1.0, 1.0]) * z * se / best)
    np.testing.assert_allclose(
        fitted.release_time_cb(C3, C1, C2), expected, rtol=1e-6
    )
    lower = fitted.release_time_cb(C3, C1, C2, alpha_ci=0.025, bound="lower")
    assert lower == pytest.approx(expected[0], rel=1e-6)
    wide = fitted.release_time_cb(C3, C1, C2, alpha_ci=0.01)
    assert wide[0] < expected[0] and wide[1] > expected[1]


def test_parametric_bootstrap_bounds_are_seeded_and_contain_the_estimate(
    fitted,
):
    kw = {"method": "parametric_bootstrap", "n_boot": 40}
    first = fitted.release_time_cb(C3, C1, C2, random_state=3, **kw)
    again = fitted.release_time_cb(C3, C1, C2, random_state=3, **kw)
    np.testing.assert_array_equal(first, again)
    best = fitted.release_time(C3, C1, C2)["time"]
    assert first[0] < best < first[1]
    upper = fitted.release_time_cb(
        C3, C1, C2, random_state=3, bound="upper", alpha_ci=0.025, **kw
    )
    assert upper == first[1]
    # (the engine's rule for every bootstrap bound: at least 2 refits;
    # this bound asked for 20 until #1823)
    with pytest.raises(ValueError, match="n_boot"):
        fitted.release_time_cb(
            C3, C1, C2, method="parametric_bootstrap", n_boot=1
        )
    with pytest.raises(ValueError, match="method"):
        fitted.release_time_cb(C3, C1, C2, method="exact")


def test_parametric_bootstrap_needs_failure_times():
    weeks = np.column_stack([np.arange(8.0), np.arange(1.0, 9.0)])
    model = GoelOkumoto.fit(weeks, c=[2] * 8, n=[12, 9, 8, 5, 4, 4, 2, 1])
    assert model.release_time_cb(0.5, 0.1, 5.0).shape == (2,)
    with pytest.raises(ValueError, match="exact event times"):
        model.release_time_cb(0.5, 0.1, 5.0, method="parametric_bootstrap")
    # 'bootstrap' there is refused as typed, naming the bound that is
    # left, with no notice pointing at the refused parametric bootstrap
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError, match="got 'bootstrap'") as err:
            model.release_time_cb(0.5, 0.1, 5.0, method="bootstrap")
    assert "Use method='wald'" in str(err.value)
    given = GoelOkumoto.from_params([A, B])
    with pytest.raises(ValueError):
        given.release_time_cb(C3, C1, C2)
    with pytest.raises(ValueError):
        given.release_time_cb(C3, C1, C2, method="parametric_bootstrap")


def test_bootstrap_on_one_system_is_the_deprecated_parametric_bootstrap(
    fitted,
):
    # (#1730, the maintainer, 12 Dec 2026) 'bootstrap' is the case
    # bootstrap; on one system, which has none, it named the parametric
    # bootstrap here, so it reads as 'parametric_bootstrap' with a
    # FutureWarning until v0.34, giving the same bounds, and then refuses
    # naming it.
    import surpyval
    from surpyval.utils.deprecation import REMOVED_IN

    def release(version):
        return tuple(int(p) for p in version.split(".")[:2])

    kw = {"n_boot": 40, "random_state": 3}
    new = fitted.release_time_cb(
        C3, C1, C2, method="parametric_bootstrap", **kw
    )
    if release(surpyval.__version__) >= release(REMOVED_IN):
        with pytest.raises(ValueError, match="parametric_bootstrap"):
            fitted.release_time_cb(C3, C1, C2, method="bootstrap", **kw)
        return
    for spelling in ("bootstrap", "Bootstrap"):
        with pytest.warns(FutureWarning, match="parametric_bootstrap"):
            old = fitted.release_time_cb(C3, C1, C2, method=spelling, **kw)
        np.testing.assert_array_equal(old, new)


def test_several_systems_have_the_case_bootstrap_and_the_parametric_one():
    # Two systems: 'bootstrap' resamples them (the case bootstrap), and
    # 'parametric_bootstrap' simulates from the fit; both are seeded.
    truth = GoelOkumoto.from_params([A, B])
    one = truth.time_terminated_simulation_data(60.0, random_state=1)
    two = truth.time_terminated_simulation_data(60.0, random_state=2)
    x = np.concatenate([one.x, two.x])
    c = np.concatenate([one.c, two.c])
    i = np.concatenate([np.zeros(one.x.size), np.ones(two.x.size)])
    model = GoelOkumoto.fit(x, i=i, c=c)
    kw = {"n_boot": 40, "random_state": 4}
    import surpyval
    from surpyval.utils.deprecation import REMOVED_IN

    def release(version):
        return tuple(int(p) for p in version.split(".")[:2])

    # For one release each fleet 'bootstrap' call says its meaning changed
    # (it was the simulation); the notice goes at REMOVED_IN, when
    # this test fails until it is removed.
    assert release(surpyval.__version__) < release(REMOVED_IN), (
        "remove release_time_cb's one-release notice that 'bootstrap' now "
        "resamples systems, and this check"
    )
    with pytest.warns(FutureWarning) as caught:
        case = model.release_time_cb(C3, C1, C2, method="bootstrap", **kw)
    (said,) = (str(w.message) for w in caught)
    assert (
        "method='bootstrap' now resamples systems (the case bootstrap); the "
        "earlier simulation from the fitted model is "
        "method='parametric_bootstrap'"
    ) in said
    simulated = model.release_time_cb(
        C3, C1, C2, method="parametric_bootstrap", **kw
    )
    best = model.release_time(C3, C1, C2)["time"]
    for cb in (case, simulated):
        assert cb[0] < best < cb[1]
    assert not np.array_equal(case, simulated)


def test_release_time_does_not_depend_on_the_units():
    # days to hours (the cost of testing is per unit of time), and the
    # currency
    days = GoelOkumoto.from_params([A, B]).release_time(C3, C1, C2)
    hours = GoelOkumoto.from_params([A, B / 24.0]).release_time(
        C3 / 24.0, C1, C2
    )
    assert hours["time"] == pytest.approx(24.0 * days["time"], rel=1e-9)
    assert hours["cost"] == pytest.approx(days["cost"], rel=1e-9)
    cents = GoelOkumoto.from_params([A, B]).release_time(
        100 * C3, 100 * C1, 100 * C2
    )
    assert cents["time"] == pytest.approx(days["time"], rel=1e-12)
    assert cents["band"] == pytest.approx(days["band"], rel=1e-9)


def test_method_is_read_by_the_one_rule_of_every_bound_method(fitted):
    # None is the default, case does not matter, and "profile" means "lr"
    # (offered since #1823); a refusal shows the value as typed.
    wald = fitted.release_time_cb(C3, C1, C2)
    for how in ("Wald", "WALD", None):
        np.testing.assert_array_equal(
            fitted.release_time_cb(C3, C1, C2, method=how), wald
        )
    kw = {"n_boot": 40, "random_state": 3}
    np.testing.assert_array_equal(
        fitted.release_time_cb(
            C3, C1, C2, method="Parametric_Bootstrap", **kw
        ),
        fitted.release_time_cb(
            C3, C1, C2, method="parametric_bootstrap", **kw
        ),
    )
    np.testing.assert_array_equal(
        fitted.release_time_cb(C3, C1, C2, method="profile"),
        fitted.release_time_cb(C3, C1, C2, method="lr"),
    )
    with pytest.raises(ValueError, match="got 'EXACT'"):
        fitted.release_time_cb(C3, C1, C2, method="EXACT")


def test_a_model_without_inference_is_refused_for_that_first():
    # A how='MSE' fit has no likelihood, whatever the method: it is
    # refused for that before the method is read, with no notice and no
    # alternative that also refuses.
    truth = GoelOkumoto.from_params([A, B])
    one = truth.time_terminated_simulation_data(60.0, random_state=1)
    two = truth.time_terminated_simulation_data(60.0, random_state=2)
    x = np.concatenate([one.x, two.x])
    c = np.concatenate([one.c, two.c])
    i = np.concatenate([np.zeros(one.x.size), np.ones(two.x.size)])
    mse = GoelOkumoto.fit(x, i=i, c=c, how="MSE")
    for method in ("wald", "bootstrap", "parametric_bootstrap"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(ValueError, match="how='MLE'"):
                mse.release_time_cb(C3, C1, C2, method=method)


def test_a_restored_model_has_the_wald_bound_and_says_why_not_more(fitted):
    restored = surpyval.from_dict(fitted.to_dict())
    assert restored.release_time_cb(C3, C1, C2).shape == (2,)
    for method in ("bootstrap", "bca", "parametric_bootstrap"):
        with pytest.raises(ValueError, match="carries no") as err:
            restored.release_time_cb(C3, C1, C2, method=method)
        assert "method='wald'" in str(err.value)
    # the likelihood ratio needs the likelihood, which it does not keep
    with pytest.raises(ValueError, match="refit it to the data"):
        restored.release_time_cb(C3, C1, C2, method="lr")


def test_lr_bound_is_the_extreme_of_the_release_time_over_the_region(fitted):
    # The cheapest release of a Goel-Okumoto process is log(a b (c2 -
    # c1) / c3) / b; its likelihood-ratio bounds are that time's extremes
    # over the likelihood-ratio region (#1823), found here by the engine
    # from the closed form.
    from surpyval._likelihood_ratio.profile import profile_bounds
    from surpyval.recurrent.parametric import _bounds

    def log_time(theta):
        a, b = theta
        return float(np.log(np.log(a * b * (C2 - C1) / C3) / b))

    region = _bounds.lr_region(fitted)
    cb = fitted.release_time_cb(C3, C1, C2, method="lr")
    best = fitted.release_time(C3, C1, C2)["time"]
    assert cb[0] < best < cb[1]
    np.testing.assert_allclose(
        cb,
        np.exp(profile_bounds(region, log_time, 0.05, "two-sided")),
        rtol=1e-6,
    )
    # one-sided at alpha is an end of two-sided at 2 alpha
    assert fitted.release_time_cb(
        C3, C1, C2, alpha_ci=0.05, bound="upper", method="lr"
    ) == pytest.approx(
        fitted.release_time_cb(C3, C1, C2, alpha_ci=0.1, method="lr")[1],
        rel=1e-9,
    )


def test_bca_resamples_the_systems_and_one_system_refuses_it(fitted):
    truth = GoelOkumoto.from_params([A, B])
    one = truth.time_terminated_simulation_data(60.0, random_state=1)
    two = truth.time_terminated_simulation_data(60.0, random_state=2)
    x = np.concatenate([one.x, two.x])
    c = np.concatenate([one.c, two.c])
    i = np.concatenate([np.zeros(one.x.size), np.ones(two.x.size)])
    model = GoelOkumoto.fit(x, i=i, c=c)
    kw = {"method": "bca", "n_boot": 40, "random_state": 4}
    first = model.release_time_cb(C3, C1, C2, **kw)
    np.testing.assert_array_equal(
        first, model.release_time_cb(C3, C1, C2, **kw)
    )
    assert first[0] <= first[1]
    with pytest.raises(ValueError, match="one system"):
        fitted.release_time_cb(C3, C1, C2, **kw)

"""What data can't say of a life that ages with the time since a service
(``ServiceAgeing``): the refusals and warnings where the servicing says
nothing of the rate, the data proven to have no maximum, against a
likelihood that is shown to grow without limit, and the edge where the
time since a service makes no difference."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.test_service_ageing import (
    FITTERS,
    quick_log_lik,
    vases,
)
from surpyval.univariate._service_data import ServiceData, free_shape_score
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

WEIBULL = sp.WeibullServiceAgeing


def quiet(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def lives(kind, n, seed):
    """Lives with a constant rate of ageing: truly Weibull, and a mixture
    of early and late failures that no Weibull fits."""
    rng = np.random.default_rng(seed)
    if kind == "Weibull":
        return 1000 * rng.weibull(2.5, n)
    early = rng.random(n) < 0.3
    return np.where(early, 300 * rng.weibull(1.5, n), 1300 * rng.weibull(5, n))


def every(gap, x):
    gap = np.broadcast_to(gap, len(x))
    return [np.arange(g, t, g) for g, t in zip(gap, x)]


# -- what the servicing doesn't show --
@pytest.mark.parametrize("name", list(FITTERS))
def test_items_never_serviced_are_refused(name):
    x = lives("Weibull", 40, 1)
    for kw in ({}, {"rate": "power"}, {"rate": "power", "fixed": {"p": 1}}):
        with pytest.raises(ValueError, match="No item was serviced before"):
            FITTERS[name].fit(x, [[]] * 40, **kw)
    # ... though the life alone can be fitted, with the rate known
    model = FITTERS[name].fit(x, [[]] * 40, fixed={"b": 1e-4})
    assert model.rate_share is None and model.maximum == "verified"


def test_never_serviced_any_rate_fits_as_well_with_a_life_to_match():
    """The proof behind the refusal: with F the life at one rate, the life
    F(v) in the effective age of another gives every item the same
    density."""
    x = np.array([3.0, 5.0, 8.0])
    b, other = 0.2, 0.5
    model = WEIBULL.from_params([20, 3, b]).at_interval(np.inf)
    v = np.expm1(other * x) / other  # effective ages at the other rate
    back = np.log1p(other * v) / other
    slope = 1 / (1 + other * v)
    np.testing.assert_allclose(
        model.df(back) * slope * np.exp(other * x), model.df(x)
    )


@pytest.mark.parametrize("kind", ["Weibull", "mixture"])
def test_one_schedule_with_few_services_is_warned_of(kind):
    """The data can't tell the rate from the life's shape, so the fit leans
    on the family: it says how much, what that has cost in a trial, and
    what would tell. The share is still there when the warning is gone."""
    x = lives(kind, 150, 2)
    with pytest.warns(UserWarning, match="on the same schedule") as told:
        model = WEIBULL.fit(x, every(800, x))
    assert len(told) == 1
    message = str(told[0].message)
    share = f"{100 * model.rate_share:.0f}%"
    assert model.rate_share < 0.6 and f"only about {share}" in message
    assert "with no effect of servicing at all" in message
    assert "23% to 58% of the samples" in message
    assert "vary the interval between items" in message
    # (every item at risk is as long past a service: that test has nothing
    # to compare, so it isn't offered)
    assert "rate_score_test" not in message
    assert f"{share} of what is known of the rate (the rest:" in repr(model)
    assert model.rate_lr_test()["rate_share"] == model.rate_share
    assert "if the life is Weibull" in repr(model)


def test_one_schedule_with_many_services_is_fitted():
    """With twenty services in a life the shape of the life can't imitate
    a rate that starts again at each: failures fall late between two."""
    true = WEIBULL.from_params([1000, 2.5, 0.02])
    x = true.random(300, 50, random_state=3)
    model = WEIBULL.fit(x, every(50, x))
    assert model.rate_share > 0.95
    lower, upper = model.param_cb("b", alpha_ci=0.001)
    assert lower < 0.02 < upper and lower > 0


def test_servicing_nearly_alike_is_warned_of():
    x = lives("Weibull", 150, 4)
    rng = np.random.default_rng(4)
    services = [
        np.cumsum(800 * rng.uniform(0.95, 1.05, 20)) for _ in range(150)
    ]
    services = [s[s < t] for s, t in zip(services, x)]
    with pytest.warns(UserWarning, match="serviced much alike") as told:
        model = WEIBULL.fit(x, services)
    assert len(told) == 1
    assert model.rate_share < 0.8
    assert f"{100 * model.rate_share:.0f}%" in str(told[0].message)


def test_the_share_is_of_the_servicing_and_not_the_family():
    """The same items, in five families that fit them more and less well:
    nearly all of what each knows of the rate comes from the servicing."""
    days, changes = vases()
    shares = {q: f.fit(days, changes).rate_share for q, f in FITTERS.items()}
    assert min(shares.values()) > 0.85
    # ... and it doesn't depend on units, order or counting
    model = WEIBULL.fit(days, changes)
    order = np.random.default_rng(0).permutation(days.size)
    for x, w, n in (
        (days * 24, [q * 24 for q in changes], None),
        (days[order], [changes[j] for j in order], None),
        (np.tile(days, 3), changes * 3, None),
        (days, changes, np.full(days.size, 3)),
    ):
        again = WEIBULL.fit(x, w, n=n)
        assert again.rate_share == pytest.approx(model.rate_share, abs=1e-6)


def test_the_share_falls_as_the_servicing_comes_to_one_schedule():
    x = lives("Weibull", 200, 5)
    rng = np.random.default_rng(5)
    noise = rng.uniform(-1, 1, (200, 20))
    shares = []
    for spread in (0.6, 0.3, 0.1, 0.01):
        services = [np.cumsum(800 * (1 + spread * e)) for e in noise]
        services = [s[s < t] for s, t in zip(services, x)]
        shares.append(quiet(WEIBULL.fit, x, services).rate_share)
    assert (np.diff(shares) < 0).all()
    assert shares[0] > 0.8 and shares[-1] < 0.5


# -- a test whatever the shape --
def test_the_score_test_is_a_cox_models():
    """The score and its variance against sums over the risk sets worked
    out one by one, with late entry, censoring and counts."""
    rng = np.random.default_rng(6)
    x = rng.uniform(3, 20, 40)
    services = [np.sort(rng.uniform(0, t, rng.integers(0, 6))) for t in x]
    c = (rng.random(40) < 0.3).astype(int)
    tl = np.where(rng.random(40) < 0.3, 0.3 * x, 0.0)
    n = rng.integers(1, 4, 40)
    d = ServiceData(x, services, c, n, tl)
    score = var = 0.0
    for i in np.flatnonzero(c == 0):
        risk = [j for j in range(40) if x[j] >= x[i] and tl[j] < x[i]]
        z = (
            np.array(
                [
                    x[i] - max([0.0, *services[j][services[j] < x[i]]])
                    for j in risk
                ]
            )
            / d.ref
        )
        mean = np.average(z, weights=n[risk])
        score += n[i] * (z[risk.index(i)] - mean)
        var += n[i] * np.average((z - mean) ** 2, weights=n[risk])
    np.testing.assert_allclose(free_shape_score(d, 1.0), (score, var))
    test = quiet(WEIBULL.fit, x, services, c, n, tl).rate_score_test()
    assert test["statistic"] == pytest.approx(score**2 / var)
    assert np.sign(test["z"]) == np.sign(score)


def test_the_score_test_holds_its_level_where_the_family_is_wrong():
    """400 samples of a life no Weibull fits, half of the items serviced
    every 300 and half never, and no effect of it. The score test finds
    one in about 5% (3% to 8% here: 5% give or take 2.8 standard errors);
    the seeds were set before any was run."""
    found = 0
    for k in range(400):
        x = lives("mixture", 150, [7, k])
        gap = np.where(np.arange(150) % 2, 300, 1e9)
        score, var = free_shape_score(ServiceData(x, every(gap, x)), 1.0)
        found += score**2 / var > 3.841459
    assert 12 <= found <= 32


def test_the_score_test_says_what_it_needs():
    x = lives("Weibull", 60, 8)
    model = quiet(WEIBULL.fit, x, every(50, x))
    with pytest.raises(ValueError, match="nothing to compare"):
        model.rate_score_test()
    days, changes = vases()
    model = WEIBULL.fit(np.column_stack([days - 0.3, days + 0.3]), changes)
    with pytest.raises(ValueError, match="needs exact failure ages, and 40"):
        model.rate_score_test()
    with pytest.raises(ValueError, match="needs the data"):
        sp.from_dict(model.to_dict()).rate_score_test()


# -- no maximum --
def rows_of(x, services, c):
    return [
        (t, [s for s in w if s < t], k, 1, 0.0)
        for t, w, k in zip(x, services, c)
    ]


TWO_PARAMETERS = ["Weibull", "LogNormal", "LogLogistic", "Gamma"]


@pytest.mark.parametrize("name", TWO_PARAMETERS)
def test_failures_that_can_be_of_one_effective_age_are_refused(name):
    """Two failures, and an item still running: at some rate the two are
    of one effective age and the third short of it. A life concentrated
    there makes them ever more likely, as the test shows."""
    x, services, c = (
        [8.0, 10.0, 7.0],
        [[4.0], [2, 4, 6, 8.0], [3.5]],
        [0, 0, 1],
    )
    for kw in ({}, {"rate": "power", "fixed": {"p": 1}}, {"rate": "power"}):
        with pytest.raises(NoFiniteMaximumError, match="one effective age"):
            FITTERS[name].fit(x, services, c, **kw)
    # (two gaps of 4, and five of 2: equal at this b)
    from scipy.optimize import brentq

    b = brentq(lambda b: 2 * np.expm1(4 * b) - 5 * np.expm1(2 * b), 0.01, 1)
    at = 2 * np.expm1(4 * b) / b
    tight = {
        "Weibull": lambda s: [at, s],
        "LogNormal": lambda s: [np.log(at), 1 / s],
        "LogLogistic": lambda s: [at, s],
        "Gamma": lambda s: [s * s, s * s / at],
    }[name]
    values = [
        quick_log_lik(
            name, tight(10.0**k), "exponential", [b], rows_of(x, services, c)
        )
        for k in range(1, 6)
    ]
    # each tenfold tightening adds log(10) for each of the two failures
    np.testing.assert_allclose(np.diff(values)[1:], 2 * np.log(10), atol=0.05)
    # The Exponential can't concentrate.
    model = quiet(sp.ExponentialServiceAgeing.fit, x, services, c)
    assert model.maximum == "verified"


def test_one_failure_is_refused_where_the_others_allow_it():
    with pytest.raises(NoFiniteMaximumError, match="the only failure"):
        WEIBULL.fit([9.0, 5.0, 7.0], [[4.0], [2.0], []], [0, 1, 1])
    # At any rate the second has aged more than the first, and it is still
    # running: no life can put the failure where it was.
    model = quiet(WEIBULL.fit, [6.0, 9.0, 4.0], [[3.0], [3.0], []], [0, 1, 1])
    assert np.isfinite(model.log_likelihood)


def test_failures_all_at_the_longest_gap_are_refused():
    """Failures found only at a service: each as long after the last one as
    any item ever was. The likelihood grows as log b."""
    x = np.array([20.0, 40, 30, 50, 25])
    services = [np.arange(10, t, 10.0) for t in x]
    c = [0, 0, 0, 0, 1]
    for name in FITTERS:
        with pytest.raises(NoFiniteMaximumError, match="as an interval"):
            FITTERS[name].fit(x, services, c)
    rows = rows_of(x, services, c)

    def best(b):
        from scipy.optimize import minimize

        scale = np.exp(10 * b) / b
        return -minimize(
            lambda u: -quick_log_lik(
                "Weibull",
                [scale * np.exp(u[0]), np.exp(u[1])],
                "exponential",
                [b],
                rows,
            ),
            [1.0, 1.0],
            method="Nelder-Mead",
        ).fun

    gains = np.diff([best(b) for b in (2.0, 4.0, 8.0, 16.0)])
    np.testing.assert_allclose(gains, 4 * np.log(2), rtol=0.05)
    # Given as what they are, the failures say no more of the rate than that
    # it is all a rise: theta runs to 0, which is told. Items seen at other
    # times since a service give it a value.
    window = np.column_stack([np.where(np.array(c) == 0, x - 10, x), x])
    held = {"rate": "power", "fixed": {"p": 1}}
    with pytest.raises(NoFiniteMaximumError, match="as theta.* goes to 0"):
        WEIBULL.fit(window, services, [2, 2, 2, 2, 1], **held)

    def age(t, q, kappa):
        gaps = np.diff(np.concatenate([[0.0], q[q < t], [t]]))
        return np.sum(gaps + kappa * gaps**2 / 2)

    def highest(kappa):
        from scipy.optimize import minimize

        low, high = (
            np.array([age(t, q, kappa) for t, q in zip(side, services)])
            for side in window.T
        )

        def fall(u):
            shape = np.exp(u[1])
            H = [np.exp(u[0]) * (v / high.max()) ** shape for v in (low, high)]
            rows = np.log(np.exp(-H[0][:4]) - np.exp(-H[1][:4]))
            return H[1][4] - rows.sum()

        with np.errstate(all="ignore"):
            return -minimize(fall, [0.0, 0.7], method="Nelder-Mead").fun

    rising = [highest(kappa) for kappa in (0.01, 0.1, 1.0, 10.0, 1e3)]
    assert np.all(np.diff(rising) > 0)


def test_a_power_rate_with_p_free_is_a_local_maximum_where_it_is_unbounded():
    """The longest time since a service is a failure's: with (s / theta)^p
    = sqrt(p) there, the likelihood grows as log sqrt(p) for ever. The fit
    is the peak inside, and says so."""
    days, changes = vases(n_each=25, params=(20, 4, 0.25), seed=11)
    # ... and one whose water was never changed
    days, changes = np.append(days, 9.5), [*changes, []]
    d = ServiceData(days, changes)
    assert d.since.max() == d.longest
    model = WEIBULL.fit(days, changes, rate="power")
    assert model.maximum == "local maximum"
    assert "no upper limit" in repr(model)
    rows = rows_of(days, changes, np.zeros(days.size))
    values = []
    for k in (3, 6, 9, 12):
        p = 10.0**k
        theta = d.longest / np.exp(0.5 * np.log(p) / p)
        values.append(
            quick_log_lik("Weibull", [14.0, 3.0], "power", [theta, p], rows)
        )
    np.testing.assert_allclose(np.diff(values), 1.5 * np.log(10), rtol=0.02)
    # Holding p, or the other shape, there is none of that.
    held = WEIBULL.fit(days, changes, rate="power", fixed={"p": 2})
    assert held.maximum == "verified"


def test_a_rate_that_runs_off_is_said():
    # A rate that rises as the square, fitted by a straight line: the line
    # does best from as low as it can go, a rate of next to none just after
    # a service, and theta runs to 0.
    true = WEIBULL.from_params([5e4, 4, 0.02, 2], rate="power")
    gap = np.repeat([1.0, 2, 3, 5], 15)
    x = true.random(60, gap, random_state=12)
    with pytest.raises(NoFiniteMaximumError, match="as theta.* goes to 0"):
        WEIBULL.fit(x, every(gap, x), rate="power", fixed={"p": 1})
    # A caller that fits them all the same is told
    with pytest.warns(UserWarning, match="No finite maximum: theta"):
        with fit_anyway():
            model = WEIBULL.fit(x, every(gap, x), rate="power", fixed={"p": 1})
    assert model.maximum == "no finite maximum"
    with pytest.raises(ValueError, match="finite maximum of the likelihood"):
        model.param_cb("beta", method="lr")


# -- no effect --
def no_effect():
    """Items that age a little slower the longer since a service: a power
    rate, which can only rise, is best not rising."""
    true = WEIBULL.from_params([20, 3, -0.06])
    gap = np.repeat([2.0, 4, 8, 16], 15)
    x = true.random(60, gap, random_state=1)
    return x, every(gap, x)


def test_a_power_rate_with_no_effect_is_the_edge():
    x, services = no_effect()
    held = WEIBULL.fit(x, services, rate="power", fixed={"p": 1})
    own = sp.Weibull.fit(x)
    assert held.maximum == "verified"
    for model in (held, WEIBULL.fit(x, services, rate="power")):
        np.testing.assert_allclose(model.dist_params, own.params)
        assert model.rate_params[0] == np.inf
        assert model.maximum in ("verified", "not proven")
        assert model.ageing_rate(5) == 1.0
        assert model.log_likelihood == pytest.approx(own.log_likelihood)
        for how, message in (
            ("wald", "constant, the edge"),
            ("bootstrap", "constant, the edge"),
        ):
            with pytest.raises(ValueError, match=message):
                model.cb_at_interval(5, 4, method=how, n_boot=20)
        lower, upper = model.cb_at_interval(10, 4, method="lr")
        assert lower < model.sf_at_interval(10, 4) < upper
        back = sp.from_json(model.to_json())
        np.testing.assert_array_equal(back.params, model.params)
        assert repr(back) == repr(model)
    assert held.rate_params[1] == 1.0 and np.isnan(model.rate_params[1])
    assert held.rate_lr_test()["p_value"] == 1.0
    # theta could be as low as the lower bound, and as high as it likes
    lower, upper = held.param_cb("theta", method="lr")
    assert 0 < lower and upper == np.inf
    with pytest.raises(ValueError, match="p has no meaning"):
        model.param_cb("theta", method="lr")
    with pytest.raises(ValueError, match="no known reference"):
        model.rate_lr_test()
    # The exponential rate can fall, and does.
    slower = WEIBULL.fit(x, services)
    assert slower.params[-1] < 0 and slower.rate_lr_test()["p_value"] < 1


def test_the_lr_test_against_the_life_alone():
    days, changes = vases()
    own = sp.Weibull.fit(days)
    model = WEIBULL.fit(days, changes)
    test = model.rate_lr_test()
    gain = 2 * (model.log_likelihood - own.log_likelihood)
    from scipy.stats import chi2

    assert test["statistic"] == pytest.approx(gain, abs=1e-6)
    assert test["p_value"] == pytest.approx(chi2.sf(gain, 1), rel=1e-6)
    held = WEIBULL.fit(days, changes, rate="power", fixed={"p": 1})
    stat = held.rate_lr_test()["statistic"]
    assert held.rate_lr_test()["p_value"] == pytest.approx(
        chi2.sf(stat, 1) / 2
    )
    for bad, message in ((dict(fixed={"b": 0.1}), "b was held"),):
        with pytest.raises(ValueError, match=message):
            WEIBULL.fit(days, changes, **bad).rate_lr_test()

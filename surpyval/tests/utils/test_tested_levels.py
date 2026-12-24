"""A likelihood-ratio bound past 99% says that SurPyval's are tested up to
99% (#2067): once a call, at the caller's line, on the methods that the
conformance suite does not pair with a model
(``test_cb_method_lr_past_the_tested_levels_says_so`` has the others)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
import surpyval.multivariate as mv
from surpyval.recurrent import (
    ChangePoint,
    CrowAMSAADiscrete,
    GeneralizedRenewal,
    GoelOkumoto,
    change_point_cb,
    intervention_test,
)

X = [26.0, 48.0, 130.0, 93.0, 28.0, 73.0, 79.0, 38.0, 117.0, 31.0, 68.0]


def _said(call):
    """The warnings of the tested levels that ``call`` gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    ours = [w for w in caught if "are tested up to" in str(w.message)]
    assert all(w.filename == __file__ for w in ours)
    return [str(w.message) for w in ours]


@pytest.fixture(scope="module")
def weibull():
    return sp.Weibull.fit(X)


def _growth():
    return CrowAMSAADiscrete.fit([5, 3, 4, 4], [14, 19, 15, 20])


def _demands():
    temp = np.array([20, 25, 30, 35, 40, 45, 20, 25, 30, 35, 40, 45.0])
    y = [1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5]
    m = [120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115]
    return sp.BinomialRegression.fit(y, m, temp)


def _arrhenius():
    rng = np.random.default_rng(3)
    kelvin = np.repeat([358.15, 378.15, 398.15], 8)
    x = 1e-6 * np.exp(0.7 / 8.617333262e-5 / kelvin) * rng.weibull(2.0, 24)
    fitter = sp.AcceleratedLife(sp.Weibull, sp.life_models.Arrhenius)
    return fitter.fit(x, Z=kelvin)


def _ph():
    return sp.WeibullPH.fit(X, Z=[0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0])


def _cure():
    rng = np.random.default_rng(5)
    lot = rng.binomial(1, 0.5, 200)
    fails = rng.random(200) < np.where(lot == 1, 0.5, 0.2)
    life = 100 * rng.weibull(2.0, 200)
    x = np.where(fails & (life < 400), life, 400.0)
    c = np.where(fails & (life < 400), 0, 1)
    return sp.WeibullMixtureCure.fit(x, lot, c=c)


def _three_series():
    rng = np.random.default_rng(3)
    z = rng.multivariate_normal(np.zeros(3), np.eye(3) * 0.4 + 0.6, 30) + 5
    margins = [sp.Normal.fit(z[:, j]) for j in range(3)]
    return mv.Gaussian.fit(z, margins=margins)


def _two_series():
    rng = np.random.default_rng(1)
    z = rng.multivariate_normal([5, 5], [[1, 0.6], [0.6, 1]], 40)
    margins = [sp.Normal.fit(z[:, j]) for j in range(2)]
    return mv.Gaussian.fit(z, margins=margins)


_PATH = np.array([[0.0], [1.0]])
CALLS = {
    "growth param_cb": (_growth, lambda m, **k: m.param_cb(**k)),
    "growth reliability_cb": (
        _growth,
        lambda m, **k: m.reliability_cb(2, **k),
    ),
    "growth next_reliability_cb": (
        _growth,
        lambda m, **k: m.next_reliability_cb(10, **k),
    ),
    "demands cb": (_demands, lambda m, **k: m.cb([30.0], **k)),
    "demands param_cb": (_demands, lambda m, **k: m.param_cb(1, **k)),
    "activation_energy": (_arrhenius, lambda m, **k: m.activation_energy(**k)),
    "cb_tvc": (_ph, lambda m, **k: m.cb_tvc(60.0, _PATH, xl=[0, 30], **k)),
    "cure param_cb": (_cure, lambda m, **k: m.param_cb("alpha", **k)),
    "three series cb": (
        _three_series,
        lambda m, **k: m.cb([[5.0, 5.0, 5.0]], **k),
    ),
    "kendall_tau_cb": (_two_series, lambda m, **k: m.kendall_tau_cb(**k)),
    "spearman_rho_cb": (_two_series, lambda m, **k: m.spearman_rho_cb(**k)),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_every_other_method_says_so_once(name):
    fit, bound = CALLS[name]
    model = fit()
    (said,) = _said(lambda: bound(model, alpha_ci=0.005, method="lr"))
    assert "tested up to 99%, and this one is at 99.5%" in said
    assert _said(lambda: bound(model, alpha_ci=0.01, method="lr")) == []
    assert _said(lambda: bound(model, alpha_ci=0.005, method="wald")) == []


def test_a_plot_says_so_once(weibull):
    import matplotlib

    matplotlib.use("Agg")
    # (plot reads get_plot_data, which reads cb)
    past = {"alpha_ci": 0.001, "method": "lr"}
    (said,) = _said(lambda: weibull.plot(**past))
    assert "this one is at 99.9%" in said
    assert len(_said(lambda: weibull.get_plot_data(**past))) == 1
    assert _said(lambda: weibull.plot(plot_bounds=False, **past)) == []
    assert _said(lambda: weibull.plot(alpha_ci=0.001)) == []


def test_the_message_gives_the_check_of_that_bound(weibull):
    (said,) = _said(
        lambda: weibull.param_cb(
            "beta", alpha_ci=0.001, bound="lower", method="lr"
        )
    )
    assert said == (
        "SurPyval's likelihood-ratio bounds are tested up to 99%, and this "
        "one is at 99.9% (alpha_ci=0.001): it can be wrong with no other "
        "warning. Check it with bound_check('beta', alpha_ci=0.001, "
        "bound='lower'), which fits the model again with 'beta' held at the "
        "bound, or compare it with method='bootstrap'."
    )
    call = "bound_check(0.1, on='quantile', alpha_ci=0.001)"
    (said,) = _said(
        lambda: weibull.quantile_cb(0.1, alpha_ci=0.001, method="LR")
    )
    assert call in said


def test_the_check_itself_does_not(weibull):
    # it is what the warning sends the user to
    assert _said(lambda: weibull.bound_check("beta", alpha_ci=0.001)) == []
    assert _said(lambda: weibull.bound_check(on="mean", alpha_ci=0.001)) == []


@pytest.mark.parametrize("alpha", [0.01, 1 - 0.99, (1 - 0.98) / 2, 0.02])
def test_99_percent_is_tested(weibull, alpha):
    for bound in ("two-sided", "lower", "upper"):
        assert (
            _said(
                lambda: weibull.cb(
                    50, alpha_ci=alpha, bound=bound, method="lr"
                )
            )
            == []
        )


def test_a_level_searched_at_inside_a_99_percent_bound_does_not():
    # a side of a cure model's quantile that the fit does not reach is
    # searched for at half the level
    model = _cure()
    assert (
        _said(lambda: model.quantile_cb(0.5, [1], alpha_ci=0.01, method="lr"))
        == []
    )


@pytest.mark.parametrize("alpha", [0, -0.1, 1.5, np.nan, "0.001", None])
def test_a_level_that_is_refused_is_refused_alone(weibull, alpha):
    def call():
        with pytest.raises(ValueError, match="alpha_ci"):
            weibull.cb(50, alpha_ci=alpha, method="lr")

    assert _said(call) == []


@pytest.mark.parametrize(
    "ask, words",
    [
        (lambda m, **k: m.param_cb("beta", bound="both", **k), "'bound'"),
        (lambda m, **k: m.param_cb("nope", **k), "Unknown parameter 'nope'"),
        (lambda m, **k: m.cb(50, on="nope", **k), "'on'"),
        (lambda m, **k: m.cs_cb(-1, 50, **k), "a window x"),
    ],
    ids=["bound", "parameter", "on", "window"],
)
def test_a_wrong_argument_is_refused_alone(weibull, ask, words):
    # (every model's: test_cb_method_lr_refuses_before_it_says_so)
    def call():
        with pytest.raises(ValueError, match=words):
            ask(weibull, alpha_ci=0.001, method="lr")

    assert _said(call) == []


def _renewal_at_its_edge():
    x = [1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2]
    i = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3]
    c = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    return GeneralizedRenewal.fit(x, i, c)


def _starts_that_do_not_matter():
    rng = np.random.default_rng(3)
    hours = 2000 * rng.weibull(2.0, 40)
    starts = np.linspace(0.0, 0.5, 40) * hours * np.linspace(0.5, 2.0, 40)
    return sp.WeibullEquivalence.fit(hours, starts)


def _change_point():
    truth = ChangePoint(GoelOkumoto, tau=30.0).from_params([80, 0.01, 4.0])
    data = truth.time_terminated_simulation_data(100.0, random_state=1)
    return ChangePoint(GoelOkumoto).fit(data.x, c=data.c)


def _mixed_effects():
    rng = np.random.default_rng(2)
    site = np.repeat(np.arange(8), 6)
    z = rng.normal(size=48)
    rate = np.exp(0.5 * z + rng.normal(0, 0.6, 8)[site])
    return sp.CoxMixedEffects.fit(
        rng.exponential(1 / rate), z.reshape(-1, 1), groups=site
    )


def _firth(_, alpha):
    x = np.arange(1, 11)
    c = [0, 0, 1, 0, 1, 1, 0, 1, 1, 1]
    z = [1, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    return sp.CoxPH.fit(x, z, c=c, firth=True, alpha_ci=alpha)


def _pooled(_, alpha):
    events, hours = [4, 1, 9, 0, 3, 7], [100, 90, 120, 60, 80, 110]
    return sp.pooled_rate(
        events, hours, method="MLE", alpha_ci=alpha, n_boot=5, random_state=1
    )


def _intervention(_, alpha):
    x = [5, 11, 18, 26, 41, 4, 9, 13, 17, 22, 30, 52, 7, 33]
    i = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3]
    return intervention_test(
        x, i, 60, intervention=25, model="power-law", alpha_ci=alpha
    )


@pytest.mark.parametrize(
    "fit, read",
    [
        (_renewal_at_its_edge, lambda m, a: m.summary(alpha_ci=a)),
        (_starts_that_do_not_matter, lambda m, a: m.reading(alpha_ci=a)),
        (_change_point, change_point_cb),
        (_mixed_effects, lambda m, a: m.variance_cb(a)),
        (None, _firth),
        (None, _pooled),
        (None, _intervention),
    ],
    ids=[
        "renewal summary",
        "equivalence reading",
        "change point",
        "variance_cb",
        "Firth's penalty",
        "pooled rate",
        "intervention test",
    ],
)
def test_an_interval_with_no_other_method_says_so(fit, read):
    # (the first two are of an estimate on the edge of its range, which has
    # no Wald interval; the others are always by the likelihood ratio)
    model = fit() if fit else None
    (said,) = _said(lambda: read(model, 0.001))
    assert said.endswith("Ask for alpha_ci=0.01, the furthest level tested.")
    assert _said(lambda: read(model, 0.01)) == []

"""The bounds of the software reliability models on the time to the next
failure, against answers worked out here (#1602)."""

import pickle

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from surpyval.recurrent import JelinskiMoranda, LittlewoodVerrall
from surpyval.tests._ratio_reference import furthest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


# -- Littlewood-Verrall ---------------------------------------------------


@pytest.fixture(scope="module", params=["linear", "quadratic"])
def campaign(request):
    form = request.param
    beta1 = {"linear": 2.0, "quadratic": 0.05}[form]
    truth = LittlewoodVerrall.from_params([3.0, 10.0, beta1], psi=form)
    gaps = truth.random(40, random_state=4)
    return gaps, form, LittlewoodVerrall.fit(gaps, gaps=True, psi=form)


def _pareto_neg_ll(gaps, form):
    """The likelihood of the gaps over ``(s, first, last)``: gap ``i`` is
    Pareto with shape ``1 / s`` and scale ``mean_i / s``, the means linear
    in ``i`` (or its square) from ``first`` to that of the next gap."""
    index = np.arange(1.0, gaps.size + 2) ** (1 + (form == "quadratic"))
    share = (index - 1) / (index[-1] - 1)

    def value(theta):
        s, first, last = theta
        mean = (first + (last - first) * share)[:-1]
        return np.sum(np.log(mean) + (1 / s + 1) * np.log1p(s * gaps / mean))

    return value


def _next(model):
    psi = model.psi(model.n + 1)
    return np.array([1, model.psi(1), psi]) / model.alpha


PREDICTIONS = {
    "sf": (
        lambda m, **k: m.next_failure_sf_cb(30.0, **k),
        lambda v: np.exp(-np.log1p(v[0] * 30 / v[2]) / v[0]),
    ),
    "quantile": (
        lambda m, **k: m.next_failure_qf_cb(0.5, **k),
        lambda v: v[2] * np.expm1(v[0] * np.log(2)) / v[0],
    ),
    "rate": (lambda m, **k: m.current_rate_cb(**k), lambda v: 1 / v[2]),
}


@pytest.mark.parametrize("name", PREDICTIONS)
def test_lr_bound_of_a_prediction_is_the_region_s_extreme(campaign, name):
    gaps, form, model = campaign
    bound, function = PREDICTIONS[name]
    neg_ll, at = _pareto_neg_ll(gaps, form), _next(model)
    assert neg_ll(at) == pytest.approx(model.neg_ll(), abs=1e-8)
    for alpha in (0.2, 0.05):
        got = bound(model, alpha_ci=alpha, method="lr")
        crit = chi2.ppf(1 - alpha, 1)
        for end, side in zip(got, (-1, 1)):
            want = furthest(
                neg_ll, at, [(0, None)] * 3, function, crit, side, starts=3
            )
            assert end == pytest.approx(want, rel=2e-4)


@pytest.mark.parametrize("name", PREDICTIONS)
def test_wald_bound_of_a_prediction_is_the_delta_method(campaign, name):
    _, form, model = campaign
    bound, function = PREDICTIONS[name]
    top = (model.n + 1) ** (1 + (form == "quadratic"))

    def on_scale(params):
        alpha, beta0, beta1 = params
        v = function(np.array([1, beta0 + beta1, beta0 + beta1 * top]) / alpha)
        return np.log(-np.log(v)) if name == "sf" else np.log(v)

    at = np.asarray(model.params)
    slope = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-6 * abs(at[j])
        rise = on_scale(at + step) - on_scale(at - step)
        slope.append(rise / (2 * step[j]))
    se = np.sqrt(np.array(slope) @ model.covariance() @ np.array(slope))
    want = np.exp(on_scale(at) + norm.ppf([0.025, 0.975]) * se)
    want = np.sort(np.exp(-want)) if name == "sf" else want
    assert bound(model, method="wald") == pytest.approx(want, rel=1e-5)


def test_the_mean_is_unbounded_where_its_tail_may_be_too_heavy(campaign):
    gaps, form, model = campaign
    neg_ll, at = _pareto_neg_ll(gaps, form), _next(model)
    seen = set()
    for alpha in (0.5, 0.2, 0.05, 0.001):
        with pytest.warns() if alpha < 0.01 else _nothing():
            lower, upper = model.mtbf_cb(alpha)
        crit = chi2.ppf(1 - alpha, 1)
        ends = [
            furthest(
                neg_ll,
                at,
                [(0, None)] * 3,
                lambda v: (1 - v[0]) / v[2],
                crit,
                side,
                starts=3,
            )
            for side in (1, -1)
        ]
        assert lower == pytest.approx(1 / ends[0], rel=2e-4)
        if ends[1] > 0:
            assert upper == pytest.approx(1 / ends[1], rel=1e-3)
        else:
            assert upper == np.inf
        seen.add(np.isfinite(upper))
        assert model.mtbf_cb(alpha / 2, "lower") == pytest.approx(lower)
    assert seen == {True, False}


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def test_a_prediction_is_bounded_at_the_limit_of_no_scatter():
    # Gaps barely more scattered than exponential ones: alpha's upper bound
    # is infinite, and the rate's bounds take in the limit's own
    truth = LittlewoodVerrall.from_params([30.0, 200.0, 20.0])
    for seed in range(20):
        gaps = truth.random(40, random_state=seed)
        try:
            model = LittlewoodVerrall.fit(gaps, gaps=True)
        except ValueError:
            continue
        if model.alpha > 20:
            break
    assert model.param_cb("alpha")[1] == np.inf
    lower, upper = model.current_rate_cb(0.05)
    share = np.arange(gaps.size) / gaps.size

    def limit(theta):
        mean = theta[0] + (theta[1] - theta[0]) * share
        return np.sum(np.log(mean) + gaps / mean)

    first = np.log([np.mean(gaps[:9]), np.mean(gaps[-9:])])
    at = np.exp(minimize(lambda u: limit(np.exp(u)), first).x)
    room = chi2.ppf(0.95, 1) - 2 * (limit(at) - model.neg_ll())
    assert room > 0
    ends = [
        furthest(limit, at, [(0, None)] * 2, lambda v: 1 / v[1], room, side)
        for side in (-1, 1)
    ]
    assert lower <= ends[0] * (1 + 1e-6) and upper >= ends[1] * (1 - 1e-6)


def test_parametric_bootstrap_of_a_prediction(campaign):
    _, _, model = campaign
    kwargs = {
        "method": "parametric_bootstrap",
        "n_boot": 39,
        "random_state": 2,
    }
    from surpyval._bootstrap import bootstrap_draws

    rates, limits = [], 0
    for fit in bootstrap_draws(model._simulation(), None, 39, 2).fits:
        if np.all(np.isfinite(fit.params)):
            rates.append(fit.current_rate())
        else:
            # (no more scattered than exponential gaps: the limit's rate)
            limits += 1
            rates.append(1 / fit.now[2])
    assert limits > 0
    # (n + 1) p = 4 and 36 of the 39 sorted refits
    want = np.sort(rates)[[3, 35]]
    got = model.current_rate_cb(0.2, **kwargs)
    assert got == pytest.approx(want, rel=1e-6)
    with pytest.raises(ValueError, match="parametric_bootstrap"):
        model.current_rate_cb(method="bootstrap")


def test_predictions_without_the_campaign_have_the_wald_bound(campaign):
    _, _, model = campaign
    restored = type(model).from_dict(model.to_dict())
    pickled = pickle.loads(pickle.dumps(model))
    assert pickled.mtbf_cb() == pytest.approx(model.mtbf_cb())
    if restored._has_covariance():
        assert restored.current_rate_cb(method="wald") == pytest.approx(
            model.current_rate_cb(method="wald")
        )
    with pytest.raises(ValueError):
        LittlewoodVerrall.from_params([0.9, 10, 2.0], n=5).mtbf_cb()
    with pytest.raises(ValueError, match="cannot be negative"):
        model.next_failure_sf_cb(-1.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        model.next_failure_qf_cb(10)


# -- Jelinski-Moranda -----------------------------------------------------


def test_jelinski_moranda_next_failure_is_its_rate_s_bounds():
    x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    model = JelinskiMoranda.fit(x)
    ahead = np.array([[0.0, 5.0], [20.0, 60.0]])
    for method in ("lr", "wald", "parametric_bootstrap"):
        more = (
            {"n_boot": 50, "random_state": 1}
            if method == "parametric_bootstrap"
            else {}
        )
        kwargs = {"alpha_ci": 0.1, "method": method, **more}
        lo, hi = model.current_rate_cb(**kwargs)
        got = model.next_failure_sf_cb(ahead, **kwargs)
        assert got.shape == (2, 2, 2)
        np.testing.assert_allclose(got[..., 0], np.exp(-hi * ahead))
        np.testing.assert_allclose(got[..., 1], np.exp(-lo * ahead))
        kwargs["alpha_ci"] = 0.05
        one = model.next_failure_sf_cb(5.0, bound="upper", **kwargs)
        assert float(one) == pytest.approx(np.exp(-lo * 5))
    with pytest.raises(ValueError, match="cannot be negative"):
        model.next_failure_sf_cb(-1.0)

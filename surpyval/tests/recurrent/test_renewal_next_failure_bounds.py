"""The bounds of the renewal processes on each unit's next failure, against
answers worked out here (#1602)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm

from surpyval import recurrent
from surpyval.recurrent import (
    ARA,
    ARI,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
)
from surpyval.tests._ratio_reference import furthest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _histories(seed):
    """Four items of a repairable system, each repair leaving it older."""
    rng = np.random.default_rng([1602, seed])
    x, i, c = [], [], []
    for item in range(4):
        now = age = 0.0
        while True:
            gap = 10 * np.sqrt((age / 10) ** 2 + rng.exponential()) - age
            if now + gap > 40:
                break
            now, age = now + gap, 0.4 * (age + gap)
            x, i, c = x + [now], i + [item], c + [0]
        x, i, c = x + [40.0], i + [item], c + [1]
    return np.array(x), np.array(i), np.array(c)


FAMILIES = {
    "G1": (GeneralizedOneRenewal, {}),
    "GRP": (GeneralizedRenewal, {}),
    "GRP II": (GeneralizedRenewal, {"kijima": "ii"}),
    "ARA": (ARA, {"m": 1}),
    "ARI": (ARI, {"m": 1}),
}


def _ahead(params, family, x, i, c, item, more):
    """The cumulative intensity over the next ``more`` of ``item``, from
    its history, by each family's definition with a Weibull lifetime (or
    power-law intensity)."""
    rho, alpha, beta = params
    times = x[(i == item) & (c == 0)]
    gaps, now = np.diff(times, prepend=0.0), x[(i == item) & (c == 1)][0]
    since = now - (times[-1] if times.size else 0.0)

    def H(t):
        return (t / alpha) ** beta

    if family == "G1":
        scale = (1 + rho) ** times.size
        return H((since + more) / scale) - H(since / scale)
    if family == "ARI":
        rate = beta / alpha * (times[-1] / alpha) ** (beta - 1)
        return H(now + more) - H(now) - rho * rate * more
    age = 0.0
    for gap in gaps:
        if family == "GRP":
            age = age + rho * gap
        elif family == "GRP II":
            age = rho * (age + gap)
        else:  # ARA with a memory of 1
            age = age + (1 - rho) * gap
    return H(age + since + more) - H(age + since)


@pytest.fixture(scope="module", params=FAMILIES)
def repaired(request):
    fitter, kwargs = FAMILIES[request.param]
    data = _histories(10)
    x, i, c = data
    return request.param, data, fitter.fit(x, i, c=c, **kwargs)


def test_renewal_lr_bound_is_the_region_s_extreme(repaired):
    family, data, model = repaired
    crit = chi2.ppf(0.9, 1)
    got = model.next_failure_sf_cb(4.0, alpha_ci=0.1, method="lr")
    assert got.shape == (4, 2)
    for item in (0, 3):

        def ahead(params, item=item):
            return _ahead(params, family, *data, item, 4.0)

        assert np.exp(-ahead(model.params)) == pytest.approx(
            model.next_failure_sf(4.0)[item]
        )
        for end, side in zip(got[item], (1, -1)):
            want = furthest(
                model._neg_ll,
                model.params,
                model._parameter_bounds(),
                ahead,
                crit,
                side,
            )
            assert end == pytest.approx(np.exp(-want), rel=5e-4)


def test_a_restoration_on_its_edge_has_the_ratio_and_no_wald_bound():
    x, i, c = _histories(2)
    model = GeneralizedRenewal.fit(x, i, c=c)
    assert model.restoration < 1e-6
    with pytest.warns(UserWarning, match="unit 0 at 4.*method='lr'"):
        assert np.isnan(model.next_failure_sf_cb(4.0)).all()
    got = model.next_failure_sf_cb(4.0, method="lr")
    sf = model.next_failure_sf(4.0)
    assert np.all((got[:, 0] < sf) & (sf < got[:, 1]))


def test_renewal_wald_bound_is_the_delta_method(repaired):
    family, data, model = repaired
    got = model.next_failure_sf_cb([4.0, 9.0], alpha_ci=0.1)
    assert got.shape == (4, 2, 2)
    at = np.asarray(model.params)
    slope = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-6 * max(abs(at[j]), 0.1)
        up, down = (
            np.log(_ahead(at + way * step, family, *data, 1, 9.0))
            for way in (1, -1)
        )
        slope.append((up - down) / (2 * step[j]))
    se = np.sqrt(np.array(slope) @ model.covariance() @ np.array(slope))
    log_H = np.log(_ahead(at, family, *data, 1, 9.0))
    want = np.exp(-np.exp(log_H + norm.ppf([0.95, 0.05]) * se))
    assert got[1, 1] == pytest.approx(want, rel=1e-4)
    lower = model.next_failure_sf_cb(9.0, alpha_ci=0.05, bound="lower")
    assert lower.shape == (4,)
    assert lower[1] == pytest.approx(want[0], rel=1e-4)


def test_renewal_resampled_bounds(repaired):
    _, _, model = repaired
    x = 4.0
    for method in ("bootstrap", "bca", "parametric_bootstrap"):
        kwargs = {"method": method, "n_boot": 20, "random_state": 1}
        got = model.next_failure_sf_cb(x, alpha_ci=0.2, **kwargs)
        assert got.shape == (4, 2)
        assert np.all((0 <= got[:, 0]) & (got[:, 0] <= got[:, 1]))
        assert np.all(got[:, 1] <= 1)


def test_renewal_bounds_of_units_of_an_age(repaired):
    _, _, model = repaired
    new = model.next_failure_sf_cb([4.0, 9.0], age=[0.0, 6.0])
    # (a unit with no failure is one of its lifetime alone, whatever the
    # repairs do, so an edge estimate of them does not matter)
    assert np.isfinite(new).all() and new.shape == (2, 2, 2)
    sf = model.next_failure_sf([4.0, 9.0], age=[0.0, 6.0])
    assert np.all((new[..., 0] < sf) & (sf < new[..., 1]))
    assert model.next_failure_sf_cb(0.0, age=[3.0]).tolist() == [[1, 1]]


def test_a_renewal_model_of_one_item_has_no_case_bootstrap():
    x, i, c = _histories(10)
    one = i == 0
    model = GeneralizedOneRenewal.fit(x[one], c=c[one])
    with pytest.raises(ValueError, match="next_failure_sf_cb"):
        model.next_failure_sf_cb(4.0, method="bootstrap")
    from_params = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
    with pytest.raises(ValueError):
        from_params.next_failure_sf_cb(4.0, age=[0.0])


def test_the_quantile_s_ratio_bounds_are_the_survival_s_turned_round(repaired):
    # A time is above the bound of the p quantile for just the parameters
    # that put the chance to run it below 1 - p, so the chance's own bound,
    # at the bound of the quantile, is 1 - p.
    _, _, model = repaired
    got = model.next_failure_qf_cb([0.1, 0.5], alpha_ci=0.1, method="lr")
    assert got.shape == (4, 2, 2)
    for item in (0, 3):
        for j, p in enumerate((0.1, 0.5)):
            for end in (0, 1):
                sf = model.next_failure_sf_cb(
                    got[item, j, end], alpha_ci=0.1, method="lr"
                )
                assert sf[item, end] == pytest.approx(1 - p, rel=2e-4)


def test_the_quantile_s_wald_bound_is_the_delta_method(repaired):
    family, data, model = repaired
    t = model.next_failure_qf(0.5)[1]
    got = model.next_failure_qf_cb(0.5, alpha_ci=0.1)
    assert got.shape == (4, 2)
    at = np.asarray(model.params)

    def ahead(params, more):
        return _ahead(params, family, *data, 1, more)

    # (by the implicit function theorem, from the hazard ahead)
    rate = (ahead(at, t * (1 + 1e-6)) - ahead(at, t * (1 - 1e-6))) / 2e-6
    slope = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-6 * max(abs(at[j]), 0.1)
        change = ahead(at + step, t) - ahead(at - step, t)
        slope.append(-change / (2 * step[j]) / rate)
    se = np.sqrt(np.array(slope) @ model.covariance() @ np.array(slope))
    want = t * np.exp(norm.ppf([0.05, 0.95]) * se)
    assert got[1] == pytest.approx(want, rel=1e-4)
    lower = model.next_failure_qf_cb(0.5, alpha_ci=0.05, bound="lower")
    assert lower[1] == pytest.approx(want[0], rel=1e-4)


def test_quantile_bounds_by_refits_and_at_the_ends(repaired):
    _, _, model = repaired
    kwargs = {"method": "bootstrap", "n_boot": 20, "random_state": 1}
    got = model.next_failure_qf_cb(0.5, alpha_ci=0.2, **kwargs)
    assert np.all((0 < got[:, 0]) & (got[:, 0] < got[:, 1]))
    # (0 and 1 are the ends, a time of 0 and of infinity)
    ends = model.next_failure_qf_cb([0.0, 0.5, 1.0], age=[0.0])
    assert np.isnan(ends[0, [0, 2]]).all() and np.isfinite(ends[0, 1]).all()


def test_a_unit_that_may_never_fail_again_has_no_upper_bound():
    # A falling intensity: the chance that it ever fails again is below 1.
    x, i, c = _falling()
    model = ARI.fit(x, i, c=c, m=1)
    never = np.isinf(model.next_failure_qf(0.45))
    assert never.any() and not never.all()
    with pytest.warns(UserWarning, match="infinite"):
        assert np.isnan(model.next_failure_qf_cb(0.45)[never]).all()
    # The time is infinite at every parameter near the estimate too, but the
    # data allow a finite one: where the chance to run it is at least 0.55.
    lower = model.next_failure_qf_cb(0.45, bound="lower", method="lr")
    assert np.isfinite(lower).all()
    item = int(np.argmax(never))
    sf = model.next_failure_sf_cb(lower[item], bound="lower", method="lr")
    assert sf[item] == pytest.approx(0.55, rel=2e-4)


def _falling():
    """Items on the falling intensity ``t ** -0.5 / 0.4``, less half of its
    value at the last failure: past four times that age it is 0, and the
    item does not fail again. Each is watched to its fourth failure, or to
    three times the age at its last."""
    rng = np.random.default_rng([1602, 77])
    x, i, c = [], [], []
    for item in range(8):
        times = [0.0]
        while len(times) < 5:
            last, need = times[-1], rng.exponential()
            rate = 0.5 * last**-0.5 / 0.4 if last > 0 else 0.0
            end = min(4 * last, 40.0) if last > 0 else 40.0

            def short(t, last=last, rate=rate, need=need):
                return (t**0.5 - last**0.5) / 0.2 - rate * (t - last) - need

            if short(end) < 0:
                break
            times.append(brentq(short, last, end))
        watched = len(times) < 5
        x += times[1:] + [3 * times[-1]] * watched
        c += [0] * (len(times) - 1) + [1] * watched
        i += [item] * (len(times) - 1 + watched)
    return np.array(x), np.array(i), np.array(c)


# -- a restoration parameter without an upper end -----------------------------


def _kijima(kind, seed, units, failures, alpha, beta, q):
    """Units watched to their last failure, repaired as Kijima's model I or
    II has it."""
    rng = np.random.default_rng(seed)
    x, i = [], []
    for unit in range(units):
        now = age = 0.0
        for _ in range(failures):
            need = rng.exponential()
            gap = alpha * ((age / alpha) ** beta + need) ** (1 / beta) - age
            now += gap
            age = age + q * gap if kind == "i" else q * (age + gap)
            x.append(now)
            i.append(unit)
    return np.array(x), np.array(i)


def test_a_ratio_bound_at_an_infinite_repair_parameter():
    # As q goes to infinity (and the shape to 1) Kijima's first model has
    # one constant rate up to a unit's first failure and another after it.
    # The bound of the time to the next lies there: 5.3494, where the
    # search over q stops at 5.328 (up to 4% short on other samples).
    x, i = _kijima("i", [5, 19], 3, 8, 8.0, 1.3, 0.4)
    model = GeneralizedRenewal.fit(x, i)
    first = np.array([x[i == u].min() for u in range(3)])
    T1 = first.sum()
    T2 = sum(x[i == u].max() for u in range(3)) - T1
    n1, n2 = 3, 21

    def beyond(rate):
        # (twice the fall of the log-likelihood, less the critical value)
        log_lik = n1 * np.log(n1 / T1) - n1 + n2 * np.log(rate) - rate * T2
        fall = -log_lik - model._neg_ll(np.asarray(model.params))
        return 2 * fall - chi2.ppf(0.95, 1)

    slowest = brentq(beyond, 1e-3 * n2 / T2, n2 / T2, xtol=1e-14)
    with warnings.catch_warnings():
        # (numpy's of an all-nan slice was one)
        warnings.simplefilter("error", RuntimeWarning)
        got = model.next_failure_qf_cb(0.5, method="lr")
        unit = int(np.argmin(got[:, 1]))
        sf = model.next_failure_sf_cb(got[unit, 1], method="lr")
    # (a unit whose end lies at an ordinary q has a wider one)
    assert got[:, 1].min() == pytest.approx(np.log(2) / slowest, rel=1e-4)
    # and there the chance to run that long has the bound of one half
    assert sf[unit, 1] == pytest.approx(0.5, rel=1e-4)


def test_a_ratio_bound_at_an_infinite_q_of_kijima_s_second_model():
    # Its limit is a constant rate after n failures of exp(a + b n).
    x, i = _kijima("ii", [6, 3], 5, 4, 8.0, 1.3, 0.5)
    model = GeneralizedRenewal.fit(x, i, kijima="ii")
    gaps = np.array([np.diff(x[i == u], prepend=0.0) for u in range(5)])
    n = np.arange(4)

    def neg_ll(at):
        return -np.sum(at[0] + at[1] * n - np.exp(at[0] + at[1] * n) * gaps)

    best = minimize(neg_ll, [-1.5, 0.1], method="BFGS", options={"gtol": 1e-9})
    left = chi2.ppf(0.95, 1) - 2 * (
        best.fun - model._neg_ll(np.asarray(model.params))
    )
    got = model.next_failure_qf_cb(0.5, method="lr")
    slower = furthest(
        neg_ll,
        best.x,
        [(None, None)] * 2,
        lambda at: -at[0] - 4 * at[1],
        left,
        1,
    )
    assert got[:, 1].min() == pytest.approx(
        np.log(2) * np.exp(slower), rel=2e-4
    )
    # The first unit's lower end lies on the way there, near q = 100: the
    # search from the fit, at q = 0, stopped at 2.70.
    fun, others = model._restricted_maximum(100.0, [np.array([5.7, 1.01])])
    left = chi2.ppf(0.95, 1) - 2 * (fun - model._neg_ll(model.params))

    def log_time(params):
        at = model.with_params(params)
        states = at._units_after(at_the_end, None)
        return np.log(at.next_failure_qf(0.5, states=states)[0])

    at_the_end = model._histories(None)
    want = furthest(
        model._neg_ll,
        np.r_[100.0, others],
        model._parameter_bounds(),
        log_time,
        left,
        -1,
    )
    assert got[0, 0] == pytest.approx(np.exp(want), rel=5e-4)


# -- with covariates ----------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["Renewal", "ARA", "ARI", "G1Renewal"], ids=str
)
def test_with_covariates_the_bounds_are_at_each_items_own(name):
    """The delta method worked out by hand, from states made of the items'
    failures and covariates, which the bounds must not leave out."""
    rng = np.random.default_rng(5)
    failures = [
        np.cumsum(rng.weibull(1.6, 6) * 6 * np.exp(-0.4 * (u % 2)))
        for u in range(12)
    ]
    now = [t[5] - 0.01 for t in failures]
    failures = [t[:5] for t in failures]
    Z = [[u % 2] for u in range(12)]
    fitter = getattr(recurrent, f"ProportionalIntensity{name}")
    model = fitter.fit(
        np.concatenate([np.r_[t, end] for t, end in zip(failures, now)]),
        Z=np.repeat(np.asarray(Z, dtype=float), 6, axis=0),
        i=np.repeat(np.arange(12), 6),
        c=np.tile([0, 0, 0, 0, 0, 1], 12),
    )

    def ahead(params):
        at = model.with_params(params)
        units = at.states(failures=failures, now=now, Z=Z)
        return -np.log(at.next_failure_sf(2.0, states=units))

    params = np.asarray(model.params, dtype=float)
    steps = np.diag(1e-4 * np.maximum(np.abs(params), 0.1))
    slopes = np.array(
        [
            (ahead(params + h) - ahead(params - h)) / (2 * h.sum())
            for h in steps
        ]
    ).T
    H = ahead(params)
    se = np.sqrt(np.einsum("ij,jk,ik->i", slopes, model.covariance(), slopes))
    spread = 1.959963984540054 * se / H
    expected = np.exp(-H[:, None] * np.exp(np.c_[spread, -spread]))
    assert np.allclose(np.exp(-H), model.next_failure_sf(2.0), rtol=1e-12)
    assert np.allclose(
        model.next_failure_sf_cb(2.0), expected, rtol=1e-4, atol=0.0
    )


@pytest.fixture(
    scope="module", params=["Renewal", "ARA", "ARI", "G1Renewal"], ids=str
)
def with_covariates(request):
    """A fit to 12 items with five failures each and one, the last, of age
    3 with none; two covariates."""
    rng = np.random.default_rng([1602, 5])
    x, i, c, Z = [], [], [], []
    for item in range(12):
        z = [item % 2, rng.normal()]
        gaps = rng.weibull(1.6, 6) * 6 * np.exp(-0.3 * z[0] - 0.2 * z[1])
        x += [*np.cumsum(gaps)]
        i, c, Z = i + [item] * 6, c + [0] * 5 + [1], Z + [z] * 6
    x, i, c, Z = x + [3.0], i + [12], c + [1], Z + [[1.0, 0.5]]
    fitter = getattr(recurrent, f"ProportionalIntensity{request.param}")
    return fitter.fit(np.array(x), np.array(Z), i=np.array(i), c=c)


@pytest.mark.parametrize(
    "method", ["wald", "lr", "bootstrap", "bca", "parametric_bootstrap"]
)
def test_a_unit_given_by_its_age_is_an_item_that_has_not_failed(
    with_covariates, method
):
    model = with_covariates
    asked = {"method": method, "alpha_ci": 0.1}
    if method not in ("wald", "lr"):
        asked.update(n_boot=4, random_state=1)
    given = {"age": [3.0, 3.0], "Z": [[0.0, -1.0], [1.0, 0.5]]}
    asks = [(model.next_failure_sf_cb, 4.0), (model.next_failure_qf_cb, 0.4)]
    # (a likelihood ratio is a search an item: the quantile's is read off
    # the survival's below)
    for bounds, at in asks[: 1 if method == "lr" else 2]:
        new, item = bounds(at, **given, **asked), bounds(at, **asked)[12]
        assert new.shape == (2, 2)
        np.testing.assert_allclose(new[1], item, rtol=1e-9)
        # (another covariate, another answer)
        assert np.all(np.abs(new[0] / new[1] - 1) > 0.01)


def test_the_bounds_of_new_units_from_their_covariates(with_covariates):
    # Before its first failure a unit's intensity is the lifetime's, or the
    # power law's, times exp(beta'Z), whatever its repairs do later.
    model = with_covariates
    z, age, more = np.array([1.0, -0.5]), 2.0, 4.0

    def log_ahead(params):
        _, alpha, beta, *coefficients = params
        H = ((age + more) / alpha) ** beta - (age / alpha) ** beta
        return np.log(H) + z @ coefficients

    at = np.asarray(model.params, dtype=float)
    asked = {"age": [age], "Z": [z], "alpha_ci": 0.1}
    states = model.states([age], Z=[z])
    assert model.next_failure_sf(more, states=states)[0] == pytest.approx(
        np.exp(-np.exp(log_ahead(at)))
    )
    steps = 1e-5 * np.diag(np.maximum(np.abs(at), 0.1))
    slope = np.array(
        [
            (log_ahead(at + h) - log_ahead(at - h)) / (2 * h.sum())
            for h in steps
        ]
    )
    cov = np.nan_to_num(model.covariance())  # (a restoration on its edge)
    spread = norm.ppf([0.95, 0.05]) * np.sqrt(slope @ cov @ slope)
    assert model.next_failure_sf_cb(more, **asked)[0] == pytest.approx(
        np.exp(-np.exp(log_ahead(at) + spread)), rel=1e-5
    )
    got = model.next_failure_sf_cb(more, **asked, method="lr")[0]
    for end, side in zip(got, (1, -1)):
        want = furthest(
            model._neg_ll,
            at,
            model._parameter_bounds(),
            log_ahead,
            chi2.ppf(0.9, 1),
            side,
        )
        assert end == pytest.approx(np.exp(-np.exp(want)), rel=5e-4)
    # The quantile's bound is where the survival's is 1 - p
    ends = model.next_failure_qf_cb(0.3, **asked, method="lr")[0]
    for k, end in enumerate(ends):
        sf = model.next_failure_sf_cb(end, **asked, method="lr")[0]
        assert sf[k] == pytest.approx(0.7, rel=2e-4)


def test_units_given_by_their_age_need_their_covariates(with_covariates):
    model = with_covariates
    for bounds, at in (
        (model.next_failure_sf_cb, 4.0),
        (model.next_failure_qf_cb, 0.4),
    ):
        one = bounds(at, age=[0.0, 5.0], Z=[1.0, 0.5])  # (one row for all)
        each = bounds(at, age=[0.0, 5.0], Z=[[1.0, 0.5]] * 2)
        np.testing.assert_allclose(one, each, rtol=1e-12)
        with pytest.raises(ValueError, match="give Z, with one row"):
            bounds(at, age=[1.0])
        with pytest.raises(ValueError, match="have their own covariates"):
            bounds(at, Z=[[1.0, 0.5]])
        with pytest.raises(ValueError, match=r"each of the 3 unit\(s\)"):
            bounds(at, age=[1.0, 2.0, 3.0], Z=[[1.0, 0.5]] * 2)
        with pytest.raises(ValueError, match="missing"):
            bounds(at, age=[1.0], Z=[[1.0, np.nan]])

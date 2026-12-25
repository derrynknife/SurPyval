"""The bounds of the renewal processes on each unit's next failure, against
answers worked out here (#1602)."""

import numpy as np
import pytest
from scipy.optimize import brentq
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
    with pytest.raises(ValueError, match="leave age out"):
        model.next_failure_sf_cb(2.0, age=[1.0])

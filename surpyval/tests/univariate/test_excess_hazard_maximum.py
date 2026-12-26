"""Whether an excess hazard likelihood has a highest point, and whether the
fit is it, against searches that share no code with the proof."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize

import surpyval as sp
from surpyval.univariate.relative import _excess_proof
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

AGES = np.arange(0, 121)


def _table(times=1.0):
    return sp.RateTable(times * 5e-5 * np.exp(0.09 * AGES), ages=AGES)


def _data(rng, n, K):
    """A small sample as the likelihood reads it: the population's rates at
    the events are from a 400th to 1."""
    x = rng.exponential(3, n) + 0.05
    event = rng.random(n) > 0.3
    event[:2] = True
    if rng.random() < 0.6:
        z = rng.choice([0, 1, 2, 3.5], n)
    else:
        z = rng.normal(size=n)
    # (each interval has an event)
    cuts = np.sort(x[event])[:1] if K > 1 else np.zeros(0)
    edges = np.r_[0, cuts, np.inf]
    spent = np.clip(x[:, None], edges[:-1], edges[1:]) - edges[:-1]
    sd = z.std() or 1.0
    return SimpleNamespace(
        n=np.ones(n),
        event=event.astype(float),
        D=np.maximum(spent, 0),
        k=np.searchsorted(cuts, x),
        K=K,
        Z=z[:, None],
        Zs=(z[:, None] - z.mean()) / sd,
        lam_P=np.exp(rng.uniform(-6, 0, n)) * event,
        H_P=np.zeros(n),
    )


def _profile(d, b):
    """The highest log-likelihood at each coefficient ``b``, the rates found
    by bisection."""
    score = np.outer(b, d.Zs[:, 0])
    total = np.zeros(len(b))
    for k in range(d.K):
        here = (d.event > 0) & (d.k == k)
        top = score[:, d.D[:, k] > 0].max(axis=1)
        r = np.exp(np.minimum(score - top[:, None], 0.0))
        T, p, a = r @ d.D[:, k], d.lam_P[here], r[:, here]
        low, high = np.zeros(len(b)), here.sum() / T
        for _ in range(80):
            mid = 0.5 * (low + high)
            up = (a / (p + mid[:, None] * a)).sum(axis=1) > T
            low, high = np.where(up, mid, low), np.where(up, high, mid)
        total += np.log(p + low[:, None] * a).sum(axis=1) - low * T
    return total


@pytest.mark.parametrize("part", range(4))
def test_one_covariate_against_a_dense_search(part):
    grid = np.linspace(-60, 60, 12001)
    seen = {"exists": 0, "none": 0, "peaks": 0}
    for seed in range(40 * part, 40 * part + 40):
        rng = np.random.default_rng([601, seed])
        d = _data(rng, int(rng.integers(4, 14)), int(rng.integers(1, 3)))
        values = _profile(d, grid)
        top = int(np.argmax(values))
        near = np.linspace(
            grid[max(top - 1, 0)], grid[min(top + 1, grid.size - 1)], 2001
        )
        fine = _profile(d, near)
        best, at = float(fine.max()), float(near[np.argmax(fine)])
        apart = np.diff(np.unique(d.Zs)).min()
        ends = _profile(d, np.array([-50.0, 50.0]) / apart)
        inside = bool(best > ends.max() + 1e-7)
        found = _excess_proof.one_covariate(d, best, at)
        if inside:
            assert found.exists is True and found.gap <= 1e-6, seed
            seen["exists"] += 1
        else:
            assert found.exists is not True and found.gap is None, seed
            seen["none"] += found.exists is False
        # Any lower peak is not taken for the highest point
        rise = np.diff(values)
        peaks = 1 + np.flatnonzero((rise[:-1] > 1e-9) & (rise[1:] < -1e-9))
        seen["peaks"] += len(peaks) > 1
        for j in peaks[values[peaks] < best - 1e-5]:
            found = _excess_proof.one_covariate(d, values[j], grid[j])
            assert found.gap is None, seed
    assert min(seen.values()) >= 1, seen


def test_a_peak_with_a_higher_limit():
    # Six units: the fit stops at a peak, and the likelihood is higher as the
    # coefficient runs off to infinity. The closer look says so.
    x, c = [1.4, 1.7, 5.4, 2.1, 3.4, 1.8], [0, 0, 1, 1, 0, 0]
    z = np.array([3.0, 0.0, 1.0, 1.0, 2.0, 3.0])
    p = np.array([0.02, 0.02, 0.002, 0.002, 1.0, 0.2])
    table = sp.RateTable([0.002, 0.02, 0.2, 1.0], ages=[0, 10, 20, 30])
    age = [10, 10, 0, 0, 30, 20]
    with pytest.warns(UserWarning, match="A local maximum: the likelihood is"):
        model = sp.ExcessHazard.fit(x, z, c=c, rate_table=table, age=age)
    assert model.maximum == "local maximum"
    found = _excess_proof.check(model)
    assert found.gap is None and "runs off to infinity" in found.reason

    def log_lik(top, beta):
        h = top * np.exp(beta * (z - 3.0))
        return np.log(p + h)[np.array(c) == 0].sum() - (p + h) @ x

    rate, beta = model.params
    np.testing.assert_allclose(
        log_lik(rate * np.exp(3 * beta), beta), -model._neg_ll
    )
    far = max(log_lik(top, 40.0) for top in np.linspace(0.3, 1.0, 71))
    assert far > -model._neg_ll + 0.05


def _groups(rng, n, share, breaks=None, high=60):
    """Two groups, a ``share`` of the units of each dead of the excess."""
    z = np.arange(n) % 2
    age = rng.uniform(40, high, n)
    table = _table()
    grid = np.linspace(0, 80, 801)
    spent = -np.log(rng.random(n))
    x = np.array(
        [np.interp(u, table.Hf(grid, a), grid) for u, a in zip(spent, age)]
    )
    early = rng.random(n) < np.asarray(share)[z]
    x = np.where(early, np.minimum(x, rng.uniform(0, 5, n)), x)
    c = (x > 10).astype(int)
    d = {"x": np.minimum(x, 10.0), "Z": z, "c": c, "age": age}
    return {**d, "rate_table": table, "breaks": breaks}


def test_each_group_has_its_own_rate():
    d = _groups(np.random.default_rng(11), 300, (0.3, 0.6))
    model = sp.ExcessHazard.fit(**d)
    assert model.maximum == "verified" and model.maximum_gap < 1e-9
    p = d["rate_table"].hf(d["x"], d["age"])
    for g, rate in enumerate(model.params[0] * np.exp([0, model.params[1]])):
        here = d["Z"] == g
        event = here & (d["c"] == 0)
        time = d["x"][here].sum()
        own = brentq(lambda h: np.sum(1 / (p[event] + h)) - time, 1e-9, 9)
        np.testing.assert_allclose(rate, own, rtol=1e-6)
    restored = sp.from_dict(model.to_dict())
    assert restored.maximum == "verified"
    assert restored.maximum_gap == model.maximum_gap


def test_a_group_with_no_more_events_than_expected_is_refused():
    # The treated have an excess hazard; the others have fewer events than
    # the population's rates expect, but some
    d = _groups(np.random.default_rng(2), 600, (0.0, 0.5))
    d["rate_table"] = _table(1.5)
    control = d["Z"] == 0
    assert np.sum(control & (d["c"] == 0)) > 10
    for breaks in (None, 2):
        with pytest.raises(NoFiniteMaximumError, match="population's rates"):
            sp.ExcessHazard.fit(**{**d, "breaks": breaks})
    # From any start, the likelihood rises as the others' excess goes to 0
    table, x, event = d["rate_table"], d["x"], d["c"] == 0
    p = table.hf(x, d["age"])

    def log_lik(rate, control_rate):
        h = np.where(control, control_rate, rate)
        return np.sum(np.log(p + h)[event]) - h @ x

    for rate in (0.01, 0.1, 1.0):
        values = [log_lik(rate, rate * np.exp(-s)) for s in range(12)]
        assert np.all(np.diff(values) > 0)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.ExcessHazard.fit(**d)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("breaks", [None, 2])
def test_no_excess_at_all_is_a_rate_of_0(breaks):
    d = _groups(np.random.default_rng(4), 400, (0.0, 0.0), breaks)
    d["rate_table"] = _table(2.0)
    with pytest.warns(UserWarning, match="no more events than") as caught:
        model = sp.ExcessHazard.fit(**d)
    assert len(caught) == 1
    K = breaks or 1
    assert model.maximum == "verified"
    np.testing.assert_array_equal(model.params, [0.0] * K + [np.nan])
    np.testing.assert_array_equal(model.aliased, [0])
    # No rates and coefficient do better
    p = d["rate_table"].hf(d["x"], d["age"])
    H = d["rate_table"].Hf(d["x"], d["age"])
    event = d["c"] == 0
    np.testing.assert_allclose(
        -model._neg_ll,
        np.sum(np.log(p[event])) - H.sum(),
    )
    for rate in (1e-6, 1e-4, 1e-2):
        for beta in (-3.0, 0.0, 3.0):
            h = rate * np.exp(beta * d["Z"])
            level = np.sum(np.log(p + h)[event]) - (H + h * d["x"]).sum()
            assert level < -model._neg_ll
    # Net survival is 1, its Wald bound nothing, and the likelihood ratio's
    # starts there
    np.testing.assert_array_equal(model.sf([1.0, 4.0], [1]), 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.all(np.isnan(model.cb([1.0, 4.0], [1])))
        low, high = model.param_cb("rate_0", method="lr")
    assert low == 0 and 0 < high < 1
    assert "At an end of" in repr(model)


def _early_excess():
    """An excess hazard in the first two years alone."""
    d = _groups(np.random.default_rng(6), 1500, (0.2, 0.4), [5.0])
    d["rate_table"] = _table(1.4)
    return d


def test_an_interval_with_no_excess_is_a_rate_of_0():
    d = _early_excess()
    with pytest.warns(UserWarning, match=r"rate_1' is 0.*\(5, inf\]"):
        model = sp.ExcessHazard.fit(**d)
    assert model.maximum == "not proven" and model.params[1] == 0
    assert _excess_proof.check(model).gap <= 1e-6
    # The rest is the fit of the first interval, and no point off the end is
    # higher
    x, z, event = d["x"], d["Z"], d["c"] == 0
    p = d["rate_table"].hf(x, d["age"])
    H = d["rate_table"].Hf(x, d["age"])

    def nll(v):
        r = np.exp(v[2] * z)
        h = np.where(x <= 5, abs(v[0]), abs(v[1])) * r
        spent = (
            np.minimum(x, 5) * abs(v[0]) + np.maximum(x - 5, 0) * abs(v[1])
        ) * r
        return (spent + H).sum() - np.log(p + h)[event].sum()

    np.testing.assert_allclose(nll(model.params), model._neg_ll)
    options = {"xatol": 1e-9, "fatol": 1e-9, "maxiter": 4000}
    for start in ([0.05, 0.01, 0.1], [0.2, 0.05, -1.0]):
        found = minimize(nll, start, method="Nelder-Mead", options=options)
        assert found.fun > model._neg_ll - 1e-7

    # The likelihood-ratio bounds let it rise from 0
    def side(j, low, high):
        def off(value):
            others = np.delete(model.params, j) + 1e-3
            held = minimize(
                lambda v: nll(np.insert(v, j, value)),
                others,
                method="Nelder-Mead",
                options=options,
            )
            return 2 * (held.fun - model._neg_ll) - 3.841458820694124

        return brentq(off, low, high, xtol=1e-7)

    low, high = model.param_cb("rate_1", method="lr")
    assert low == 0
    np.testing.assert_allclose(high, side(1, 1e-7, 0.1), rtol=1e-3)
    beta = model.params[2]
    np.testing.assert_allclose(
        model.param_cb("coef_0", method="lr"),
        [side(2, beta - 1.5, beta), side(2, beta, beta + 1.5)],
        atol=1e-4,
    )
    wald = model.param_cb("coef_0")
    assert np.all(np.isfinite(wald)) and wald[0] < beta < wald[1]
    assert np.all(np.isnan(model.param_cb("rate_1")))
    assert np.all(np.isfinite(model.cb([1.0, 7.0], [1])))


def test_a_population_with_no_rates_leaves_a_concave_likelihood():
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(60, 2))
    x = rng.exponential(np.exp(-0.5 * Z[:, 0])) + 0.01
    table = sp.RateTable([0.0], ages=[0])
    model = sp.ExcessHazard.fit(x, Z, rate_table=table, age=50, breaks=2)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6


def test_an_interval_taken_to_0_by_the_search_is_in_the_proof():
    # The first interval's events have no population rate, so its likelihood is
    # concave, and holds the coefficient near 0. There the second interval is
    # best at 0; with a coefficient of 5.4 it is not, and the likelihood is
    # higher by 4.96. The fit stopped at the first, and was called verified.
    table = sp.RateTable(
        [0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0], ages=np.arange(8) * 10
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.ExcessHazard.fit(
            [0.5, 0.5, 8.3, 6.3, 3.3, 1.1],
            [0, 1, 0, 0, 0, 1],
            n=[2, 2, 6, 6, 1, 7],
            c=[0, 0, 1, 1, 0, 0],
            age=[0, 0, 50, 60, 30, 60],
            breaks=[1.0],
            rate_table=table,
        )
    assert -model._neg_ll == pytest.approx(-50.8828266, abs=1e-6)
    np.testing.assert_allclose(
        model.params, [0.00215589, 0.0281026, 5.43883], rtol=1e-4
    )
    assert model.maximum == "not proven"


@pytest.mark.parametrize("events, exists", [(0.9, False), (1.0, None)])
def test_a_group_at_the_edge_of_an_excess(events, exists):
    # One event in 8 units of time at a population rate of 1/8: the slope at
    # an excess of 0 is exactly 0, and that group is best at 0. Beside a group
    # with an excess there is then no best answer; it isn't said that there is.
    side = _excess_proof._slopes_at_0(
        np.array([0.125, 0.125]),
        np.array([events, 5.0]),
        np.array([0, 1]),
        np.array([8.0, 8.0]),
    )[1]
    found = _excess_proof.Cells(np.where(side > 0, 1.0, 0.0), side, 0.0)
    apart = _excess_proof.Separate(found, np.array([[0.0], [1.0]]))
    assert apart.exists is exists


def test_a_search_that_breaks_down_still_says_where_it_ran():
    # The likelihood rises for ever as the coefficient falls. The search took a
    # step past the numbers there are, and blamed the rate table.
    table = sp.RateTable(
        [0, 0.002, 0.02, 0.1, 0.2, 0.5, 1.0, 4.0], ages=np.arange(8) * 10
    )
    with pytest.warns(UserWarning, match="No finite maximum: a coefficient"):
        model = sp.ExcessHazard.fit(
            [0.3, 0.3, 2.3, 0.2, 1.0, 0.4, 4.1],
            [-0.56, -0.1, -0.34, -0.59, 1.28, 0.37, 1.19],
            c=[0, 1, 0, 0, 1, 1, 0],
            age=[50, 50, 30, 40, 10, 70, 40],
            breaks=[0.2, 0.4],
            rate_table=table,
        )
    assert model.maximum == "no finite maximum"


def test_a_group_at_the_edge_of_an_excess_is_not_refused():
    # One event in 8 units of time at a population rate of 1/8, and a group
    # with no event: no excess is best, and no covariate separates anything
    table = sp.RateTable([0.125], ages=[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ExcessHazard.fit(
            [4, 4, 6, 6],
            [0, 0, 1, 1],
            c=[0, 1, 1, 1],
            rate_table=table,
            age=[0] * 4,
        )
    assert model.params[0] == 0 and model.maximum == "verified"
    best = np.log(0.125) - 0.125 * 20
    assert -model._neg_ll == pytest.approx(best, abs=1e-9)

"""The bounds of a degradation analysis on its life's quantiles: the times
at which its bounds on the survival are 1 - p (#1602)."""

import numpy as np
import pytest

import surpyval as sp
from surpyval import DegradationAnalysis
from surpyval.univariate.regression.tvc_schedule import StepSchedule

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _paths(units=14, seed=1, stress=None):
    """Straight paths from about 5, a unit's rate its own (and doubled for
    each unit of stress), read every 100 to 300; a failure is at 60."""
    rng = np.random.default_rng([1602, 51, seed])
    x = np.tile([0.0, 100.0, 200.0, 300.0], units)
    i = np.repeat(np.arange(units), 4)
    rate = 0.1 * np.exp(rng.normal(0, 0.15, units))
    if stress is not None:
        rate = rate * 2.0**stress
    y = rng.normal(5, 1, units)[i] + rate[i] * x + rng.normal(0, 0.5, x.size)
    return x, y, i


@pytest.fixture(scope="module")
def plain():
    return DegradationAnalysis.fit(*_paths(), threshold=60.0)


STRESS = np.repeat([0.0, 0.5, 1.0], 6)


@pytest.fixture(scope="module")
def accelerated():
    x, y, i = _paths(18, 2, STRESS)
    return DegradationAnalysis.fit(
        x, y, i, threshold=60.0, Z=STRESS[i][:, None]
    )


@pytest.fixture(scope="module")
def clock():
    # Every unit's stress goes from 0 to 1 at 200, which doubles its rate.
    rng = np.random.default_rng([1602, 52])
    x = np.tile(np.arange(0.0, 351.0, 50.0), 14)
    i = np.repeat(np.arange(14), 8)
    rate = 0.08 * np.exp(rng.normal(0, 0.15, 14))
    aged = x + np.maximum(x - 200, 0)
    y = rng.normal(5, 1, 14)[i] + rate[i] * aged + rng.normal(0, 0.5, x.size)
    return DegradationAnalysis.fit(
        x,
        y,
        i,
        threshold=60.0,
        Z=(x > 200).astype(float)[:, None],
        acceleration="clock",
        stress_ref=[0.0],
    )


@pytest.mark.parametrize("method", ["wald", "bootstrap", "bca"])
def test_the_survival_s_bound_is_one_less_p_there(plain, method):
    # (with 39 refits each end of the percentile interval is one refit's
    # quantile, where that refit's own survival is 1 - p)
    how = {"alpha_ci": 0.1, "method": method}
    if method != "wald":
        how |= {"n_boot": 39, "random_state": 2}
    got = plain.quantile_cb([0.1, 0.5], **how)
    assert np.all(got[:, 0] < plain.qf([0.1, 0.5]))
    assert np.all(plain.qf([0.1, 0.5]) < got[:, 1])
    if method == "bca":  # (its levels fall between the refits)
        return
    for column in (0, 1):
        sf = plain.cb(got[:, column], **how)
        assert sf[:, column] == pytest.approx([0.9, 0.5], rel=1e-6)


def test_shapes_and_sides(plain):
    two = plain.quantile_cb(0.1, alpha_ci=0.1)
    assert two.shape == (2,)
    for k, bound in enumerate(("lower", "upper")):
        one = plain.quantile_cb(0.1, alpha_ci=0.05, bound=bound)
        assert np.shape(one) == () and one == pytest.approx(two[k])
    ends = plain.quantile_cb([0.0, 0.5, 1.0])
    assert np.isnan(ends[[0, 2]]).all() and np.isfinite(ends[1]).all()
    with pytest.raises(ValueError, match="quantile_cb"):
        plain.quantile_cb(0.1, method="lr")


@pytest.mark.parametrize("which", ["accelerated", "clock"])
def test_under_stress(which, request):
    model = request.getfixturevalue(which)
    for z in ([0.0], [0.8]):
        got = model.quantile_cb([0.1, 0.5], z, alpha_ci=0.1)
        for column in (0, 1):
            sf = model.cb(got[:, column], z, alpha_ci=0.1)
            assert sf[:, column] == pytest.approx([0.9, 0.5], rel=1e-6)
    how = {"method": "bootstrap", "n_boot": 20, "random_state": 1}
    low, high = model.quantile_cb(0.5, [0.8], **how)
    assert low < model.qf(0.5, [0.8]) < high


def test_a_row_for_each_probability(accelerated):
    rows = [[0.0], [0.5], [1.0]]
    got = accelerated.quantile_cb(0.1, rows)
    assert got.shape == (3, 2)
    for k, row in enumerate(rows):
        alone = accelerated.quantile_cb(0.1, row)
        assert got[k] == pytest.approx(alone, rel=1e-9)
    with pytest.raises(ValueError, match="3 rows|pair"):
        accelerated.quantile_cb([0.1, 0.5], rows)


def test_under_a_schedule(clock):
    schedule = StepSchedule.from_changepoints([0, 200], [0.0, 1.0])
    got = clock.quantile_cb(0.5, schedule)
    sf = clock.cb(got, schedule)
    assert [sf[0, 0], sf[1, 1]] == pytest.approx([0.5, 0.5], rel=1e-6)


def test_a_life_on_the_whole_line():
    model = DegradationAnalysis.fit(
        *_paths(), threshold=60.0, distribution=sp.Normal
    )
    got = model.quantile_cb([0.01, 0.5], alpha_ci=0.1)
    for column in (0, 1):
        sf = model.cb(got[:, column], alpha_ci=0.1)
        assert sf[:, column] == pytest.approx([0.99, 0.5], rel=1e-6)

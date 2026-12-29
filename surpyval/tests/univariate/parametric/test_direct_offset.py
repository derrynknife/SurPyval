"""The LogNormal with an offset without a search (``fitters.direct_offset``,
docs/proofs/offsets_mixtures)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import a_law_of_ones_own
from surpyval.univariate.parametric.fitters import direct_offset as direct
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak

#: The shares of failures at known ages, running units, units found failed
#: and ranges
ROWS = {
    "failures": [1, 0, 0, 0],
    "running": [0.6, 0.4, 0, 0],
    "found": [0.6, 0.2, 0.2, 0],
    "mixed": [0.5, 0.2, 0.1, 0.2],
}


def sample(seed, rows, units=40, start=10.0):
    rng = np.random.default_rng([seed, 2495])
    x = start + np.exp(2 + 0.6 * rng.normal(size=units))
    c = rng.choice([0, 1, -1, 2], units, p=ROWS[rows])
    c[np.argsort(x)[:3]] = 0
    high = np.where(c == 2, x + rng.choice([0.1, 2.0, 9.0], units), x)
    data = [[a, b] if k == 2 else a for a, b, k in zip(x, high, c)]
    return {"x": data, "c": c, "n": rng.integers(1, 4, units)}


def quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def searched(monkeypatch, data, **options):
    with monkeypatch.context() as patch:
        patch.setattr(mle_module, "_without_a_search", lambda model: None)
        return quiet(sp.LogNormal.fit, **data, offset=True, **options)


def fitted(data, **options):
    return quiet(sp.LogNormal.fit, **data, offset=True, **options)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("seed", range(4))
def test_it_is_the_peak_of_the_search(monkeypatch, rows, seed):
    data = sample(seed, rows)
    model, other = fitted(data), searched(monkeypatch, data)
    assert model.optimizer == "direct" and other.optimizer != "direct"
    assert model.maximum == other.maximum == "local maximum"
    size = 1e-10 * abs(other.log_likelihood)
    assert model.log_likelihood >= other.log_likelihood - size
    assert model.log_likelihood == pytest.approx(
        other.log_likelihood, rel=1e-8
    )
    assert model.params == pytest.approx(other.params, rel=1e-3)
    assert model.covariance() == pytest.approx(
        other.covariance(), rel=1e-2, abs=1e-8
    )
    assert str(model).split("Offset")[0] == str(other).split("Offset")[0]


@pytest.mark.parametrize("rows", ROWS)
def test_the_slopes_are_0_there(rows):
    """Against differences of the log-likelihood itself."""
    data = sp.SurpyvalData(**sample(11, rows))
    found = direct.solve_offset(sp.LogNormal, data)
    at, steps = found.params, 1e-4 * found.params[2] * np.ones(3)

    def neg_ll(p):
        return float(
            sp.LogNormal._neg_ll_func(data, p[1], p[2], p[0], 0.0, 1.0)
        )

    assert -neg_ll(at) == pytest.approx(found.log_likelihood, rel=1e-12)
    for i, step in enumerate(steps):
        move = step * np.eye(3)[i]
        up, down = neg_ll(at + move), neg_ll(at - move)
        # (a parabola, but for the third slope)
        assert min(up, down) > neg_ll(at)
        assert abs(up - down) < 1e-2 * (up + down - 2 * neg_ll(at))


@pytest.mark.parametrize("rows", ROWS)
def test_the_slope_read_is_that_of_the_profile(rows):
    units = direct._units(sp.LogNormal, sp.SurpyvalData(**sample(3, rows)))
    v = units.range * np.array([300.0, 5.0, 0.3, 0.02, 1e-3])

    def height(v):
        return direct._with_offset(units, v).log_likelihood

    slope = direct._slope(units, v).slope
    for one, s in zip(v, slope):
        # (as the distance falls by a share of itself)
        by = (height(one * 0.999) - height(one * 1.001)) / 0.002
        assert s == pytest.approx(by, rel=2e-3)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
@pytest.mark.parametrize("rows", ["running", "mixed"])
def test_the_unit_of_the_ages_does_not_matter(rows, unit):
    data = sample(5, rows)
    model = fitted(data)
    ages = [
        [a * unit for a in x] if isinstance(x, list) else x * unit
        for x in data["x"]
    ]
    other = fitted({**data, "x": ages})
    assert other.optimizer == "direct"
    assert other.gamma == pytest.approx(model.gamma * unit, rel=1e-8)
    assert other.sigma == pytest.approx(model.sigma, rel=1e-8)
    assert other.mu - np.log(unit) == pytest.approx(model.mu, rel=1e-8)


@pytest.mark.parametrize("seed", range(6))
def test_it_is_the_highest_that_is_proven_to_be_there(seed):
    data = sp.SurpyvalData(**sample(seed, "running", units=12))
    proven = highest_peak(sp.LogNormal, data)
    found = direct.solve_offset(sp.LogNormal, data)
    if not proven.peaks:
        assert found is None
        return
    assert found.log_likelihood == pytest.approx(
        proven.log_likelihood, rel=1e-10
    )


@pytest.mark.parametrize(
    "ages, n, nearest",
    [
        ([10, 10.000008, 10.094035, 14.292568], [1, 19, 182, 70], False),
        ([10, 10.000091, 10.579152, 16.441248], [1, 34, 199, 114], False),
        ([10, 10.000002, 10.054561, 12.941783], [1, 36, 316, 70], True),
    ],
)
def test_the_higher_of_two_peaks_is_taken(ages, n, nearest):
    """Found among random samples; both peaks are proven to be there."""
    data = sp.SurpyvalData(ages, n=n)
    proven = highest_peak(sp.LogNormal, data)
    seen = direct._peaks(direct._units(sp.LogNormal, data))
    assert proven.peaks == len(seen) == 2
    model = fitted({"x": ages, "n": n})
    assert model.optimizer == "direct"
    assert model.log_likelihood == pytest.approx(
        proven.log_likelihood, rel=1e-9
    )
    assert 10 - model.gamma == pytest.approx(seen[nearest], rel=1e-6)


def test_data_without_a_peak_are_refused_as_before(monkeypatch):
    for x in ([55, 60, 70, 80, 90, 95, 99], [1, 1.01, 1.1, 3, 20, 400]):
        said = []
        for way in (fitted, lambda data: searched(monkeypatch, data)):
            with pytest.raises(ValueError, match="no peak") as refused:
                way({"x": x})
            said.append(str(refused.value))
        assert said[0] == said[1]


def test_what_it_is_not_for():
    data = sample(1, "running")
    ages, n = np.array(data["x"]), len(data["x"])

    for law, more in (
        (sp.LogNormal, {"tl": 5.0}),
        (sp.LogNormal, {"w": np.linspace(0.5, 1.5, n)}),
        (a_law_of_ones_own(sp.LogNormal), {}),
        (sp.Weibull, {}),
    ):
        given = sp.SurpyvalData(ages, data["c"], data["n"], **more)
        assert direct.solve_offset(law, given) is None
    # (nor where a unit is known to have failed before the first failure)
    found_before = sp.SurpyvalData([9.0, 10, 12, 15, 20], [-1, 0, 0, 0, 0])
    assert direct.solve_offset(sp.LogNormal, found_before) is None
    for options in (
        {"fixed": {"sigma": 0.6}},
        {"fixed": {"gamma": 9.0}},
        {"lfp": True},
        {"hr": 2.0},
    ):
        assert fitted(data, **options).optimizer != "direct"


def test_equal_weights_change_nothing():
    data = sample(2, "running")
    one = fitted(data)
    other = fitted({**data, "w": np.full(40, 3.0)})
    assert other.params == pytest.approx(one.params, rel=1e-9)
    assert other.gamma == pytest.approx(one.gamma, rel=1e-9)


def test_a_start_of_the_users_is_still_searched_from():
    data = sample(4, "failures")
    model = fitted(data)
    near = [model.gamma - 0.1, model.mu, model.sigma]
    other = fitted(data, init=near)
    assert other.log_likelihood == pytest.approx(
        model.log_likelihood, rel=1e-9
    )


def test_the_bounds_and_the_model_saved(monkeypatch):
    data = sample(6, "running")
    model, other = fitted(data), searched(monkeypatch, data)
    for name in ("gamma", "mu", "sigma"):
        for method in ("wald", "lr"):
            bound = quiet(model.param_cb, name, method=method)
            assert bound == pytest.approx(
                quiet(other.param_cb, name, method=method), rel=5e-3
            )
    assert quiet(model.cb, [14.0, 20.0]) == pytest.approx(
        quiet(other.cb, [14.0, 20.0]), rel=5e-3
    )
    kept = json.loads(json.dumps(model.to_dict(with_data=True)))
    again = sp.Parametric.from_dict(kept)
    assert again.params.tolist() == model.params.tolist()
    assert again.gamma == model.gamma and again.maximum == model.maximum
    assert again.covariance() == pytest.approx(model.covariance())


def test_what_a_search_would_have_had_is_there_when_asked():
    model = fitted(sample(7, "mixed"))
    assert "highest peak seen" in model.res.message
    info = model.fitting_info
    back = info["inv_trans"](info["const"](model.res.x))
    assert np.asarray(back, float) == pytest.approx(
        [model.gamma, *model.params], rel=1e-9
    )


def test_ages_nearly_equal_and_a_start_of_life_far_before():
    rng = np.random.default_rng(8)
    ages = np.exp(2 + 0.6 * rng.normal(size=60))
    near, far = fitted({"x": ages}), fitted({"x": 1e6 + ages})
    assert far.optimizer == "direct"
    assert far.gamma - 1e6 == pytest.approx(near.gamma, abs=1e-6)
    assert far.params == pytest.approx(near.params, rel=1e-6)


def near_groups(seed, most):
    """Failures at four ages, the first two next to one another, and many
    units, nearly all still running."""
    rng = np.random.default_rng(seed)
    x1 = 10 ** rng.uniform(-6, -2)
    x2 = 10 ** rng.uniform(-2.5, -1)
    d = np.r_[0, np.sort(np.r_[x1, x2, 1])] * 10
    n = np.r_[
        1, rng.integers(5, 60), rng.integers(100, 400), rng.integers(40, 150)
    ]
    m, s = int(rng.integers(*most)), rng.uniform(0, 1.2)
    ages = rng.choice(d[1:], m, p=n[1:] / n[1:].sum())
    ages = ages * np.exp(s * rng.normal(size=m) - rng.uniform(0, 3))
    codes = rng.choice([1, -1], m, p=[0.95, 0.05])
    return {
        "x": np.r_[d, ages],
        "c": np.r_[np.zeros(4, int), codes],
        "n": np.r_[n, np.ones(m, int)],
    }


def test_a_higher_peak_of_many_units_is_not_missed(monkeypatch):
    """With the offsets read for a part of the units only, a peak 3.45 lower
    than the search's was taken here."""
    data = near_groups([20261228, 98, 130], (2000, 3000))
    model, other = fitted(data), searched(monkeypatch, data)
    assert model.optimizer == "direct"
    assert model.log_likelihood == pytest.approx(-1454.696, abs=1e-3)
    assert model.log_likelihood >= other.log_likelihood - 1e-7


def test_a_highest_peak_far_nearer_than_the_readings_is_seen():
    """It is 2e-22 before the first failure, and 0.9 above the other."""
    data = near_groups([20261228, 2495, 215], (200, 4500))
    known = sp.SurpyvalData(**data)
    units = direct._units(sp.LogNormal, known)
    with np.errstate(all="ignore"):
        assert min(direct._peaks(units)) == pytest.approx(2.04e-22, rel=0.01)
    assert highest_peak(sp.LogNormal, known).peaks == 2
    assert direct.solve_offset(sp.LogNormal, known) is None


@pytest.mark.parametrize("rows", ["running", "mixed"])
def test_very_many_units_are_searched_for(rows):
    """That is faster there; failures alone are never too many."""
    data = sample(9, rows, units=20_000)
    known = sp.SurpyvalData(**data)
    assert direct.solve_offset(sp.LogNormal, known) is None
    ages = sample(9, "failures", units=20_000)
    assert fitted(ages).optimizer == "direct"


def test_a_bootstraps_refits_are_searched_for(monkeypatch):
    data = sample(10, "running", units=20)
    model, asked = fitted(data), []
    peaks = direct._peaks
    monkeypatch.setattr(
        direct, "_peaks", lambda units: asked.append(1) or peaks(units)
    )
    bound = quiet(
        model.param_cb, "mu", method="bootstrap", n_boot=20, random_state=1
    )
    assert np.all(np.isfinite(bound)) and not asked
    assert fitted(data).optimizer == "direct" and asked


def test_a_highest_peak_on_the_first_failure_is_left_to_the_search(
    monkeypatch,
):
    """It is less than 1.5e-8 of the range before it, by the proof."""
    rng = np.random.default_rng([2495, 490])
    near = np.sort(rng.exponential(1e-3, 75))
    x = np.concatenate([near, 5 + rng.exponential(5, 225)])
    data = sp.SurpyvalData(x)
    proven = highest_peak(sp.LogNormal, data)
    assert proven.peaks == 2
    assert x.min() - proven.gamma < 1.5e-8 * np.ptp(x)
    assert direct.solve_offset(sp.LogNormal, data) is None
    model, other = fitted({"x": x}), searched(monkeypatch, {"x": x})
    assert model.maximum == other.maximum
    assert model.log_likelihood == other.log_likelihood

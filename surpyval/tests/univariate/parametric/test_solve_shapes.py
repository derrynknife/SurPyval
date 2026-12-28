"""``fit(..., solve=True)`` of an ExpoWeibull and a GeneralizedGamma
(``docs/proofs/larger_families.rst``)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric import _solved_shapes as shapes
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.utils.no_maximum import NoFiniteMaximumError

pytestmark = pytest.mark.filterwarnings("ignore")

INF = np.inf
FAMILIES = (surv.ExpoWeibull, surv.GeneralizedGamma)
#: Ages whose logs lie evenly about 0: a GeneralizedGamma at Q and one at -Q
#: are as good as each other (``proofs/larger_families``)
TWINS = {
    "xl": [0.5, 2, 0.125, 4, 0.5, 2, 0],
    "xr": [0.5, 2, 0.25, 8, 2, INF, 0.5],
    "n": [5, 5, 1, 1, 2, 10, 10],
}


def sample(seed, mixed=True):
    """60 units, a quarter still running, and with ``mixed`` some seen in an
    interval or only found failed."""
    rng = np.random.default_rng(seed)
    x = 50 * rng.weibull(2, 60)
    end = np.quantile(x, 0.75)
    ran, x = x > end, np.minimum(x, end)
    low, high = x.copy(), np.where(ran, INF, x)
    kind = np.where(ran, 0.5, rng.random(60))
    if mixed:
        low = np.where(kind < 0.3, 0.8 * x, np.where(kind > 0.85, 0.0, low))
        high = np.where(kind < 0.3, 1.2 * x, high)
    return {"xl": low, "xr": high}


@pytest.mark.parametrize("mixed", [False, True], ids=["running", "mixed"])
@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_it_is_the_fit_of_a_search_and_proven(dist, mixed):
    data = sample(1, mixed)
    searched, model = dist.fit(**data), dist.fit(**data, solve=True)
    assert searched.maximum == "not proven"
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.optimizer == DIRECT
    assert model.params == pytest.approx(searched.params, rel=1e-3)
    assert model.neg_ll() <= searched.neg_ll() + 1e-8
    assert model.covariance() == pytest.approx(searched.covariance(), rel=1e-2)
    check = model.solution.check()
    assert check.status == "proven"
    assert check.theorem.startswith("proofs/larger_families: Theorem")


@pytest.mark.parametrize("seed", range(20, 26))
def test_no_search_is_higher(seed):
    dist = FAMILIES[seed % 2]
    data = sample(seed)
    searched, model = dist.fit(**data), dist.fit(**data, solve=True)
    assert model.neg_ll() <= searched.neg_ll() + 1e-6
    if model.optimizer != DIRECT:
        assert np.array_equal(model.params, searched.params)
        assert model.maximum == searched.maximum


def test_two_answers_as_good_as_each_other_are_both_given():
    model = surv.GeneralizedGamma.fit(**TWINS, solve=True)
    assert model.maximum == "verified"
    first, second, third = model.solution.optima
    assert second.below_best == pytest.approx(0.0, abs=1e-9)
    # (the one with the larger Q first, whatever the last digits say)
    assert first.params[2] > 0
    assert first.params == pytest.approx(second.params * [-1, 1, -1], rel=1e-4)
    # (and a lower one between them, which is shown to be a peak)
    assert abs(third.params[2]) < 1e-3
    assert third.below_best == pytest.approx(0.113389, rel=1e-4)


def test_the_higher_of_two_peaks_is_given_however_large_the_counts():
    # Two peaks 3.7e-4 apart in a log-likelihood of a million: the one with
    # the larger shape is the lower
    low = [0, 1.3445398659609318, 5.361005606679537, 0, 0.5193933099439848]
    low += [0, 0.9860799550297237, 1.2240494141779494, 0.6269068296564299]
    low += [0, 0, 3.129669123072525, 4.49674142727539]
    high = [0.3080963187207643, 1.3445398659609318, INF, 0.08533833335362205]
    high += [0.7807663640442486, 1.5429494269809867, 0.9860799550297237, INF]
    high += [0.6269068296564299, 2.3381194621185095, 0.30782136972144103]
    high += [56.48248509520357, 4.49674142727539]
    n = [117000, 9041, 72086, 3015, 47882, 60000, 39000, 24384, 93381, 90000]
    n += [92749, 114000, 74271]
    model = surv.ExpoWeibull.fit(xl=low, xr=high, n=n, solve=True)
    assert model.maximum == "verified"
    assert model.params[2] == pytest.approx(0.0177359, rel=1e-4)
    first, second = model.solution.optima
    assert first.below_best == 0.0
    # (3.70e-4 in 50 digits)
    assert second.below_best == pytest.approx(3.70e-4, rel=1e-2)


def test_a_climb_that_stops_on_a_level_stretch_is_no_peak():
    # Towards a mu of 0 the curve is level to rounding: a hump of the grid's
    # values there is the rounding's
    data = surv.SurpyvalData(**sample(1), n=np.full(60, 10_000))
    rows = shapes.rows_of(surv.ExpoWeibull, data).rows
    kind = shapes._family(surv.ExpoWeibull)
    x = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
    with np.errstate(all="ignore"):
        start = (0.0, 1.0, float(np.mean(x)))
        top = shapes._climbed(kind, rows, start, np.array([-15.0]))
        far = -15.0, float(top.rho[0]), float(top.a[0])
        value, at, is_top = shapes._polished(kind, rows, far, 0.1)
        best, there, peak = shapes._polished(kind, rows, start, 0.1)
    assert peak and best >= value - 1e-6
    assert not is_top or at[0] == pytest.approx(there[0], abs=1e-3)


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_with_less_work_a_wider_gap_is_shown(dist, monkeypatch):
    # (enough for a ceiling, and not for one within 1e-6)
    data = surv.SurpyvalData(**sample(1))
    whole = shapes.solve(dist, data)
    monkeypatch.setattr(shapes, "_SHAPES", shapes._family(dist).take[0] - 1)
    found = shapes.solve(dist, data)
    assert whole.ended and not found.ended
    assert "work" in found.why and 1e-6 < found.gap <= 1e-4
    # (and with next to none nothing is asked for)
    monkeypatch.setattr(shapes, "_SHAPES", 1)
    found = shapes.solve(dist, data)
    assert found.looks == 0 and found.gap == INF


def test_many_ages_are_looked_at_as_fewer_rows_first():
    rng = np.random.default_rng(3)
    x = 50 * rng.weibull(2, 3000)
    data = {"x": x, "c": (rng.random(3000) < 0.3).astype(int)}
    rows = shapes.rows_of(surv.ExpoWeibull, surv.SurpyvalData(**data))[0]
    few = shapes._condensed(rows)
    assert len(few.x) == shapes._ENOUGH and len(few.r) == len(rows.r)
    assert few.units == pytest.approx(rows.units)
    assert np.sum(few.n_x * few.x) == pytest.approx(np.sum(rows.n_x * rows.x))
    searched = surv.ExpoWeibull.fit(**data)
    model = surv.ExpoWeibull.fit(**data, solve=True)
    assert model.maximum == "verified"
    assert model.neg_ll() <= searched.neg_ll() + 1e-7


@pytest.mark.filterwarnings("default")
def test_with_no_best_answer_shown_it_is_the_fit_of_a_search():
    # A peak below the best limit
    rng = np.random.default_rng(7)
    x = 50 * rng.weibull(rng.choice([0.8, 2, 4]), 60)
    if rng.random() < 0.3:
        x[:20] *= 5
    c = (x > np.quantile(x, 0.75)).astype(int)
    x = np.minimum(x, np.quantile(x, 0.75))
    k = rng.random(60)
    low, high = x.copy(), np.where(c == 1, INF, x)
    ranged, found = (c == 0) & (k < 0.3), (c == 0) & (k > 0.85)
    low[ranged], high[ranged], low[found] = 0.8 * x[ranged], 1.2 * x[ranged], 0
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        searched = surv.ExpoWeibull.fit(xl=low, xr=high)
    with pytest.warns(UserWarning, match="that an ExpoWeibull comes near to"):
        model = surv.ExpoWeibull.fit(xl=low, xr=high, solve=True)
    assert model.maximum == searched.maximum == "local maximum"
    assert np.array_equal(model.params, searched.params)
    assert model.optimizer == searched.optimizer


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
@pytest.mark.parametrize(
    "given",
    [
        {"tr": 200.0},
        {"tl": 0.5},
        {"offset": True},
        {"lfp": True},
        {"w": np.linspace(1, 2, 12)},
        {"how": "MPS"},
    ],
    ids=lambda given: next(iter(given)),
)
def test_what_is_not_covered_is_refused(dist, given):
    x = 1 + np.random.default_rng(1).weibull(2, 12)
    with pytest.raises(ValueError, match="no solved method for an? "):
        dist.fit(x, c=[0] * 10 + [1] * 2, solve=True, **given)


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_data_without_a_best_answer_are_refused_as_ever(dist):
    with pytest.raises(NoFiniteMaximumError):
        dist.fit([3, 4, 7], solve=True)


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_watched_from_new_is_no_truncation(dist):
    model = dist.fit(**sample(1), solve=True)
    same = dist.fit(**sample(1), tl=0, tr=INF, solve=True)
    assert same.maximum == "verified"
    np.testing.assert_allclose(same.params, model.params, rtol=1e-9)


def test_an_answer_out_of_a_ceiling_it_did_not_reach(monkeypatch):
    # With next to no work allowed the best found stays, without a proof
    monkeypatch.setattr(shapes, "_SHAPES", 1)
    data = sample(1)
    found = shapes.solve(surv.ExpoWeibull, surv.SurpyvalData(**data))
    assert found.exists and not found.ended and found.why
    model = surv.ExpoWeibull.fit(**data, solve=True)
    assert model.maximum == "not proven" and model.maximum_gap is None


def test_a_saved_model_keeps_what_it_said():
    model = surv.GeneralizedGamma.fit(**sample(1), solve=True)
    again = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "verified" and again.optimizer == DIRECT
    assert again.maximum_gap == model.maximum_gap


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_a_function_of_ones_own_is_named(dist, monkeypatch):
    own = dist.log_df
    monkeypatch.setattr(
        dist, "log_df", lambda x, *params: 1.05 * own(x, *params)
    )
    with pytest.raises(ValueError, match="one of its functions .* replaced"):
        dist.fit(**sample(1), solve=True)

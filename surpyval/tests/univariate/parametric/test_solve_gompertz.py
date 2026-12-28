"""``Gompertz.fit(..., solve=True)``: the best answer over every shape, below 0
and above (``docs/proofs/solved_gompertz.rst``)."""

import json

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric._existence import curve_check
from surpyval.univariate.parametric.fitters import _curve_ceiling as ceiling
from surpyval.univariate.parametric.fitters import _one_curve
from surpyval.univariate.parametric.fitters import solved_peaks as peaks
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.utils.no_maximum import NoFiniteMaximumError

from .test_solve import by_chance, of_rows

pytestmark = pytest.mark.filterwarnings("ignore")

INF = np.inf
Gompertz = surv.Gompertz

#: Two peaks, the higher where the hazard falls (``proofs/truncated``,
#: Theorem 9a)
TWO = [
    *((5, 5, 2, 9, 2), (3, 3, 2, 9, 3), (4, 4, 2, 5, 3), (1, 1, 0, 5, 1)),
    *((2, 6, 2, INF, 1), (5, INF, 0, INF, 3)),
]
#: And where it rises (``proofs/gamma_beta_gompertz``, Theorem 8)
RISES = {"x": [1, 5, 30, 100], "c": [1, -1, 1, -1], "n": [50, 10, 100, 10]}
#: Found failed and still running, both from the age 2 on, and two rows from
#: an earlier age, one found failed in a window that ends
AT_ENTRY = [
    *((2, 4, 2, INF, 6), (2, 3, 2, INF, 5), (3, INF, 2, INF, 9)),
    *((0, 3, 0, 5, 2), (1, 2, 1, INF, 3)),
]


def solved(data):
    return peaks.solve(Gompertz, surv.SurpyvalData(**data))


def sides_of(data):
    curve = peaks.solvable(Gompertz, surv.SurpyvalData(**data))
    return curve, None if curve is None else peaks._Sides(curve)


def test_the_best_of_two_peaks_has_a_hazard_that_falls():
    model = Gompertz.fit(**of_rows(TWO), solve=True)
    assert model.optimizer == DIRECT
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.params == pytest.approx([-0.2512687351, 0.1092323291])
    first, second = model.solution.optima
    assert first.below_best == 0
    assert second.params == pytest.approx([0.59463864, 0.034764637], rel=1e-6)
    searched = Gompertz.fit(**of_rows(TWO))
    assert model.neg_ll() == pytest.approx(searched.neg_ll(), abs=1e-9)
    assert model.covariance() == pytest.approx(searched.covariance(), rel=1e-4)


def test_the_best_of_two_peaks_has_a_hazard_that_rises():
    model = Gompertz.fit(**RISES, solve=True)
    assert model.maximum == "verified"
    assert model.params == pytest.approx([0.0361855268, 0.00228715083])
    searched = Gompertz.fit(**RISES)
    assert model.covariance() == pytest.approx(searched.covariance(), rel=1e-4)


def test_its_check_names_its_page():
    model = Gompertz.fit(**of_rows(TWO), solve=True)
    check = model.maximum_check()
    assert check.status == "proven"
    assert check.theorem.startswith("proofs/solved_gompertz: Theorem 1")
    assert curve_check(Gompertz.fit(**of_rows(TWO))).status == "proven"


@pytest.mark.parametrize("seed", range(400, 424))
def test_no_search_is_higher(seed):
    data = by_chance(seed)
    try:
        model = Gompertz.fit(**data, solve=True)
    except NoFiniteMaximumError:
        with pytest.raises(NoFiniteMaximumError):
            Gompertz.fit(**data)
        return
    searched = Gompertz.fit(**data)
    assert model.neg_ll() <= searched.neg_ll() + 2e-5
    if model.maximum == "verified":
        assert model.neg_ll() <= searched.neg_ll() + 1e-6


@pytest.mark.parametrize("sign", [-1, 1])
def test_a_law_and_its_mirror_have_both_signs(sign):
    # (enough units for the sign of the shape to be that of the law)
    age = np.linspace(0.02, 0.98, 60)
    x = np.log1p(-sign * 0.2 * np.log1p(-age) / 0.25) / (sign * 0.2)
    keep = np.isfinite(x) & (x < 8)
    c = np.where(np.arange(60) % 3 == 0, -1, 0)
    data = {"x": np.where(keep, x, 8.0), "c": np.where(keep, c, 1)}
    model = Gompertz.fit(**data, solve=True)
    assert model.maximum == "verified"
    assert np.sign(model.params[0]) == sign


def test_a_shape_next_to_0_is_like_any_other():
    # Exponential ages, whose best shape is close to 0, and a weight that
    # takes it through 0
    x, c = [1.0, 2.0, 3.0, 5.0, 8.0], [0, -1, 0, 1, 0]
    shapes = []
    for w in np.linspace(0.5, 3.0, 9):
        given = {"x": x, "c": c, "w": [w, 1.0, 1.0, 1.0, 1.0]}
        model = Gompertz.fit(**given, solve=True)
        assert model.maximum == "verified"
        shapes.append(model.params[0])
    assert shapes[0] > 0 > shapes[-1]
    assert np.all(np.diff(shapes) < 0) and np.max(-np.diff(shapes)) < 0.1


def test_no_value_is_above_a_ceiling_nor_a_slope_outside_its_range():
    rng = np.random.default_rng(7)
    looked = 0
    for seed in range(40):
        try:
            data = by_chance(seed)
            curve, sides = sides_of(data)
        except ValueError:
            continue
        limit = None
        if curve is not None:
            limit = peaks._the_limit(Gompertz, surv.SurpyvalData(**data))
        if limit is None:
            continue
        pieces = peaks._Pieces(sides, limit, peaks._Work(len(curve.n), INF))
        lo = np.sinh(rng.uniform(-6, 6, 16))
        hi = lo + rng.exponential(0.1, 16) * np.maximum(1, np.abs(lo))
        hi = np.where((lo < 0) & (hi > 0), 0.0, hi)
        # (and the two that end at 0)
        lo, hi = np.append(lo, [0.0, -0.2]), np.append(hi, [0.2, 0.0])
        with np.errstate(all="ignore"):
            top, over = pieces.over(lo, hi, -INF), sides.slopes(lo, hi).slope
            for part in np.linspace(0, 1, 5):
                b = lo + part * (hi - lo)
                along = _one_curve.follow(curve, b)
                size = 1e-9 * (1 + np.abs(along.value))
                assert np.all(along.value <= top + size)
                # The slope of the curve, by its values at the best rate
                known = np.isfinite(along.log_k) & (np.abs(b) < 50)
                k = np.where(known, along.log_k, 0.0)
                step = 1e-5 * np.maximum(1, np.abs(b))
                up, down = (
                    _one_curve.likelihood(curve, b + to, k)
                    for to in (step, -step)
                )
                slope = (up - down) / (2 * step)
                off = 1e-4 * (1 + np.abs(slope))
                known &= np.isfinite(over.lo)
                assert np.all((slope >= over.lo - off)[known])
                assert np.all((slope <= over.hi + off)[known])
        looked += int(np.sum(np.isfinite(top)))
    assert looked > 300


def entered(seed):
    """Units found failed since their entry and others still running, that
    entered at a few ages, some in windows that end."""
    rng = np.random.default_rng(seed)
    many = int(rng.integers(3, 9))
    tl = rng.choice([0.0, 1.0, 2.0, 3.0], many)
    span = rng.exponential(3, many) + 0.1
    failed = rng.random(many) < 0.5
    shut = failed & (rng.random(many) < 0.4)
    low = np.where(failed, tl, tl + span)
    high = np.where(failed, tl + span, INF)
    tr = np.where(shut, tl + 2 * span, INF)
    n = rng.integers(1, 20, many)
    return {"xl": low, "xr": high, "tl": tl, "tr": tr, "n": n}


def test_no_falling_hazard_is_above_its_bound():
    looked = 0
    for seed in range(120):
        data = by_chance(seed) if seed % 2 else entered(seed)
        try:
            curve, sides = sides_of(data)
        except ValueError:
            continue
        if curve is None:
            continue
        for B in (4.0, 30.0, 500.0, 1e4):
            bound = peaks._from_below(sides.down, B)
            b = -B * np.geomspace(1, 50, 20)
            value = _one_curve.follow(curve, b).value
            size = 1e-9 * (1 + np.abs(value))
            assert np.all(value <= bound + size)
            looked += np.isfinite(bound)
    assert looked > 200


def test_the_bound_tends_to_the_limit_of_failure_at_entry_or_never():
    # The last units found failed entered at 2, as the first still running
    # did: 11 beside 9. The first age says nothing of either.
    curve, sides = sides_of(of_rows(AT_ENTRY))
    split = 11 * np.log(11 / 20) + 9 * np.log(9 / 20)
    bound = peaks._from_below(sides.down, 1e4)
    assert bound == pytest.approx(split, abs=1e-9)
    assert ceiling._falling(sides.down, 1e4) == 0
    # A unit that ran from 1 on beside one that failed after 2: no such law
    late = [*AT_ENTRY, (3, INF, 1, INF, 1)]
    curve, sides = sides_of(of_rows(late))
    assert peaks._from_below(sides.down, 1e4) < -500
    found = solved(of_rows(late))
    assert found.ended and found.exists


def test_where_a_limit_explains_every_row_there_is_no_answer():
    # (all that failed entered before those that still run)
    data = of_rows([(0, 4, 0, INF, 4), (1, 3, 1, INF, 1), (5, INF, 2, INF, 5)])
    found = solved(data)
    assert not found.exists and found.limit == 0 and found.gap == 0
    with pytest.raises(NoFiniteMaximumError) as plain:
        Gompertz.fit(**data)
    with pytest.raises(NoFiniteMaximumError) as other:
        Gompertz.fit(**data, solve=True)
    assert str(plain.value) == str(other.value)


def test_a_limit_that_is_higher_leaves_the_fit_of_the_search():
    data = {
        "x": [3, 4, 5, 7],
        "c": [0, -1, 1, 0],
        "tl": [0, 1, 2, 3],
        "tr": [9, 10, INF, 20],
    }
    found = solved(data)
    assert found.ended and not found.exists and found.gap <= 1e-6
    searched = Gompertz.fit(**data)
    with pytest.warns(UserWarning, match="above the best law that"):
        model = Gompertz.fit(**data, solve=True)
    assert np.array_equal(model.params, searched.params)
    assert model.maximum == searched.maximum == "local maximum"


def test_a_rate_out_of_the_range_of_the_numbers_is_said():
    # (the rate is that at the age 0: here about e^750)
    rows = np.array(TWO, dtype=float)
    rows[:, :4] += 3000.0
    with pytest.warns(UserWarning, match="measure the ages from the first"):
        model = Gompertz.fit(**of_rows(rows), solve=True)
    assert model.maximum != "verified"
    # (from the first entry on, as it says, and from 100 before it)
    for later in (3000.0, 2900.0):
        moved = rows - np.array([later] * 4 + [0.0])
        model = Gompertz.fit(**of_rows(moved), solve=True)
        assert model.maximum == "verified"
        assert model.params[0] == pytest.approx(-0.2512687351, rel=1e-8)


def test_a_rate_with_few_digits_left_is_out_of_range_too():
    # The best has a rate of 5.9e-323 at the age 0, from which some were seen
    at = 320.0833563081869
    windows = [
        *((0.0, INF, 108, 80), (306.65734356799567, 330.5918128062634, 8, 2)),
        (250.42937126543214, 729.313088729663, 73, 3),
        (319.2525510407419, 326.4511761790731, 45, 31),
        (292.1394047905274, 499.8720029042244, 4, 19),
    ]
    rows = []
    for tl, tr, failed, running in windows:
        rows += [(tl, at, tl, tr, failed), (at, tr, tl, tr, running)]
    found = solved(of_rows(rows))
    assert found.why == peaks._OUT_OF_RANGE and not found.exists
    with pytest.warns(UserWarning, match="seen from the age 0 .* another mod"):
        Gompertz.fit(**of_rows(rows), solve=True)


@pytest.mark.parametrize("unit", [1e-9, 1e6])
def test_it_is_the_same_in_any_unit(unit):
    rows = np.array(TWO, dtype=float)
    rows[:, :4] *= unit
    model = Gompertz.fit(**of_rows(rows), solve=True)
    expected = np.array([-0.2512687351, 0.1092323291]) / unit
    assert model.params == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(
    "given",
    [
        {"offset": True},
        {"lfp": True, "c": [0, 0, 1, 1]},
        {"fixed": {"shape": 0.2}, "tr": 9, "c": [0, -1, 0, 0]},
        {"hr": 2.0, "tr": 9},
        {"how": "MSE"},
    ],
    ids=str,
)
def test_what_only_a_search_finds_is_refused(given):
    with pytest.raises(ValueError, match="no solved method.*Leave `solve`"):
        Gompertz.fit([1, 2.5, 3, 4], solve=True, **given)


def test_one_solved_anyway_is_the_same():
    x, c = [1, 2.5, 3, 4], [0, 0, 0, 1]
    one, other = Gompertz.fit(x, c=c), Gompertz.fit(x, c=c, solve=True)
    assert np.array_equal(one.params, other.params)
    assert one.optimizer == other.optimizer == DIRECT


def test_weights_and_a_saved_model():
    data = {**of_rows(TWO), "w": [1.0, 2.0, 0.5, 1.5, 1.0, 2.0]}
    model, searched = Gompertz.fit(**data, solve=True), Gompertz.fit(**data)
    assert model.maximum == "verified"
    assert model.standard_errors() == pytest.approx(
        searched.standard_errors(), rel=1e-3
    )
    again = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "verified" and again.optimizer == DIRECT
    assert again.maximum_gap == model.maximum_gap

"""How far the lines of a probability plot reach over all the most likely
Turnbull curves: ``fit(..., how="MPP", heuristic="Turnbull", solve=True)``
(Theorems 47 to 49 of ``docs/proofs/nonparametric.rst``)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.nonparametric import _curve_range
from surpyval.univariate.parametric.fitters import line_range

inf = np.inf

#: 55 units watched from 0, 82 from 4 and 68 from 7.5
LOOKS = dict(
    x=[12.5, 12.5, [4, 6.5], 6.5, [7.5, 8.5], 8.5],
    c=[-1, 1, 2, 1, 2, 1],
    n=[50, 5, 12, 70, 12, 56],
    tl=[0, 0, 4, 4, 7.5, 7.5],
)
#: The same, read from the last age to the first
TURNED = dict(
    xl=[12.5, 0, 18.5, 0, 16.5, 0],
    xr=[25, 12.5, 21, 18.5, 17.5, 16.5],
    tr=[25, 25, 21, 21, 17.5, 17.5],
    n=LOOKS["n"],
)
AGES = np.array([4, 6.5, 7.5, 8.5, 12.5])


def solved(family, data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(surv, family).fit(
            **data, how="MPP", heuristic="Turnbull", solve=True, **options
        )


def best_curves_of_looks(many):
    """The survival at ``AGES`` of a grid of the best curves, by hand: S(12.5)
    is 5/55, S(6.5) / S(4) = 70/82 and S(8.5) / S(7.5) = 56/68."""
    a, b, last = 70 / 82, 56 / 68, 5 / 55
    near = np.geomspace(1e-12, 1, many)
    fall = np.append(near, 1 - near[:-1])
    first = np.exp(np.log(last / (a * b)) * fall)
    for s in first[first < 1]:
        low, high = last / b, a * s
        then = low * (high / low) ** np.append(0.0, fall)
        for v in then:
            yield np.array([s, a * s, v, b * v, last])


@pytest.mark.parametrize(
    "family", ["Weibull", "Normal", "GumbelLEV", "LogLogistic"]
)
def test_against_a_grid_of_the_best_curves(family):
    dist = getattr(surv, family)
    lines = []
    for S in best_curves_of_looks(60):
        x, y = dist.mpp_x_transform(AGES), dist.mpp_y_transform(1 - S)
        lines.append(dist.unpack_rr(np.polyfit(x, y, 1), "y"))
    lines = np.array(lines)
    found = solved(family, LOOKS).solution.range()
    assert np.all(lines >= found["at_least"].to_numpy() * (1 - 1e-9) - 1e-4)
    assert np.all(lines <= found["at_most"].to_numpy() * (1 + 1e-9) + 1e-4)
    # The ends that a curve is at are met by the grid
    for end, far, reached in (
        ("lower", lines.min(axis=0), "lower_reached"),
        ("upper", lines.max(axis=0), "upper_reached"),
    ):
        there = found[reached].to_numpy()
        np.testing.assert_allclose(
            far[there], found[end].to_numpy()[there], rtol=0.02
        )


def test_the_weibull_and_its_words():
    with pytest.warns(UserWarning, match="do not settle the line") as caught:
        model = surv.Weibull.fit(
            **LOOKS, how="MPP", heuristic="Turnbull", solve=True
        )
    said = " ".join(str(w.message) for w in caught)
    assert "next to no failures at 4" in said
    assert "beta has no upper limit" in said
    found = model.solution.range()
    assert found.loc["beta", "upper"] == inf
    assert found.loc["beta", "lower"] == pytest.approx(0.14973, abs=1e-5)
    assert found.loc["alpha", "upper"] == pytest.approx(10.608, abs=1e-3)
    low, high = found["lower"].to_numpy(), found["upper"].to_numpy()
    assert np.all((low < model.params) & (model.params < high))
    assert "do not settle the line" in repr(model)
    assert model.maximum_check().status == "not known"


@pytest.mark.parametrize("family", ["Gumbel", "GumbelLEV", "Weibull"])
def test_right_truncation_against_a_grid(family):
    """Read from the last age on, what outlives an age has failed by it: the
    chances at 21, 18.5, 17.5, 16.5 and 12.5 are the survivals at 4 to 12.5."""
    dist = getattr(surv, family)
    x = dist.mpp_x_transform(25 - np.array([4, 6.5, 7.5, 8.5, 12.5]))
    lines = np.array(
        [
            dist.unpack_rr(np.polyfit(x, dist.mpp_y_transform(S), 1), "y")
            for S in best_curves_of_looks(60)
        ]
    )
    found = solved(family, TURNED).solution.range()
    assert np.all(lines >= found["at_least"].to_numpy() * (1 - 1e-9) - 1e-4)
    assert np.all(lines <= found["at_most"].to_numpy() * (1 + 1e-9) + 1e-4)
    for end, far, reached in (
        ("lower", lines.min(axis=0), "lower_reached"),
        ("upper", lines.max(axis=0), "upper_reached"),
    ):
        there = found[reached].to_numpy()
        np.testing.assert_allclose(
            far[there], found[end].to_numpy()[there], rtol=0.02
        )


def points(data):
    x, c, n, t = surv.xcnt_handler(**data)
    data = {"x": x, "c": c, "n": n, "t": t}
    out, _ = _curve_range.best_one(data)
    return data, out


def test_the_curve_that_stands_for_all():
    """It does not depend on where a search stopped, and is the most likely
    one with two more units at each age."""
    data, out = points(LOOKS)
    curves, u = line_range.curves_to_draw(
        _curve_range.curves_of(data, out), out["bounds"]
    )
    np.testing.assert_array_equal(curves.ages, AGES)
    for S in list(best_curves_of_looks(6))[::3]:
        fall = np.append(1.0, S)
        at = np.searchsorted(AGES, out["x"], side="right")
        other = dict(out, R=fall[at])
        _, v = line_range.curves_to_draw(
            _curve_range.curves_of(data, other), out["bounds"]
        )
        np.testing.assert_allclose(v, u, rtol=1e-7)

    def extra(S):
        step = -np.diff(np.log(np.append(1.0, S)))
        with np.errstate(divide="ignore"):
            return np.sum(np.log(-np.expm1(-step)) - step)

    own = extra(np.exp(-curves.V @ u))
    assert all(extra(S) <= own + 1e-9 for S in best_curves_of_looks(12))


def test_a_free_stretch():
    """Nothing is known of the units between 3 and 4: the curve that stands
    for all has half of those alive fail there."""
    data = dict(x=[2, 3, 5, 6, 7], c=[0, 1, 0, 0, 1], tl=[0, 0, 4, 4, 4])
    model = solved("Weibull", data)
    S = np.array([0.5, 0.25, 0.25 * 2 / 3, 0.25 / 3])
    line = np.polyfit(np.log([2, 4, 5, 6]), np.log(-np.log(S)), 1)
    assert model.beta == pytest.approx(line[0], abs=1e-9)
    found = model.solution.range()
    assert found.loc["beta", "upper"] == inf
    with pytest.warns(UserWarning, match="next to no survivors past 4"):
        surv.Weibull.fit(**data, how="MPP", heuristic="Turnbull", solve=True)


def test_one_best_curve():
    data = dict(x=[2, 3, 3, 4, 5, 6], tl=[0, 0, 1, 1, 2, 2])
    model = solved("Weibull", data)
    plain = surv.Weibull.fit(**data, how="MPP", heuristic="Turnbull")
    np.testing.assert_array_equal(model.params, plain.params)
    found = model.solution.range()
    np.testing.assert_array_equal(found["lower"], model.params)
    np.testing.assert_array_equal(found["upper"], model.params)
    assert "one best curve" in repr(model)
    assert "Range" not in repr(plain)


@pytest.mark.parametrize("with_data", [True, False])
def test_it_is_saved(with_data):
    for data in (LOOKS, dict(x=[2, 3, 4, 6], tl=[0, 0, 1, 1])):
        model = solved("Weibull", data)
        saved = json.dumps(model.to_dict(with_data), allow_nan=False)
        back = surv.from_dict(json.loads(saved))
        assert back.solution.range().equals(model.solution.range())
        assert repr(back) == repr(model)


def test_what_is_refused():
    plot = dict(how="MPP", heuristic="Turnbull")
    with pytest.raises(ValueError, match="or solve=True, which gives"):
        surv.Weibull.fit(**LOOKS, **plot)
    with pytest.raises(ValueError, match="Use rr='y'"):
        solved("Weibull", LOOKS, rr="x")
    with pytest.raises(ValueError, match="Leave on_d_is_0 out"):
        solved("Weibull", LOOKS, on_d_is_0=True)
    with pytest.raises(ValueError, match="'Kaplan-Meier'"):
        solved("Weibull", LOOKS, turnbull_estimator="Nelson-Aalen")
    with pytest.raises(ValueError, match="worked out for Weibull"):
        solved("Rayleigh", LOOKS)
    apart = dict(x=[2, 3, 5, 6, 7], tl=[0, 0, 4, 4, 4], tr=[3.5] * 2 + [9] * 3)
    with pytest.raises(ValueError, match="any share of the failures"):
        solved("Weibull", apart)
    # A Turnbull curve has a range at ages, and a line none
    model = solved("Weibull", LOOKS)
    with pytest.raises(ValueError, match="Leave `at` out"):
        model.solution.range(at=3)
    # Neither do the data settle the line of a resample
    for method in (None, "bootstrap"):
        with pytest.raises(ValueError, match="do not settle the line"):
            model.cb([3], method=method)
    with pytest.raises(ValueError, match="do not settle the line"):
        model.bootstrap(n_boot=5, random_state=1)


@pytest.mark.parametrize("family", sorted(line_range._FAMILIES))
def test_the_heights_on_the_paper(family):
    """Theorem 47: as the family's own, concave, with their slope."""
    dist = getattr(surv, family)
    H = np.geomspace(1e-6, 30, 400)
    for back in (False, True):
        paper = line_range._FAMILIES[family][int(back)]()
        y = paper.height(H)
        near = (H > 1e-3) & (H < 15)
        F = np.exp(-H) if back else -np.expm1(-H)
        own = dist.mpp_y_transform(F[near]) * (-1 if back else 1)
        np.testing.assert_allclose(y[near], own, rtol=1e-6, atol=1e-8)
        rise = np.diff(y) / np.diff(H)
        slope = paper.slope(H)
        assert np.all(rise <= slope[:-1] * (1 + 1e-9))
        assert np.all(rise >= slope[1:] * (1 - 1e-9))
        assert np.all(slope >= paper.far)


def a_search(family="Weibull"):
    data, out = points(LOOKS)
    curves, u = line_range.curves_to_draw(
        _curve_range.curves_of(data, out), out["bounds"]
    )
    dist = getattr(surv, family)
    x = dist.mpp_x_transform(curves.ages)
    paper = line_range._FAMILIES[family][0]()
    return line_range._Search(curves, x, paper, u)


@pytest.mark.parametrize("family", ["Weibull", "Logistic"])
def test_the_bound_of_a_box(family):
    """Theorem 49 (a): no best curve in a box is above its bound."""
    search = a_search(family)
    hazards = -np.log(np.array(list(best_curves_of_looks(25))))
    rng = np.random.default_rng(5)
    told = 0
    for _ in range(40):
        H = hazards[rng.integers(len(hazards))]
        low = np.where(rng.random(5) < 0.3, 0.0, H * rng.uniform(0.3, 1, 5))
        high = H * rng.uniform(1, 3, 5)
        box = line_range._Box(
            np.maximum.accumulate(np.maximum(low, search.box.low)),
            np.minimum.accumulate(np.minimum(high, search.box.high)[::-1])[
                ::-1
            ],
        )
        # (relative: the heights are as the logs of these)
        inside = np.all(
            (hazards >= box.low * (1 - 1e-9))
            & (hazards <= box.high * (1 + 1e-9)),
            axis=1,
        )
        c = rng.normal(size=5)
        search.programs = 0
        bound = search._relaxed(c, box, -inf)[0]
        with np.errstate(divide="ignore"):
            values = search.paper.height(hazards[inside]) @ c
        if len(values):
            told += 1
            assert bound >= values.max() - 1e-6
    assert told > 20


def test_a_search_that_runs_out_gives_a_bracket(monkeypatch):
    whole = solved("Weibull", LOOKS).solution.range()
    monkeypatch.setattr(line_range, "MOST_PROGRAMS", 3)
    found = solved("Weibull", LOOKS).solution.range()
    assert np.all(found["at_least"] <= whole["lower"] * (1 + 1e-9))
    assert np.all(found["at_most"] >= whole["upper"] * (1 - 1e-9))
    assert found.loc["alpha", "at_most"] > found.loc["alpha", "upper"] * 1.01


def test_a_solver_that_calls_a_box_empty_is_not_believed():
    """50 units of a life test. The survival at 5.9 is open from 0.5 to 0.92,
    and the linear program of the first box, which is tight to the last digit
    at the other ages, was called infeasible: the range then had no width."""
    rng, grid = np.random.default_rng(2), 0.05
    life = 10 * rng.weibull(2, 150)
    entry = np.round(rng.uniform(0, 8, 150) / grid) * grid
    here = life > entry
    life, entry = life[here][:50], entry[here][:50]
    steps = np.round(rng.uniform(0.5, 5, len(entry)) / grid)
    look = entry + np.maximum(steps, 1) * grid
    failed = life <= look
    data = dict(
        x=[[a, b] if f else [b, b] for a, b, f in zip(entry, look, failed)],
        c=np.where(failed, 2, 1),
        tl=entry,
    )
    found = solved("Weibull", data).solution.range()
    curves, own = line_range.curves_to_draw(
        *(lambda d, out: (_curve_range.curves_of(d, out), out["bounds"]))(
            *points(data)
        )
    )
    H = curves.V @ own
    k = int(np.flatnonzero(np.isclose(curves.ages, 5.9))[0])
    lines = []
    for S in (0.5 + 1e-9, 0.7, 0.9238):
        other = H.copy()
        other[k] = -np.log(S)
        x, y = np.log(curves.ages), np.log(other)
        lines.append(surv.Weibull.unpack_rr(np.polyfit(x, y, 1), "y"))
    lines = np.array(lines)
    assert np.ptp(lines[:, 1]) > 0.1
    assert np.all(lines >= found["at_least"].to_numpy() - 1e-9)
    assert np.all(lines <= found["at_most"].to_numpy() + 1e-9)
    search = a_search()
    empty, there = search._is_empty(search.box)
    assert not empty and there is not None
    H = search.box.high[-1]
    nowhere = line_range._Box(search.box.low * 0 + 2 * H, np.full(5, 3 * H))
    assert search._is_empty(nowhere)[0]

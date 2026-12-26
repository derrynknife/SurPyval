"""The proof that a BetaGeometric fit of counts seen through windows is the
maximum (``_beta_geometric_windows``): each of its steps against a reference
of its own, and the whole against a separate search."""

import warnings
from fractions import Fraction
from math import log

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _beta_geometric_windows as bgw
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf


def sample(rng, size):
    """``(first, last, low, high, n)`` of ``y = k - 1`` and of its window for
    the rows of a sample, and the same as data."""
    low = np.where(rng.random(size) < 0.4, rng.integers(1, 5, size), 0)
    high = np.where(
        rng.random(size) < 0.6, low + rng.integers(2, 20, size), INF
    )
    y = low + rng.geometric(rng.beta(1.5, 3.0, size)) - 1
    y = np.minimum(y, np.where(np.isinf(high), 60, high)).astype(float)
    n = rng.integers(1, 4, size)
    kind = rng.random(size)
    running = (kind < 0.2) & (y + 1 < high)
    early = (kind > 0.2) & (kind < 0.35)
    first = np.where(running, y + 1, np.where(early, low, y))
    last = np.where(running, high, y)
    c = np.where(running, 1, np.where(early, -1, 0))
    data = sp.SurpyvalData(y + 1, c, n, t=np.column_stack([low, high + 1]))
    return (first, last, low, high, n), data


def exact(rows, a, b):
    """The log-likelihood in fractions."""
    a, b = Fraction(a), Fraction(b)
    total = 0.0
    for first, last, low, high, n in zip(*rows):

        def passes(start, stop):
            chance = Fraction(1)
            for j in range(int(start), int(stop)):
                chance *= (b + j) / (a + b + j)
            return chance

        chance = passes(low, first)
        if np.isfinite(last):
            chance *= 1 - passes(first, last + 1)
        if np.isfinite(high):
            chance /= 1 - passes(low, high + 1)
        total += int(n) * (log(chance.numerator) - log(chance.denominator))
    return total


def squares(rows):
    return [bgw._Square(rows, k) for k in range(3)]


def test_the_log_likelihood_is_within_the_rounding_allowed_for():
    rng = np.random.default_rng(1)
    seen = 0
    for _ in range(12):
        sets, data = sample(rng, 6)
        rows = bgw.windowed(data)
        if rows is None:
            continue
        for a, b in np.exp(rng.uniform(-8.0, 12.0, (6, 2))):
            true = exact(sets, a, b)
            k, u, v = bgw._place(a, b)
            square = bgw._Square(rows, k)
            value, off = square.at(u, v)
            assert abs(value[0] - true) <= off[0] + 1e-13 * abs(true)
            # and as a difference of the two functions, written both ways
            for low in (
                square._low(np.column_stack([u, u, v, v])),
                bgw._Most(
                    [np.full((1, len(t)), np.nan) for _, t, _ in rows.sets],
                    np.ones((1, rows.top)),
                ),
            ):
                up, down = (square._convex(s, u, v, low) for s in (1, -1))
                off = bgw.ULPS * bgw._EPS * (up.size + down.size)
                apart = up.value[0] - down.value[0] - true
                assert abs(apart) <= off[0] + 1e-13 * abs(true)
            seen += 1
    assert seen >= 48


def test_the_slopes_are_those_of_the_two_functions():
    rng = np.random.default_rng(2)
    _, data = sample(rng, 20)
    rows = bgw.windowed(data)
    h = 1e-6
    for square in squares(rows):
        for u, v in rng.uniform(-4.0, -0.1, (6, 2)):
            u, v = np.array([u]), np.array([v])
            low = square._low(np.column_stack([u, u, v, v]))
            for sign in (1, -1):
                here = square._convex(sign, u, v, low).slopes[:, 0]
                for i, (du, dv) in enumerate(((h, 0.0), (0.0, h))):
                    up = square._convex(sign, u + du, v + dv, low).value
                    down = square._convex(sign, u - du, v - dv, low).value
                    slope = (up - down)[0] / (2.0 * h)
                    assert abs(slope - here[i]) < 1e-5 * (1.0 + abs(slope))


def test_no_law_in_a_box_is_above_its_ceiling():
    rng = np.random.default_rng(3)
    seen = 0
    for _ in range(40):
        _, data = sample(rng, int(rng.integers(3, 25)))
        rows = bgw.windowed(data)
        if rows is None:
            continue
        for square in squares(rows):
            u1, v1 = np.minimum(rng.uniform(-6.0, 1.0, 2), 0.0)
            u0, v0 = (w - rng.exponential(1.0) for w in (u1, v1))
            boxes = np.array(
                [
                    (u0, u1, v0, v1),
                    (-INF, u1, v0, v1),
                    (u0, u1, -INF, v1),
                    (-INF, u1, -INF, v1),
                ]
            )
            for box, top in zip(boxes, square.ceilings(boxes)[0]):
                near = np.where(
                    np.isinf(box[[0, 2]]),
                    box[[1, 3]] - 15.0 * rng.random(2),
                    box[[0, 2]],
                )
                u, v = (
                    g.ravel()
                    for g in np.meshgrid(
                        np.linspace(near[0], box[1], 9),
                        np.linspace(near[1], box[3], 9),
                    )
                )
                assert np.max(square.at(u, v)[0]) <= top + 1e-10 * abs(top)
                seen += 1
    assert seen > 300


def test_a_small_box_has_a_near_ceiling():
    """The ceilings come down to the likelihood, on an edge too."""
    rng = np.random.default_rng(4)
    _, data = sample(rng, 15)
    rows = bgw.windowed(data)
    for square in squares(rows):
        box = np.array([[-1.001, -1.0, -0.901, -0.9]])
        value = square.at(np.array([-1.0]), np.array([-0.9]))[0]
        assert 0 <= square.ceilings(box)[0] - value < 0.1
    # next to a Geometric
    box = np.array([[-1.0001, -1.0, -INF, -20.0]])
    square = bgw._Square(rows, 1)
    value = square.at(np.array([-1.0]), np.array([-20.0]))[0]
    assert 0 <= square.ceilings(box)[0] - value < 0.1


def test_the_edges_are_limits_of_the_family():
    rng = np.random.default_rng(5)
    for _ in range(10):
        _, data = sample(rng, 8)
        rows = bgw.windowed(data)
        if rows is None:
            continue
        for edge in bgw.edges(rows):
            if edge.log_likelihood < -190.0:
                continue  # (it gives some row no chance)
            t = edge.value
            a, b = {
                "geometric": (1e9 * t, 1e9 * (1.0 - t)),
                "a = 0": (1e-10, t),
                "b = 0": (t, 1e-10),
                "first or never": (1e-10 * (1.0 - t), 1e-10 * t),
            }[edge.kind]
            if min(a, b) <= 0 or not 1e-6 < t < 1e6:
                continue
            near = rows.value(np.array([[a]]), np.array([[b]]))[0][0]
            assert abs(near - edge.log_likelihood) < 1e-4


def test_a_proven_fit_is_the_best_a_search_finds():
    rng = np.random.default_rng(6)
    proven = 0
    for _ in range(12):
        sets, data = sample(rng, 25)
        if bgw.windowed(data) is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.BetaGeometric.fit(data)
        if model.maximum != "verified":
            continue
        proven += 1

        def negative(at):
            return sp.BetaGeometric._neg_ll_func(
                data, *np.exp(at), 0.0, 0.0, 1.0
            )

        best = min(
            minimize(negative, start, method="Nelder-Mead").fun
            for start in ((0.0, 0.0), (2.0, 3.0), (-2.0, -1.0), (4.0, 1.0))
        )
        assert -model._neg_ll >= -best - PROVEN_WITHIN - 1e-9
    assert proven >= 4


@pytest.mark.parametrize(
    "rows",
    [
        # every row allows the first trial of its window
        dict(x=[1, 1, 2, 3], tl=[0, 0, 1, 2], tr=9),
        dict(x=[4, 1, 3], c=[-1, 0, -1], tl=[0, 0, 2], tr=9),
        # units that fail on their first trial, seen only as they failed, and
        # others that never do
        dict(x=[1, 1, 5, 9], c=[0, 0, 1, 1], tr=[4, 5, INF, INF]),
        dict(
            x=[2, 1, 5, 9],
            c=[-1, 0, 1, 1],
            tl=[0, 0, 2, 0],
            tr=[4, 5, INF, INF],
        ),
        # units from the start that may have failed on their first trial, and
        # later ones still running
        dict(x=[1, 2, 1, 6, 9], c=[0, -1, 0, 1, 1], tl=[0, 0, 0, 2, 3]),
    ],
)
def test_data_with_no_best_answer_are_refused(rows):
    with pytest.raises(NoFiniteMaximumError, match="has no maximum"):
        sp.BetaGeometric.fit(**rows)


def test_a_class_of_the_users_own_is_not_the_packages():
    class BetaGeometric_(type(sp.BetaGeometric)):
        def Hf(self, x, *params):
            return sp.BetaGeometric.Hf(x, *params)

    from surpyval.univariate.parametric._maximum_exists import covered

    data = sp.SurpyvalData([3, 3, 4], c=[0, 0, -1], tl=2)
    assert covered(sp.BetaGeometric, data) is not None
    assert covered(BetaGeometric_("BetaGeometric"), data) is None


@pytest.mark.parametrize(
    "rows",
    [
        # a failure past the first trial of its window
        dict(x=[2, 2, 5, 9], c=[0, 0, 1, 1], tr=[4, 5, INF, INF]),
        # one that ends in a window without an end
        dict(x=[1, 1, 5, 9, 1], c=[0, 0, 1, 1, 0], tr=[4, 5, INF, INF, INF]),
        # one that entered late and failed on its next trial
        dict(
            x=[1, 3, 5, 9],
            c=[0, 0, 1, 1],
            tl=[0, 2, 0, 0],
            tr=[4, 5, INF, INF],
        ),
    ],
)
def test_one_unit_otherwise_is_not_said_to_have_none(rows):
    assert bgw.gathers(sp.SurpyvalData(**rows)) == ""


def test_few_failures_are_counted_only_where_no_member_is_above_the_edges():
    model = sp.BetaGeometric.fit([4, 9, 9], [0, 1, 1], tl=[0, 2, 3])
    assert model.maximum == "verified"
    with pytest.raises(NoFiniteMaximumError, match="too few to pin"):
        sp.BetaGeometric.fit([4, 4, 4], tr=9)


@pytest.mark.parametrize(
    "rows, words",
    [
        (dict(x=[2, 3, 5, 9, 1], tl=[1, 1, 1, 1, 0]), "with b = 0"),
        (
            dict(
                x=[1, 4, 1, 6, 9, 9, 3],
                c=[0, 1, 0, 1, 1, 1, 0],
                tl=[0, 0, 0, 0, 0, 0, 2],
                tr=[5, INF, INF, INF, INF, INF, 6],
            ),
            "on its first trial or never",
        ),
        (
            dict(
                x=[1, 2, 5, 20, 20],
                c=[0, 0, 0, 1, 1],
                tr=[9, 9, 9, INF, INF],
            ),
            "with a = 0",
        ),
    ],
)
def test_the_warning_names_the_edge(rows, words):
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        model = sp.BetaGeometric.fit(**rows)
    assert model.maximum == "no finite maximum"
    assert any(words in str(w.message) for w in told)


def test_late_entries_and_one_unit_that_passed_its_first_trial():
    """``b = 0`` is an edge that the proof without windows that end leaves
    out: every unit known to have passed its first trial entered after it."""
    from surpyval.univariate.parametric import _beta_geometric_maximum

    data = sp.SurpyvalData(
        [2, 2, 2, 3, 3, 8, 20, 1], tl=[1, 1, 1, 1, 2, 1, 2, 0]
    )
    a, b = 1.0, 1.0
    assert _beta_geometric_maximum.shortfall(data, [a, b]) is None
    rows = bgw.windowed(data)
    assert any(edge.kind == "b = 0" for edge in bgw.edges(rows))


def test_a_fit_that_is_not_the_best_is_not_proven():
    data = sp.SurpyvalData([1, 1, 1, 1, 2, 2, 3, 5, 9, 14], tr=15)
    model = sp.BetaGeometric.fit(data)
    assert model.maximum == "verified"
    a, b = model.params
    assert bgw.shortfall(data, [a, b]) <= PROVEN_WITHIN
    for off in (0.99, 1.01):
        assert bgw.shortfall(data, [a * off, b], quick=False) is None
        assert bgw.shortfall(data, [a, b * off], quick=False) is None


def test_a_fit_does_not_run_to_the_geometric_past_a_better_answer():
    """Its search ended at the Geometric, 1.3 below the best answer."""
    x, c = [1] * 20, [0] * 20
    x[13] = 2
    c[7] = c[15] = c[17] = 1
    c[12] = -1
    seen_to = [28, 29, 8, 23, 16, 8, 22, INF, 15, 6]
    seen_to += [15, INF, INF, 25, 11, INF, 12, INF, INF, 17]
    model = sp.BetaGeometric.fit(x, c, tr=seen_to)
    assert model.maximum == "verified"
    geometric = bgw.edges(bgw.windowed(model.surv_data))[0]
    assert geometric.kind == "geometric"
    assert -model.neg_ll() > geometric.log_likelihood + 1.2


@pytest.mark.parametrize("window", [{"tr": 9}, {"tl": 2, "tr": 9}])
def test_units_looked_at_once_leave_a_curve_or_nothing(window):
    """Four of five failed by 5: many members give just that share. Two of
    five: none does, as fewer than evenly spread failures would."""
    x = [5.0] * 5
    with pytest.raises(NoFiniteMaximumError, match="no single best answer"):
        sp.BetaGeometric.fit(x, [-1, -1, -1, -1, 1], **window)
    best = 4 * log(0.8) + log(0.2)
    for a in (3.0, 6.0):
        model = sp.BetaGeometric.fit(
            x, [-1, -1, -1, -1, 1], fixed={"a": a}, **window
        )
        assert -model.neg_ll() == pytest.approx(best, abs=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.BetaGeometric.fit(x, [-1, -1, 1, 1, 1], **window)
    assert model.maximum == "no finite maximum"

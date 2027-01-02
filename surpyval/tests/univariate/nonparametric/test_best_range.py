"""The range of the survival among all the most likely curves:
``Turnbull.fit(..., solve=True)`` (Theorems 44 to 46 of
``docs/proofs/nonparametric.rst``)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval import KaplanMeier, Turnbull, Weibull
from surpyval.univariate.nonparametric import _best_range
from surpyval.univariate.nonparametric._npmle_proof import Rows
from surpyval.utils.errors import NotAvailable

inf = np.inf

#: 55 units watched from 0, 82 from 4 and 68 from 7.5
LOOKS = dict(
    x=[12.5, 12.5, [4, 6.5], 6.5, [7.5, 8.5], 8.5],
    c=[-1, 1, 2, 1, 2, 1],
    n=[50, 5, 12, 70, 12, 56],
    tl=[0, 0, 4, 4, 7.5, 7.5],
)


def solved(**data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Turnbull.fit(**data, solve=True)


def test_the_range_by_hand():
    """S(12.5) is 5/55. S(6.5) / S(4) = 70/82 and S(8.5) / S(7.5) = 56/68, so
    with every other step 0 each end is a product of these."""
    model = solved(**LOOKS)
    a, b, last = 70 / 82, 56 / 68, 5 / 55
    want = [
        [last / (a * b), 1],
        [last / b, a],
        [last / b, a],
        [last, a * b],
        [last, last],
    ]
    found = model.solution.range()
    np.testing.assert_array_equal(found.index, [4, 6.5, 7.5, 8.5, 12.5])
    np.testing.assert_allclose(found[["lower", "upper"]], want, atol=1e-9)
    assert found["within"].max() < 1e-9
    assert found["lower_reached"].all() and found["upper_reached"].all()
    np.testing.assert_allclose(
        model.sf_range([[1, 5], [7, 99]]),
        [[[1, 1], want[0]], [want[1], want[4]]],
        atol=1e-9,
    )
    assert np.isnan(model.sf_range(np.nan)).all()
    assert "many best curves" in repr(model)


def test_read_from_the_end_it_is_the_mirror_image():
    turned = dict(
        xl=[12.5, 0, 18.5, 0, 16.5, 0],
        xr=[25, 12.5, 21, 18.5, 17.5, 16.5],
        tr=[25, 25, 21, 21, 17.5, 17.5],
        n=LOOKS["n"],
    )
    model, back = solved(**LOOKS), solved(**turned)
    for at in (4, 6.5, 8.5, 12.5):
        low, high = model.sf_range(at)
        # (past an interval the survival is that before the mirrored one)
        other = back.solution.range().loc[25 - at]
        assert other["upper"] == pytest.approx(1 - low, abs=1e-9)
        assert other["lower"] == pytest.approx(1 - high, abs=1e-9)


def test_an_end_that_no_curve_reaches():
    """The unit last seen at 3 may have failed before the next enter at 4:
    nothing says how likely that is."""
    found = solved(
        x=[2, 3, 5, 6, 7], c=[0, 1, 0, 0, 1], tl=[0, 0, 4, 4, 4]
    ).solution.range()
    np.testing.assert_allclose(
        found[["lower", "upper"]],
        [[0.5, 0.5]] * 2 + [[0, 0.5], [0, 1 / 3], [0, 1 / 6], [0, 1 / 6]],
        atol=1e-12,
    )
    assert found["lower_reached"].tolist() == [True] * 2 + [False] * 4
    assert found["upper_reached"].all()


def test_groups_that_nothing_joins():
    """Two and three failures, each group in a window of its own."""
    found = solved(
        x=[2, 3, 5, 6, 7], tl=[0, 0, 4, 4, 4], tr=[3.5, 3.5, 9, 9, 9]
    ).solution.range()
    ends = found[["lower", "upper"]]
    np.testing.assert_allclose(ends.loc[2], [0.5, 1], atol=1e-9)
    for at in (3, 3.5, 4):
        np.testing.assert_allclose(ends.loc[at], [0, 1], atol=1e-9)
    np.testing.assert_allclose(ends.loc[5], [0, 2 / 3], atol=1e-9)
    np.testing.assert_allclose(ends.loc[6], [0, 1 / 3], atol=1e-9)
    np.testing.assert_allclose(ends.loc[7], [0, 0], atol=1e-9)
    assert not found["upper_reached"].loc[2]


@pytest.mark.parametrize("estimator", ["Kaplan-Meier", "Fleming-Harrington"])
def test_one_best_curve_has_no_width(estimator):
    data = dict(x=[2, 3, 3, 4, 5, 6], tl=[0, 0, 1, 1, 2, 2])
    model = solved(**data, turnbull_estimator=estimator)
    found = model.solution.range()
    np.testing.assert_array_equal(found["lower"], found["upper"])
    np.testing.assert_allclose(
        found["lower"], KaplanMeier.fit(**data).sf(found.index), atol=1e-7
    )
    assert "one best curve" in repr(model)
    # The model's own curve is as without the option
    plain = Turnbull.fit(**data, turnbull_estimator=estimator)
    np.testing.assert_array_equal(model.R, plain.R)
    assert "Range" not in repr(plain)


def test_without_truncation():
    model = solved(x=[[1, 5], [2, 3], [3, 6], [1, 8], [9, 10]])
    found = model.solution.range()
    np.testing.assert_array_equal(found["lower"], found["upper"])


def test_weights_count_as_units_do():
    plain = solved(**LOOKS).solution.range()
    ones = dict(LOOKS, n=np.ones(6, dtype=int), w=np.array(LOOKS["n"]) / 7.0)
    weighted = solved(**ones).solution.range()
    np.testing.assert_allclose(
        weighted[["lower", "upper"]], plain[["lower", "upper"]], atol=1e-8
    )


@pytest.mark.parametrize("with_data", [True, False])
def test_it_is_saved(with_data):
    for data in (LOOKS, dict(x=[2, 3, 4], tl=[0, 0, 1])):
        model = solved(**data)
        saved = json.dumps(model.to_dict(with_data), allow_nan=False)
        back = surv.from_dict(json.loads(saved))
        ages = [4, 5, 9]
        np.testing.assert_array_equal(
            back.sf_range(ages), model.sf_range(ages)
        )
        assert back.solution.range().equals(model.solution.range())
        assert repr(back) == repr(model)


def test_what_is_refused():
    late = dict(x=[3, [2, 5], 4, 6], c=[0, 2, 1, 0], tl=[1, 1, 2, 2])
    with pytest.raises(ValueError, match="only some of the best curves"):
        solved(
            x=[8, 3, 4, 10, 12, 9, 3, 9, 3],
            c=[0, 0, 0, 0, 0, -1, 0, 0, 0],
            n=[16, 12, 13, 6, 18, 12, 14, 18, 8],
            tl=[6, 1, 1, 6, 6, 6, 2, 6, 2],
            tr=[11, 5, 5, 10, 12, 12, 7, 9, 7],
        )
    with pytest.raises(ValueError, match="does not guarantee"):
        solved(
            x=[5, 3, 1, 2, 6],
            c=[-1, 0, 0, 0, 0],
            n=[13, 17, 2, 17, 8],
            tl=[2, 2, 0, 0, 2],
            tr=[6, 6, 5, 4, 7],
        )
    with pytest.raises(ValueError, match="option of Turnbull.fit"):
        KaplanMeier.fit([1, 2, 3], solve=True)
    with pytest.raises(NotAvailable, match="solve=True"):
        Turnbull.fit(**late).sf_range(3)
    with pytest.raises(NotAvailable, match="solve=True"):
        Weibull.fit([1, 2, 3]).solution.range()


def likelihood(S, W, n, p):
    return float(n @ (np.log(S @ p) - np.log(W @ p)))


def random_rows(seed):
    """Units that come under watch and are looked at once, later on."""
    rng = np.random.default_rng(seed)
    K = int(rng.integers(4, 8))
    lo, hi, wl, n = [], [], [], []
    for _ in range(rng.integers(3, 6)):
        first = int(rng.integers(0, K - 1))
        look = int(min(first + rng.integers(1, 4), K - 1))
        lo += [first, look]
        hi += [look - 1, K - 1]
        wl += [first, first]
        n += rng.integers(1, 30, 2).tolist()
    return Rows(
        *(np.array(v) for v in (lo, hi, wl)),
        np.full(len(lo), K - 1),
        np.array(n, dtype=float),
        K,
    )


def test_random_rows_against_an_em():
    """Every curve that an EM from random starts ends at is in the range, and
    a curve at each end is as likely."""
    many = 0
    for seed in range(60):
        rows = random_rows(seed)
        at = np.arange(rows.K)
        S = (rows.lo[:, None] <= at) & (at <= rows.hi[:, None])
        W = (rows.wl[:, None] <= at) & (at <= rows.wh[:, None])
        S, W, n = S.astype(float), W.astype(float), rows.n
        rng = np.random.default_rng(1000 + seed)
        ends = []
        for _ in range(4):
            p = rng.exponential(size=rows.K) * S.any(axis=0)
            p /= p.sum()
            for _ in range(5000):
                new = p * (n / (S @ p) @ S + n / (W @ p) @ (1 - W))
                new /= new.sum()
                moved, p = np.abs(new - p).max(), new
                if moved < 1e-13:
                    break
            ends.append(p)
        top = max(likelihood(S, W, n, p) for p in ends)
        best = _best_range.BestCurves(rows, ends[0])
        many += best.many
        # There are many exactly where the EM ends at different curves
        spread = max(
            np.ptp([p[k + 1 :].sum() for p in ends])
            for k in range(rows.K)
            if best.at[k] is not None
        )
        assert best.many == (spread > 1e-3), (seed, spread)
        for k in range(rows.K):
            for p in ends:
                # (a failure in a piece that is one with the next counts
                # at the end of the two)
                one = best.at[k] is not None
                if one and likelihood(S, W, n, p) > top - 1e-9 * n.sum():
                    after = p[k + 1 :].sum()
                    assert after >= best.ends.lower[k] - 1e-3, seed
                    assert after <= best.ends.upper[k] + 1e-3, seed
            for high in (False, True):
                reached = (
                    best.ends.upper_reached
                    if high
                    else (best.ends.lower_reached)
                )
                q = best.curve(k, high, 0.0 if reached[k] else 1e-9)
                want = best.ends.upper if high else best.ends.lower
                assert abs(q[k + 1 :].sum() - want[k]) < 1e-7, seed
                assert likelihood(S, W, n, q) > top - 1e-7 * n.sum(), seed
    assert many > 0


def test_how_far_off_holds_for_a_rough_fit():
    """Theorem 45 at steps that are some way from the best: what the best
    curves share is inside what it allows."""
    lo, hi = np.array([0, 1]), np.array([0, 2])
    n, c = np.array([5.0, 8.0]), np.array([20.0, 9.0, 9.0])
    # Each support by itself: e^-s is the share that outlives it
    s = np.log([25 / 20, 17 / 9])
    rng = np.random.default_rng(3)
    told = 0
    for size in (1e-3, 1e-5, 1e-7, 1e-9):
        u = np.array([s[0], 0.3 * s[1], 0.7 * s[1]])
        u *= 1.0 + size * rng.uniform(-1, 1, 3)
        found = _best_range._how_far_off(lo, hi, n, c, u)
        if found is None:
            continue
        told += 1
        sums = np.array([u[0], u[1] + u[2]])
        assert np.all(np.abs(sums - s) <= found.sums)
        total = 20 * s[0] + 9 * s[1]
        assert abs(c @ u - total) <= found.total
        assert np.all(found.sums < 100 * size)
    assert told >= 2


def test_any_multipliers_give_a_bound():
    rows = Rows(
        np.array([0, 1, 2]),
        np.array([1, 2, 2]),
        np.array([0, 0, 1]),
        np.array([2, 2, 2]),
        np.ones(3),
        3,
    )
    steps = _best_range.Steps(rows, np.array([0.25, 0.25, 0.5]))
    goal = np.array([1.0, 0.0])
    top, bound, _ = steps.furthest(goal)
    assert top == pytest.approx(np.log(2), abs=1e-10)
    assert top <= bound < top + 1e-9
    rng = np.random.default_rng(0)
    for y in rng.normal(size=(50, len(steps.b))):
        assert steps.beyond(goal, y) >= top

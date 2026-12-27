"""A unit still running at ``x`` that is in the data only because it failed
by ``tr`` is known to have failed, in ``(x, tr]`` (docs/Conventions.rst).
The same data given with ``c = 1`` and ``tr``, or as that interval, give the
same answers: the likelihood, and whatever counts failures or asks when they
were."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import ItemLifetime, SurpyvalData
from surpyval.ml import SurvivalTree
from surpyval.multistate import ParametricMultiState, TransitionMatrix
from surpyval.multivariate import Clayton, MultivariateSurpyvalData
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.utils.rows_as_read import codes_as_read, rows_as_read
from surpyval.utils.warnings import ignoring_warnings

inf = np.inf


def _both(x, c, tr):
    """The data with units running until their window ends, and the same
    data with those units as intervals."""
    x, c, tr = np.asarray(x, float), np.asarray(c), np.asarray(tr, float)
    made = (c == 1) & np.isfinite(tr)
    pairs = np.column_stack([x, np.where(made, tr, x)])
    return (
        {"x": x, "c": c, "tr": tr},
        {"x": pairs, "c": np.where(made, 2, c), "tr": tr},
    )


#: The data of the issue
X = [2.0, 4, 5, 7, 3, 6, 8, 9]
C = [0, 0, 0, 0, 1, 1, 0, 1]
TR = [inf, 12, inf, 12, 12, 10, inf, 12]
RUNNING, RANGES = _both(X, C, TR)


def _regression():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(30, 1))
    life = np.maximum(8 * np.exp(-0.4 * Z[:, 0]) * rng.weibull(2, 30), 0.2)
    k = np.arange(30)
    c = np.where((k % 3 == 0) | (k % 7 == 1), 1, 0)
    x = np.where(c == 1, 0.7 * life, life).round(2)
    tr = np.where(k % 3 == 0, life + 3, np.where(k % 5 == 2, life + 5, inf))
    running, ranges = _both(x, c, tr.round(2))
    return {**running, "Z": Z}, {**ranges, "Z": Z}


def test_rows_as_read():
    t = np.array([[-inf, 9.0], [-inf, inf], [1.0, inf], [1.0, 9.0]])
    x, c = np.array([3.0, 4.0, 5.0, 6.0]), np.array([1, 1, -1, 0])
    lower, upper, codes = rows_as_read(x, c, t)
    assert codes.tolist() == [2, 1, 2, 0]
    assert lower.tolist() == [3.0, 4.0, 1.0, 6.0]
    assert upper.tolist() == [9.0, 4.0, 5.0, 6.0]
    data = sp.SurpyvalData(x, c, tl=t[:, 0], tr=t[:, 1])
    read = codes_as_read(data.c, data.t)
    np.testing.assert_array_equal(read == 2, data.mask_i)


def test_joint_rows_count_once():
    t = np.full((2, 2, 2), [-inf, inf])
    t[0, 1, 1] = 9.0
    assert ic_sample_size([[1, 1], [1, 1]], [3, 5], t=t) == 3.0


_FITS = {
    "Weibull": lambda d: sp.Weibull.fit(**d),
    "Gamma": lambda d: sp.Gamma.fit(**d),
    "Poisson": lambda d: sp.Poisson.fit(**d),
    "Weibull offset": lambda d: sp.Weibull.fit(**d, offset=True),
    "Weibull lfp": lambda d: sp.Weibull.fit(**d, lfp=True),
    "Mixture": lambda d: sp.MixtureModel.fit(**d, dist=sp.Weibull, m=2),
    "RoystonParmar": lambda d: sp.RoystonParmar.fit(**d, df=1),
}


@pytest.mark.parametrize("name", _FITS)
def test_issue_2441_criteria_of_a_life_distribution(name):
    a, b = _FITS[name](RUNNING), _FITS[name](RANGES)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-6)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-6)
    assert a.aic_c() == pytest.approx(b.aic_c(), abs=1e-6, nan_ok=True)
    if name != "Poisson":
        assert a.rmst()["tau"] == b.rmst()["tau"] == 12.0


def test_issue_2441_the_numbers_of_the_issue():
    model = sp.Weibull.fit(**RUNNING)
    assert model.neg_ll() == pytest.approx(14.110071, abs=1e-5)
    assert model.aic_c() == pytest.approx(34.620143, abs=1e-5)
    assert model.bic() == pytest.approx(32.379026, abs=1e-5)


@pytest.mark.parametrize(
    "name", ["WeibullPH", "WeibullAFT", "WeibullPO", "CoxPH"]
)
def test_issue_2441_criteria_of_a_regression(name):
    running, ranges = _regression()
    a = getattr(sp, name).fit(**running)
    b = getattr(sp, name).fit(**ranges)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-5)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-5)
    assert a.aic_c() == pytest.approx(b.aic_c(), abs=1e-5)


@pytest.mark.parametrize("all_running", [False, True])
def test_issue_2441_turnbull_bounds(all_running):
    running, ranges = RUNNING, RANGES
    if all_running:
        # (with no failure at a known age the variance was 0)
        running, ranges = _both([2.0, 3, 5], [1, 1, 1], [4.0, 6, 9])
    a, b = sp.Turnbull.fit(**running), sp.Turnbull.fit(**ranges)
    np.testing.assert_allclose(a.R, b.R, atol=1e-10)
    # (the last piece holds next to no unit: its variance is some 1e8)
    np.testing.assert_allclose(a.greenwood, b.greenwood, rtol=1e-6)
    at = [3.5, 5.5, 8.0]
    np.testing.assert_allclose(a.cb(at), b.cb(at))
    assert np.all(np.diff(a.cb([5.5])) > 0)


def test_issue_2441_the_offset_is_before_a_failure_known_by_its_window():
    # The unit running at 1 failed by 3, before the first failure at a known
    # age: an offset past 3 gives it no chance
    running, ranges = _both([5.0, 6, 8, 1], [0, 0, 0, 1], [inf, inf, inf, 3])
    a = sp.Weibull.fit(**running, offset=True)
    b = sp.Weibull.fit(**ranges, offset=True)
    assert a.bounds[0] == b.bounds[0] == (None, 3.0)
    assert a.maximum == b.maximum
    assert a.gamma < 3
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)


def test_issue_2441_proportional_hazards_check():
    running, ranges = _regression()
    tables = [
        sp.WeibullPH.fit(**d).diagnose().table for d in (running, ranges)
    ]
    for column in ("statistic", "p"):
        a, b = (t[column].astype(float).to_numpy() for t in tables)
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("kind", ["weibull", "exponential", "non-parametric"])
def test_issue_2441_survival_tree(kind):
    running, ranges = _regression()
    a, b = (SurvivalTree.fit(**d, kind=kind) for d in (running, ranges))
    at = [2.0, 5.0, 9.0]
    Z = running["Z"][:6]
    np.testing.assert_allclose(
        a.sf(at, Z, grid=True), b.sf(at, Z, grid=True), rtol=1e-5
    )
    assert a.describe() == b.describe()


def test_issue_2441_a_leaf_of_failures_has_failures():
    running, _ = _both([2.0, 3, 5, 6], [1] * 4, [4.0, 6, 9, 9])
    tree = SurvivalTree.fit(**running, Z=np.zeros((4, 1)))
    assert "never occurs" not in tree.describe()


def test_issue_2441_copula():
    # (the likelihood, too, gave such a value all the time past ``x``)
    rng = np.random.default_rng(2)
    life = rng.weibull(2, (40, 2)) * 8
    life[:, 1] = life.mean(axis=1)
    c, t = np.zeros((40, 2), int), np.full((40, 2, 2), [-inf, inf])
    x = life.copy()
    c[::3, 0] = 1
    c[3::6, 1] = 1
    made = c == 1
    x[made] *= 0.7
    t[..., 1][made] = life[made] + 2
    xr = np.where(made, t[..., 1], x)
    margins = [sp.Weibull, sp.Weibull]
    a = Clayton.fit(x, margins=margins, c=c, t=t)
    b = Clayton.fit(x, margins=margins, c=2 * c, t=t, xl=x, xr=xr)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-6)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-6)
    data = MultivariateSurpyvalData(x, c=c, t=t)
    np.testing.assert_array_equal(data.c, c)
    np.testing.assert_array_equal(data.dimension(0)[1], 2 * c[:, 0])


def test_issue_2441_multi_state():
    running = np.asarray(C) == 1
    moves = np.where(running, None, "failed")
    tm = TransitionMatrix([("on", "failed")])
    args = {"i": np.arange(8), "transitions": tm, "tr": TR}
    a = ParametricMultiState.fit(X, moves, ["on"] * 8, **args)
    b = ParametricMultiState.fit(
        RANGES["x"], ["failed"] * 8, ["on"] * 8, **args
    )
    life = sp.Weibull.fit(**RUNNING)
    np.testing.assert_allclose(a.params, b.params)
    np.testing.assert_allclose(a.params, life.params, rtol=1e-5)
    assert a.bic() == pytest.approx(life.bic(), abs=1e-6)
    again = ParametricMultiState.from_dict(a.to_dict())
    np.testing.assert_allclose(again.params, a.params)


def test_issue_2441_a_unit_that_may_have_been_elsewhere_is_refused():
    tm = TransitionMatrix.illness_death(("well", "ill", "dead"))
    with pytest.raises(ValueError, match="in another state on the way"):
        ParametricMultiState.fit(
            [3.0, 6.0],
            ["dead", None],
            ["well", "well"],
            i=[1, 2],
            transitions=tm,
            tr=9.0,
        )


def _modes(running, by_record):
    """Six items of two failure modes, the third known only to have failed
    in (3, 9]; ``by_record`` gives a reading, which the reshapes on the
    arrays do not take."""
    seen = {"right_censored": 3} if running else {"interval_censored": [3, 9]}
    readings = {"markers": {1: 0.5}} if by_record else {}
    items = [
        ItemLifetime(1, observed=2, event_type="A", right_truncation=8),
        ItemLifetime(2, observed=4, event_type="B", **readings),
        ItemLifetime(3, right_truncation=9, **seen),
        ItemLifetime(4, observed=5, event_type="A"),
        ItemLifetime(5, right_censored=1),
        ItemLifetime(6, left_censored=6, event_type="B"),
    ]
    with ignoring_warnings():
        return SurpyvalData.from_items(items)


def _rows(data):
    x = np.asarray(data.x, dtype=float)
    x = x if x.ndim == 2 else np.column_stack([x, x])
    e = [None] * len(x) if data.e is None else list(data.e)
    return x.tolist(), data.c.tolist(), data.tr.tolist(), e


@pytest.mark.parametrize("by_record", [False, True])
def test_one_mode_of_a_unit_that_failed_by_its_cut_off(by_record):
    running, interval = (_modes(r, by_record) for r in (True, False))
    for masked in ("censor", "count"):
        with warnings.catch_warnings(record=True) as first:
            warnings.simplefilter("always")
            one = running.for_event_type("A", masked=masked)
        with warnings.catch_warnings(record=True) as second:
            warnings.simplefilter("always")
            two = interval.for_event_type("A", masked=masked)
        assert _rows(one) == _rows(two)
        assert [str(w.message) for w in first] == [
            str(w.message) for w in second
        ]
        # Counted: a failure of this mode in (3, 9]; else running at 3
        x, c, _, _ = _rows(one)
        assert (x[2], c[2]) == (
            ([3, 9], 2) if masked == "count" else ([3, 3], 1)
        )
    for data in (running, interval):
        with pytest.raises(ValueError, match="1 failure has no recorded"):
            data.for_event_type("A", masked="refuse")
    named = [d.relabel_event_types({None: "C"}) for d in (running, interval)]
    assert _rows(named[0]) == _rows(named[1])
    assert _rows(named[0])[3] == ["A", "B", "C", "A", None, "B"]
    # A unit still running with no cut-off has not failed, and renaming
    # another mode leaves the running unit as it was given
    assert running.relabel_event_types({"B": "C"}).c.tolist() == (
        running.c.tolist()
    )

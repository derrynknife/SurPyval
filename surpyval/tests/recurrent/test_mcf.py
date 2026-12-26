"""The non-parametric mean cumulative function (``NonParametricCounting``):
the estimate, its Lawless-Nadeau variance and bounds, and the risk set.
"""

import numpy as np
import pytest

from surpyval.recurrent import NonParametricCounting
from surpyval.utils.event_history_data import EventHistoryData


def test_linear_mcf_bounds_rise_from_zero_like_the_mcf():
    model = NonParametricCounting.fit(
        [2, 4, 6, 3, 5], [1, 1, 1, 2, 2], [0, 0, 1, 0, 1]
    )
    query = np.array([0.0, 1.0, 2.0])
    mcf = model.mcf(query, interp="linear")
    cb = model.mcf_cb(query, interp="linear")
    assert np.allclose(cb[0], [0.0, 0.0])
    assert np.all(cb[:, 0] <= mcf) and np.all(mcf <= cb[:, 1])
    upper = model.mcf_cb(query, interp="linear", bound="upper")
    assert upper[0] == 0 and np.all(upper >= mcf)
    # before the origin both are undefined
    assert np.isnan(model.mcf(-1.0, interp="linear")).all()
    assert np.isnan(model.mcf_cb(-1.0, interp="linear")).all()


def test_mcf_is_defined_at_negative_times_inside_a_negative_tl():
    model = NonParametricCounting.fit(
        [-3, -1, 2, 4], [1, 1, 1, 1], [0, 0, 0, 1], tl=-5
    )
    assert np.allclose(model.mcf([-4, -3, 0]), [0, 1, 2])
    assert np.isnan(model.mcf(-6)).all()
    assert np.allclose(model.mcf_cb([-4])[0], [0, 0])
    restored = NonParametricCounting.from_dict(model.to_dict())
    assert np.allclose(restored.mcf([-4, -3, 0]), [0, 1, 2])


def test_recurrent_event_data_to_xrd_keeps_integer_counts():
    data = EventHistoryData(
        np.array([1, 2, 1]), np.array([1, 1, 2]), np.zeros(3), np.ones(3, int)
    )
    _, r, d = data.to_xrd()
    assert d.dtype.kind == "i" and r.dtype.kind == "i"


# ---------------------------------------------------------------------------
# The normal bounds and the robust (Lawless-Nadeau) variance.
# ---------------------------------------------------------------------------


def _heterogeneous_fleet(n_items=30, T=10.0, seed=0):
    rng = np.random.default_rng(seed)
    x, i, c = [], [], []
    for k in range(n_items):
        rate = rng.gamma(0.5, 2.0) * 0.5
        t = 0.0
        while True:
            t += rng.exponential(1 / rate)
            if t > T:
                break
            x.append(t), i.append(k), c.append(0)
        x.append(T), i.append(k), c.append(1)
    return np.array(x), np.array(i), np.array(c)


def test_mcf_normal_bounds_are_estimate_plus_minus_z_se():
    x, i, c = _heterogeneous_fleet()
    model = NonParametricCounting.fit(x, i, c)
    t = np.array([5.0])
    k = np.searchsorted(model.x, 5.0, side="right") - 1
    se = np.sqrt(model.var[k])
    lower, upper = model.mcf_cb(t, bound_type="plain", variance="robust")[0]
    assert lower == pytest.approx(model.mcf_hat[k] - 1.959964 * se)
    assert upper == pytest.approx(model.mcf_hat[k] + 1.959964 * se)


def test_mcf_default_bounds_are_jackknife_with_t_on_its_count():
    """Every item watched to the same end: the jackknife variance is
    ``n / (n - 1)`` times the Lawless-Nadeau one, and Bell and
    McCaffrey's count (``df_jackknife``), a number of the risk sets
    alone, is ``n - 1`` exactly, whatever the events: the bounds take
    Student's t on 5 degrees of freedom."""
    from scipy.stats import t as student

    rng = np.random.default_rng(1233)
    x, i, c = [], [], []
    for item in range(6):
        times = np.sort(rng.uniform(0, 10, rng.poisson(4)))
        x += [*times, 10.0]
        i += [item] * (times.size + 1)
        c += [0] * times.size + [1]
    model = NonParametricCounting.fit(x, i=i, c=c)
    assert model.n_items == 6 and model.lone_from is None
    np.testing.assert_allclose(model.var_jackknife, model.var * 6 / 5)
    # (1, unread, before the first event, where the bounds are [0, 0])
    counted = model.x >= model.x[np.flatnonzero(model.d > 0)[0]]
    np.testing.assert_allclose(model.df_jackknife[counted], 5.0)
    np.testing.assert_allclose(model.df_jackknife[~counted], 1.0)
    k = np.searchsorted(model.x, 5.0, side="right") - 1
    q = student.ppf(0.975, 5)
    se = np.sqrt(model.var_jackknife[k])
    lower, upper = model.mcf_cb([5.0], bound_type="plain")[0]
    assert lower == pytest.approx(model.mcf_hat[k] - q * se)
    assert upper == pytest.approx(model.mcf_hat[k] + q * se)
    # z with the jackknife variance, asked for
    lower, upper = model.mcf_cb([5.0], bound_type="plain", dist="z")[0]
    assert upper == pytest.approx(model.mcf_hat[k] + 1.959964 * se)
    # kept by to_dict, and a dict without it reads as robust
    again = type(model).from_dict(model.to_dict())
    np.testing.assert_allclose(again.mcf_cb([5.0]), model.mcf_cb([5.0]))
    old = model.to_dict()
    for key in ("var_jackknife", "df_jackknife", "n_items"):
        old.pop(key, None)
    older = type(model).from_dict(old)
    np.testing.assert_allclose(
        older.mcf_cb([5.0]), model.mcf_cb([5.0], variance="robust")
    )
    with pytest.raises(ValueError, match="variance='robust'"):
        older.mcf_cb([5.0], variance="jackknife")


def test_a_model_from_counts_keeps_its_own_variance_and_z():
    model = NonParametricCounting.from_xrd([1.0, 2.0], [3, 3], [1, 2])
    assert model.var_jackknife is None
    np.testing.assert_allclose(
        model.mcf_cb([1.5]), model.mcf_cb([1.5], variance="robust")
    )
    with pytest.raises(ValueError, match="per-item data"):
        model.mcf_cb([1.5], variance="jackknife")
    with pytest.raises(ValueError, match="method='bootstrap'"):
        NonParametricCounting.fit(
            [1, 3, 5, 2, 4, 5], i=[1, 1, 1, 2, 2, 2], c=[0, 0, 1, 0, 0, 1]
        ).mcf_cb([3.0], method="bootstrap", variance="robust")


def test_mcf_variance_is_robust_to_heterogeneous_items():
    # Lawless-Nadeau: close to the sampling variance even when items have
    # very different rates; the per-step variance was ~8 times too small
    estimates, variances = [], []
    for seed in range(150):
        x, i, c = _heterogeneous_fleet(seed=seed)
        model = NonParametricCounting.fit(x, i, c)
        k = np.searchsorted(model.x, 7.0, side="right") - 1
        estimates.append(model.mcf_hat[k])
        variances.append(model.var[k])
    ratio = np.mean(variances) / np.var(estimates)
    assert 0.75 < ratio < 1.3


def test_mcf_variance_matches_the_per_step_form_for_single_events():
    # one event per item, no ties: no within-item covariance to add, so
    # the robust variance reduces to the per-step one
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    i = np.array([1, 2, 3, 4, 5])
    c = np.zeros(5, dtype=int)
    model = NonParametricCounting.fit(x, i, c)
    naive = NonParametricCounting.from_xrd(model.x, model.r, model.d)
    np.testing.assert_allclose(model.var, naive.var)


# ---------------------------------------------------------------------------
# The per-step variance of ``from_xrd`` with ties.
# ---------------------------------------------------------------------------


def test_from_xrd_per_step_variance_with_ties():
    # Two events among three items at risk: d (r - d) / r^3 = 2/27. The
    # old formula centred on 1/r and gave 1/9.
    model = NonParametricCounting.from_xrd([1.0], [3], [2])
    np.testing.assert_allclose(model.var, [2 / 27])


def test_from_xrd_single_event_steps_unchanged():
    r = np.array([5, 4, 3])
    model = NonParametricCounting.from_xrd([1.0, 2.0, 3.0], r, [1, 1, 1])
    np.testing.assert_allclose(model.var, np.cumsum((r - 1) / r**3))


def test_from_xrd_more_events_than_at_risk_gives_nan_variance():
    # The triple cannot say how three events shared out over two items.
    model = NonParametricCounting.from_xrd([1.0, 2.0], [4, 2], [1, 3])
    assert model.var[0] == pytest.approx(3 / 64)
    assert np.isnan(model.var[1])


# ---------------------------------------------------------------------------
# ``mcf_cb`` selects by query position before masking, and
# returns ``[lower, upper]`` (#285).
# ---------------------------------------------------------------------------


class TestMCFConfidenceBounds:
    @staticmethod
    def _model():
        # The items' event counts differ at the queried times: with the
        # Lawless-Nadeau variance, items that have had the same number of
        # events so far give zero variance (and zero-width bounds).
        return NonParametricCounting.fit(
            x=[4, 5, 6, 8, 10, 12], i=[1, 1, 2, 1, 1, 2], c=[0] * 6
        )

    def test_two_sided_off_grid_queries(self):
        # 285: masks used to zero the whole upper-bound column and crash
        # when queries outnumbered the two bound rows.
        m = self._model()
        out = np.asarray(m.mcf_cb(np.array([1.0, 5.5, 6.5, 20.0])))
        assert out.shape == (4, 2)
        # below the first time: [0, 0]; above the last: NaN
        assert np.all(out[0] == 0.0)
        assert np.all(np.isnan(out[3]))
        # in-range rows are finite with lower < upper
        for row in out[1:3]:
            assert np.all(np.isfinite(row))
            assert row[0] < row[1]

    def test_more_queries_than_bound_rows_no_crash(self):
        m = self._model()
        out = np.asarray(m.mcf_cb(np.array([1.0, 5.5, 20.0])))
        assert out.shape == (3, 2)

    def test_one_sided_out_of_range(self):
        m = self._model()
        low = np.asarray(
            m.mcf_cb(np.array([1.0, 6.5, 20.0]), bound="lower"), dtype=float
        )
        assert low[0] == 0.0
        assert np.isfinite(low[1])
        assert np.isnan(low[2])

    def test_column_order_lower_upper(self):
        # 285: two-sided order used to be [upper, lower], inconsistent
        # with the parametric cif_cb.
        m = self._model()
        out = np.asarray(m.mcf_cb(np.array([8.5])))
        assert out[0, 0] < out[0, 1]


def test_666_fitted_mcf_repr_says_what_it_is():
    model = NonParametricCounting.fit(
        [2, 4, 6, 3, 5], [1, 1, 1, 2, 2], [0, 0, 1, 0, 1]
    )
    text = repr(model)
    assert "object at" not in text
    assert "Mean cumulative function" in text
    assert "2 items: 3 events at 3 unique times" in text


def _long_stretch(seed, n=10, k=2, rate=0.4):
    """``n`` items watched to 10 and ``k`` of them on to 50."""
    rng = np.random.default_rng(seed)
    x, i, c = [], [], []
    for item in range(n):
        end = 50.0 if item < k else 10.0
        events = np.sort(rng.uniform(0, end, rng.poisson(rate * end)))
        x += [*events, end]
        i += [item] * (events.size + 1)
        c += [0] * events.size + [1]
    return x, i, c


def test_the_count_is_bell_and_mccaffrey_s_from_the_risk_sets():
    """Two stretches, all ``n`` items to 10 and ``k`` of them on to 50:
    with ``A`` and ``B`` the sums of the MCF's steps over ``(Y - 1)^2`` in
    each, the count is ``(A (n - 1) + B (k - 1))^2 / (A^2 (n - 1) + 2 A B
    (k - 1) + B^2 (k - 1))``, whatever the items' own counts."""
    x, i, c = _long_stretch(1240, n=10, k=3)
    model = NonParametricCounting.fit(x, i=i, c=c)
    step = np.diff(np.r_[0.0, model.mcf_hat])
    for t in (5.0, 12.0, 30.0, 49.0):
        A = np.sum(step[model.x <= min(t, 10)]) / 9**2
        B = np.sum(step[(model.x > 10) & (model.x <= t)]) / 2**2
        want = (9 * A + 2 * B) ** 2 / (9 * A**2 + 4 * A * B + 2 * B**2)
        j = np.searchsorted(model.x, t, side="right") - 1
        assert model.df_jackknife[j] == pytest.approx(want, rel=1e-12)


def _dense_count(model, windows, n):
    """``tr(Omega)^2 / tr(Omega^2)`` with ``Omega`` built item by item."""
    out = np.full(model.x.size, np.nan)
    omega = np.zeros((n, n))
    for j, s in enumerate(model.x):
        risk = np.array([any(a < s <= b for a, b in w) for w in windows])
        Y = risk.sum()
        if model.d[j] > 0:
            if Y < 2:
                break
            P = np.diag(risk.astype(float)) - np.outer(risk, risk) / Y
            omega += model.d[j] / model.r[j] / (Y - 1) ** 2 * P
        if np.trace(omega) > 0:
            out[j] = max(np.trace(omega) ** 2 / np.trace(omega @ omega), 1)
    return out


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_the_count_carries_the_overlaps_with_late_entry_and_windows(
    seed, late
):
    """Items entering late (one window each: a sweep over the entries and
    exits), or watched in windows with gaps: the count takes the items at
    risk at both of two events, as the dense ``tr(Omega)^2 /
    tr(Omega^2)`` does, item by item; 1, unread, where there is none."""
    rng = np.random.default_rng(1250 + seed)
    n = 8 if not late else 30
    x, i, windows = [], [], {}
    for item in range(n):
        # (half from 0 to past 20, half in one or two windows anywhere)
        cuts = np.sort(rng.uniform(0, 50, 2 * int(rng.integers(1, 3))))
        if item < n // 2:
            cuts = np.array([0.0, rng.uniform(20, 50)])
        elif late:
            cuts = np.sort(rng.uniform(0, 50, 2))
        windows[item] = [
            (float(cuts[2 * j]), float(cuts[2 * j + 1]))
            for j in range(cuts.size // 2)
        ]
        for a, b in windows[item]:
            events = np.sort(rng.uniform(a, b, rng.poisson(0.4 * (b - a))))
            if seed % 2:
                events = np.ceil(events)
                events = events[(events > a) & (events <= b)]
            x += list(events)
            i += [item] * events.size
    model = NonParametricCounting.fit(x, i=i, windows=windows)
    want = _dense_count(model, list(windows.values()), n)
    known = np.isfinite(want)
    assert known.any()
    np.testing.assert_allclose(model.df_jackknife[known], want[known], 1e-12)
    np.testing.assert_array_equal(model.df_jackknife[~known], 1.0)


def test_the_bounds_end_where_one_item_alone_is_watched():
    """From the first event at which one item alone is at risk its events
    tell nothing of how the items differ: every bound is NaN from there
    on, with one warning; variance='robust' keeps reda's numbers with a
    warning of its own; the bootstrap's are NaN too."""
    x, i, c = _long_stretch(1241, n=10, k=1)
    model = NonParametricCounting.fit(x, i=i, c=c)
    assert 10 < model.lone_from < 50
    late = model.lone_from + 1.0
    with pytest.warns(UserWarning, match="one item alone") as said:
        bounds = model.mcf_cb([5.0, late])
    assert len([w for w in said if "one item alone" in str(w.message)]) == 1
    assert np.all(np.isfinite(bounds[0])) and np.all(np.isnan(bounds[1]))
    with pytest.warns(UserWarning, match="one item alone"):
        assert np.isnan(model.mcf_cb([late], bound_type="plain")).all()
    with pytest.warns(UserWarning, match="too narrow"):
        robust = model.mcf_cb([late], variance="robust")
    assert np.all(np.isfinite(robust))
    with pytest.warns(UserWarning, match="one item alone"):
        boot = model.mcf_cb(
            [late], method="bootstrap", n_boot=50, random_state=1
        )
    assert np.isnan(boot).all()
    # kept by to_dict
    again = type(model).from_dict(model.to_dict())
    assert again.lone_from == model.lone_from
    np.testing.assert_allclose(again.df_jackknife, model.df_jackknife)
    # two watched to the end: no cut
    x, i, c = _long_stretch(1241, n=10, k=2)
    assert NonParametricCounting.fit(x, i=i, c=c).lone_from is None


def test_linear_bounds_end_where_the_line_to_the_lone_event_starts():
    """Joined linearly, the bounds between the last time before the lone
    event and the lone event would be drawn towards its bounds, which the
    rule calls unknown: NaN from just after that time."""
    x = [2, 4, 8, 10, 3, 6, 10, 1, 5, 7, 20, 30]
    i = [1] * 4 + [2] * 3 + [3] * 5
    c = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1]
    model = NonParametricCounting.fit(x, i=i, c=c)
    assert model.lone_from == 20
    with pytest.warns(UserWarning, match="joined linearly, from just after"):
        linear = model.mcf_cb([9.5, 10.0, 10.5, 19.99, 20.0], interp="linear")
    assert np.isfinite(linear[:2]).all() and np.isnan(linear[2:]).all()
    with pytest.warns(UserWarning, match="one item alone"):
        step = model.mcf_cb([19.99, 20.0])
    assert np.isfinite(step[0]).all() and np.isnan(step[1]).all()

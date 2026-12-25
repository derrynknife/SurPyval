"""The likelihood-ratio bounds of an Exponential with an offset on truncated
lives (#2043).

Below every entry time the likelihood does not depend on the offset: where
the level allows one there it allows them all, and a quantile, the mean and
``sf`` have no lower end. The search stopped on the way, often in silence:
the median of 15 lives past 20 had the lower end 25.46. With different entry
times the likelihood has a kink at each, where the search could stop too.

The region is worked out again here, one offset at a time, by a likelihood
and root searches of the test's own.
"""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2

import surpyval as sp

ONE = np.round(20 + 9 * np.random.default_rng(0).exponential(1, 15), 3)
#: Each life's own entry time; and lives seen in a window, some censored
ENTRIES = dict(
    x=[37.88, 26.752, 31.712, 24.765, 20.271, 23.905, 25.779, 21.037]
    + [20.52, 29.006, 29.81, 30.493, 22.049, 39.639, 32.888],
    tl=[16.52, 19.773, 16.889, 16.511, 19.926, 20.0, 19.99, 18.459]
    + [16.507, 21.663, 19.675, 13.55, 20.736, 20.0, 20.1],
)
WINDOW = dict(
    x=[20.39, 21.2, 21.9, 22.4, 23.0, 23.1, 24.9, 25.0, 27.7, 29.5, 31.2],
    c=[0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    tl=[20.0] * 11,
    tr=[33.79] * 11,
)
CASES = {
    "one entry time": dict(x=ONE.tolist(), tl=[20.0] * 15),
    "entry times": ENTRIES,
    "a window, censored": WINDOW,
}
INF = np.inf


def _fit(case):
    asked = {**case}
    for name in ("tl", "tr"):
        if name in asked and len(set(asked[name])) == 1:
            asked[name] = asked[name][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Exponential.fit(offset=True, **asked)


def _log_lik(case, g, rate):
    x, tl = np.array(case["x"]), np.array(case["tl"])
    c = np.array(case.get("c", np.zeros(x.size)))
    tr = np.array(case.get("tr", np.full(x.size, INF)))
    a = np.maximum(tl, g)
    if np.any((c == 0) & (x < g)):
        return -INF
    past = np.exp(-rate * (tr - a))
    log_f = np.log(rate) - rate * (x - a)
    with np.errstate(divide="ignore"):
        log_s = np.log(np.exp(-rate * np.maximum(x - a, 0.0)) - past)
    return np.where(c == 0, log_f, log_s).sum() - np.log1p(-past).sum()


def _region(case, alpha_ci, also=()):
    """Offsets of the region, with the least and greatest rate at each, and
    whether it goes on below them for good."""
    x = np.array(case["x"])
    top = x[np.array(case.get("c", np.zeros(x.size))) == 0].min()
    kinks = [t for t in [*case["tl"], *also] if t < top]
    grid = np.unique([*np.linspace(min(kinks) - 3, top, 800), *kinks, top])

    def best(g):
        found = minimize_scalar(
            lambda u: -_log_lik(case, g, np.exp(u)),
            bounds=(-9, 2),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return found.x, -found.fun

    at = [best(g) for g in grid]
    least = max(height for _, height in at) - chi2.ppf(1 - alpha_ci, 1) / 2
    rows = []
    for g, (u, height) in zip(grid, at):
        if height >= least:

            def over(v, g=g):
                return _log_lik(case, g, np.exp(v)) - least

            # (a window can allow every rate down to 0)
            low = 0.0
            if over(-16) < 0:
                low = np.exp(brentq(over, -16, u))
            rows.append((g, low, np.exp(brentq(over, u, 4))))
    return np.array(rows), at[0][1] >= least


def _of(kind, at):
    """The function of the offset and the rate, and where it goes as the
    offset falls for good."""
    if kind == "gamma":
        return lambda g, r: g, [-INF]
    if kind == "failure_rate":
        return lambda g, r: r, []
    if kind == "quantile":
        return lambda g, r: g - np.log1p(-at) / r, [-INF]
    if kind == "mean":
        return lambda g, r: g + 1 / r, [-INF]
    if kind == "mrl":
        return lambda g, r: np.maximum(g - at, 0) + 1 / r, []

    def H(g, r):
        return r * np.maximum(at - g, 0)

    return {
        "sf": (lambda g, r: np.exp(-H(g, r)), [0.0]),
        "ff": (lambda g, r: -np.expm1(-H(g, r)), [1.0]),
        "Hf": (H, [INF]),
        "hf": (lambda g, r: np.where(at >= g, r, 0.0), []),
        "df": (lambda g, r: np.where(at >= g, r, 0) * np.exp(-H(g, r)), [0.0]),
    }[kind]


def _ask(model, kind, at, **ask):
    if kind in ("gamma", "failure_rate"):
        return np.ravel(model.param_cb(kind, method="lr", **ask))
    if kind == "quantile":
        return np.ravel(model.quantile_cb(at, method="lr", **ask))
    if kind == "mean":
        return np.ravel(model.mean_cb(method="lr", **ask))
    if kind == "mrl":
        return np.ravel(model.mrl_cb(at, method="lr", **ask))
    return np.ravel(model.cb(at, on=kind, method="lr", **ask))


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05])
@pytest.mark.parametrize("name", list(CASES))
def test_every_bound_is_an_end_of_the_region(name, alpha_ci):
    case = CASES[name]
    model = _fit(case)
    early, late = 20.2, float(np.median(case["x"]))
    region, for_good = _region(case, alpha_ci, also=(early,))
    g, low, high = region.T
    asked = [("gamma", None), ("failure_rate", None), ("mean", None)]
    asked += [("quantile", p) for p in (0.1, 0.5, 0.9)]
    kinds = ("sf", "ff", "Hf", "hf", "df", "mrl")
    asked += [(kind, at) for kind in kinds for at in (early, late)]
    for kind, at in asked:
        f, limits = _of(kind, at)
        with np.errstate(divide="ignore"):
            values = [f(g, low), f(g, high)]
        if kind == "df":
            peak = np.clip(1 / np.maximum(at - g, 1e-9), low, high)
            values.append(f(g, peak))
        values = np.append(values, limits if for_good else [])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = _ask(model, kind, at, alpha_ci=alpha_ci)
        ends = np.array([values.min(), values.max()])
        # (the grid here stops short of an end between its offsets)
        size = np.ptp(case["x"]) if kind in ("mean", "quantile") else 1.0
        np.testing.assert_allclose(
            found, ends, rtol=2e-3, atol=2e-3 * size, err_msg=f"{kind} {at}"
        )


def test_the_bounds_that_were_wrong_in_silence():
    model = _fit(CASES["one entry time"])
    low, high = model.quantile_cb(0.5, method="lr")
    assert low == -INF and high == pytest.approx(35.105018, rel=1e-6)
    assert np.ravel(model.mean_cb(method="lr"))[0] == -INF
    assert model.param_cb("gamma", method="lr").tolist() == [-INF, 20.012]
    np.testing.assert_allclose(
        model.cb([25.0], on="sf", method="lr"), [[0.0, 0.79526967]], atol=1e-8
    )
    # A kink, with the offsets below the entry times outside the level: the
    # median's lower end was 23.475, and an offset of 18.829 allows 23.232
    model = _fit(ENTRIES)
    low, _ = model.quantile_cb(0.5, method="lr")
    assert low == pytest.approx(23.231212, rel=1e-6)


def _binned_best(low, high, n, tl, g):
    """The greatest log-likelihood at the offset ``g`` of lives known to be
    in the bins, and the rate it is at."""
    a = np.maximum(tl, g)
    start = np.maximum(low, a)

    def nll(u):
        r = np.exp(u)
        inside = np.log(-np.expm1(-r * (high - start)))
        return -(n * (inside - r * (start - a))).sum()

    found = minimize_scalar(
        nll, bounds=(-6, 2), method="bounded", options={"xatol": 1e-11}
    )
    return -found.fun, np.exp(found.x)


def test_the_best_offset_just_above_the_entry_time_is_found():
    # Lives in bins from one entry time. The likelihood is greatest at an
    # offset of 0.585, between the entry time and the next offset looked at,
    # and the level was measured 0.31 too low
    lives = np.random.default_rng(37).exponential(8, 900)
    low, n = np.unique(10 * np.floor(lives / 10), return_counts=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Exponential.fit(
            np.c_[low, low + 10],
            c=np.full(low.size, 2),
            n=n,
            offset=True,
            tl=0.0,
        )

    def height(g):
        return _binned_best(low, low + 10, n, 0.0, g)[0]

    best = max(height(g) for g in np.linspace(0, 2, 401))
    assert best - height(0.0) == pytest.approx(0.308, abs=1e-3)
    level = best - chi2.ppf(0.95, 1) / 2
    end = brentq(lambda g: height(g) - level, 0.585, 5)
    found = _ask(model, "gamma", None)
    assert found[0] == -INF and found[1] == pytest.approx(end, abs=1e-4)


#: Lives in bins whose region is in two parts, by the offset
PARTS = dict(
    low=[0, 10.759, 3.191, 10.759, 21.519, 0, 6.284, 10.759, 21.519, 0],
    high=[10.759, 21.519, 10.759, 21.519, 32.278, 10.759, 10.759, 21.519]
    + [32.278, 10.759],
    n=[3, 27, 5, 9, 14, 9, 29, 13, 26, 1],
    tl=[0, 8.128, 3.191, 0, 5.798, 0, 6.284, 8.139, 5.538, 0],
)


def test_parts_of_the_region_whose_values_overlap_are_one_range():
    # The rate's upper end was 0.12151, that of the part with the best offset
    low, high, n, tl = (np.array(v, dtype=float) for v in PARTS.values())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Exponential.fit(
            np.c_[low, high], c=np.full(10, 2), n=n, tl=tl, offset=True
        )
    grid = np.linspace(-1, high.min() - 0.01, 1200)
    heights = np.array([_binned_best(low, high, n, tl, g)[0] for g in grid])
    inside = heights >= heights.max() - chi2.ppf(0.95, 1) / 2
    assert np.count_nonzero(np.diff(inside.astype(int)) == 1) == 1
    assert inside[0]  # (so two parts, the first without an end below)
    found = _ask(model, "failure_rate", None)
    assert found == pytest.approx([0.0841514, 0.12224793], rel=1e-5)


def test_an_end_of_an_interval_that_the_offset_goes_up_to():
    # All the lives in the first bin or the next: the rate has no end as the
    # offset goes to the first one's
    model = _fit(dict(x=[[0, 10], [10, 20]] * 4, c=[2] * 8, tl=[0.0] * 8))
    assert _ask(model, "failure_rate", None, alpha_ci=0.01)[1] == INF
    assert _ask(model, "sf", 10.5, alpha_ci=0.01)[0] == 0.0


def test_a_missing_time_has_no_bound():
    model = _fit(ENTRIES)
    for on in ("sf", "ff", "Hf", "hf", "df"):
        found = model.cb([np.nan, 25.0], on=on, method="lr")
        assert np.isnan(found[0]).all() and np.isfinite(found[1]).all()


def test_one_side_several_values_and_a_saved_model():
    model = _fit(ENTRIES)
    both = model.quantile_cb([0.1, 0.5], alpha_ci=0.1, method="lr")
    for k, bound in enumerate(("lower", "upper")):
        one = model.quantile_cb(
            [0.1, 0.5], alpha_ci=0.05, method="lr", bound=bound
        )
        np.testing.assert_allclose(one, both[:, k], rtol=1e-12)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.quantile_cb([0.1, 0.5], alpha_ci=0.1, method="lr"), both
    )
    # Past every life, and before every offset
    far = model.cb([INF, -INF], on="sf", method="lr")
    assert far.tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_a_known_hazard_ratio_and_a_held_rate():
    case = CASES["one entry time"]
    x, plain = case["x"], _fit(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twice = sp.Exponential.fit(x, tl=20.0, offset=True, hr=2.0)
        held = {"failure_rate": 0.1}
        held = sp.Exponential.fit(x, tl=20.0, offset=True, fixed=held)
    # The lives' own rate is the same, twice the model's
    for kind, at in (("quantile", 0.5), ("sf", 25.0), ("gamma", None)):
        np.testing.assert_allclose(
            _ask(twice, kind, at), _ask(plain, kind, at), rtol=1e-6
        )
    np.testing.assert_allclose(
        2 * _ask(twice, "failure_rate", None),
        _ask(plain, "failure_rate", None),
        rtol=1e-6,
    )
    # With the rate held the drop from the first life's offset down is that
    # of the 15 lives' time since, up to the entry
    first = min(x)
    assert 2 * 15 * 0.1 * (first - 20.0) < 3.84
    assert _ask(held, "gamma", None).tolist() == [-INF, first]
    assert _ask(held, "failure_rate", None) == pytest.approx([0.1, 0.1])
    low, high = _ask(held, "quantile", 0.5)
    assert low == -INF
    assert high == pytest.approx(first + 10 * np.log(2), rel=1e-9)


def test_other_models_keep_the_searches():
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    x, tl = ENTRIES["x"], ENTRIES["tl"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in (
            sp.Exponential.fit(x, offset=True),
            sp.Exponential.fit(x, tl=tl, offset=True, fixed={"gamma": 18.0}),
            sp.Exponential.fit(x, tl=tl),
        ):
            assert own.offset_region(model) is None
    assert own.offset_region(_fit(ENTRIES)) is not None


def test_a_level_that_leaves_the_fit_out_says_so():
    # A fit that stopped short of the greatest likelihood: the bounds are
    # measured from there all the same
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    model = _fit(ENTRIES)
    right = model.quantile_cb(0.5, method="lr")
    region = own.offset_region(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        own.warn_left_out(region, model, 1.92)
    model._neg_ll = model._neg_ll + 3.0
    with pytest.warns(RuntimeWarning, match="stopped short of the greatest"):
        own.warn_left_out(region, model, 1.92)
    assert np.isfinite(right).all()


#: Lives with many entry times, exits and lives known to be in an interval:
#: the ends come between two entry times, beside one, or at a time asked for
HARD = {
    "entries and exits": dict(
        x=[4.291, 5.12, 0.856, 1.477, 2.208, 0.719, 1.946, 0.795, 2.306]
        + [1.792, 1.349],
        n=[2, 3, 1, 1, 2, 3, 2, 1, 2, 2, 1],
        tl=[2.645, 1.504, 0.846, 1.467, 2.198, 0.646, -4.909, 0.785, 2.296]
        + [1.782, -5.062],
        tr=[6.086, INF, 8.099, 7.483, 6.542, INF, INF, 10.747, 8.011]
        + [INF, 13.298],
    ),
    "a peak in the last part before an entry": dict(
        x=[3.153, 3.886, 6.841, 3.335, 4.724, 3.056, 2.235, 0.942, 9.491]
        + [1.393],
        n=[3, 1, 2, 3, 2, 3, 2, 1, 2, 3],
        tl=[2.426, 3.786, 6.741, 3.032, 4.723, -INF, -INF, 0.941, 1.706]
        + [1.293],
        tr=[INF, 6.015, 11.745, INF, INF, INF, 2.707, INF, INF, 9.075],
    ),
    "some in intervals": dict(
        x=[1.608, [29.5, 30], 7.535, [4, 4.5], [5.5, 6], [8, 8.5], 0.594]
        + [2.259, [6, 6.5], [2, 2.5], [5, 5.5], 0.814, 1.006, 14.669, 5.08]
        + [[2.712, 3], [0.174, 0.5], 10.659, 14.461, 1.298],
        n=[3, 2, 3, 3, 2, 2, 1, 1, 1, 3, 3, 1, 2, 2, 1, 3, 1, 3, 1, 2],
        tl=[-5.547, 27.68, 6.903, -6.147, 4.597, 6.722, 0.094, 2.145, 1.217]
        + [1.043, 4.49, -0.873, 0.822, 14.169, 4.58, 2.712, 0.174, 7.012]
        + [13.907, -10.74],
        tr=[INF, INF, 18.354, *[INF] * 7, 13.026, 14.03, *[INF] * 6]
        + [20.699, 3.28],
    ),
    "all in intervals, cut at the entry": dict(
        x=[[2.976, 3], [2.325, 3], [1.853, 3], [1.987, 3], [3.16, 5.817]]
        + [[1.858, 3], [3, 6], [0, 3], [7.984, 9], [2.001, 3], [3.465, 6]]
        + [[3, 6], [2.31, 3]],
        n=[1, 3, 2, 2, 3, 3, 2, 2, 2, 3, 1, 1, 3],
        tl=[2.976, 2.325, 1.853, 1.987, 3.16, 1.858, 2.373, -11.684, 7.984]
        + [2.001, 3.465, 1.53, 2.31],
        tr=[*[INF] * 4, 5.817, INF, INF, 4.438, 11.988, 12.896, INF]
        + [8.045, INF],
    ),
}


def test_an_end_between_two_entry_times_is_found():
    case = HARD["entries and exits"]
    model = _fit(case)
    low, high = _ask(model, "sf", 1.792)
    # (it was 0.1564: another part had the best of the offsets looked at)
    x, n, tl, tr = (np.array(case[k]) for k in ("x", "n", "tl", "tr"))

    def log_lik(g, r):
        a = np.maximum(tl, g)
        den = np.log1p(-np.exp(-r * (tr - a)))
        return (n * (np.log(r) - r * (x - a) - den)).sum()

    g, r = 0.426, 1.3885
    assert -model.neg_ll() - log_lik(g, r) < chi2.ppf(0.95, 1) / 2
    assert low <= np.exp(-r * (1.792 - g))
    assert (low, high) == pytest.approx((0.149974, 0.475544), abs=1e-6)


@pytest.mark.parametrize("name", HARD)
def test_no_offset_between_those_looked_at_goes_further(name):
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    region = own.offset_region(_fit(HARD[name]))
    drop = chi2.ppf(0.95, 1) / 2
    with np.errstate(all="ignore"):
        pieces, least = region.within(drop)
        top = region.offsets()[-1]
        everywhere = np.linspace(pieces[0][0], top, 20_001)
        assert region.peak(everywhere)[1].max() <= region.best[0] + 1e-9
        looked = [np.linspace(p[0], p[-1], 4001) for p in pieces]
        rates = [region.rates(g, least) for g in looked]
        times = [("quantile", p) for p in (0.05, 0.5, 0.95)]
        times += [(k, t) for k in ("sf", "hf", "df") for t in (0.8, 2.0, 5.0)]
        for kind, at in [("failure_rate", None), ("mean", None), *times]:
            f = _of(kind, at)[0]
            kind = "qf" if kind == "quantile" else kind
            for piece, g, pair in zip(pieces, looked, rates):
                low, high = own._range(region, piece, least, kind, at)
                found = [f(g + region.top, r) for r in pair]
                near = 1e-5 * min(high - low, 1e9)
                assert low <= np.nanmin(found) + near, (kind, at)
                assert high >= np.nanmax(found) - near, (kind, at)


# ---------------------------------------------------------------------------
# With zeros beside the lives (zi=True). Where every window opens after 0, or
# there is none, the likelihood is that of the share of zeros times that of
# the lives, and the searches stopped in silence as they did without: the
# median of ONE at -750 and its cumulative hazard at 36 (#2043).

#: Lives early enough that some can fail before 0, some with no entry time
EARLY = dict(
    x=[0.31, 0.52, 0.9, 1.3, 1.31, 2.2, 2.9, 3.4, 5.1, 5.6, 7.7, 12.4],
    c=[0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    tl=[-INF, 0.2, -INF, 0.7, 0.2, 1.9, -INF, 0.4, 0.4, 3.0, 2.0, 0.2],
)
LATE = dict(
    x=[20.63, 20.9, 21.4, 22.2, 23.1, 24.0, 26.2, 28.9, 31.0, 33.5],
    tl=[20.6] * 10,
    tr=[36.1] * 10,
)
ZEROS = {
    "no zeros": (CASES["one entry time"], 0),
    "zeros, and every life entered late": (ENTRIES, 4),
    "zeros and a window": (WINDOW, 2),
    "zeros, and lives with no entry time": (EARLY, 3),
    "room next to a share of 1 alone": (LATE, 4),
}


def _fit_with_zeros(name, **ask):
    case, zeros = ZEROS[name]
    n = len(case["x"])
    c, tr = case.get("c", [0] * n), case.get("tr", [INF] * n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Exponential.fit(
            [*case["x"], *[0.0] * zeros],
            c=[*c, *[0] * zeros],
            tl=[*case["tl"], *[-INF] * zeros],
            tr=[*tr, *[INF] * zeros],
            offset=True,
            zi=True,
            **ask,
        )


def _scan(name, alpha_ci, times):
    """Points of the region (offsets, rates, shares), a grid of them with
    one offset very far below the lives, and whether the share goes to 1."""
    case, zeros = ZEROS[name]
    x, tl = np.array(case["x"]), np.array(case["tl"])
    c = np.array(case.get("c", np.zeros(x.size)))
    tr = np.array(case.get("tr", np.full(x.size, INF)))
    whole = int((np.isinf(tl) & np.isinf(tr)).sum())
    top, size = x[c == 0].min(), np.ptp(x)
    kinks = [t for t in [*tl[np.isfinite(tl)], *times] if t < top]
    g = top - size * np.r_[0, np.geomspace(1e-5, 3, 80)]
    g = np.unique([*g, *kinks, *(np.array(kinks) - 1e-9), top - 1e9 * size])
    r = np.geomspace(1e-3, 60, 900) / size
    a = np.maximum(tl, g[:, None])[:, None, :]
    rate = r[:, None]
    # (the survival from each life's start, and its window's)
    log_f = np.log(rate) - rate * (x - a)
    with np.errstate(divide="ignore"):
        past = np.exp(-rate * (tr - a))
        log_s = np.log(np.exp(-rate * np.maximum(x - a, 0.0)) - past)
    lives = np.where(c == 0, log_f, log_s) - np.log1p(-past)
    lives = lives.sum(axis=2)
    drop = chi2.ppf(1 - alpha_ci, 1) / 2

    def of_share(f0):
        return xlogy(zeros, f0) + xlog1py(whole, -f0)

    # The greatest likelihood, not that of the grid: with the best rate at
    # the best of the offsets, and the share that failed at 0 (all of them,
    # where the windows say nothing of the others)
    best = of_share(zeros / (zeros + whole) if zeros + whole else 0.0)
    best += -min(
        minimize_scalar(
            lambda u, at=at: -_log_lik(case, at, np.exp(u)),
            bounds=(-9, 2),
            method="bounded",
            options={"xatol": 1e-10},
        ).fun
        for at in g[np.argsort(-lives.max(axis=1))[:3]]
    )
    f0 = np.linspace(0, 1, 100_001)[1:-1]
    f0 = f0[of_share(f0) >= best - lives.max() - drop]
    f0 = np.linspace(f0[0], f0[-1], 121)
    share = of_share(f0)
    points = []
    for f, height in zip(f0, share):
        i, j = np.nonzero(lives + height >= best - drop)
        points.append(np.c_[g[i], r[j], np.full(i.size, f)])
    return np.concatenate(points).T, not whole


def _with_zeros(kind, at, g, r, f0):
    """The function of the model, zeros and all (from 0 on)."""
    alive = 1 - f0
    if kind == "mean":
        return alive * (g + 1 / r)
    if kind == "f0":
        return f0
    if kind == "quantile":
        # The share failed before 0, then the zeros, then the rest
        early = alive * -np.expm1(-r * np.maximum(-g, 0))
        before = g - np.log1p(-np.minimum(at / alive, 1 - 1e-16)) / r
        after = np.clip((at - f0) / alive, 0, None)
        after = g - np.log1p(-after) / r
        return np.where(
            at > early + f0, after, np.where(at < early, before, 0.0)
        )
    H = r * np.maximum(at - g, 0)
    if kind in ("hf", "mrl"):
        return r * (at >= g) if kind == "hf" else np.maximum(g - at, 0) + 1 / r
    return {
        "sf": alive * np.exp(-H),
        "ff": 1 - alive * np.exp(-H),
        "Hf": H - np.log(alive),
        "df": alive * r * np.exp(-H) * (at >= g),
    }[kind]


def _ask_with_zeros(model, kind, at, **ask):
    if kind == "f0":
        return np.ravel(model.param_cb("f0", method="lr", **ask))
    return _ask(model, kind, at, **ask)


@pytest.mark.parametrize(
    "name, alpha_ci", list(zip(list(ZEROS)[:4], (0.05, 0.2, 0.05, 0.2)))
)
def test_every_bound_with_zeros_is_an_end_of_the_region(name, alpha_ci):
    model = _fit_with_zeros(name)
    x = np.array(ZEROS[name][0]["x"])
    early, late = times = [0.8 * x.min(), float(np.median(x))]
    (g, r, f0), to_one = _scan(name, alpha_ci, times)
    asked = [("sf", early), ("Hf", late), ("df", early), ("hf", early)]
    if name in ("no zeros", "zeros and a window"):
        asked = [("ff", late), ("df", late), ("mrl", early)]
    asked += [(kind, None) for kind in ("f0", "mean")]
    asked += [("quantile", p) for p in (0.05, 0.5)]
    for kind, at in asked:
        values = _with_zeros(kind, at, g, r, f0)
        low, high = values.min(), values.max()
        if low < -1e6 * np.ptp(x):
            low = -INF
        if kind in ("Hf", "ff") and (to_one or high > 1e5):
            high = {"Hf": INF, "ff": 1.0}[kind]
        if kind in ("mean", "mrl", "quantile") and high > 100 * np.ptp(x):
            high = INF  # (the least rate looked at: a window allows 0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = _ask_with_zeros(model, kind, at, alpha_ci=alpha_ci)
        size = np.ptp(x) if kind in ("mean", "quantile") else 0.0
        near = 0.02 * max(size, abs(high) if np.isfinite(high) else 1.0)
        # No point of the region is past the bound, and one is next to it
        say = f"{kind} {at}: {found}, for {low}, {high}"
        assert found[0] <= low + 1e-9 and found[1] >= high - 1e-9, say
        if np.isfinite(low):
            assert found[0] >= low - near, say
        if np.isfinite(high):
            assert found[1] <= high + near, say


def test_the_ends_with_zeros_that_were_wrong_in_silence():
    model = _fit_with_zeros("no zeros")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = _ask(model, "quantile", 0.5)
        assert low == -INF and high == pytest.approx(35.105018, rel=1e-6)
        low, high = _ask(model, "mean", None)
        assert low == -INF and high == pytest.approx(41.786622, rel=1e-6)
        low, high = _ask(model, "Hf", 25.0)
        assert low == pytest.approx(0.229074, rel=1e-5) and high == INF
        # Nothing says how many zeros there were before the lives entered
        assert _ask_with_zeros(model, "f0", None).tolist() == [0.0, 1.0]
        model = _fit_with_zeros("zeros, and every life entered late")
        found = _ask_with_zeros(model, "f0", None)
    # (its lower end was nan) Four zeros, each seen: f0 ** 4 is their
    # likelihood, and the lives have no part in it
    assert found[1] == 1.0
    assert found[0] == pytest.approx(np.exp(-chi2.ppf(0.95, 1) / 8), rel=1e-9)


def test_a_share_that_only_a_few_values_leave_room_for():
    # With every life entered late the likelihood is highest at a share of 1.
    # Only next to it do the lives have enough of the level left to reach an
    # offset below the time asked for: the density's upper end was 0
    name = "room next to a share of 1 alone"
    model = _fit_with_zeros(name)
    (g, r, f0), _ = _scan(name, 0.05, [18.0])
    most = _with_zeros("df", 18.0, g, r, f0).max()
    assert most > 0
    assert _ask(model, "df", 18.0)[1] >= most


def test_a_held_share_of_zeros():
    name = "zeros, and lives with no entry time"
    model = _fit_with_zeros(name, fixed={"f0": 0.2})
    plain = _fit(EARLY)
    for kind, at in (("gamma", None), ("failure_rate", None), ("hf", 2.0)):
        assert _ask(model, kind, at) == pytest.approx(
            _ask(plain, kind, at), rel=1e-7
        )
    both = 0.8 * _ask(plain, "sf", 2.0)
    assert _ask(model, "sf", 2.0) == pytest.approx(both, rel=1e-7)


def test_zeros_that_do_not_part_from_the_lives_keep_the_searches():
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    x, tl = [*EARLY["x"], 0, 0], [*EARLY["tl"], -INF, -INF]
    c = [*EARLY["c"], 0, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {
            # A window that opens at 0 or before holds the zeros' mass
            "window": dict(x=x, c=c, tl=[*tl[:-1], -1.0]),
            # So does a life known only to have failed by a time
            "by a time": dict(x=x, c=[-1, *c[1:]], tl=tl),
            "hazard ratio": dict(x=x, c=c, tl=tl, hr=2.0),
        }
        for why, data in fits.items():
            model = sp.Exponential.fit(offset=True, zi=True, **data)
            assert own.offset_region(model) is None, why
    model = _fit_with_zeros("zeros, and lives with no entry time")
    region = own.offset_region(model)
    assert isinstance(region, own.ZeroInflatedRegion)
    # Before 0, where the zeros are still to come, and at 0 for the density
    assert region.bounds("sf", -0.1, 1.92) is None
    assert region.bounds("df", 0.0, 1.92) is None


# ---------------------------------------------------------------------------
# With a limited share (lfp=True) and an end to every window: a unit is seen
# because it failed in its window, and the share is in no part of the
# likelihood. Next to it a quantile's bounds were nan (#2043).

#: Failures late in their windows: the likelihood is highest at a rate of 0
LATE_IN_WINDOWS = dict(x=[6.0, 7.1, 8.4, 9.2, 9.6], tr=[10.0] * 5)


def _fit_with_a_share(x, tr, **ask):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Exponential.fit(x, tr=tr, lfp=True, **ask)


def _rates(x, tr, alpha_ci):
    """The least and the greatest rate allowed, of the lives alone."""
    x, tr = np.array(x), np.array(tr)

    def nll(u):
        r = np.exp(u)
        return -(u - r * x - np.log(-np.expm1(-r * tr))).sum()

    found = minimize_scalar(
        nll, bounds=(-25, 5), method="bounded", options={"xatol": 1e-11}
    )
    least = min(found.fun, nll(-25)) + chi2.ppf(1 - alpha_ci, 1) / 2
    low = 0.0
    if nll(-25) > least:
        low = np.exp(brentq(lambda u: nll(u) - least, -25, found.x))
    return low, np.exp(brentq(lambda u: nll(u) - least, found.x, 6))


@pytest.mark.parametrize(
    "case, alpha_ci",
    [
        (LATE_IN_WINDOWS, 0.05),
        (
            dict(x=[0.8, 2.1, 3.3, 4.7, 6.2, 9.9], tr=[8, 9, 11, 9, 14, 12]),
            0.2,
        ),
    ],
)
def test_a_share_that_the_likelihood_does_not_have(case, alpha_ci):
    model = _fit_with_a_share(**case)
    low, high = _rates(case["x"], case["tr"], alpha_ci)
    ends = {
        ("failure_rate", None): (low, high),
        ("sf", 4.0): (np.exp(-4 * high), 1.0),
        ("ff", 4.0): (0.0, 1 - np.exp(-4 * high)),
        ("Hf", 4.0): (0.0, 4 * high),
        ("hf", 4.0): (0.0, high),
    }
    # (0.6 is the share reported, where nothing says what it is)
    assert model.lfp_p == pytest.approx(0.6)
    for p in (0.1, 0.59, 0.5999, 0.6, 0.9):
        ends["quantile", p] = -np.log1p(-p) / high, INF
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for (kind, at), right in ends.items():
            found = _ask(model, kind, at, alpha_ci=alpha_ci)
            assert found == pytest.approx(right, rel=1e-6, abs=1e-9), (
                kind,
                at,
            )
        share = model.param_cb("lfp_p", alpha_ci=alpha_ci, method="lr")
    assert share.tolist() == [0.0, 1.0]


def test_an_offset_beside_that_share():
    # At a share of 1 it is the model without one
    x, tr = np.array(WINDOW["x"]), np.array(WINDOW["tr"])
    with_share = _fit_with_a_share(x, tr, tl=20.0, offset=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = sp.Exponential.fit(x, tr=tr, tl=20.0, offset=True)
    for kind, at, side in (("quantile", 0.5, 0), ("ff", 23.0, 1)):
        found, whole = _ask(with_share, kind, at), _ask(alone, kind, at)
        assert found[side] == pytest.approx(whole[side], rel=1e-6)
    assert _ask(with_share, "quantile", 0.5)[1] == INF
    assert _ask(with_share, "ff", 23.0)[0] == 0.0
    assert _ask(with_share, "gamma", None) == pytest.approx(
        _ask(alone, "gamma", None), rel=1e-6
    )


def test_a_share_that_the_likelihood_has_keeps_the_searches():
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    x, tr = LATE_IN_WINDOWS["x"], LATE_IN_WINDOWS["tr"]
    others = (
        _fit_with_a_share(x, [*tr[:-1], INF]),
        _fit_with_a_share(x, tr, fixed={"lfp_p": 0.8}),
        _fit_with_a_share(x, tr, hr=2.0),
        _fit_with_a_share([*x, 0], [*tr, INF], zi=True),
    )
    assert [own.offset_region(model) for model in others] == [None] * 4

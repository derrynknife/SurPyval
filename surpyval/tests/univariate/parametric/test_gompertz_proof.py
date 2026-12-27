"""Gompertz fits to any censoring, with or without late entry, proven to be the
maximum by a ceiling over the shape (``fitters.gompertz_proof``), against
likelihoods written by hand. Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric._existence import theorem_of_fit
from surpyval.univariate.parametric.fitters.gompertz_proof import (
    _flat_bound,
    gap,
    rows_of,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

KINDS = ["running", "mixed", "inspected", "intervals", "late entry"]


def drawn(kind, rng):
    size = int(rng.integers(4, 25))
    shape = rng.choice([-1.5, -0.3, 0.3, 1.0, 3.0])
    room = 1 + shape * rng.exponential(1, size) * rng.uniform(0.3, 3)
    # (with a falling hazard some units never fail)
    x = np.where(room > 0, np.log(np.maximum(room, 1e-300)) / shape, 9.0)
    x = np.minimum(x, 9.0)
    q = rng.uniform(0.1, 3, size)
    c = (x > q).astype(int)
    if kind == "inspected":
        return sp.SurpyvalData(np.ceil(3 * q) / 3, np.where(c == 1, 1, -1))
    if kind == "intervals":
        first = np.floor(x / 0.7) * 0.7
        return sp.SurpyvalData(np.c_[first, first + 0.7].tolist(), [2] * size)
    y = np.minimum(x, q)
    if kind != "running":
        c[(rng.random(size) < 0.5) & (c == 0)] = -1
    if kind == "late entry":
        late = rng.random(size) < 0.6
        return sp.SurpyvalData(y, c, tl=y * rng.uniform(0, 0.8, size) * late)
    return sp.SurpyvalData(y, c)


def summed(a, b, shape):
    """The hazard between two ages, over the rate."""
    return (np.exp(shape * b) - np.exp(shape * a)) / shape


def by_hand(data, shape, rate):
    out = np.sum(
        data.n_o
        * (np.log(rate) + shape * data.x_o - rate * summed(0, data.x_o, shape))
    )
    out -= np.sum(data.n_r * rate * summed(0, data.x_r, shape))
    left = rate * summed(0, data.x_l, shape)
    out += np.sum(data.n_l * np.log(-np.expm1(-left)))
    between = rate * summed(data.x_il, data.x_ir, shape)
    out += np.sum(
        data.n_i
        * (np.log(-np.expm1(-between)) - rate * summed(0, data.x_il, shape))
    )
    entry = np.maximum(data.tl_unique, 0.0)
    return float(
        out + np.sum(data.n_t_unique * rate * summed(0, entry, shape))
    )


def samples(kind, stream, count):
    rng = np.random.default_rng([20261226, stream, KINDS.index(kind)])
    for _ in range(count):
        data = drawn(kind, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = sp.Gompertz.fit(data)
            except NoFiniteMaximumError:
                continue
        if model.maximum != "no finite maximum":
            yield data, model


@pytest.mark.parametrize("kind", KINDS)
def test_no_search_finds_more_than_the_ceiling(kind):
    proven = 0
    for data, model in samples(kind, 31, 24):
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        proven += 1
        shape, rate = model.params
        fit = by_hand(data, shape, rate)
        assert fit == pytest.approx(-model.neg_ll(), rel=1e-9, abs=1e-9)
        # (the hazard summed to the last age is of order 1 about the top)
        last = np.nanmax(np.where(np.isfinite(data.x), data.x, np.nan))
        for s in shape + np.linspace(-6, 6, 25) + 1e-7:

            def lower(log_rate, s=s):
                with np.errstate(all="ignore"):
                    value = by_hand(data, s, np.exp(log_rate))
                return -value if np.isfinite(value) else 1e300

            at = -np.log(summed(0, last, s))
            found = minimize_scalar(lower, bracket=(at - 0.1, at + 0.1))
            assert -found.fun <= fit + model.maximum_gap + 1e-9
        for more, by in ((0.05, 1), (-0.1, 1), (0, 1.02)):
            lost = fit - by_hand(data, shape + more, rate * by)
            if lost > 1.01 * PROVEN_WITHIN:
                assert gap(data, [shape + more, rate * by]) is None
    assert proven >= 10


@pytest.mark.parametrize("kind", KINDS)
def test_all_but_the_known_part_is_concave(kind):
    """``L - G`` half way between two points is no lower than the mean of its
    values at them; and ``L`` alone can be."""
    rng = np.random.default_rng([20261226, 32, KINDS.index(kind)])
    for _ in range(10):
        rows = rows_of(drawn(kind, rng))
        s = rng.normal(0, 5, (500, 2))
        theta = rng.normal(0, 2, (500, 2)) - np.maximum(s, 0)
        s = np.c_[s, s.mean(axis=1)]
        theta = np.c_[theta, theta.mean(axis=1)]
        c = theta + np.maximum(s, 0)
        with np.errstate(all="ignore"):
            at = rows.look(s.ravel(), c.reshape(-1, 1))
        q = at.value.reshape(-1, 3) - rows.known(s)
        q = q[np.all(np.isfinite(q), axis=1)]
        size = 1e-11 * (1 + np.max(np.abs(q), axis=1))
        assert np.all(q[:, 2] >= 0.5 * (q[:, 0] + q[:, 1]) - size)


def test_the_bound_next_to_the_flat_law():
    data = sp.SurpyvalData(
        [1, 2, 3, 3, 4], [1, -1, 1, -1, -1], [5, 1, 3, 2, 6]
    )
    rows = rows_of(data)
    flat = 9 * np.log(9 / 17) + 8 * np.log(8 / 17)
    for first in (-3.0, -30.0, -300.0):
        bound = _flat_bound(rows, first)
        for shape in first / 4 * np.array([1.0, 1.5, 4.0]):
            for part in np.linspace(0.05, 5, 100):
                # (the hazard adds up to ``part`` over all time)
                assert by_hand(data, shape, -shape * part) <= bound + 1e-12
        assert bound >= flat
    assert bound <= flat + 1e-10
    # Not with a failure at a known age, nor above a shape of 0
    assert _flat_bound(rows, 1.0) == np.inf
    more = sp.SurpyvalData([1, 2, 3], [0, -1, 1])
    assert _flat_bound(rows_of(more), -3.0) == np.inf


def test_against_40_digits():
    """Each kind of row, at shapes far from 0 and next to it."""
    from mpmath import exp, expm1, log, mp, mpf

    data = sp.SurpyvalData(
        [[2, 2], [3, 3], [5, 5], [1, 4]], [0, 1, -1, 2], tl=[0.5, 1, 0, 0]
    )
    rows = rows_of(data)
    rng = np.random.default_rng([20261226, 33])
    shapes = [-40.0, -3.0, -1e-3, -1e-9, 1e-9, 1e-5, 0.4, 3.0, 40.0]
    for s in shapes:
        for c in rng.normal(0, 3, 4):
            at = rows.look(np.array([s]), np.array([[c]]))
            with mp.workdps(40):
                S, rate = mpf(s), exp(mpf(float(c)) - max(mpf(s), 0))

                def H(x, S=S, rate=rate):
                    return rate * expm1(S * mpf(x) / 5) / S

                right = log(rate) + S * mpf(2) / 5 - H(2) + H(0.5)
                right += H(1) - H(3) + log(-expm1(-H(5)))
                right += log(exp(-H(1)) - exp(-H(4)))
                off = abs(mpf(float(at.value[0])) - right)
            assert float(off) <= at.rounding[0]


def test_with_zeros_and_with_the_shape_held():
    x, c = [0, 0, 1, 2, 3, 3, 4, 5], [0, 0, 0, 0, 1, 0, 1, 1]
    assert sp.Gompertz.fit(x, c, zi=True).maximum == "verified"
    x, c = [1, 2, 3, 3, 4, 5], [-1, 0, 1, -1, 1, 1]
    held = sp.Gompertz.fit(x, c, tl=0.5, fixed={"shape": -0.4})
    assert held.maximum == "verified"
    assert held.maximum_gap <= PROVEN_WITHIN


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_with_the_rate_held(kind):
    """Proven by the ceiling along the line on which the rate is fixed."""
    rng = np.random.default_rng([20261226, 15, KINDS.index(kind)])
    for _ in range(6):
        data = drawn(kind, rng)
        rate = float(np.exp(rng.normal(-0.7, 0.7)))
        try:
            model = sp.Gompertz.fit(data, fixed={"rate": rate})
        except NoFiniteMaximumError:
            continue
        assert model.maximum == "verified"
        best = by_hand(data, *model.params)
        for by in np.linspace(-4, 4, 81):
            near = by_hand(data, model.params[0] + by, rate)
            assert not near > best + model.maximum_gap + 1e-9


def test_a_fit_goes_on_to_the_higher_peak():
    """Of two peaks, the ceiling meets the higher one on its way."""
    rng = np.random.default_rng([31, 20250])
    size = int(rng.integers(3, 7))
    x = np.sort(np.exp(rng.normal(size=size) * 1.2))
    c = rng.choice([-1, 1], size)
    if rng.random() < 0.3:
        c[rng.integers(size)] = 0
    n = np.round(np.exp(rng.uniform(0, 5, size))).astype(int)
    data = sp.SurpyvalData(x, c, n)
    model = sp.Gompertz.fit(data)
    assert model.maximum == "verified"

    def at_best_rate(shape, near):
        found = minimize_scalar(
            lambda u: -by_hand(data, shape, np.exp(u)),
            bracket=(near - 0.1, near + 0.1),
        )
        return -found.fun, found.x

    # The profile over the shape has another peak, well below
    shapes = model.params[0] + np.linspace(-1, 1, 401) * 40 / x[-1]
    values = np.full(shapes.size, np.nan)
    for way in (range(200, 401), range(200, -1, -1)):
        near = np.log(model.params[1])
        for i in way:
            values[i], near = at_best_rate(shapes[i], near)
    inner = values[1:-1]
    peaks = inner[(inner > values[:-2]) & (inner > values[2:])]
    assert peaks.size == 2
    assert np.min(peaks) < np.max(peaks) - 1
    assert np.max(peaks) <= -model.neg_ll() + PROVEN_WITHIN

    # From the lower one the ceiling gives where to go on
    lower = 1 + int(np.flatnonzero(values[1:-1] == np.min(peaks))[0])
    near = np.log(model.params[1])
    for i in range(200, lower, 1 if lower > 200 else -1):
        near = at_best_rate(shapes[i], near)[1]
    found = minimize_scalar(
        lambda a: -at_best_rate(a, near)[0],
        bounds=(shapes[lower - 1], shapes[lower + 1]),
        method="bounded",
        options=dict(xatol=1e-9),
    )
    met = {}
    start = [found.x, np.exp(at_best_rate(found.x, near)[1])]
    assert gap(data, start, met=met) is None
    assert by_hand(data, *met["higher"]) > np.min(peaks)


@pytest.mark.parametrize(
    "x, c, n",
    [
        ([0.117, 0.586, 0.947, 7.169], [1, -1, 1, -1], [16, 3, 14, 76]),
        ([0.268, 0.67, 1.88, 7.736], [-1, 1, -1, -1], [1, 5, 99, 13]),
    ],
)
def test_inspections_that_only_large_shapes_settle(x, c, n):
    """The hazard at the last age is above every number at those shapes."""
    assert sp.Gompertz.fit(x, c, n).maximum == "verified"


def test_a_profile_that_is_level_to_the_last_places():
    """The first shapes are no more than are looked at in all."""
    data = sp.SurpyvalData(
        xl=[0.12546244506880785, 0, 0.5323450613957592, 0.44192756937922484],
        xr=[np.inf, 1, np.inf, 0.6274639923524498],
        n=[1, 91, 1, 17],
    )
    assert gap(data, [1237.3293523480793, 1e-323]) is None


def test_what_is_not_proven():
    x, c = [1, 2, 3, 3, 4, 5], [-1, 0, 1, -1, 1, 1]
    data = sp.SurpyvalData(x, c)
    params = sp.Gompertz.fit(data).params
    assert gap(data, params) is not None
    assert gap(data, params, 100) is None
    assert gap(sp.SurpyvalData(x, c, tr=9.0), params) is None
    assert gap(data, [np.nan, 1.0]) is None


def test_an_ordinary_peak_is_kept_where_no_best_member_is_known():
    """Units that entered late, found failed or running: nothing says that
    there is a best member. The proof meets more likely ones at shapes far
    below 0, whose likelihood rises to that of a limit; a fit that went on
    to them ended at a shape of -147, with every chance 1. The limit is told
    of."""
    x = [6.4, 8.3, 4.4, 4.4, 7.1, 1.1, 4.9, 1.9]
    c = [1, -1, -1, 1, -1, 1, 1, 1]
    entry = [4.4, -np.inf, -np.inf, 0.3, -np.inf, 0.8, 0.6, 0.7]
    with pytest.warns(UserWarning, match="limit as the shape falls") as said:
        model = sp.Gompertz.fit(x, c, tl=entry)
    assert len(said) == 1
    assert model.maximum_exists is None
    assert model.maximum == "local maximum"
    assert model.params == pytest.approx([0.4615, 0.0254], abs=1e-3)
    # The peak: lower on every side
    data = model.surv_data
    rate = model.params[1]
    for shape in model.params[0] + np.array([-0.05, 0.05]):
        for other in rate * np.exp(np.linspace(-0.5, 0.5, 21)):
            value = sp.Gompertz._neg_ll_func(data, shape, other, 0, 0, 1)
            assert value > model.neg_ll()


@pytest.mark.parametrize(
    "data, page",
    [
        ({"tl": 1}, "weibull_direct_late"),
        ({"tr": 30}, "counting_peaks"),
        ({"tl": 1, "tr": 30}, "counting_peaks"),
        ({"c": [0, 0, -1, 0, 1], "tr": 30}, "counting_peaks"),
        ({"c": [0, 0, -1, 0, 1], "tl": 1}, "gamma_beta_gompertz"),
    ],
)
def test_a_verified_fit_in_windows_names_its_theorem(data, page):
    # (those of the ceiling on the one curve of the peaks went unnamed)
    model = sp.Gompertz.fit([4, 7, 9, 12, 15], **data)
    assert model.maximum == "verified"
    assert theorem_of_fit(model).startswith(f"proofs/{page}: Theorem")

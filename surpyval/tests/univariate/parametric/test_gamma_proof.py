"""Gamma fits to censored rows proven to be the maximum (``fitters.concave``
where the failures are at least half of the rows, ``fitters.gamma_proof``
where they are fewer), and the argument they rest on, against likelihoods
written by hand. Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric.fitters.concave import coordinates
from surpyval.univariate.parametric.fitters.gamma_proof import (
    Rows,
    _evaluate,
    above_the_fit,
    best_at,
    gap,
    known_part,
    rows_of,
    turning_shape,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

KINDS = ["running", "mixed", "inspected", "intervals", "of every kind"]


def fitted(dist, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **kwargs)


def drawn(kind, rng):
    """Lives of a Gamma of any shape, seen as ``kind`` says."""
    size = int(rng.integers(4, 60))
    shape = np.exp(rng.uniform(np.log(0.2), np.log(30)))
    x = rng.gamma(shape, 1 / shape, size)
    q = rng.gamma(2, rng.uniform(0.2, 2) / 2, size) + 1e-3
    c = (x > q).astype(int)
    if kind == "running":
        return sp.SurpyvalData(np.minimum(x, q), c)
    if kind == "mixed":
        early = (rng.random(size) < 0.4) & (c == 0)
        return sp.SurpyvalData(np.minimum(x, q), np.where(early, -1, c))
    if kind == "inspected":
        return sp.SurpyvalData(q, np.where(c == 1, 1, -1))
    width = rng.uniform(0.1, 1.5)
    first = np.floor(x / width) * width
    ends, c = np.c_[first, first + width], np.full(size, 2)
    if kind == "of every kind":
        r = rng.random(size)
        for some, ages, code in ((r < 0.3, x, 0), (r > 0.7, q, 1)):
            ends[some], c[some] = ages[some, None], code
    return sp.SurpyvalData(ends.tolist(), c)


def by_hand(data, k, rate):
    """The log-likelihood, by scipy's incomplete gammas alone."""
    x = data.x_o
    out = np.sum(
        data.n_o
        * (
            k * np.log(rate)
            + (k - 1) * np.log(x)
            - rate * x
            - special.gammaln(k)
        )
    )
    out += np.sum(data.n_r * np.log(special.gammaincc(k, rate * data.x_r)))
    out += np.sum(data.n_l * np.log(special.gammainc(k, rate * data.x_l)))
    a, b = rate * data.x_il, rate * data.x_ir
    chance = np.where(
        a > k,
        special.gammaincc(k, a) - special.gammaincc(k, b),
        special.gammainc(k, b) - special.gammainc(k, a),
    )
    return float(out + np.sum(data.n_i * np.log(chance)))


# -- the argument -------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_all_but_the_known_part_is_concave(kind):
    """``L - n A(k) + m log k`` is concave in ``k`` and ``u = k log(rate /
    k)``: half way between any two points it is no lower than the mean of
    its values there."""
    rng = np.random.default_rng([20261226, 1, KINDS.index(kind)])
    for _ in range(12):
        data = drawn(kind, rng)
        rows = rows_of(data)
        exact, censored = rows.weight
        k = np.exp(rng.uniform(np.log(0.05), np.log(60), (400, 2)))
        v = rng.uniform(-1, 1, (400, 2)) * (0.5 + 1 / k) - np.mean(
            np.log(np.maximum(data.x, 1e-3))
        )
        k = np.c_[k, k.mean(axis=1)]
        u = k[:, :2] * v
        v = np.c_[v, u.mean(axis=1) / k[:, 2]]
        with np.errstate(all="ignore"):
            at = _evaluate(rows, k.ravel(), v.reshape(-1, 1))
        known = (exact + censored) * known_part(k) - censored * np.log(k)
        q = at.value.reshape(-1, 3) - known
        q = q[np.all(np.isfinite(q), axis=1)]
        assert len(q) > 100
        size = 1e-12 * (1 + np.max(np.abs(q), axis=1))
        assert np.all(q[:, 2] >= 0.5 * (q[:, 0] + q[:, 1]) - size)


def test_where_the_known_part_turns():
    from mpmath import mp, mpf, psi

    for share in (0.501, 0.6, 0.9, 0.999):
        turn = turning_shape(1 - share, share)
        with mp.workdps(30):
            # (k* is rounded down: the known part is still concave there)
            over = [
                mpf(k) ** 2 * psi(1, mpf(k)) - mpf(k) - mpf(share)
                for k in (turn, turn * (1 + 1e-5))
            ]
        assert over[0] > 0 > over[1]
    assert turning_shape(1, 1) == np.inf and turning_shape(0, 1) == 0


def test_the_known_part_against_40_digits():
    from mpmath import loggamma, mp, mpf

    k = np.geomspace(1e-6, 1e9, 60)
    with mp.workdps(40):
        right = [
            float(mpf(v) * mp.log(mpf(v)) - mpf(v) - loggamma(mpf(v)))
            for v in k
        ]
    assert known_part(k) == pytest.approx(right, rel=1e-13, abs=1e-14)


# -- the ceiling --------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_no_search_finds_more_than_the_ceiling(kind):
    """Every data set with a maximum has its fit proven, and a separate
    search, shape by shape, finds nothing above the ceiling."""
    rng = np.random.default_rng([20261226, 2, KINDS.index(kind)])
    proven = 0
    for _ in range(14):
        data = drawn(kind, rng)
        try:
            model = fitted(sp.Gamma, data)
        except NoFiniteMaximumError:
            continue
        shape, rate = model.params
        short = gap(data, model.params)
        assert short is not None and 0 <= short <= PROVEN_WITHIN
        proven += 1
        fit = by_hand(data, shape, rate)
        assert fit == pytest.approx(-model.neg_ll(), rel=1e-9, abs=1e-9)
        for k in shape * np.exp(np.linspace(-3, 3, 19)):
            middle = np.log(rate / shape * k)

            def lower(log_rate, k=k):
                with np.errstate(all="ignore"):
                    value = by_hand(data, k, np.exp(log_rate))
                return -value if np.isfinite(value) else 1e300

            found = minimize_scalar(
                lower, bracket=(middle - 0.1, middle + 0.1)
            )
            assert -found.fun <= fit + short + 1e-9
    assert proven >= 7


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_that_is_short_is_not_proven(kind):
    rng = np.random.default_rng([20261226, 3, KINDS.index(kind)])
    checked = 0
    for _ in range(12):
        data = drawn(kind, rng)
        try:
            shape, rate = fitted(sp.Gamma, data).params
        except NoFiniteMaximumError:
            continue
        best = by_hand(data, shape, rate)
        for k, r in ((1.02, 1.02), (0.97, 0.97), (1.0, 1.01), (1.5, 1.4)):
            lost = best - by_hand(data, shape * k, rate * r)
            if lost > 1.01 * PROVEN_WITHIN:
                assert gap(data, [shape * k, rate * r]) is None
                checked += 1
    assert checked > 20


def test_the_best_rate_at_a_shape_is_between_its_two_values():
    rng = np.random.default_rng([20261226, 4])
    for kind in KINDS:
        data = drawn(kind, rng)
        rows = rows_of(data)
        shapes = np.array([1e-3, 0.03, 0.4, 2.0, 40.0, 3000.0])
        start = -np.full((6, 1), np.log(np.mean(data.x)))
        with np.errstate(all="ignore"):
            best = best_at(rows, shapes, start, -np.inf)
            for c in np.linspace(-0.3, 0.3, 13):
                at = _evaluate(rows, shapes, best.c + c / shapes[:, None])
                assert np.all(~(at.value - at.rounding > best.most))
        assert np.all(best.most - best.least < 1e-6)


def test_with_covariates_on_the_life():
    """The same ceiling with a design: two groups, whose best rates at each
    shape are found together."""
    rng = np.random.default_rng([20261226, 5])
    size = 60
    group = np.arange(size) % 2
    x = rng.gamma(2.0, np.where(group, 3.0, 1.0))
    q = rng.uniform(0.2, 4.0, size)
    c = (x > q).astype(int)
    data = sp.SurpyvalData(np.minimum(x, q), c, group_and_sort=False)
    X = np.c_[np.ones(size), group]
    rows = rows_of(data, X)
    assert rows.weight[1] > rows.weight[0]

    def at(log_k):
        k = np.exp([log_k])
        return best_at(rows, k, np.zeros((1, 2)), -np.inf)

    top = minimize_scalar(
        lambda u: -at(u).least[0], bounds=(-1, 3), method="bounded"
    )
    found = at(top.x)
    k, best = found.k[0], found.c[0]
    short = above_the_fit(rows, k, best)
    assert short is not None and short <= PROVEN_WITHIN
    assert above_the_fit(rows, 1.02 * k, best) is None
    assert above_the_fit(rows, k, best + [0.0, 0.01]) is None


# -- the fits -----------------------------------------------------------------

LIVES = [2.1, 3.4, 4.0, 4.4, 5.2, 6.1, 7.7, 9.0, 12.5, 15.0]


@pytest.mark.parametrize(
    "c",
    [
        [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        [-1, 0, -1, 0, 1, -1, 0, 1, 1, 1],
        [1, 1, -1, 1, 1, -1, 1, -1, -1, -1],
    ],
    ids=["few running", "most running", "of each", "inspected"],
)
def test_a_censored_fit_is_verified(c):
    data = sp.SurpyvalData(LIVES, c)
    model = fitted(sp.Gamma, data)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    # (by planes where the failures are at least half, by the ceiling else)
    half = np.sum(np.array(c) == 0) >= 5
    assert (coordinates(sp.Gamma, data, {}) is not None) == half
    # Counted by weight, whatever their size
    weighted = fitted(sp.Gamma, LIVES, c, w=np.full(10, 1e-3))
    assert weighted.maximum == "verified"
    assert weighted.maximum_gap <= 1e-3 * PROVEN_WITHIN
    assert weighted.params == pytest.approx(model.params, rel=1e-4)


def test_more_weight_on_the_censored_rows_is_not_concave():
    data = dict(x=[1.0, 2.0, 3.0, 4.0], c=[0, 0, 0, 1])
    held = coordinates(sp.Gamma, sp.SurpyvalData(**data), {})
    assert held is not None
    data["w"] = [1, 1, 1, 4]
    assert coordinates(sp.Gamma, sp.SurpyvalData(**data), {}) is None


@pytest.mark.parametrize("fixed", [{"alpha": 2.0}, {"beta": 0.3}])
def test_a_fit_with_one_parameter_held(fixed):
    c = [-1, -1, 1, 0, -1, 1, 1, 1, 1, 1]
    model = fitted(sp.Gamma, LIVES, c, fixed=fixed)
    assert model.maximum == "verified"
    assert model.maximum_gap <= PROVEN_WITHIN
    data = model.surv_data
    (name,) = fixed
    for by in np.exp(np.linspace(-4, 4, 81)):
        shape, rate = model.params
        if name == "alpha":
            rate = rate * by
        else:
            shape = shape * by
        assert by_hand(data, shape, rate) <= -model.neg_ll() + 1e-6


@pytest.mark.parametrize("fixed", [{"alpha": 2.0}, {"beta": 0.3}])
@pytest.mark.parametrize(
    "xl, xr, says",
    [
        ([0, 0, 0], [2, 3, 4], "is fixed, and no unit is known to have last"),
        ([2, 3], [np.inf] * 2, "only right censored"),
    ],
)
def test_one_parameter_held_and_no_maximum(fixed, xl, xr, says):
    with pytest.raises(NoFiniteMaximumError, match=says):
        sp.Gamma.fit(xl=xl, xr=xr, fixed=fixed)


def test_zeros_beside_a_censored_gamma():
    model = fitted(
        sp.Gamma, [0, 0, *LIVES], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], zi=True
    )
    assert model.maximum == "verified"
    assert model.maximum_gap <= PROVEN_WITHIN
    assert model.f0 == pytest.approx(2 / 12, rel=1e-6)


def test_what_is_not_proven():
    c = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    seen_late = sp.SurpyvalData(LIVES, c, tl=1.0)
    model = fitted(sp.Gamma, seen_late)
    assert model.maximum == "not proven"
    assert gap(seen_late, model.params) is None
    data = sp.SurpyvalData(LIVES, c)
    params = fitted(sp.Gamma, data).params
    # Out of work, nothing is claimed
    assert gap(data, params, 100) is None
    assert gap(data, params) is not None
    assert gap(data, [np.nan, 1.0]) is None


@pytest.mark.parametrize("shape", [1e-3, 0.05, 1.0, 30.0, 1e3, 1e6, 1e10])
def test_the_rounding_of_a_row_is_within_its_bound(shape):
    """Each kind of censored row, against 40 digits."""
    from mpmath import exp, expm1, gammainc, inf, log, loggamma, mp, mpf, quad

    def later(k, t):
        """The chance of an age above ``k e^t``."""
        k = mpf(k)
        if k < 2e5:
            return gammainc(k, k * exp(t), inf, regularized=True)
        first, last = t, max(t, mpf(0)) + 30 / mp.sqrt(k)
        density = quad(
            lambda s: exp(-k * (expm1(s) - s)),
            [first + (last - first) * i / 12 for i in range(13)],
        )
        return density * exp(k * log(k) - k - loggamma(k))

    rng = np.random.default_rng([20261226, 6, int(100 + np.log10(shape))])
    none, X, one = np.zeros(0), np.zeros((0, 1)), np.ones(1)
    exact, right, left, between = (
        (none, none, X),
        (none, none, X),
        (
            none,
            none,
            X,
        ),
        (none, none, none, X),
    )
    for _ in range(8):
        k = shape * rng.uniform(0.5, 2)
        spread = 1 / np.sqrt(k)
        y = rng.uniform(-3, 3)
        end = y + spread * rng.uniform(0.01, 2)
        v = -y + spread * rng.uniform(-6, 6)
        at, X1 = np.array([y]), np.ones((1, 1))
        with mp.workdps(40):
            first = later(k, mpf(y) + mpf(v))
            last = later(k, mpf(end) + mpf(v))
            truth = [log(first), log(1 - first), log(first - last)]
            rows = [
                Rows(*exact, at, one, X1, *left, *between),
                Rows(*exact, *right, at, one, X1, *between),
                Rows(*exact, *right, *left, at, np.array([end]), one, X1),
            ]
            for row, right_value in zip(rows, truth):
                found = _evaluate(row, np.array([k]), np.array([[v]]))
                off = abs(mpf(float(found.value[0])) - right_value)
                assert float(off) <= found.rounding[0]


# -- what a reader found ------------------------------------------------------


@pytest.mark.parametrize("shape", [0.1, 0.6, 2.5, 30.0, 400.0])
def test_groups_of_ages_are_within_their_bound(shape):
    """The sums over hundreds of ages from fewer tails, and their slopes,
    differ from those over the ages by no more than they say."""
    rng = np.random.default_rng([20261226, 9, int(10 * shape)])
    size = 1500
    spread = shape**-0.5 + 0.3
    x = np.exp(rng.normal(0, spread, size))
    c = np.where(rng.random(size) < 0.5, 1, -1)
    rows = rows_of(sp.SurpyvalData(x, c))
    groups = rows.grouped(shape)
    assert groups.tails < 0.7 * rows.tails
    k = shape * np.exp(rng.normal(0, 0.7, 150))
    v = rng.normal(0, 1.2, (150, 1)) * spread
    with np.errstate(all="ignore"):
        one, other = _evaluate(rows, k, v), _evaluate(groups, k, v)
    known = np.isfinite(one.value) & np.isfinite(other.rounding)
    assert np.sum(known) > 50
    off = np.abs(one.value - other.value)
    assert np.all((off <= one.rounding + other.rounding)[known])
    off = np.abs(one.slope - other.slope)
    room = one.slope_rounding + other.slope_rounding
    assert np.all((off <= room)[known])


@pytest.mark.parametrize("shape", [0.2, 3.0, 40.0])
def test_groups_with_ages_far_from_the_rest(shape):
    """Ages of a millionth and a million of the median, two of them in one
    group, and weights that differ by a million."""
    rng = np.random.default_rng([20261226, 14, int(10 * shape)])
    size = 600
    y = np.log(rng.gamma(shape, 1 / shape, size))
    far = np.median(y) + np.log(1e6) * np.array([-1, 0.9, 1])
    y[:4] = [*far, far[-1] + 1e-9]
    n = np.exp(rng.uniform(0, np.log(1e6), size))
    k = shape * np.exp(rng.normal(0, 1, 60))
    v = rng.normal(0, 1.5, (60, 1))
    for code in (1, -1):
        data = sp.SurpyvalData(np.exp(y), np.full(size, code))
        rows = rows_of(data)
        kind = "n_right" if code == 1 else "n_left"
        rows = rows._replace(**{kind: n})
        groups = rows.grouped(shape)
        assert groups.tails < rows.tails / 2
        with np.errstate(all="ignore"):
            one, other = _evaluate(rows, k, v), _evaluate(groups, k, v)
        for what in ("value", "slope"):
            room = "rounding" if what == "value" else "slope_rounding"
            room = getattr(one, room) + getattr(other, room)
            exact = getattr(one, what)
            known = np.isfinite(exact) & np.isfinite(room)
            assert np.sum(known) > 10
            off = np.abs(exact - getattr(other, what))
            assert np.all((off <= room)[known])


@pytest.mark.parametrize("shape", [2.5, 60.0])
@pytest.mark.parametrize("size", [600, 6000])
def test_field_data_with_an_age_for_each_unit(size, shape):
    rng = np.random.default_rng([20261226, 10, size])
    x, q = rng.gamma(shape, 25 / shape, size), rng.uniform(2, 25, size)
    model = fitted(sp.Gamma, np.minimum(x, q), (x > q).astype(int))
    assert np.sum(model.surv_data.c == 1) > size / 2
    assert model.maximum == "verified"
    assert model.maximum_gap <= PROVEN_WITHIN


def test_rows_that_say_nothing_are_left_out():
    x = [2.1, 3.4, 4, 4.4, 5.2, 6.1, 7.7, 9]
    c = [0, 0, 1, 1, 1, 1, -1, 1]
    plain = fitted(sp.Gamma, x, c)
    model = fitted(sp.Gamma, [*x, 0], [*c, 1])
    assert plain.maximum == model.maximum == "verified"
    assert model.params == pytest.approx(plain.params, rel=1e-6)
    ends = [[v, v] for v in x] + [[0, np.inf]]
    model = fitted(sp.Gamma, ends, [*c, 2])
    assert model.maximum == "verified"


def test_a_proof_lost_in_rounding_warns_of_nothing():
    """Twelve failures known to 1e-8 of their age, and more of them than
    censored rows: nothing is wrong with the fit."""
    rng = np.random.default_rng([12, 3])
    x = rng.gamma(3, 1000 / 3, 30)
    low, high = x.copy(), x.copy()
    low[:12] = np.floor(x[:12] / 1e-5) * 1e-5
    high[:12] = low[:12] + 1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Gamma.fit(xl=low, xr=high)
    assert model.maximum in ("not proven", "verified")


def test_a_few_failures_among_thousands():
    n = [1, 1, 1, 1, 2000]
    model = fitted(sp.Gamma, [400, 650, 900, 980, 1000], [0, 0, 0, 0, 1], n)
    assert model.maximum == "verified"


def test_the_check_goes_on_where_a_fit_stops():
    rng = np.random.default_rng([20261226, 11])
    x, q = rng.gamma(2.5, 10, 4000), rng.uniform(2, 25, 4000)
    model = fitted(sp.Gamma, q, np.where(x > q, 1, -1))
    check = model.maximum_check()
    assert check.status == "proven" and check.gap <= PROVEN_WITHIN
    assert model.maximum_exists is True
    late = fitted(sp.Gamma, LIVES, [0, 0, 0, 1, 1, 1, 1, 1, 1, 1], tl=1.0)
    assert late.maximum_check().status != "proven"

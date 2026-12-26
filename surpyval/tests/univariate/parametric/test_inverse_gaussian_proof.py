"""InverseGaussian fits to units found failed by an age or between two, proven
to be the maximum by a ceiling over one number
(``fitters.inverse_gaussian_proof``), and the inequalities it rests on, against
likelihoods written by hand. Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _edge_laws
from surpyval.univariate.parametric._maximum_exists import Ranges
from surpyval.univariate.parametric.fitters import inverse_gaussian_proof
from surpyval.univariate.parametric.fitters.inverse_gaussian_proof import (
    _above_the_edge,
    gap,
    rows_of,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

KINDS = ["mixed", "inspected", "intervals", "of every kind"]


def drawn(kind, rng):
    size = int(rng.integers(4, 30))
    lam = np.exp(rng.uniform(np.log(0.1), np.log(60)))
    x = rng.wald(1, lam, size)
    q = rng.gamma(2, 0.7, size) + 0.02
    if kind == "inspected":
        looked = np.ceil(4 * q) / 4
        return sp.SurpyvalData(looked, np.where(x > looked, 1, -1))
    if kind == "mixed":
        c = (x > q).astype(int)
        c[(rng.random(size) < 0.5) & (c == 0)] = -1
        return sp.SurpyvalData(np.minimum(x, q), c)
    width = rng.uniform(0.1, 1)
    first = np.floor(x / width) * width
    ends, c = np.c_[first, first + width], np.full(size, 2)
    if kind == "of every kind":
        r = rng.random(size)
        for some, ages, code in ((r < 0.3, x, 0), (r > 0.7, q, 1)):
            ends[some], c[some] = ages[some, None], code
    return sp.SurpyvalData(ends.tolist(), c)


def chances(x, mu, lam):
    """Of a failure by ``x``, and after it."""
    root = np.sqrt(lam / x)
    a, b = root * (x / mu - 1), root * (x / mu + 1)
    second = np.exp(2 * lam / mu + special.log_ndtr(-b))
    return special.ndtr(a) + second, special.ndtr(-a) - second


def by_hand(data, mu, lam):
    x = data.x_o
    terms = 0.5 * np.log(lam / (2 * np.pi * x**3))
    terms = terms - lam * (x - mu) ** 2 / (2 * mu**2 * x)
    out = np.sum(data.n_o * terms)
    out += np.sum(data.n_r * np.log(chances(data.x_r, mu, lam)[1]))
    out += np.sum(data.n_l * np.log(chances(data.x_l, mu, lam)[0]))
    early = chances(np.maximum(data.x_il, 1e-300), mu, lam)
    late = chances(data.x_ir, mu, lam)
    chance = np.maximum(late[0] - early[0], early[1] - late[1])
    return float(out + np.sum(data.n_i * np.log(chance)))


def samples(kind, stream, count):
    rng = np.random.default_rng([20261226, stream, KINDS.index(kind)])
    for _ in range(count):
        data = drawn(kind, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = sp.InverseGaussian.fit(data)
            except NoFiniteMaximumError:
                continue
        if model.maximum != "no finite maximum":
            yield data, model, rng


@pytest.mark.parametrize("kind", KINDS)
def test_no_search_finds_more_than_the_ceiling(kind):
    proven = 0
    for data, model, rng in samples(kind, 41, 14):
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        short = gap(data, model.params)
        assert short is not None and short <= PROVEN_WITHIN
        proven += 1
        fit = by_hand(data, *model.params)
        assert fit == pytest.approx(-model.neg_ll(), rel=1e-7, abs=1e-7)

        def lower(p, data=data):
            with np.errstate(all="ignore"):
                value = by_hand(data, *np.exp(p))
            return -value if np.isfinite(value) else 1e10

        for i in range(4):
            found = minimize(
                lower,
                np.log(model.params) + (i > 0) * rng.normal(0, 1.5, 2),
                method="Nelder-Mead",
                options=dict(xatol=1e-8, fatol=1e-11),
            )
            assert -found.fun <= fit + short + 1e-8
        for by in ([1.03, 1], [1, 0.95], [1.1, 1.1]):
            off = model.params * by
            if fit - by_hand(data, *off) > 1.01 * PROVEN_WITHIN:
                assert gap(data, off) is None
    assert proven >= 5


def test_the_second_derivatives_of_a_range():
    """In the drift and the level the log of the chance of any range of ages
    is concave in each, and its cross derivative is between 0 and 1; by
    differences at 120 digits."""
    from mpmath import erfc, exp, log, mp, mpf, sqrt

    def below(x, v, h):
        root = sqrt(2 * x)
        return (
            erfc(-(v * x - h) / root)
            + exp(2 * v * h) * erfc((v * x + h) / root)
        ) / 2

    rng = np.random.default_rng([20261226, 42])
    seen = 0
    with mp.workdps(120):
        step = mpf(10) ** -20
        for _ in range(400):
            v, h = (
                mpf(float(p))
                for p in np.exp(rng.uniform(np.log(1e-3), np.log(12), 2))
            )
            last = mpf(float(np.exp(rng.normal())))
            first = last * mpf(float(rng.random() ** rng.choice([0.05, 1, 4])))
            kind = rng.integers(3)

            def chance(v, h, first=first, last=last, kind=kind):
                if kind == 0:
                    return log(below(last, v, h))
                if kind == 1:
                    return log(1 - below(first, v, h))
                return log(below(last, v, h) - below(first, v, h))

            at = chance(v, h)
            if at < -100:
                # (the digits of a difference this small are used up)
                continue
            seen += 1
            up, down = chance(v + step, h), chance(v - step, h)
            assert (up + down - 2 * at) / step**2 <= mpf(10) ** -30
            up, down = chance(v, h + step), chance(v, h - step)
            assert (up + down - 2 * at) / step**2 <= mpf(10) ** -30
            cross = (
                chance(v + step, h + step)
                - chance(v + step, h - step)
                - chance(v - step, h + step)
                + chance(v - step, h - step)
            ) / (4 * step**2)
            assert -mpf(10) ** -30 <= cross <= 1 + mpf(10) ** -30
    assert seen > 300


@pytest.mark.parametrize("kind", KINDS)
def test_the_concave_bounds_far_out(kind):
    """They are above the log-likelihood, everywhere, and concave."""
    rng = np.random.default_rng([20261226, 43, KINDS.index(kind)])
    for _ in range(6):
        rows = rows_of(drawn(kind, rng), 1.0)
        w = np.exp(rng.uniform(np.log(0.05), np.log(30), 600))
        c = w * rng.uniform(-1, 0.999, 600)
        with np.errstate(all="ignore"):
            at = rows.look(w, c[:, None])
            bounds = rows._replace(bounded=True)
            more = bounds.look(w, c[:, None])
            known = np.isfinite(at.value)
            assert np.all(
                (at.value - at.rounding <= more.value + more.rounding)[known]
            )
            half = bounds.look(
                0.5 * (w[:300] + w[300:]), 0.5 * (c[:300] + c[300:])[:, None]
            )
        mean = 0.5 * (more.value[:300] + more.value[300:])
        room = 1e-11 * (
            1 + np.abs(more.value[:300]) + np.abs(more.value[300:])
        )
        assert np.all(half.value >= mean - room)


def test_against_40_digits():
    """Each kind of row, next to its edges too, is within its rounding."""
    from mpmath import erfc, exp, log, mp, mpf, sqrt

    rng = np.random.default_rng([20261226, 44])
    for _ in range(40):
        x, y = np.sort(np.exp(rng.normal(0, 1, 2)))
        data = sp.SurpyvalData(
            [[0.7, 0.7], [x, x], [x, x], [x, y]], [0, 1, -1, 2]
        )
        rows = rows_of(data, 1.0)
        w = np.exp(rng.uniform(np.log(0.01), np.log(8)))
        c = w * rng.uniform(-1, 0.99)
        with np.errstate(all="ignore"):
            at = rows.look(np.array([w]), np.array([[c]]))
        with mp.workdps(80):
            v, h = (mpf(w) + mpf(c)) / 2, (mpf(w) - mpf(c)) / 2

            def below(t, v=v, h=h):
                t = mpf(t)
                root = sqrt(2 * t)
                second = exp(2 * v * h) * erfc((v * t + h) / root)
                return (erfc((h - v * t) / root) + second) / 2

            age = mpf(0.7)
            right = log(h) - (h - v * age) ** 2 / (2 * age)
            right += log(1 - below(x)) + log(below(x))
            right += log(below(y) - below(x))
            off = abs(mpf(float(at.value[0])) - right)
        if np.isfinite(at.value[0]):
            assert float(off) <= at.rounding[0]


@pytest.mark.parametrize("fixed", [{"lam": 3.0}, {"mu": 3.0}])
def test_a_fit_with_one_parameter_held(fixed):
    x = [1, 2, [2, 3], 3, 4, 6]
    model = sp.InverseGaussian.fit(x, [0, -1, 2, 0, 1, 1], fixed=fixed)
    assert model.maximum == "verified"
    mu, lam = model.params
    for by in np.exp(np.linspace(-3, 3, 61)):
        at = (mu * by, lam) if "lam" in fixed else (mu, lam * by)
        with np.errstate(all="ignore"):
            assert not by_hand(model.surv_data, *at) > -model.neg_ll() + 1e-6


@pytest.mark.parametrize("held", ["mu", "lam"])
def test_where_there_is_a_best_answer_with_one_held(held):
    """Refused exactly where the likelihood is highest at an end of a scan
    over the other one."""
    rng = np.random.default_rng([20261226, 16, len(held)])
    seen = {True: 0, False: 0}
    for _ in range(60):
        size = int(rng.integers(1, 4))
        x = np.round(rng.gamma(2, 0.5, size) + 0.1, 1)
        c = rng.choice([-1, 1, 1], size)
        value = float(np.round(np.exp(rng.normal(0, 0.7)), 1)) + 0.05
        data = sp.SurpyvalData(x, c, rng.integers(1, 5, size))
        rows = rows_of(data, 1.0)
        if rows is None:
            continue
        # (at 80 points, by the sums that are tested against 40 digits)
        other = np.geomspace(1e-5, 1e6, 80)
        mu, lam = (value, other) if held == "mu" else (other, value)
        v, h = np.sqrt(lam) / mu, np.sqrt(lam) * np.ones(80)
        with np.errstate(all="ignore"):
            values = rows.look(v + h, (v - h)[:, None]).value
        values = np.where(np.isfinite(values), values, -np.inf)
        best = int(np.argmax(values))
        ends = max(values[0], values[-1])
        inside = 1 < best < 78 and values[best] > ends + 1e-9
        try:
            sp.InverseGaussian.fit(data, fixed={held: value})
            exists = True
        except NoFiniteMaximumError:
            exists = False
        assert exists == inside, (x, c, value)
        seen[exists] += 1
    assert min(seen.values()) > 5


def test_the_best_law_with_an_infinite_mean():
    """The fit has to be above it, by however little: at one below it no
    member may be the best."""
    x, c = np.array([4.0, 5, 100, 100, 100]), np.array([-1, 0, 1, 1, 1])
    data = sp.SurpyvalData(x, c)
    start, end = np.where(c == -1, -np.inf, x), np.where(c == 1, np.inf, x)
    edge = _edge_laws.infinite_mean(Ranges(start, end, np.ones(5), c != 1))
    assert not edge.rises
    # (the rows leave out the constants of the exact failure)
    best = edge.log_likelihood + 0.5 * np.log(2 * np.pi) + 1.5 * np.log(5)
    rows = rows_of(data, 1.0)
    for start in (0.1, edge.value, 40.0):
        assert _above_the_edge(rows, start, best + 1e-9, np.inf)
        assert not _above_the_edge(rows, start, best - 1e-9, np.inf)
    assert not _above_the_edge(rows, edge.value, best + 1e-9, 40)
    # A member as close to it as numbers allow is not proven
    params = [1e10, edge.value**2]
    assert by_hand(data, *params) < edge.log_likelihood
    assert gap(data, params, 1e6) is None


def test_the_rounding_of_a_unit_all_but_sure_to_have_failed():
    """The chance is then the difference of two Mills' ratios close
    together."""
    mp = pytest.importorskip("mpmath").mp
    v, h, x = 0.0013, 7.9e-6, 0.023
    none = np.zeros(0)
    rows = inverse_gaussian_proof.Rows(
        *(0.0, 0.0, 0.0, np.array([x]), np.ones(1)), *[none] * 5
    )
    w, c = v + h, v - h
    at = rows.look(np.array([w]), np.array([[c]]))
    with mp.workdps(60):
        v, h = (mp.mpf(w) + mp.mpf(c)) / 2, (mp.mpf(w) - mp.mpf(c)) / 2
        root = mp.sqrt(mp.mpf(x))
        chance = mp.ncdf(h / root - v * root)
        chance -= mp.exp(2 * v * h) * mp.ncdf(-h / root - v * root)
        off = float(abs(mp.log(chance) - mp.mpf(float(at.value[0]))))
    assert off <= at.rounding[0] < 1e-8


def test_what_is_not_proven():
    x, c = [1, 2, 3, 3, 4, 6], [0, 1, 0, -1, 0, 1]
    data = sp.SurpyvalData(x, c)
    params = sp.InverseGaussian.fit(data).params
    assert gap(data, params) is not None
    assert gap(data, params, 50) is None
    assert gap(sp.SurpyvalData(x, c, tl=0.5), params) is None
    assert gap(data, [np.inf, 1.0]) is None


@pytest.mark.parametrize("dist", ["InverseGaussian", "Gompertz", "Beta"])
def test_rows_that_say_nothing_are_left_out(dist):
    x = np.array([1, 2, 3, 3, 4, 5, 6, 7]) / (8 if dist == "Beta" else 1)
    c = [0, 1, 0, -1, 0, 1, 1, 1]
    fit = getattr(sp, dist).fit
    plain, more = fit(x, c), fit([*x, 0], [*c, 1])
    assert plain.maximum == more.maximum == "verified"
    ends = [[v, v] for v in x] + [[0, 1 if dist == "Beta" else np.inf]]
    model = fit(ends, [*c, 2])
    assert model.maximum == "verified"
    assert model.params == pytest.approx(plain.params, rel=1e-5)


def test_the_height_of_the_edge_is_a_ceiling():
    """Two tangents of a concave function are above it, and close to it."""
    x, c = np.array([4.0, 5, 100, 100, 100]), np.array([-1, 0, 1, 1, 1])
    start, end = np.where(c == -1, -np.inf, x), np.where(c == 1, np.inf, x)
    rows = Ranges(start, end, np.ones(5), c != 1)
    edge = _edge_laws.infinite_mean(rows)
    near = edge.value * np.exp(np.linspace(-1e-3, 1e-3, 201))
    values = [_edge_laws.infinite_mean(rows, h).log_likelihood for h in near]
    assert max(values) <= edge.log_likelihood < max(values) + 1e-10

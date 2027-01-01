"""The best product of spacings: whether there is one, and the proof that a
fit is it (``fitters.spacings_proof`` and ``fitters.offset_spacings``).

The made up rows are compared with the measure itself, the bounds behind the
ceilings with random members, and the answers with a separate search that
knows nothing of them. Seeds were fixed before the first run.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import ndtri

import surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings
from surpyval.univariate.parametric.fitters.offset_spacings import best_offset
from surpyval.univariate.parametric.fitters.spacings_proof import (
    as_data,
    best_exists,
    pose,
    prove_best,
    spacings_of,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

mpmath = pytest.importorskip("mpmath")

CONCAVE = {
    "Weibull": (10.0, 2.0),
    "LogNormal": (1.0, 0.5),
    "LogLogistic": (10.0, 3.0),
    "Normal": (20.0, 2.0),
    "Logistic": (20.0, 2.0),
    "Gumbel": (20.0, 2.0),
    "GumbelLEV": (20.0, 2.0),
    "BirnbaumSaunders": (0.5, 10.0),
    "Exponential": (0.1,),
    "Rayleigh": (3.0,),
}
WITH_OFFSET = {
    "Weibull": (10.0, 1.5),
    "LogNormal": (1.0, 0.7),
    "LogLogistic": (10.0, 3.0),
}


def _sample(name, params, seed, censoring=(0, 0, 0, 1, -1), at_least=2):
    """Ages, some tied, with flags, and two different failures or more."""
    rng = np.random.default_rng(seed)
    dist = getattr(sp, name)
    while True:
        n = int(rng.integers(3, 25))
        x = dist.random(n, *params, random_state=rng)
        x = np.maximum(np.round(x, int(rng.integers(0, 4))), 0.25)
        c = rng.choice(censoring, n)
        if np.unique(x[c == 0]).size >= at_least:
            return dist, x, c


def _measure(dist, x, c, params, gamma=0.0):
    """The log of the product, as the fit's own objective has it."""
    data = sp.SurpyvalData(x, c)
    with np.errstate(all="ignore"):
        value = dist.neg_mean_D(
            data.x - gamma, data.c, data.n, -np.inf, np.inf, *params
        )
    return -float(value) * data.n.sum()


def _quietly(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    return model, [str(w.message) for w in caught]


# -- without an offset -------------------------------------------------------


@pytest.mark.parametrize("name", CONCAVE)
def test_the_measure_is_the_likelihood_of_the_made_up_rows(name):
    for seed in range(5):
        dist, x, c = _sample(name, CONCAVE[name], 100 + seed)
        rows = spacings_of(x, c, np.ones(x.size))
        at = np.array(CONCAVE[name]) * 1.1
        want = _measure(dist, x, c, at)
        got = -float(dist._neg_ll_func(as_data(rows), *at, 0.0, 0.0, 1.0))
        assert got == pytest.approx(want, rel=1e-10)
        posed = pose(dist, rows, False, {})
        s = posed.flat.down(posed.to(at))
        assert posed.at(s)[0] == pytest.approx(want, rel=1e-10)
        assert posed.back(posed.to(at)) == pytest.approx(at, rel=1e-12)


@pytest.mark.parametrize("name", CONCAVE)
def test_the_derivatives_are_those_of_the_measure(name):
    dist, x, c = _sample(name, CONCAVE[name], 17)
    posed = pose(dist, spacings_of(x, c, np.ones(x.size)), False, {})
    s = posed.flat.down(posed.to(np.array(CONCAVE[name])))
    _, grad, info = posed.at(s)
    for i in range(s.size):
        h = 1e-5 * max(abs(s[i]), 1.0) * np.eye(s.size)[i]
        ahead, behind = posed.at(s + h), posed.at(s - h)
        size = 2.0 * h[i]
        assert (ahead[0] - behind[0]) / size == pytest.approx(
            grad[i], rel=1e-5, abs=1e-5
        )
        assert (behind[1] - ahead[1]) / size == pytest.approx(
            info[i], rel=1e-5, abs=1e-5
        )


@pytest.mark.parametrize("name", CONCAVE)
def test_a_proven_fit_is_not_beaten_by_a_separate_search(name):
    rng = np.random.default_rng(5)
    for seed in range(4):
        dist, x, c = _sample(name, CONCAVE[name], 200 + seed)
        model, said = _quietly(lambda: dist.fit(x, c=c, how="MPS"))
        assert said == []
        assert model._proof.gap <= 1e-6
        top = _measure(dist, x, c, model.params)
        low = np.array([b[0] == 0 for b in dist.bounds])

        def natural(u):
            return np.where(low, np.exp(np.clip(u, -300, 300)), u)

        def fun(u):
            value = -_measure(dist, x, c, natural(u))
            return value if np.isfinite(value) else 1e10

        at = np.where(
            low, np.log(np.where(low, model.params, 1)), model.params
        )
        for _ in range(6):
            start = at + rng.normal(0, 1.5, at.size)
            found = minimize(fun, start, method="Nelder-Mead")
            assert -found.fun <= top + model._proof.gap + 1e-9


@pytest.mark.parametrize("name", CONCAVE)
def test_two_ages_of_failure_are_enough(name):
    dist = getattr(sp, name)
    rows = spacings_of([3.0, 4.0, 9.0, 1.0], [0, 0, 1, -1], np.ones(4))
    assert best_exists(dist, rows) == (True, "")


def test_a_fixed_parameter_keeps_the_proof():
    x = [3.0, 5.0, 8.0, 13.0, 21.0]
    for fixed in ({"alpha": 9.0}, {"beta": 2.0}):
        model = sp.Weibull.fit(x, how="MPS", fixed=fixed)
        assert model._proof.gap <= 1e-6
    model = sp.Normal.fit(x, how="MPS", fixed={"mu": 9.0})
    assert model._proof.gap <= 1e-6


def test_what_is_not_known_to_be_concave_is_not_proven():
    x = [3.0, 5.0, 8.0, 13.0]
    assert sp.Gamma.fit(x, how="MPS")._proof is None
    assert best_exists(sp.Gamma, spacings_of(x, [0] * 4, [1] * 4))[0]
    assert sp.Gamma.fit(x, how="MPS", tl=2.0)._proof is None


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "Normal", "Gamma", "BirnbaumSaunders"]
)
def test_no_best_answer_is_said(name):
    # One exact failure, and one that came before 12: the law can gather at
    # 7. The Weibull returned a shape of 6.4 in silence
    dist, x, c = getattr(sp, name), [12.0, 7.0], [-1, 0]
    model, said = _quietly(lambda: dist.fit(x, c=c, how="MPS"))
    assert len(said) == 1
    assert "No finite maximum" in said[0]
    assert model.maximum_exists is False


def test_a_law_that_gathers_there_is_above_every_member():
    values = [
        _measure(sp.Weibull, [12.0, 7.0], [-1, 0], [7 * 2 ** (0.5 / b), b])
        for b in (5.0, 50.0, 500.0)
    ]
    assert values == sorted(values)
    model, _ = _quietly(
        lambda: sp.Weibull.fit([12.0, 7.0], c=[-1, 0], how="MPS")
    )
    top = _measure(sp.Weibull, [12.0, 7.0], [-1, 0], model.params)
    assert top < 2 * np.log(0.5)


# -- an Exponential or a Rayleigh with an offset -----------------------------


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
def test_a_moved_law_is_proven(name):
    for seed in range(8):
        dist, x, c = _sample(name, CONCAVE[name], 300 + seed, (0, 0, 1))
        x = x + 5.0
        model, said = _quietly(
            lambda: dist.fit(x, c=c, how="MPS", offset=True)
        )
        assert said == []
        assert model._proof.gap <= 1e-6
        top = _measure(dist, x, c, model.params, model.gamma)
        first = np.min(x[c == 0])
        for gamma in np.linspace(first - 10, first, 60, endpoint=False):
            for by in np.geomspace(0.3, 3.0, 40):
                value = _measure(dist, x, c, model.params * by, gamma)
                assert value <= top + 1e-6


def test_the_best_offset_can_be_the_age_of_a_unit_still_running():
    # A kink there, so that no slope is 0: the fit warned
    x, c = [4.6, 1.2, 8.4, 12.9], [0, 1, 1, 0]
    model, said = _quietly(
        lambda: sp.Exponential.fit(x, c=c, how="MPS", offset=True)
    )
    assert said == []
    assert model.gamma == pytest.approx(1.2, abs=1e-9)
    assert model._proof.gap <= 1e-6


# -- a Weibull, LogNormal or LogLogistic with an offset ----------------------


@pytest.mark.parametrize("name", WITH_OFFSET)
def test_a_piece_lies_above_the_measure(name):
    rng = np.random.default_rng(11)
    checked = 0
    for seed in range(12):
        dist, x, c = _sample(
            name, WITH_OFFSET[name], 400 + seed, (0, 0, 1, -1), 3
        )
        rows = spacings_of(x, c, np.ones(x.size))
        if offset_spacings._no_answer(dist, rows) is not None:
            continue
        over = offset_spacings._Offsets(dist, rows)
        for _ in range(25):
            f, e = np.sort(rng.random(2) ** rng.integers(1, 6))
            if rng.random() < 0.2:
                e = 1.0
            if rng.random() < 0.2:
                f = 0.0
            r = rng.random() ** 2
            # (an offset inside the piece)
            s = over.s(e) + r * (over.s(f) - over.s(e))
            inner = 1.0 - s * over.D
            if not 0 < inner < 1:
                continue
            start = over.start(inner)
            v = np.array(
                [start[0] + rng.normal(), start[1] * np.exp(rng.normal())]
            )
            with np.errstate(all="ignore"):
                above = over.above(over.piece(e, f), np.r_[v, r * v[1]])[0]
                params = over.params(inner, v)
            value = _measure(dist, x, c, params[1:], params[0])
            if np.isfinite(value):
                assert above >= value - 1e-7 * abs(value)
                checked += 1
    assert checked > 100


def _exactly(name, x, c, params):
    """The log of the product in 50 digits, the offset first."""
    gamma, head, second = (mpmath.mpf(float(p)) for p in params)

    def chance(age):
        y = mpmath.mpf(float(age)) - gamma
        if y <= 0:
            return mpmath.mpf(0)
        if name == "Weibull":
            return 1 - mpmath.exp(-((y / head) ** second))
        if name == "LogLogistic":
            return 1 / (1 + (y / head) ** -second)
        return mpmath.ncdf((mpmath.log(y) - head) / second)

    ages, n = np.unique(x[c == 0], return_counts=True)
    assert np.all(n == 1)
    steps = [mpmath.mpf(0), *map(chance, ages), mpmath.mpf(1)]
    shares = [b - a for a, b in zip(steps, steps[1:])]
    shares += [1 - chance(age) for age in x[c == 1]]
    return float(sum(mpmath.log(share) for share in shares))


@pytest.mark.parametrize("name", WITH_OFFSET)
def test_a_piece_of_no_length_is_the_measure(name):
    dist, x, c = _sample(name, WITH_OFFSET[name], 3, (0, 0, 1), 4)
    x = np.round(x + 0.01 * np.arange(x.size), 6)
    over = offset_spacings._Offsets(dist, spacings_of(x, c, np.ones(x.size)))
    with mpmath.workdps(50):
        for e in (0.99, 0.5, 0.01):
            v = over.start(e)
            top = over.above(over.piece(e, e), np.r_[v, 0.0])[0]
            want = _exactly(name, x, c, over.params(e, v))
            assert top == pytest.approx(want, rel=1e-9)


def _by_search(dist, x, c, best):
    """The best measure of a search from many starts, offset and all."""
    first = np.min(x[c != 1])
    wide = np.ptp(x)
    rng = np.random.default_rng(23)

    def fun(u):
        gamma = first - wide * np.exp(np.clip(u[0], -40, 40))
        second = np.exp(np.clip(u[2], -40, 40))
        head = u[1] if dist is sp.LogNormal else np.exp(np.clip(u[1], -40, 40))
        value = -_measure(dist, x, c, (head, second), gamma)
        return value if np.isfinite(value) else 1e10

    out = -np.inf
    for gap in (-4.0, -1.0, 1.0, 3.0):
        start = first - wide * np.exp(gap)
        data = np.asarray(x)[c == 0] - start
        logs = np.log(data)
        middle, by = np.mean(logs), max(np.std(logs), 1e-3)
        second = by if dist is sp.LogNormal else 1.0 / by
        u = np.array([gap, middle, np.log(second)])
        for _ in range(2):
            found = minimize(
                fun,
                u + rng.normal(0, 0.1, 3),
                method="Nelder-Mead",
                options=dict(maxiter=1500, maxfev=1500),
            )
            out = max(out, -found.fun)
    return out


@pytest.mark.parametrize("name", WITH_OFFSET)
def test_the_ceiling_over_the_offsets_against_a_separate_search(name):
    known = 0
    for seed in range(5):
        dist, x, c = _sample(
            name, WITH_OFFSET[name], 500 + seed, (0, 0, 0, 1), 3
        )
        x = np.round(x + 5.0 + 0.0137 * np.arange(x.size), 6)
        model, said = _quietly(
            lambda: dist.fit(x, c=c, how="MPS", offset=True)
        )
        own = [model.gamma, *model.params]
        found = best_offset(dist, spacings_of(x, c, np.ones(x.size)), own)
        top = _by_search(dist, x, c, own)
        value = _measure(dist, x, c, model.params, model.gamma)
        if found.exists:
            known += 1
            assert not said
            assert top <= value + found.short_by + 1e-7
            if found.better is None:
                assert found.short_by <= 1.1e-6
        elif found.exists is False:
            known += 1
            # The limit law is above everything the search finds
            limit = {
                "Weibull": sp.Gumbel,
                "LogNormal": sp.Normal,
                "LogLogistic": sp.Logistic,
            }[name].fit(x, c=c, how="MPS")
            assert top <= _measure(limit.dist, x, c, limit.params) + 1e-7
            assert "No finite maximum" in said[0]
    assert known >= 4


@pytest.mark.parametrize("name", WITH_OFFSET)
def test_a_tied_first_failure_leaves_no_best_answer(name):
    dist = getattr(sp, name)
    x, c = np.array([5.0, 5.0, 6.0, 8.0, 9.0]), np.zeros(5, dtype=int)
    rows = spacings_of(x, c, np.ones(5))
    assert best_exists(dist, rows, offset=True)[0] is False
    assert best_offset(dist, rows).exists is False
    values = []
    for k in (8, 16, 24, 32, 44):
        # An offset within 2^-k of the first failure
        near = 2.0**-k
        by = 1.0 / abs(np.log(near))
        params = (0.0, 1.0 / by) if name == "LogNormal" else (1.0, by)
        values.append(_measure(dist, x, c, params, 5.0 - near))
    assert values == sorted(values)
    # Unless a unit was found failed before it
    rows = spacings_of(np.r_[x, 4.0], np.r_[c, -1], np.ones(6))
    assert best_offset(dist, rows).exists


def test_other_fits_are_not_known():
    rows = spacings_of([1.0, 2.0, 4.0, 9.0], [0] * 4, [1] * 4)
    assert best_offset(sp.Gamma, rows) is None
    two = rows._replace(ages=rows.ages[:2], ties=rows.ties[:2])
    assert best_offset(sp.Weibull, two).exists is None
    assert best_exists(sp.Gamma, rows, offset=True)[0] is None
    assert prove_best(sp.Gamma, rows, [1.0, 1.0]) is None


def test_a_uniform_has_a_formula():
    x = np.array([2.0, 3.0, 3.0, 7.0, 12.0])
    model = sp.Uniform.fit(x, how="MPS")
    assert model._proof.gap <= 1e-6
    # A range of 10, and five failures
    assert model.params == pytest.approx([2.0 - 2.5, 12.0 + 2.5], rel=1e-3)
    zeros = np.zeros(5, dtype=int)
    top = _measure(sp.Uniform, x, zeros, [-0.5, 14.5])
    rng = np.random.default_rng(6)
    for p, q in rng.exponential(2.5, (300, 2)):
        assert _measure(sp.Uniform, x, zeros, [2 - p, 12 + q]) <= top
    rows = spacings_of(x, zeros, np.ones(5))
    proof, params = prove_best(sp.Uniform, rows, [1.0, 20.0])
    assert proof.moved
    assert params.tolist() == [-0.5, 14.5]
    assert best_exists(sp.Uniform, rows) == (True, "")


# -- a single failure, and the join of a piece at the limit law --------------


@pytest.mark.parametrize("c", [[0], [0, 1], [0, -1], [1, -1]])
def test_one_age_leaves_a_line_of_best_answers(c):
    x = [5.0] * len(c)
    exists, why = best_exists(sp.Normal, spacings_of(x, c, np.ones(len(c))))
    assert exists is True
    assert "no one best answer" in why
    # The chance of failure by 5 is all that counts: q units before, of all
    failed, before, after = c.count(0), c.count(-1), c.count(1)
    share = (failed + before) / (2 * failed + before + after)
    found = [
        _measure(sp.Normal, x, c, [5.0 - s * ndtri(share), s])
        for s in (0.1, 1.0, 10.0)
    ]
    assert np.ptp(found) < 1e-9
    other = _measure(sp.Normal, x, c, [5.0 - ndtri(share + 0.05), 1.0])
    assert other < found[0]
    # (without a failure at a known age it is the likelihood, and its words)
    said = "too few to pin" if failed else "no single best answer"
    with pytest.raises(NoFiniteMaximumError, match=said):
        sp.Normal.fit(x, c=c, how="MPS")


@pytest.mark.parametrize(
    "name, x, n, member",
    [
        (
            "LogNormal",
            [16.0, 16.68, 23.95, 36.631],
            [1, 8, 58, 1],
            [-771.0499999999992, 6.677340278535712, 0.003901783869700707],
        ),
        (
            "Weibull",
            [13.77, 15.13, 19.28, 21.143],
            [1, 1, 54, 1],
            [-374.29142857142836, 393.73273053163, 603.232057460177],
        ),
    ],
)
def test_a_member_just_above_the_limit_law_is_not_said_to_be_none(
    name, x, n, member
):
    # The slope of the ceiling at the limit law was that on the wrong side of
    # it, and members with an offset are higher
    dist = getattr(sp, name)
    rows = spacings_of(x, np.zeros(4), np.array(n, float))
    # The best limit law, and the member above it, in 40 digits
    over = offset_spacings._Offsets(dist, rows)
    with np.errstate(all="ignore"):
        limit, top, (a, b) = over.best_at(1.0, over.start(1.0))
    gamma, head, second = map(mpmath.mpf, member)
    with mpmath.workdps(40):

        def law(v):
            return mpmath.mpf(a) + b * (mpmath.mpf(v) - over.middle), b

        def moved(v):
            y = mpmath.mpf(v) - gamma
            if name == "Weibull":
                return second * mpmath.log(y / head), second / y
            return (mpmath.log(y) - head) / second, 1 / (second * y)

        assert _in_full(name, law, x, n) == pytest.approx(limit, abs=1e-10)
        assert _in_full(name, moved, x, n) > top + 1e-3
    assert best_offset(dist, rows).exists is not False
    assert offset_spacings.beats_the_limit(dist, rows, member)
    assert best_offset(dist, rows, member).exists is True


def _in_full(name, line, x, n):
    """The log of the product with its ties, for ``line`` the ``z`` of an age
    and its slope."""
    chances, total = [mpmath.mpf(0)], mpmath.mpf(0)
    for age, count in zip(x, n):
        z, slope = line(age)
        if name == "Weibull":
            chances.append(1 - mpmath.exp(-mpmath.exp(z)))
            density = mpmath.exp(z - mpmath.exp(z))
        else:
            chances.append(mpmath.ncdf(z))
            density = mpmath.npdf(z)
        total += (count - 1) * mpmath.log(density * slope)
    chances.append(mpmath.mpf(1))
    steps = zip(chances, chances[1:])
    return float(total + sum(mpmath.log(b - a) for a, b in steps))


@pytest.mark.parametrize("name", WITH_OFFSET)
def test_a_piece_is_concave_from_its_start(name):
    rng = np.random.default_rng(12)
    for seed in range(8):
        dist, x, c = _sample(
            name, WITH_OFFSET[name], 700 + seed, (0, 0, 1, -1), 4
        )
        rows = spacings_of(x, c, np.ones(x.size))
        if offset_spacings._no_answer(dist, rows) is not None:
            continue
        over = offset_spacings._Offsets(dist, rows)
        with np.errstate(all="ignore"):
            for e, f in ((1.0, 0.8), (1.0, 0.99), (0.3, 0.1), (0.05, 0.0)):
                piece = over.piece(e, f)
                start = over.start(e)
                at = np.r_[start, 0.0]
                value, slope, _ = over.above(piece, at)
                # The slope is the one into the piece ...
                h = 1e-7 * start[1]
                rise = over.above(piece, at + [0, 0, h])[0] - value
                assert rise / h == pytest.approx(
                    slope[2], abs=1e-4 * (1 + abs(slope[2]))
                )
                # ... and no point of it is above the tangent there
                for _ in range(20):
                    v = np.array(
                        [
                            start[0] + rng.normal(),
                            start[1] * np.exp(rng.normal()),
                            0.0,
                        ]
                    )
                    v[2] = v[1] * rng.random() ** 3
                    there = over.above(piece, v)[0]
                    if np.isfinite(there):
                        most = value + slope @ (v - at)
                        assert there <= most + 1e-9 * abs(most)


@pytest.mark.parametrize("name", WITH_OFFSET)
def test_the_slope_at_the_best_limit_law_is_bounded(name):
    # From a point as far off it as a search can leave. Every other sample is
    # symmetric, where a row can be at its best place exactly
    dist, checked = getattr(sp, name), 0
    rng = np.random.default_rng(14)
    for k in range(30):
        x = np.unique(np.round(rng.normal(50, 8, 6), 1))
        n = np.r_[1.0, rng.integers(1, 20, x.size - 1)]
        if k % 2:
            x = np.unique(np.r_[x, 100 - x])
            n = np.ones(x.size)
        over = offset_spacings._Offsets(
            dist, spacings_of(x, np.zeros(x.size), n)
        )
        with np.errstate(all="ignore"):
            near = over.best_at(1.0, over.start(1.0))[2]
            piece = over.piece(1.0, 0.95)
            found = over.slope_at_the_best(piece, near)
            for _ in range(5):
                _, slope, info = over.above(piece, np.r_[near, 0.0])
                near = near + np.linalg.solve(info[:2, :2], slope[:2])
            _, slope, info = over.above(piece, np.r_[near, 0.0])
        wide = np.sqrt(info[2, 2])
        assert slope[2] - 1e-9 * wide <= found <= slope[2] + 1e-5 * wide
        checked += 1
    assert checked == 30


def test_one_age_for_other_families():
    rows = spacings_of([5.0], [0], [1])
    assert best_exists(sp.Exponential, rows) == (True, "")
    assert best_exists(sp.Gamma, rows)[0]
    assert best_exists(sp.GeneralizedGamma, rows)[0]
    assert best_exists(sp.ExpoWeibull, rows)[0]


@pytest.mark.parametrize("unit", [1.0, 3e8, 1 / 3e8])
@pytest.mark.parametrize("name", WITH_OFFSET)
def test_none_is_said_in_any_unit(name, unit):
    # The slope that decides it was held to a fixed number of units of age
    x = unit * np.array([10.0, 14.0, 16.0, 17.0, 17.5, 18.0])
    rows = spacings_of(x, np.zeros(6), np.ones(6))
    assert best_offset(getattr(sp, name), rows).exists is False


def test_none_is_not_read_from_a_piece_that_reaches_a_running_unit():
    # Offsets of the piece down to 0.8 reach the unit still running at 80,
    # whose row counts as 0 there: at the limit law too, where it is below 0
    x = [97, 98.4, 99.2, 99.7, 100.1, 100.4, 100.7, 101.3963782159867, 80]
    rows = spacings_of(x, [0] * 8 + [1], np.ones(9))
    over = offset_spacings._Offsets(sp.Weibull, rows)
    with np.errstate(all="ignore"):
        limit = over.best_at(1.0, over.start(1.0))
        at = np.r_[limit[2], 0.0]
        for f, whole in ((0.8, False), (0.9, True)):
            over_it = over.above(over.piece(1.0, f), at)[0] - limit[0]
            assert (over_it == 0) is whole
            end = over.best_at(f, limit[2])
            assert over.ceiling(1.0, f, limit, end)[1] is whole
    assert best_offset(sp.Weibull, rows).exists is False


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
def test_a_best_answer_in_a_window_by_the_middles_of_the_rows(name):
    # Theorem 25: the mean of the middles of the rows' ranges, of the age or
    # half its square, before the middle of the window
    dist, rng, met = getattr(sp, name), np.random.default_rng(16), set()
    for _ in range(40):
        x = np.unique(np.round(2 + 6 * rng.beta(*rng.choice([1, 3], 2), 4), 2))
        ends = np.r_[2.0, x, 8.0]
        y = ends if name == "Exponential" else ends**2 / 2
        exists = np.mean((y[1:] + y[:-1]) / 2) < (y[0] + y[-1]) / 2
        first = {"Exponential": 1 / y, "Rayleigh": ends}[name][1]
        rates = first * (np.geomspace(1e-5, 1e2, 4001))
        values = [
            -dist.neg_mean_D(
                x, np.zeros(x.size), np.ones(x.size), 2.0, 8.0, rate
            )
            for rate in rates[::20]
        ]
        flat = 0 if name == "Exponential" else -1
        assert (np.nanmax(values) > values[flat] + 1e-9) == exists
        met.add(bool(exists))
    assert met == {True, False}

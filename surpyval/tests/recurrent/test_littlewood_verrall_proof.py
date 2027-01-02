"""The proof that a Littlewood-Verrall fit is the best there is, or that none
is (``software/_gap_cover.py``), against the sum of Pareto densities written
out here, over a grid of means. The seeds were fixed before the results were
seen."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import LittlewoodVerrall
from surpyval.recurrent.parametric._no_best_fit import run_offs_kept
from surpyval.recurrent.software._gap_cover import (
    GapPlane,
    better_than_limits,
    no_best_gaps,
    prove_gaps,
)
from surpyval.recurrent.software.littlewood_verrall import _Gaps
from surpyval.utils.no_maximum import NoFiniteMaximumError

SEED = 20261226


def campaign(rng):
    """Gaps from a model with a random shape, some shrinking, and the time
    since the last failure (0 for half)."""
    n = int(rng.choice([5, 6, 8, 15, 30]))
    alpha = rng.choice([1.2, 3.0, 10.0, 50.0])
    first, slope = rng.choice([1.0, 10.0, 30.0]), rng.choice([-0.05, 0, 1, 5])
    psi = np.maximum(first + slope * np.arange(1, n + 1), 0.2)
    gaps = rng.exponential(1 / rng.gamma(alpha, 1 / psi))
    since = float(rng.exponential(gaps[-1])) if rng.random() < 0.5 else 0.0
    return gaps, since, int(rng.integers(1, 3))


def fit(gaps, since, power):
    x = np.append(gaps, since) if since else gaps
    c = [0] * gaps.size + [1] if since else None
    psi = {1: "linear", 2: "quadratic"}[power]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return LittlewoodVerrall.fit(x, c=c, gaps=True, psi=psi)


def grid(gaps, since, power):
    """The greatest log-likelihood over a grid of the two ends of ``psi``,
    ``alpha`` at its best, and that of the exponential limit."""
    n, unit = gaps.size, gaps.mean()
    number = np.arange(1.0, n + 2) ** power
    place = (number - 1) / (number[-1] - 1)
    at = np.exp(np.linspace(-9, 9, 121))
    first, last = (v.ravel()[:, None] for v in np.meshgrid(at, at))
    shape = first * (1 - place) + last * place
    t = np.append(gaps, since) / unit
    exposure = np.sum(np.log1p(t / shape), axis=1)
    best = n * np.log(n / exposure) - n
    best = best - np.sum(np.log(shape[:, :-1] + t[:-1]), axis=1)
    mean = np.sum(t / shape, axis=1) / n
    limit = -n * np.log(mean) - np.sum(np.log(shape[:, :-1]), axis=1) - n
    return best.max() - n * np.log(unit), limit.max() - n * np.log(unit)


def ends(gaps, power, last):
    """The greatest log-likelihood with ``psi`` at the next gap ``last`` times
    that at the first, over a grid of that."""
    n, unit = gaps.size, gaps.mean()
    number = np.arange(1.0, n + 2) ** power
    place = (number - 1) / (number[-1] - 1)
    first = np.exp(np.linspace(-9, 9, 4001))[:, None]
    shape = first * (1 - place + last * place)[:-1]
    t = gaps / unit
    best = n * np.log(n / np.sum(np.log1p(t / shape), axis=1)) - n
    best = best - np.sum(np.log(shape + t), axis=1)
    return best.max() - n * np.log(unit)


def test_a_fit_is_proven_or_refused_and_nothing_is_higher():
    rng = np.random.default_rng(20261226)
    said = {"verified": 0, "alpha": 0, "psi": 0}
    for _ in range(70):
        gaps, since, power = campaign(rng)
        best, limit = grid(gaps, since, power)
        try:
            model = fit(gaps, since, power)
        except NoFiniteMaximumError as error:
            alpha = "alpha has no estimate" in str(error)
            said["alpha" if alpha else "psi"] += 1
            if alpha:
                assert best <= limit + 0.02
            else:
                # (it rises as psi falls to 0 at the next gap)
                last = np.geomspace(1, 1e-9, 10)
                rise = [ends(gaps, power, v) for v in last]
                assert since == 0 and np.all(np.diff(rise) > -1e-9)
                assert best <= rise[-1] + 0.02
            continue
        said[model.maximum] += 1
        assert 0 <= model.maximum_gap <= 1e-6
        assert best <= model.log_likelihood + model.maximum_gap + 1e-9
        assert model.log_likelihood > limit
    # Every one is proven to be the best, or refused
    assert sum(said.values()) == 70
    assert min(said["verified"], said["alpha"]) > 10


def test_the_ceilings_are_above_the_likelihood():
    rng = np.random.default_rng(11)
    falls = 0
    for _ in range(40):
        gaps, since, power = campaign(rng)
        data = _Gaps(gaps, since, power)
        plane = GapPlane(data.t, data.since, data.g)
        cells = rng.dirichlet(np.full(3, 0.7), size=(200, 3))
        cells[::4, 0, 2] = 0.0
        cells[1::4, 0, 1] = 0.0
        # (half of them small, and by the two sides)
        cells[100:] = cells[100:, :1] + 0.02 * cells[100:]
        cells[100:150, :, 2] *= 0.02 * rng.random((50, 3))
        cells[150:, :, 1] *= 0.02 * rng.random((50, 3))
        cells /= cells.sum(axis=2, keepdims=True)
        share = rng.dirichlet(np.ones(3), size=60)
        inside = np.einsum("pj,kjx->kpx", share, cells)
        value = plane.value(inside.reshape(-1, 3)).reshape(200, 60)
        ceiling, _ = plane.ceilings(cells)
        assert np.all(value <= ceiling[:, None] + 1e-9)
        # By the slopes: below the value at the side on the same line
        for lower, kept in ((plane.falls, [1, 1, 0]), (None, [1, 0, 1])):
            if lower is None:
                if not plane.open_end:
                    continue
                lower = plane.falls_to_end
            known = lower(cells)
            falls += known.sum()
            side = inside[known] * np.array(kept)
            side = side / side.sum(axis=2, keepdims=True)
            there = plane.value(side.reshape(-1, 3))
            assert np.all(value[known].ravel() <= there + 1e-9)
        # The corner that is cut off
        for cut in (0.3, 0.01):
            x = rng.dirichlet(np.full(3, 0.5), size=300)
            x = (1 - cut) * np.array([0, 1, 0]) + cut * x
            assert np.all(plane.value(x) <= plane.corner(cut) + 1e-9)
    assert falls > 100


def test_the_slopes_are_the_slopes():
    data = _Gaps(np.array([3.0, 1.0, 4.0, 1.5, 9.0]), 2.0, 1)
    plane = GapPlane(data.t, data.since, data.g)
    for x in ([0.3, 0.5, 0.2], [0.8, 0.1, 0.1], [0.2, 0.799999, 1e-6]):
        x = np.array(x)
        _, slope, _ = plane.concave(x[None])
        for k in range(3):
            step = 1e-7 * np.eye(3)[k]
            up, down = (plane.concave((x + s)[None])[0] for s in (step, -step))
            assert (up - down)[0] / 2e-7 == pytest.approx(
                slope[0, k], rel=1e-4
            )


def test_gaps_that_shrink_to_nothing():
    # The best psi falls to 0 at the next failure. Nothing says that the next
    # gap was not 0, unless time has passed since the last failure
    gaps = np.array([9.0, 1.0, 20.0, 2.0, 5.0, 0.4, 3.0, 0.2, 0.6, 0.02])
    data = _Gaps(gaps, 0.0, 1)
    assert no_best_gaps(data) == "psi"
    with pytest.raises(NoFiniteMaximumError, match="since the last failure"):
        fit(gaps, 0.0, 1)
    assert fit(gaps, 0.5, 1).maximum == "verified"
    # A bootstrap's refit is where the search stopped
    with run_offs_kept(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LittlewoodVerrall.fit(gaps, gaps=True)
    assert model.maximum_gap is None


def test_a_model_that_is_not_the_best():
    gaps = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(
        40, random_state=1
    )
    model = LittlewoodVerrall.fit(gaps, gaps=True)
    data = model._data
    alpha, first, last = np.exp(model._u)
    gap, better = prove_gaps(data, (alpha, first, last))
    assert gap == model.maximum_gap and better is None
    gap, better = prove_gaps(data, (alpha, 1.1 * first, last))
    assert gap is None
    assert data.log_likelihood(*better) > data.log_likelihood(
        alpha, 1.1 * first, last
    )


def test_the_gap_is_saved():
    gaps = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(
        40, random_state=1
    )
    model = LittlewoodVerrall.fit(gaps, gaps=True)
    again = type(model).from_dict(model.to_dict())
    assert (again.maximum, again.maximum_gap) == (
        "verified",
        model.maximum_gap,
    )


def test_the_limit_can_have_two_peaks():
    # The search for the best exponential gaps stopped at the lower, and a fit
    # with an alpha of 1.8e14 was returned as above it
    gaps = np.array([0.4469, 2.108, 3.9368, 3.3256, 0.3732])
    best, limit = grid(gaps, 0.0, 1)
    found, first, last = _Gaps(gaps, 0.0, 1).limit_fit()
    assert limit - 1e-9 <= found <= limit + 0.01
    assert first < last
    with pytest.raises(NoFiniteMaximumError):
        fit(gaps, 0.0, 1)


def test_two_to_four_failures_can_have_a_best_fit():
    # They were refused for their number
    rng = np.random.default_rng(SEED)
    said = {"verified": 0, "refused": 0, "not proven": 0}
    for k in range(90):
        gaps = rng.exponential(1 / rng.gamma(0.8, 1.0, 2 + k % 3))
        since = float(rng.exponential(1.0)) if k % 2 else 0.0
        best, limit = grid(gaps, since, 1)
        try:
            model = fit(gaps, since, 1)
        except NoFiniteMaximumError as error:
            said["refused"] += 1
            if "alpha has no estimate" in str(error):
                assert best <= limit + 0.02
            continue
        said[model.maximum] += 1
        assert best <= model.log_likelihood + 1e-6
    # (a gap 2,000 times another can take more cells than a fit looks at)
    assert said["not proven"] < 5
    assert min(said["verified"], said["refused"]) > 5


def test_what_has_no_best_fit_whatever_the_rest():
    # (one gap over psi is u, and log(1 + u) (1 + u) / u only rises with it)
    u = np.geomspace(1e-6, 1e6, 500)
    assert np.all(np.diff(np.log1p(u) * (1 + u) / u) > 0)
    with pytest.raises(ValueError, match="at least 2 failures"):
        fit(np.array([3.0]), 1.0, 1)
    # With a gap of 0 the likelihood has no bound
    gaps = np.array([3.0, 0.0, 5.0])
    small = [
        np.sum(np.log(a) + a * np.log(p) - (a + 1) * np.log(p + gaps))
        for p in 10.0 ** -np.arange(10, 300, 40)
        for a in [3 / np.sum(np.log1p(gaps / p))]
    ]
    assert np.all(np.diff(small) > 50)
    with pytest.raises(NoFiniteMaximumError, match="between failures are 0"):
        fit(gaps, 0.0, 1)


def test_a_model_above_every_limit():
    # What a search that stops at a limit is run from again
    gaps = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(
        40, random_state=1
    )
    model = LittlewoodVerrall.fit(gaps, gaps=True)
    data = model._data
    found = data.log_likelihood(*better_than_limits(data))
    assert data.limit_fit()[0] < found <= model.log_likelihood + 1e-9
    # and none where it is proven that there is no best
    even = _Gaps(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 1.0, 1)
    assert no_best_gaps(even) == "alpha" and better_than_limits(even) is None

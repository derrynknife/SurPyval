"""The cover of the profile likelihood of interval-censored proportional
hazards with late entry (``_profile_cover``): its ceilings hold, and it finds
the higher of two peaks."""

import warnings

import numpy as np
import pytest

from surpyval import CoxPH, IntervalCoxPH
from surpyval.univariate.regression.proportional_hazards import (
    _concave_baseline as concave,
)
from surpyval.univariate.regression.proportional_hazards import (
    _interval_npmle as engine,
)
from surpyval.univariate.regression.proportional_hazards import (
    _profile_cover as profile,
)
from surpyval.univariate.regression.proportional_hazards import interval_cox
from surpyval.utils.maximum_proof import PROVEN_WITHIN

inf = np.inf


def fitted(x, Z, c, tl):
    """The fit's search, and its rows; ``None`` where there is no fit."""
    Z = np.asarray(Z, dtype=float).reshape(len(x), -1)
    kept = np.arange(Z.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            data = interval_cox._validate(x, Z, c, None, tl)
            interval_cox._refuse_runoff(data, kept)
            fit = interval_cox._Fit(data, kept, 1e-10)
        except ValueError:
            return None
    if fit.atoms.verdict != "exists":
        return None
    return fit, concave.rows_of_atoms(fit.atoms, data.n)


def small(rng, p):
    """A few inspected units, some of which entered late."""
    N = int(rng.integers(6, 12))
    Z = rng.normal(size=(N, p)).round(2)
    low = rng.integers(0, 6, N).astype(float)
    c = np.where(rng.random(N) < 0.35, 1, 2)
    x = np.column_stack([low, np.where(c == 1, low, low + 2 + low % 2)])
    early = np.maximum(low - rng.integers(0, 3, N), 0)
    return x, Z, c, np.where(rng.random(N) < 0.6, early, -inf)


def its_profile(fit, beta):
    """The profile by the fit's own search, from a few starts."""
    with np.errstate(all="ignore"):
        return max(
            engine.profile(fit.lik, beta, size * fit.lik.start()).value
            for size in (1.0, 0.1)
        )


@pytest.mark.parametrize("p", [1, 2])
def test_the_ceiling_of_a_box_is_above_the_profile_in_it(p):
    rng = np.random.default_rng([20270102, p])
    checked = 0
    for _ in range(40):
        made = fitted(*small(rng, p))
        if made is None:
            continue
        fit, rows = made
        data = profile._Data(rows, fit.lik.Z)
        if data.ended is None or not data.failed.size:
            continue
        far = np.array(data.far()).reshape(-1, p)
        for half in (0.02, 0.3, 1.5):
            at, h = rng.normal(0, 1.5, p), np.full(p, half)
            with np.errstate(all="ignore"):
                d, on, value = data.at(at)
                top = profile._ceiling(data, at, d, on, h)
                out = profile._ceiling_far(far, at, h)
                exact = profile._ceiling(data, at, d, on, 0.0 * h)
            # At the centre the ceiling is the profile itself
            assert exact == pytest.approx(value, abs=1e-7)
            for _ in range(3):
                beta = at + h * rng.uniform(-1, 1, p)
                there = its_profile(fit, beta)
                assert there <= top + 1e-8
                assert there <= out + 1e-8
                checked += 1
    assert checked > 60


@pytest.mark.parametrize("p", [1, 2])
def test_the_ceiling_holds_with_any_baseline(p):
    """A poor baseline gives a higher ceiling, not a wrong one."""
    rng = np.random.default_rng([20270103, p])
    for _ in range(20):
        made = fitted(*small(rng, p))
        if made is None:
            continue
        fit, rows = made
        data = profile._Data(rows, fit.lik.Z)
        if data.ended is None or not data.failed.size:
            continue
        at, h = rng.normal(0, 1, p), np.full(p, 0.2)
        with np.errstate(all="ignore"):
            d, on, _ = data.at(at)
            d = d * rng.exponential(1, d.size) + 0.01
            top = profile._ceiling(data, at, d, on, h)
        beta = at + h * rng.uniform(-1, 1, p)
        assert its_profile(fit, beta) <= top + 1e-8


def test_no_coefficient_on_a_grid_is_above_a_proven_maximum():
    rng = np.random.default_rng(20270104)
    proven = 0
    for _ in range(40):
        made = fitted(*small(rng, 1))
        if made is None:
            continue
        fit, rows = made
        out = profile.cover(rows, fit.lik.Z, fit.solution.beta)
        if out.gap is None:
            assert out.why
            continue
        proven += 1
        assert 0 <= out.gap <= PROVEN_WITHIN
        assert out.value >= fit.solution.value - 1e-7
        for beta in np.linspace(-8, 8, 17):
            there = its_profile(fit, np.array([beta]))
            assert there <= out.value + out.gap + 1e-8
    assert proven >= 10


def test_the_higher_of_two_peaks_is_found_and_proven():
    """The fit's search stops at -2.70478, at a coefficient of 0.42. The
    profile falls beyond it, and rises to a peak 0.9 higher, far out."""
    x = np.array([[5.0, 5], [4, 4], [5, 7], [1, 4], [6, 6], [3, 5], [4, 4]])
    Z = np.array([-1.03, 1.4, 0.36, 1.76, 0.31, 0.32, 0.21])
    c = np.array([1, 1, 2, 2, 1, 2, 1])
    tl = np.array([4.0, -inf, 4, 0, 5, -inf, -inf])
    fit, rows = fitted(x, Z, c, tl)
    near, dip = (its_profile(fit, np.array([b])) for b in (0.42, 0.5))
    assert near == pytest.approx(-2.704781, abs=1e-6)
    assert dip < near - 0.002
    out = profile.cover(rows, fit.lik.Z, fit.solution.beta)
    assert out.gap is not None and out.gap <= PROVEN_WITHIN
    assert out.value == pytest.approx(-1.80302, abs=1e-5)
    assert out.beta[0] == pytest.approx(10.56, abs=0.1)
    assert its_profile(fit, out.beta) == pytest.approx(out.value, abs=1e-6)
    # (said as it is of the fit)
    for fitter in (IntervalCoxPH, CoxPH):
        model = fitter.fit(x, Z, c=c, tl=tl)
        assert model.maximum == "not proven"
        found = profile.check(model)
        assert found.gap is not None
        assert found.value > model.log_likelihood + 0.9


def test_what_it_does_not_cover_it_says():
    rng = np.random.default_rng(20270105)
    made = None
    while made is None:
        made = fitted(*small(rng, 3))
    fit, rows = made
    out = profile.cover(rows, fit.lik.Z, fit.solution.beta)
    assert (out.gap, out.why) == (None, "one covariate or two")
    assert profile.cover(None, fit.lik.Z, [0.0]).gap is None
    while True:
        made = fitted(*small(rng, 1))
        if made is not None:
            fit, rows = made
            few = profile.cover(rows, fit.lik.Z, fit.solution.beta, most=1)
            if few.boxes:
                break
    assert (few.gap, few.why) == (None, "too many boxes")

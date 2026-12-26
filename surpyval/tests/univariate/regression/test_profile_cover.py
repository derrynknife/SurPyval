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


#: Seven units whose profile has a peak of -2.70478 at a coefficient of 0.42,
#: falls beyond it, and rises to one 0.9 higher, far out.
TWO_PEAKS = {
    "x": np.array([[5.0, 5], [4, 4], [5, 7], [1, 4], [6, 6], [3, 5], [4, 4]]),
    "Z": np.array([-1.03, 1.4, 0.36, 1.76, 0.31, 0.32, 0.21]),
    "c": np.array([1, 1, 2, 2, 1, 2, 1]),
    "tl": np.array([4.0, -inf, 4, 0, 5, -inf, -inf]),
}


def test_the_higher_of_two_peaks_is_found_and_proven():
    fit, rows = fitted(*TWO_PEAKS.values())
    near, dip = (its_profile(fit, np.array([b])) for b in (0.42, 0.5))
    assert near == pytest.approx(-2.704781, abs=1e-6)
    assert dip < near - 0.002
    out = profile.cover(rows, fit.lik.Z, fit.solution.beta)
    assert out.gap is not None and out.gap <= PROVEN_WITHIN
    assert out.value == pytest.approx(-1.80302, abs=1e-5)
    assert out.beta[0] == pytest.approx(10.56, abs=0.1)
    assert its_profile(fit, out.beta) == pytest.approx(out.value, abs=1e-6)


@pytest.mark.parametrize("fitter", [IntervalCoxPH, CoxPH])
def test_the_fit_goes_to_the_higher_peak(fitter):
    model = fitter.fit(**TWO_PEAKS)
    assert model.log_likelihood == pytest.approx(-1.8030196, abs=1e-6)
    assert model.params[0] == pytest.approx(10.558, abs=0.01)
    assert model.maximum == "not proven"
    answer = model.maximum_check()
    assert answer.status == "proven"
    assert answer.gap <= PROVEN_WITHIN


@pytest.mark.parametrize("fitter", [IntervalCoxPH, CoxPH])
def test_a_fit_at_the_lower_peak_is_said_to_be_beaten(fitter, monkeypatch):
    monkeypatch.setattr(profile, "_SMALL", 0)
    model = fitter.fit(**TWO_PEAKS)
    assert model.log_likelihood == pytest.approx(-2.704781, abs=1e-6)
    assert model.maximum == "not proven"
    answer = model.maximum_check()
    assert answer.status == "beaten" and answer.maximum_exists
    assert answer.by == pytest.approx(0.90176, abs=1e-4)
    assert answer.params[0] == pytest.approx(10.56, abs=0.1)
    assert model.maximum == "local maximum"


def test_what_it_does_not_cover_it_says():
    rng = np.random.default_rng(20270105)
    made = None
    while made is None:
        made = fitted(*small(rng, 3))
    fit, rows = made
    out = profile.cover(rows, fit.lik.Z, fit.solution.beta)
    assert (out.gap, out.why) == (
        None,
        "the slower proof is for one covariate or two",
    )
    assert profile.cover(None, fit.lik.Z, [0.0]).gap is None
    while True:
        made = fitted(*small(rng, 1))
        if made is not None:
            fit, rows = made
            few = profile.cover(rows, fit.lik.Z, fit.solution.beta, most=1)
            if few.boxes:
                break
    assert (few.gap, few.why) == (None, "too many boxes were needed")


def test_a_gap_past_the_limit_is_not_a_proof(monkeypatch):
    """The cover's gap and what the fit is short by can each be within the
    limit, and together past it."""
    model = IntervalCoxPH.fit(**TWO_PEAKS)
    beta = np.asarray(model.beta, dtype=float)
    for gap, short, status in (
        (0.4 * PROVEN_WITHIN, 0.4 * PROVEN_WITHIN, "proven"),
        (0.8 * PROVEN_WITHIN, 0.8 * PROVEN_WITHIN, "exists"),
    ):
        found = profile.Cover(beta, model.log_likelihood + short, gap, 1)
        monkeypatch.setattr(profile, "check", lambda _, found=found: found)
        assert profile.maximum_check(model).status == status
        assert model.maximum == "not proven"

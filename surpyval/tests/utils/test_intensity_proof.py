"""The proof that a Crow-AMSAA, Duane or Cox-Lewis intensity, plain or
proportional, is at the maximum of its likelihood
(``utils.intensity_proof``)."""

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.recurrent import (
    CoxLewis,
    CrowAMSAA,
    Duane,
    GoelOkumoto,
    ProportionalIntensityNHPP,
)
from surpyval.utils.intensity_proof import prove_intensity
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

PROCESSES = {"CrowAMSAA": CrowAMSAA, "Duane": Duane, "CoxLewis": CoxLewis}


def _systems(rng, m, late=False):
    """``m`` systems, each watched from its own age to its own end, with
    their events at whole ages."""
    out = []
    for i in range(m):
        end = float(rng.integers(20, 60))
        entry = float(rng.integers(1, 6)) if late else 0.0
        n = rng.poisson(4) + 1
        events = np.sort(rng.integers(int(entry) + 1, int(end), n))
        out.append((events.astype(float), entry, end, float(i % 2)))
    return out


def _rows(systems):
    x, i, c, tl, z = [], [], [], [], []
    for k, (events, entry, end, group) in enumerate(systems):
        n = len(events)
        x += [*events, end]
        i += [k] * (n + 1)
        c += [0] * n + [1]
        tl += [entry] * (n + 1)
        z += [[group]] * (n + 1)
    return {"x": x, "i": i, "c": c, "tl": tl}, np.array(z)


def _data(rows, Z=None):
    """The rows as the fitters hold them."""
    return handle_xicn(Z=Z, **{"n": None, "tl": None, **rows})


def _log_likelihood(name, p, systems, coef=0.0):
    out = 0.0
    for events, entry, end, group in systems:
        if name == "CrowAMSAA":
            log_rate = np.log(p[1]) - p[1] * np.log(p[0])
            log_rate = log_rate + (p[1] - 1) * np.log(events)
            watched = (end / p[0]) ** p[1] - (entry / p[0]) ** p[1]
        elif name == "Duane":
            log_rate = np.log(p[0] * p[1]) + (p[0] - 1) * np.log(events)
            watched = p[1] * (end ** p[0] - entry ** p[0])
        else:
            log_rate = p[0] + p[1] * events
            watched = np.exp(p[0]) * (
                np.exp(p[1] * end) - np.exp(p[1] * entry)
            )
            watched = watched / p[1]
        out += np.sum(log_rate + coef * group)
        out -= np.exp(coef * group) * watched
    return float(out)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("name", PROCESSES)
def test_no_search_goes_above_the_ceiling(name, late):
    rng = np.random.default_rng([31, late, list(PROCESSES).index(name)])
    for _ in range(6):
        systems = _systems(rng, 3, late)
        rows, _ = _rows(systems)
        if not late:
            del rows["tl"]
        m = PROCESSES[name].fit(**rows)
        params, gap = prove_intensity(PROCESSES[name], _data(rows), m.params)
        assert gap is not None and 0 <= gap <= PROVEN_WITHIN
        assert params == pytest.approx(m.params, rel=1e-3)
        here = _log_likelihood(name, params, systems)
        with np.errstate(all="ignore"):
            found = minimize(
                lambda p: -_log_likelihood(name, p, systems),
                params * [1.1, 0.95],
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000},
            )
        assert -found.fun <= here + gap + 1e-9


@pytest.mark.parametrize("name", PROCESSES)
def test_a_proportional_intensity_is_proven(name):
    """With a system watched from age 0 and a shape below 1 too, where
    autograd has no slope of the intensity at 0."""
    rng = np.random.default_rng([32, list(PROCESSES).index(name)])
    for _ in range(3):
        systems = _systems(rng, 6)
        rows, Z = _rows(systems)
        dist = PROCESSES[name]
        m = ProportionalIntensityNHPP.fit(
            rows["x"], Z, i=rows["i"], c=rows["c"], baseline=dist
        )
        full = np.r_[m.params, m.coeffs]
        data = _data(rows, Z)
        full, gap = prove_intensity(dist, data, full, data.Z)
        assert gap is not None and 0 <= gap <= PROVEN_WITHIN
        here = _log_likelihood(name, full[:2], systems, full[2])
        for _ in range(20):
            other = full * (1 + rng.normal(size=3) * rng.choice([1e-4, 0.05]))
            there = _log_likelihood(name, other[:2], systems, other[2])
            assert there <= here + gap + 1e-9


def test_a_poor_start_is_taken_to_the_maximum():
    systems = _systems(np.random.default_rng(7), 3)
    rows, _ = _rows(systems)
    m = CrowAMSAA.fit(**rows)
    params, gap = prove_intensity(
        CrowAMSAA, _data(rows), m.params * [2.0, 1.5]
    )
    assert gap <= PROVEN_WITHIN
    assert params == pytest.approx(m.params, rel=1e-4)


def test_a_coefficient_that_is_held_stays():
    """An aliased one, at 0."""
    systems = _systems(np.random.default_rng(3), 6)
    rows, Z = _rows(systems)
    m = ProportionalIntensityNHPP.fit(
        rows["x"], Z, i=rows["i"], c=rows["c"], baseline=Duane
    )
    data = _data(rows, Z)
    twice = np.c_[data.Z, data.Z]
    start = np.r_[m.params, m.coeffs, 0.0]
    params, gap = prove_intensity(Duane, data, start, twice, held=[3])
    assert gap <= PROVEN_WITHIN
    assert params[3] == 0.0
    assert params[:3] == pytest.approx(start[:3], rel=1e-3)
    # (free, the two columns have no single maximum)
    assert prove_intensity(Duane, data, start, twice)[1] is None


def test_there_is_no_proof_without_a_maximum():
    x = [3.0, 9.0, 20.0, 5.0, 14.0, 20.0, 20.0, 20.0]
    i = [0, 0, 0, 1, 1, 1, 2, 3]
    c = [0, 0, 1, 0, 0, 1, 1, 1]
    Z = np.array([0, 0, 0, 0, 0, 0, 1, 1.0]).reshape(-1, 1)
    # The items with Z = 1 have no event: their coefficient runs off
    with pytest.raises(NoFiniteMaximumError, match="separates the events"):
        ProportionalIntensityNHPP.fit(x, Z, i=i, c=c, baseline=CrowAMSAA)
    rest = CrowAMSAA.fit(x[:6], i[:6], c[:6])
    data = _data({"x": x, "i": i, "c": c}, Z)
    for coefficient in (-1.0, -10.0, -30.0):
        full = np.r_[rest.params, coefficient]
        _, gap = prove_intensity(CrowAMSAA, data, full, data.Z)
        assert gap is None
    # Every event at the last age: the shape runs off
    late = _data({"x": [30.0, 30.0], "i": [0, 1], "c": [0, 0]})
    assert prove_intensity(CrowAMSAA, late, [20.0, 3.0])[1] is None


def test_nothing_is_said_of_counts_and_of_other_intensities():
    """A count over an interval adds the log of an integral, which is not
    concave; nor is a Goel-Okumoto intensity listed."""
    events = {"x": [1.0, 2, 4, 7, 15, 40], "i": [1] * 6, "c": [0] * 5 + [1]}
    assert prove_intensity(GoelOkumoto, _data(events), [5.0, 0.1]) is None
    windows = np.array([[0.0, 10.0], [10.0, 20.0], [20.0, 30.0]])
    counts = {"x": windows, "i": [1] * 3, "c": [2] * 3, "n": [5, 3, 2]}
    assert prove_intensity(CrowAMSAA, _data(counts), [5.0, 1.0]) is None

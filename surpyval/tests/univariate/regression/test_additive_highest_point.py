"""On which data an additive hazards likelihood has a highest point: the
condition of ``_exists``, against the ridge's and against the likelihood far
off, worked out here in many digits."""

import mpmath
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.additive_hazards._exists import (
    balanced,
    has_highest_point,
)
from surpyval.univariate.regression.additive_hazards._ridge import find_ridge

BASELINES = ("Weibull", "LogNormal", "Normal", "Gumbel", "Logistic", "Gamma")


def _told(name, x, c, Z):
    data = sp.SurpyvalData(x, c, Z=Z)
    return has_highest_point(getattr(sp, name), data, data.Z)[0]


def test_what_is_in_a_balance():
    Z = np.array([[0.0, 0], [1, 0], [-1, 1], [0, -1], [1, 1], [0, 2]])
    # (rows 1 to 3 add to 0, and with them any other can)
    assert balanced(Z).all()
    assert balanced(Z[[0, 1, 2, 4]]).tolist() == [True, False, False, False]
    assert balanced(np.array([[1.0], [2.0]])).tolist() == [False, False]


def test_never_beside_a_ridge():
    both = 0
    for seed in range(400):
        rng = np.random.default_rng([61, seed])
        n, p = int(rng.integers(5, 14)), int(rng.integers(1, 3))
        low = 0 if rng.random() < 0.5 else -2
        Z = rng.integers(low, 2 - low // 2, (n, p)).astype(float)
        x = rng.integers(1, 12, n).astype(float)
        c = (rng.random(n) < 0.25).astype(int)
        c[0] = 0
        if np.linalg.matrix_rank(Z) < p:
            continue
        data = sp.SurpyvalData(x, c, Z=Z)
        for name in BASELINES:
            start = np.r_[5.0, 2.0, np.zeros(p)]
            fitter = getattr(sp, f"{name}AH")
            ridge = find_ridge(fitter, data, start, set()) is not None
            has = has_highest_point(fitter.dist, data, data.Z)[0]
            assert not (ridge and has), (seed, name)
            both += bool(has)
    assert both > 500


def _far(x, c, z, b, name):
    """The highest log-likelihood over the coefficient of one covariate, and
    over the places of a baseline with the shape (or one over the scale)
    ``b``, in 700 digits: at each end of the support and within it."""
    mp = mpmath.mp
    ages = sorted(set(x))
    places = [t for t in ages] + [
        (s + t) / 2 for s, t in zip(ages[:-1], ages[1:])
    ]
    best = -mpmath.inf
    with mpmath.workdps(700):
        for place in places:
            if name == "Weibull":
                H = [mp.power(mp.mpf(t) / place, b) for t in x]
                h = [b * v / t for v, t in zip(H, x)]
            else:
                d = [b * (mp.mpf(t) - place) for t in x]
                sf = [mp.erfc(v / mp.sqrt(2)) / 2 for v in d]
                H = [-mp.log(v) for v in sf]
                h = [b * mp.npdf(v) / s for v, s in zip(d, sf)]
            # The support: h + e >= 0 and H + x e >= 0 at every unit
            low = max(
                [
                    -min(hi, Hi / t) / w
                    for hi, Hi, t, w in zip(h, H, x, z)
                    if w > 0
                ]
                or [-mp.mpf(1)]
            )
            size = max(abs(low), mp.mpf("0.01"))
            near = [
                low + size * mp.mpf(10) ** -k
                for k in (0, 1, 2, 4, 8, 20, 60, 200, 400)
            ]
            for beta in [*near, 0, 0.02, 0.1, 0.5]:
                hazard = [hi + beta * w for hi, w in zip(h, z)]
                if any(v <= 0 for v, k in zip(hazard, c) if k == 0):
                    continue
                total = sum(mp.log(v) for v, k in zip(hazard, c) if k == 0)
                total -= sum(Hi + t * beta * w for Hi, t, w in zip(H, x, z))
                best = max(best, total)
    return float(best)


@pytest.mark.parametrize("name", ["Weibull", "Normal"])
def test_the_likelihood_falls_as_the_baseline_concentrates(name):
    tried = 0
    for seed in range(40):
        rng = np.random.default_rng([62, seed])
        n = int(rng.integers(5, 9))
        x = [int(v) for v in rng.integers(2, 12, n)]
        z = [int(v) for v in rng.integers(0, 2, n)]
        c = [int(v) for v in rng.random(n) < 0.2]
        if not any(z) or all(c):
            continue
        if _told(name, x, c, np.array(z, float)[:, None]):
            tried += 1
            levels = [_far(x, c, z, b, name) for b in (100, 200, 400)]
            assert levels[0] > levels[1] > levels[2], seed
    assert tried >= 10


def test_one_group_at_one_age_can_undo_two_failures_at_0():
    # The baseline gathers at 5 and the group's is cancelled at 20
    x, z, c = [4, 5, 20, 20, 20], [0, 0, 1, 1, 1], [0] * 5
    Z = np.array(z, float)[:, None]
    assert _told("Weibull", x, c, Z) is None
    levels = [_far(x, c, z, b, "Weibull") for b in (10, 20, 40, 80)]
    assert np.all(np.diff(levels) > 30)
    # Not so for a Normal, nor for a Weibull once the group has two ages
    assert _told("Normal", x, c, Z) is True
    assert _told("Weibull", [4, 5, 20, 20, 21], c, Z) is True
    levels = [_far([4, 5, 20, 20, 21], c, z, b, "Weibull") for b in (40, 80)]
    assert levels[1] < levels[0]


def test_the_model_says_so():
    x = [4, 7, 9, 12, 5, 8, 11, 15]
    Z = [[0]] * 4 + [[1]] * 4
    model = sp.LogNormalAH.fit(x, Z)
    assert model.maximum_exists is True
    ridge = sp.WeibullAH.fit([4, 5, 6, 9], Z=[[1], [1], [1], [0]])
    assert ridge.maximum_exists is False

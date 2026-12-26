"""On which data an additive hazards likelihood has a highest point: the
condition of ``_exists``, against the ridge's and against the likelihood far
off, worked out here in many digits."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.additive_hazards._earlier_ridge import (
    rises_earlier,
)
from surpyval.univariate.regression.additive_hazards._exists import (
    balanced,
    exists,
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
            ridge = ridge or bool(rises_earlier(fitter, data, start, set()))
            has = has_highest_point(fitter.dist, data, data.Z)[0]
            assert not (ridge and has), (seed, name)
            both += bool(has)
    assert both > 500


def _far(x, c, z, b, name):
    """The highest log-likelihood over the coefficient of one covariate, and
    over the places of a baseline with the shape (or one over the scale)
    ``b``, in 700 digits: at each end of the support and within it."""
    mpmath = pytest.importorskip("mpmath")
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


def _gathers(name, x, c, z):
    data = sp.SurpyvalData(
        np.array(x, float), c, Z=np.array(z, float)[:, None]
    )
    fitter = getattr(sp, f"{name}AH")
    return rises_earlier(fitter, data, [5.0, 2.0, 0.0], set())


def test_a_baseline_that_gathers_before_the_last_failures():
    z = [0, 0, 1, 1, 1]
    assert _gathers("Weibull", [4, 5, 20, 20, 20], [0] * 5, z) == 5
    # What the failure at 4 loses is not paid for by a Normal's logs
    assert _gathers("Normal", [4, 5, 20, 20, 20], [0] * 5, z) is None
    # With both at 5 nothing is lost
    assert _gathers("Normal", [5, 5, 20, 20, 20], [0] * 5, z) == 5
    # One failure after it pays exactly at 25 / 4: 5 / 4 is 25 / 4 over 5
    assert _gathers("Weibull", [4, 5, 6.25], [0] * 3, [0, 0, 1]) == 5
    assert _gathers("Weibull", [4, 5, 6.2499], [0] * 3, [0, 0, 1]) is None
    assert _gathers("Gumbel", [4, 5, 6], [0] * 3, [0, 0, 1]) == 5
    assert _gathers("Gumbel", [4, 5, 5.99], [0] * 3, [0, 0, 1]) is None


def test_the_model_says_that_it_has_none():
    x, Z = [4, 5, 20, 20, 20], [[0], [0], [1], [1], [1]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z)
    assert model.maximum_exists is False
    assert model.maximum not in ("verified", "not proven")


def test_the_likelihood_rises_where_that_is_said():
    seen = 0
    for seed in range(300):
        rng = np.random.default_rng([63, seed])
        n = int(rng.integers(3, 7))
        z = [int(v) for v in rng.integers(0, 2, n)]
        x = [int(v) for v in rng.integers(2, 8, n)]
        late = int(rng.integers(6, 15))
        x = [late if v else t for t, v in zip(x, z)]
        c = [int(v) for v in rng.random(n) < 0.2]
        if all(c) or not any(z) or _gathers("Weibull", x, c, z) is None:
            continue
        seen += 1
        if seen <= 12:
            levels = [_far(x, c, z, b, "Weibull") for b in (50, 100, 200)]
            assert levels[0] < levels[1] < levels[2], seed
    assert seen >= 12


@pytest.mark.parametrize(
    "x, c, Z, exists",
    [
        # every earlier failure has a covariate that adds to its hazard
        ([2, 3, 5, 6], [0, 0, 1, 0], [[1, 0], [0, 1], [1, 1], [0, 0]], False),
        # as much covariate pulls each way, but for a rounding of 1e-12
        ([2, 3, 5, 6], [0, 0, 1, 0], [[1], [1], [-1e-12], [0]], None),
        # the last failure's own unit is moved down, and stands a little of it
        ([1, 2, 2.5, 3], [0, 0, 0, 0], [[1], [1], [2], [-1]], False),
        # units found failed
        ([2, 3, 4, 6], [0, 0, -1, 0], [[1], [1], [1], [0]], False),
    ],
)
def test_no_highest_point_is_said_on_exact_numbers(x, c, Z, exists):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z=Z, c=c)
    assert model.maximum_exists is exists


@pytest.mark.parametrize(
    "held",
    [{"fixed": {"beta": 2.0}}, {"fixed": {"coef_0": 0.05}}, {"center": True}],
)
def test_nothing_is_said_of_another_likelihood(held):
    # (the ridge's data: with a parameter held, or the covariates measured from
    # their means, the theorem is of another model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit([4, 5, 6, 9], Z=[[1], [1], [1], [0]], **held)
    assert model.maximum_exists is None
    assert model.maximum_check().status != "none"
    assert "no highest point" not in repr(model)


def test_no_highest_point_is_kept_when_saved():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit([4, 5, 6, 9], Z=[[1], [1], [1], [0]])
    assert model.maximum == "local maximum"
    again = type(model).from_dict(model.to_dict())
    assert model.maximum_exists is False and again.maximum_exists is False


@pytest.mark.parametrize("small, said", [(0.0, False), (-1e-12, None)])
def test_the_warning_says_no_more_than_the_proof(small, said):
    # two of a group alive after the last failure, and one more row, which a
    # covariate of -1e-12 leaves to rounding
    x = [4, 5, 6, 9, 11, 11, 3]
    c = [0, 0, 0, 0, 1, 1, 1]
    Z = [[1, 0], [1, 0], [1, 0], [0, 0], [0, 1], [0, 1], [small, 0]]
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        model = sp.WeibullAH.fit(x, Z=Z, c=c)
    assert model.maximum_exists is said
    words = " ".join(str(each.message) for each in heard) + repr(model)
    assert ("has no highest point" in words) == (said is False)


def test_an_answer_names_its_theorem():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = sp.WeibullAH.fit(
            [4, 7, 9, 12, 5, 8, 11, 15], [[0]] * 4 + [[1]] * 4
        )
        none = sp.WeibullAH.fit([4, 5, 6, 9], Z=[[1], [1], [1], [0]])
    for model, theorem in (
        (found, "Theorems A3 and A4"),
        (none, "Theorem A11"),
    ):
        told = repr(model.maximum_check())
        assert "proven" in told and theorem in told


def test_a_weibull_needs_only_the_last_unit_late():
    # The last unit cancels only with one seen first of all
    x, z, c = [2, 5, 7, 9], [-1, 0, 1, 1], [0] * 4
    Z = np.array(z, float)[:, None]
    assert _told("Weibull", x, c, Z) is True
    assert _told("Gumbel", x, c, Z) is None
    levels = [_far(x, c, z, b, "Weibull") for b in (20, 40, 80)]
    assert levels[0] > levels[1] > levels[2]
    model = sp.WeibullAH.fit(x, Z)
    theorem = "proofs/additive_weibull: Theorem 5"
    assert exists(model) == (True, exists(model).why, theorem)


@pytest.mark.parametrize("name", ["Weibull", "Gumbel"])
def test_a_late_balance_need_not_be_of_zeros(name):
    # Theorem A3 of docs/proofs/additive_distributional.rst: the failure at 2
    # is a balance, and those at 4 and 9 are one that is later throughout and
    # holds the last failure
    x, Z = [2, 3, 4, 5, 6, 9], np.array([[0.0], [0], [-1], [1], [0], [1]])
    data = sp.SurpyvalData(x, [0] * 6, Z=Z)
    found = has_highest_point(getattr(sp, name), data, data.Z)
    theorem = "proofs/additive_distributional: Theorems A3 and A4"
    assert found[0] is True and found[2] == theorem

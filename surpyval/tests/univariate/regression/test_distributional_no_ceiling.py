"""Distributional fits of one covariate whose likelihood has no upper limit
say that they are at a local maximum, and only where it is shown."""

import json
import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.univariate.regression.distributional._no_ceiling import (
    _a_line_serves,
    has_no_ceiling,
)
from surpyval.utils.no_maximum import state_of_checks

# (the law of the life, or of its logarithm, in its location and scale)
LAWS = {
    "Normal": (stats.norm, False),
    "Logistic": (stats.logistic, False),
    "Gumbel": (stats.gumbel_l, False),
    "GumbelLEV": (stats.gumbel_r, False),
    "LogNormal": (stats.norm, True),
    "LogLogistic": (stats.logistic, True),
    "Weibull": (stats.gumbel_l, True),
}


def _data(rng, name, running):
    """Small data, two rows or more to a value of the covariate at times,
    and their ages on the scale of the location as decimals."""
    n = int(rng.integers(5, 10))
    z = (rng.normal(size=n) * 3).round(int(rng.integers(0, 2)))
    if LAWS[name][1]:
        y = (3 + z / 3 + 0.5 * rng.normal(size=n)).round(2)
    else:
        y = (20 + 2 * z / 3 + 3 * rng.normal(size=n)).round(2)
    return y, z, (rng.random(n) < running).astype(int), rng.integers(1, 4, n)


def _claimed(name, y, z, c, n, on=(True, True), tl=None):
    x = np.exp(y) if LAWS[name][1] else y
    data = sp.SurpyvalData(x, c, n, Z=z[:, None], tl=tl)
    first = "log" if name in ("Weibull", "LogLogistic") else "identity"
    return has_no_ceiling(getattr(sp, name), (first, "log"), on, data)


def _way_up(y, z, c, w, slopes=True):
    """In exact arithmetic, a way up without end: ``(side, pivot, a, b)``,
    the scale falling to 0 where ``side * z`` is below ``pivot`` (everywhere
    where that is ``None``) and the locations ``a + b z``; ``None`` where
    there is none, ``"edge"`` where the likelihood neither rises nor falls.
    ``b`` is 0 unless it ``slopes``."""
    y, z, w = ([Fraction(str(v)) for v in part] for part in (y, z, w))
    every, edge = range(len(y)), None
    for side in (1, -1):
        u = [side * v for v in z]
        for pivot in [*sorted(set(u))[1:], None]:
            near = [i for i in every if pivot is None or u[i] < pivot]
            f = [i for i in near if c[i] == 0]
            q = [i for i in near if c[i] == 1]
            if not f:
                continue
            rate = sum(
                w[i] * (1 if pivot is None else pivot - u[i])
                for i in every
                if c[i] == 0
            )
            if rate < 0:
                continue
            i = f[0]
            other = next((j for j in f if u[j] != u[i]), None)
            if not slopes:
                b = Fraction(0)
            elif other is not None:
                b = (y[other] - y[i]) / (u[other] - u[i])
            else:
                low = [(y[j] - y[i]) / (u[j] - u[i]) for j in q if u[j] > u[i]]
                top = [(y[j] - y[i]) / (u[j] - u[i]) for j in q if u[j] < u[i]]
                b = Fraction(0)
                if low and top:
                    b = (max(low) + min(top)) / 2
                elif low:
                    b = max(low) + 1
                elif top:
                    b = min(top) - 1
            line = [y[i] + b * (u[j] - u[i]) for j in every]
            if all(line[j] == y[j] for j in f) and all(
                line[j] >= y[j] for j in q
            ):
                if rate > 0:
                    return side, pivot, y[i] - b * u[i], b * side
                edge = "edge"
    return edge


def _along(name, way, steep, y, z, c, n):
    """The log-likelihood (of the logarithms, for a law of them) on the way
    up, with the log of the scale rising by ``steep`` a unit, less that of the
    rows at the pivot, which is the same however steep."""
    side, pivot, a, b = way
    law = LAWS[name][0]
    total = 0.0
    for age, at, run, count in zip(y, z, c, n):
        u = side * Fraction(str(at))
        if u == pivot:
            continue
        left = float(Fraction(str(age)) - a - b * Fraction(str(at)))
        rise = -steep if pivot is None else steep * float(u - pivot)
        away = left * np.exp(-rise) if left else 0.0
        with np.errstate(all="ignore"):
            each = law.logsf(away) if run else law.logpdf(away) - rise
        total += count * float(each)
    return total


@pytest.mark.parametrize("name", LAWS)
def test_it_is_claimed_where_the_likelihood_rises_without_end(name):
    claims = 0
    for seed in range(150):
        rng = np.random.default_rng([71, seed])
        y, z, c, n = _data(rng, name, 0.4 * (seed % 2))
        way = _way_up(y, z, c, n)
        if way == "edge":
            continue
        assert _claimed(name, y, z, c, n) == (way is not None), seed
        if way is not None:
            claims += 1
            steps = [_along(name, way, k, y, z, c, n) for k in (30, 50, 70)]
            assert steps[2] > steps[1] + 1 > steps[0] + 2, seed
    assert claims >= 50


def test_with_the_covariate_on_the_scale_alone():
    claims = 0
    for seed in range(400):
        rng = np.random.default_rng([73, seed])
        y, z, c, n = _data(rng, "Normal", 0.4 * (seed % 2))
        y = np.round(y / 3)  # (ages in common, that a level line can serve)
        way = _way_up(y, z, c, n, slopes=False)
        if way == "edge":
            continue
        claim = _claimed("Normal", y, z, c, n, on=(False, True))
        assert claim == (way is not None), seed
        if claim:
            claims += 1
            steps = [_along("Normal", way, k, y, z, c, n) for k in (30, 70)]
            assert steps[1] > steps[0] + 1, seed
    assert claims >= 50


@pytest.mark.parametrize("name", LAWS)
def test_what_the_fit_says(name):
    said = 0
    for seed in range(8):
        rng = np.random.default_rng([72, seed])
        y, z, c, n = _data(rng, name, 0.2)
        x = np.exp(y) if LAWS[name][1] else y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = sp.Distributional(getattr(sp, name)).fit(
                    x, z[:, None], c=c, n=n
                )
            except ValueError:
                continue
        if _claimed(name, y, z, c, n):
            assert model.maximum not in ("verified", "not proven")
            said += model.maximum == "local maximum"
        else:
            assert model.maximum != "local maximum"
    assert said >= 1


def test_a_line_serves_what_it_can():
    y, z = np.array([5.0, 7.0, 6.0]), np.array([0.0, 1.0, 2.0])
    failed = np.array([True, True, True])
    assert _a_line_serves(y[:2], z[:2], failed[:2], True)
    assert not _a_line_serves(y[:2], z[:2], failed[:2], False)
    assert not _a_line_serves(y, z, failed, True)
    # A unit running past the line, and one before it
    failed = np.array([True, True, False])
    assert _a_line_serves(np.array([5.0, 7.0, 8.9]), z, failed, True)
    assert not _a_line_serves(np.array([5.0, 7.0, 9.1]), z, failed, True)
    # Through one failure, above a unit on each side, or not
    failed = np.array([False, True, False])
    assert _a_line_serves(np.array([4.0, 5.0, 5.9]), z, failed, True)
    assert not _a_line_serves(np.array([5.5, 5.0, 5.5]), z, failed, True)
    # Two ages at one value of the covariate
    both = np.array([True, True])
    assert not _a_line_serves(np.array([5.0, 6.0]), np.zeros(2), both, True)
    assert _a_line_serves(np.array([5.0, 5.0]), np.zeros(2), both, True)


# (two lone failures far below the rest of the covariate)
X = np.array([12.0, 31.0, 18.0, 25.0, 21.0, 24.0])
Z = np.array([0.0, 1.0, 5.0, 5.1, 5.2, 5.4])


def _fit(**kwargs):
    with warnings.catch_warnings():
        # (the usual estimate: nothing to warn of)
        warnings.simplefilter("error")
        return sp.Distributional(sp.LogNormal).fit(X, Z[:, None], **kwargs)


def test_the_fit_says_so_and_goes_on_as_before():
    model = _fit()
    assert model.maximum == "local maximum"
    assert model.maximum_gap is None
    assert state_of_checks(model) == "not proven"
    assert "no highest point" in repr(model)
    assert np.all(np.isfinite(model.standard_errors()))
    assert np.all(np.isfinite(model.cb([20.0], [[5.0]])))
    assert model.likelihood_ratio_test()["df"] == 2
    for again in (
        type(model).from_dict(json.loads(json.dumps(model.to_dict()))),
        pickle.loads(pickle.dumps(model)),
    ):
        assert again.maximum == "local maximum"
        assert state_of_checks(again) == "not proven"
        assert "no highest point" in repr(again)
    assert model.with_params(model.params).maximum == "not applicable"
    assert "highest point" not in repr(model.with_params(model.params))


def test_nothing_is_said_of_other_fits():
    # A covariate on the location alone; two covariates; a held shape
    assert _fit(covariates={"mu": [0]}).maximum == "verified"
    n = np.ones(X.size, dtype=int)
    c = np.zeros(X.size, dtype=int)
    assert _claimed("LogNormal", np.log(X), Z, c, n)
    assert not _claimed("LogNormal", np.log(X), Z, c, n, on=(True, False))
    # (a level line serves the two far ones only where they are of one age)
    level = np.log(np.r_[X[1], X[1:]])
    assert not _claimed("LogNormal", np.log(X), Z, c, n, on=(False, True))
    assert _claimed("LogNormal", level, Z, c, n, on=(False, True))
    two = sp.SurpyvalData(X, c, n, Z=np.c_[Z, Z**2])
    links = ("identity", "log")
    assert not has_no_ceiling(sp.LogNormal, links, (True, True), two)
    # Entries change nothing; intervals are not known
    assert _claimed("LogNormal", np.log(X), Z, c, n, tl=X / 2)
    assert not _claimed("LogNormal", np.log(X), Z, np.r_[-1, c[1:]], n)

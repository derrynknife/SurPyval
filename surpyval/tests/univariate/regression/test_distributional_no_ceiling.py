"""Distributional fits whose likelihood has no upper limit say so, or that they
are at a local maximum, and only where it is shown."""

import itertools
import json
import pickle
import warnings
from fractions import Fraction

import autograd.numpy as anp
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import OptimizeResult, linprog

import surpyval as sp
from surpyval.univariate.parametric.fitters.runaway import search_derivatives
from surpyval.univariate.regression._fit_skeleton import SearchVerdict
from surpyval.univariate.regression.distributional._no_ceiling import (
    _a_line_serves,
    _planes,
    has_no_ceiling,
)
from surpyval.univariate.regression.distributional.fitter import (
    _joint_run_off,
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
    columns = tuple(np.arange(int(acts)) for acts in on)
    return has_no_ceiling(
        getattr(sp, name), (first, "log"), columns, data, np.ones(1)
    )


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
        told = np.unique(z[c == 0]).size > 1  # (else only that there is none)
        want = True if way is not None else False if told else None
        assert _claimed(name, y, z, c, n) is want, seed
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
        assert claim is (True if way is not None else None), seed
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
            assert not model._no_highest_point
            if model.maximum == "local maximum":
                # (one with a higher point known, short of no end)
                assert model.maximum_exists is True
                assert model.maximum_check().status == "beaten"
    assert said >= 1


def test_units_running_on_the_only_line_there_is():
    # Two of them, on either side of a failure: their ages say that one slope
    # will do, to a digit that their differences have lost
    y = np.array([1000000.004, 1000000.002, 1000000, 1000000.006, 999999.999])
    z = np.array([0.003, 0.002, 0.001, 0.004, 0.001])
    c, n = np.array([0, 1, 0, 1, 0]), np.ones(5, dtype=int)
    assert _way_up(y, z, c, n) is not None
    assert _claimed("Normal", y, z, c, n) is None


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
    on, at = (np.arange(2), np.arange(1)), np.ones(1)
    assert has_no_ceiling(sp.LogNormal, links, on, two, at)
    # (with one unit still running, nothing is said of two covariates)
    some = sp.SurpyvalData(X, np.r_[c[1:], 1], n, Z=np.c_[Z, Z**2])
    assert has_no_ceiling(sp.LogNormal, links, on, some, at) is None
    # Entries change nothing; intervals are not known
    assert _claimed("LogNormal", np.log(X), Z, c, n, tl=X / 2)
    assert not _claimed("LogNormal", np.log(X), Z, np.r_[-1, c[1:]], n)


def _some_planes_serve(Z, w):
    """Whether any choice of three failures for the plane of the locations
    leaves a way up: the log of the scale negative at no other failure, and
    its sum over them all negative. (All there is, of failures in general
    position.)"""
    A = np.column_stack([np.ones(len(Z)), (Z - Z.mean(0)) / Z.std(0)])
    for served in itertools.combinations(range(len(Z)), 3):
        rest = np.delete(A, served, axis=0)
        found = linprog(
            w @ A / w.sum(),
            A_ub=-rest,
            b_ub=np.zeros(len(rest)),
            bounds=[(-1, 1)] * 3,
        )
        if found.status == 0 and found.fun < -1e-7:
            return True
    return False


def test_the_planes_show_it_only_where_it_is_so():
    shown, some = 0, 0
    for seed in range(60):
        rng = np.random.default_rng([74, seed])
        n = int(rng.integers(6, 12))
        Z = rng.normal(size=(n, 2)).round(2)
        w = np.ones(n)
        w[int(rng.integers(n))] = int(10 ** rng.uniform(0, 4))
        so = _some_planes_serve(Z, w)
        some += so
        # (from the slopes of a search, near a spike or not)
        for slopes in rng.normal(size=(4, 2)):
            if _planes(Z, Z, w, slopes):
                shown += 1
                assert so, seed
    assert some >= 30 and shown >= 30


def _two(seed):
    rng = np.random.default_rng([81, seed, 2])
    n = int(rng.integers(8, 25))
    Z = rng.normal(size=(n, 2)).round(2)
    x = (20 + 2 * Z[:, 0] + 3 * rng.normal(size=n)).round(3)
    count = np.ones(n, dtype=int)
    count[int(rng.integers(n))] = int(10 ** rng.uniform(0, 6))
    return x, Z, count


def test_fits_of_two_covariates():
    said = {"no finite maximum": 0, "local maximum": 0, "not proven": 0}
    for seed in range(0, 60, 5):
        x, Z, count = _two(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.Distributional(sp.Gumbel).fit(x, Z, n=count)
        said[model.maximum] = said.get(model.maximum, 0) + 1
        if model.maximum in ("no finite maximum", "local maximum"):
            assert _some_planes_serve(Z, count), seed
    assert min(said["no finite maximum"], said["not proven"]) >= 1


def _one_row_of_many(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 15))
    z = rng.normal(size=n).round(2)
    x = (20 + 2 * z + rng.normal(size=n) * 3).round(3)
    count = np.ones(n, dtype=int)
    count[int(rng.integers(n))] = int(10 ** rng.uniform(0, 6))
    assert _way_up(x, z, np.zeros(n, dtype=int), count) is None
    return x, z[:, None], count


def test_a_search_lost_to_rounding_is_unverified():
    # One row of many units: the curvature at the top is lost to rounding, and
    # the search does not arrive, but there is a maximum
    x, Z, count = _one_row_of_many([61, 382])
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = sp.Distributional(sp.Logistic).fit(x, Z, n=count)
    assert model.maximum == "unverified"


def test_a_search_that_was_lost_to_rounding_arrives():
    # The same, but here the search arrives since the logistic law's second
    # derivative is given and not taken through its formula's kinks (#2364).
    # It stopped at a log-likelihood of 65.28, "unverified"
    x, Z, count = _one_row_of_many([52, 277])
    model = sp.Distributional(sp.Logistic).fit(x, Z, n=count)
    assert model.maximum == "not proven"
    assert model.log_likelihood == pytest.approx(66.680239, abs=1e-5)


def test_a_likelihood_next_to_one_is_no_maximum():
    # Rows with no exact failure can all come to be as good as sure. A search
    # that stopped 1e-9 short of that found every curvature alike, and next to
    # nothing: only those far below the largest were looked along, so none was
    def short_of_one(v):
        return 1e-9 * (anp.exp(-v[0]) + anp.exp(-0.5 * v[1]))

    at = np.zeros(2)
    verdict = SearchVerdict(
        OptimizeResult(x=at, fun=float(short_of_one(at))),
        "not proven",
        search_derivatives(short_of_one, at),
        [],
    )
    said = _joint_run_off(short_of_one, verdict, 1.0, [(1, 0)], [(0, "shape")])
    assert said.maximum == "no finite maximum"
    assert said.runaway == [0]

    # and a peak as flat is one still
    def with_a_top(v):
        return 1e-9 * (v[0] ** 2 + v[1] ** 2)

    verdict = SearchVerdict(
        OptimizeResult(x=at, fun=0.0),
        "not proven",
        search_derivatives(with_a_top, at),
        [],
    )
    said = _joint_run_off(with_a_top, verdict, 1.0, [(1, 0)], [(0, "shape")])
    assert said.maximum == "not proven"

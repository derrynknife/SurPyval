"""``RankAFT`` on data with no single best coefficient, and on data that
give one without a standard error.

The smoothed loss that the fit minimises keeps falling out to infinity exactly
when some combination ``d'Z`` of the covariates is lowest at every failure
among all the units, and has one lowest point otherwise (the proof is in the
module's docstring). The tests decide that themselves, in exact arithmetic
(``fractions.Fraction``), on every small sample of a grid, and compare the
refusal with it. Where a best coefficient exists, the fit must return it: it
is compared with the exact minimiser, found at the loss's breakpoints.
"""

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from surpyval import RankAFT, WeibullAFT
from surpyval._bootstrap import Resample
from surpyval.univariate.regression.proportional_hazards.cox_separation import (  # noqa: E501
    proven_runoff,
)
from surpyval.univariate.regression.rank_aft import rank_aft as ra
from surpyval.utils.no_maximum import NoFiniteMaximumError


def _small_samples(n, levels):
    """Every sample of ``n`` units ``(x, z, c)`` with times 1, 2, ... (as
    ranks), a covariate on ``range(levels)`` that varies, and a failure."""
    seen = set()
    units = itertools.product(range(1, n + 1), range(levels), (0, 1))
    for key in itertools.combinations_with_replacement(sorted(units), n):
        x, z, c = zip(*key)
        ranks = sorted(set(x)) == list(range(1, len(set(x)) + 1))
        if ranks and min(z) == 0 < max(z) and 0 in c and key not in seen:
            seen.add(key)
            yield key


def _null_space(rows, p):
    """A basis of ``{d : row'd = 0 for every row}``, in Fractions."""
    M = [[Fraction(v) for v in row] for row in rows]
    pivots = []
    for k in range(p):
        r = len(pivots)
        at = next((i for i in range(r, len(M)) if M[i][k]), None)
        if at is None:
            continue
        M[r], M[at] = M[at], M[r]
        M[r] = [v / M[r][k] for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][k]:
                M[i] = [a - M[i][k] * b for a, b in zip(M[i], M[r])]
        pivots.append(k)
    basis = []
    for free in (k for k in range(p) if k not in pivots):
        d = [Fraction(int(k == free)) for k in range(p)]
        for r, k in enumerate(pivots):
            d[k] = -M[r][free]
        basis.append(d)
    return basis


def _has_no_best(Z, failed):
    """Whether some ``d'z`` is highest at every failure and lower
    somewhere, exactly. The directions that satisfy it are a cone with no
    line in it (the columns are identified), so if there is one there is
    an edge of the cone, level with ``p - 1`` independent rows."""
    p = len(Z[0])
    first = Z[failed.index(True)]
    gaps = [[Fraction(a) - Fraction(b) for a, b in zip(z, first)] for z in Z]
    level = [g for g, f in zip(gaps, failed) if f]
    rest = [g for g, f in zip(gaps, failed) if not f and any(g)]
    m = len(_null_space(level, p))
    if m == 0:
        return False
    for tight in itertools.combinations(rest, m - 1):
        edge = _null_space(level + list(tight), p)
        if len(edge) != 1:
            continue
        for sign in (1, -1):
            v = [sign * sum(a * b for a, b in zip(edge[0], g)) for g in rest]
            if max(v) <= 0 and min(v) < 0:
                return True
    return False


def _refused(Z, failed, n=None):
    Z = np.asarray(Z, dtype=float)
    w = np.ones(len(Z)) if n is None else np.asarray(n, dtype=float)
    delta = np.asarray(failed, dtype=float)
    try:
        ra._refuse_no_best(delta, Z, w, np.arange(Z.shape[1]))
    except NoFiniteMaximumError:
        return True
    return False


# -- the refusal ------------------------------------------------------------


@pytest.mark.parametrize("n, levels", [(2, 3), (3, 3), (4, 2)])
def test_refuses_exactly_the_small_samples_with_no_best(n, levels):
    count = {True: 0, False: 0}
    for key in _small_samples(n, levels):
        _, z, c = zip(*key)
        failed = [flag == 0 for flag in c]
        truth = _has_no_best([[v] for v in z], failed)
        assert _refused([[v] for v in z], failed) == truth, key
        count[truth] += 1
    assert min(count.values()) > 0


@pytest.mark.parametrize("kind", ["integers", "decimals"])
def test_refuses_exactly_with_several_covariates(kind):
    rng = np.random.default_rng(20261224)
    count = {True: 0, False: 0}
    for _ in range(300):
        p = int(rng.integers(2, 4))
        n = int(rng.integers(p + 2, 10))
        Z = (
            rng.integers(0, 3, (n, p)).astype(float)
            if kind == "integers"
            else np.round(rng.normal(size=(n, p)), 2)
        )
        failed = (rng.random(n) < 0.4).tolist()
        design = np.column_stack([np.ones(n), Z])
        if not any(failed) or np.linalg.matrix_rank(design) <= p:
            continue
        truth = _has_no_best(Z.tolist(), failed)
        assert _refused(Z, failed) == truth, (Z.tolist(), failed)
        count[truth] += 1
    assert min(count.values()) > 50


def test_a_covariate_just_short_of_separating_is_not_refused():
    """One surviving unit past the failures by less than the linear
    programme's tolerance: a best coefficient exists."""
    z = np.array([[0.0], [0.0], [1.0], [1.0], [-1e-9]])
    failed = [True, True, False, False, False]
    assert not _has_no_best(z.tolist(), failed)
    assert not _refused(z, failed)
    z[-1] = 0.0
    assert _refused(z, failed)


def test_a_unit_of_count_zero_does_not_count():
    z, failed = [[0.0], [0.0], [1.0], [-1.0]], [True, True, False, False]
    assert not _refused(z, failed)
    assert _refused(z, failed, n=[1, 1, 1, 0])


@pytest.mark.parametrize("weights", ra.RANK_WEIGHTS)
def test_a_group_with_no_failure_is_refused_by_name(weights):
    """Two groups of 15 watched to 120, with no failure in the second."""
    rng = np.random.default_rng(1)
    group = np.repeat([0, 1], 15)
    life = np.round(100 * rng.weibull(2.0, 30)) + 1
    life[group == 1] = 999
    x, c = np.minimum(life, 120), (life > 120).astype(int)
    df = pd.DataFrame(
        {"x": x, "c": c, "age": np.round(rng.normal(size=30), 2), "g": group}
    )
    message = (
        r"no best coefficient for covariate column\(s\) 1 \('g'\) of Z: "
        r"every failure has the lowest value of column 1 \('g'\) among all "
        r"the units.*merge the group.*WeibullAFT"
    )
    with pytest.raises(NoFiniteMaximumError, match=message):
        RankAFT.fit_from_df(
            df, "x", ["age", "g"], c_col="c", rank_weights=weights
        )
    # The advice holds: the penalised fit is finite, and the fit without
    # the column goes through.
    fit = WeibullAFT.fit(x, df[["age", "g"]].values, c=c, penalizer=0.1)
    assert np.all(np.isfinite(fit.params)) and fit.params[-1] < 0
    assert np.isfinite(RankAFT.fit(x, df[["age"]].values, c=c).beta[0])


def test_a_combination_is_named_as_one():
    """No failure among the units with neither treatment: neither column
    separates the failures alone, their sum does."""
    Z = [[1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [0, 0]]
    c = [0, 0, 0, 0, 1, 1]
    message = (
        r"column\(s\) 0, 1 of Z: every failure has the highest value of "
        r"1 x column 0 \+ 1 x column 1 among"
    )
    with pytest.raises(NoFiniteMaximumError, match=message):
        RankAFT.fit([1, 2, 3, 4, 5, 5], Z, c=c)


def test_the_loss_and_the_function_never_turn_along_the_direction():
    """What the refusal says, on the loss and the log-rank function
    themselves: with no failure at z = 1, the loss never rises and the
    log-rank function never changes sign on the way out."""
    x = np.array([3.0, 5.0, 9.0, 4.0, 8.0])
    z = np.array([[0.0], [0.0], [0.0], [1.0], [1.0]])
    delta = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    args = np.log(x), delta, z, np.ones(5)
    out = np.linspace(-3, 60, 200)
    loss = [ra.gehan_loss([g], *args) for g in out]
    assert np.all(np.diff(loss) <= 1e-12)
    score = [ra.logrank_function([g], *args)[0] for g in out]
    assert max(score) <= 0 and score[-1] == 0


def test_no_finite_coefficient_solves_either_smoothed_function():
    """On separated data with one to three covariates, the smoothed Gehan
    and log-rank functions keep one sign along the direction found, at any
    coefficients and smoothing."""
    rng = np.random.default_rng(20261225)
    seen = 0
    while seen < 150:
        p = int(rng.integers(1, 4))
        n = int(rng.integers(p + 2, 9))
        Z = rng.integers(0, 3, (n, p)).astype(float)
        delta = (rng.random(n) < 0.4).astype(float)
        design = np.column_stack([np.ones(n), Z])
        if not delta.any() or np.linalg.matrix_rank(design) <= p:
            continue
        found = proven_runoff(
            np.where(delta == 1, 1.0, 2.0), Z, 1 - delta, np.ones(n), 0 * delta
        )
        if found is None:
            continue
        seen += 1
        A = rng.normal(size=(p, p))
        sums = ra._smoothed_sums(
            rng.normal(size=p),
            rng.normal(size=n),
            delta,
            Z,
            np.ones(n),
            ra._chol(A @ A.T + np.eye(p)),
        )
        along = sums["U"] @ found[0]
        assert along.sum() > 0
        assert (along / sums["R"]).sum() > 0


def test_equally_good_coefficients_and_the_one_reported():
    """The exact Gehan loss of log times 1, 1, 2 at Z = 0, 1, 0, all
    failures, is level for slopes from -1 to 0. The smoothed loss has one
    lowest point, reached from either side."""
    Y, z = [Fraction(1), Fraction(1), Fraction(2)], [0, 1, 0]

    def loss(slope):
        e = [y - Fraction(slope) * v for y, v in zip(Y, z)]
        return sum(max(b - a, Fraction(0)) for a in e for b in e)

    level = [loss(Fraction(k, 4)) for k in range(-4, 1)]
    assert set(level) == {2}
    assert loss(Fraction(-5, 4)) > 2 and loss(Fraction(1, 4)) > 2

    arrays = np.array([1.0, 1, 2]), np.ones(3), np.c_[[0.0, 1, 0]], np.ones(3)
    for start in (-1.0, 0.0, 1.0):
        slope = ra._newton(
            np.array([start]), *arrays, np.ones(3), np.eye(1), 1e-10, 100
        )
        np.testing.assert_allclose(slope, -0.5, atol=1e-8)
    model = RankAFT.fit(np.exp([1.0, 1, 2]), np.c_[[0.0, 1, 0]])
    np.testing.assert_allclose(model.beta, 0.5, atol=1e-8)


def test_the_bootstrap_leaves_out_a_resample_with_no_best():
    x = np.array([2.0, 3, 5, 7, 9, 4, 6, 8, 9, 9])
    z = np.repeat([0.0, 1.0], 5)
    c = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1])
    model = RankAFT.fit(x, z[:, None], c=c)
    _, delta, Z, _ = model._data
    # The units drawn that failed all have z = 0
    drawn = np.flatnonzero((Z[:, 0] == 0) | (delta == 0))
    counts = np.bincount(drawn, minlength=10)
    with pytest.raises(NoFiniteMaximumError, match="RankAFT"):
        model._resampling().refit(Resample(counts, drawn))


# -- a best coefficient without a standard error -----------------------------


def _best(Y, delta, z):
    """The lowest Gehan loss over a single covariate, and the ends of the
    interval it is reached on: a piecewise linear function, so among its
    breakpoints."""
    pairs = itertools.product(np.flatnonzero(delta == 1), range(Y.size))
    points = np.unique(
        [(Y[j] - Y[i]) / (z[j] - z[i]) for i, j in pairs if z[j] != z[i]]
    )
    args = Y, delta, z[:, None], np.ones(Y.size)
    loss = np.array([ra.gehan_loss([g], *args) for g in points])
    at = points[loss <= loss.min() + 1e-12]
    return at.min(), at.max()


@pytest.mark.parametrize("weights", ra.RANK_WEIGHTS)
def test_every_small_sample_with_a_best_is_fitted(weights):
    """No small sample stops with a bare "Singular matrix": each is
    refused, or fitted; and where the standard error is missing the
    coefficient is the exact one."""
    without = 0
    for key in _small_samples(3, 2):
        x, z, c = (np.array(v, dtype=float) for v in zip(*key))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model = RankAFT.fit(
                    x, z[:, None], c=c.astype(int), rank_weights=weights
                )
            except NoFiniteMaximumError:
                assert _has_no_best(z[:, None].tolist(), (c == 0).tolist())
                continue
        assert np.isfinite(model.beta[0]), key
        said = [w for w in caught if "standard error" in str(w.message)]
        assert len(said) == int(np.isnan(model.standard_errors()[0])), key
        if not said:
            assert model.standard_errors()[0] > 0
            continue
        without += 1
        Y, delta = np.log(x), (c == 0).astype(float)
        if weights == "gehan":
            low, high = _best(Y, delta, z)
            assert low - 1e-7 <= -model.beta[0] <= high + 1e-7, key
        else:
            sides = [
                ra.logrank_function(
                    [-model.beta[0] + step], Y, delta, z[:, None], np.ones(3)
                )[0]
                for step in (-1e-6, 0.0, 1e-6)
            ]
            assert min(sides) <= 1e-12 and max(sides) >= -1e-12, key
    assert without > 0


def test_the_missing_standard_error_is_said():
    """The one event at z = 1 and those at z = 0 line up at exactly
    ``log(8 / 3)``, where the loss is 0."""
    with pytest.warns(UserWarning, match="cannot estimate the standard"):
        model = RankAFT.fit([3, 8, 8, 2], [[1], [0], [0], [1]], c=[0, 0, 0, 1])
    np.testing.assert_allclose(model.beta, np.log(8 / 3), rtol=1e-7)
    assert model.converged
    assert np.all(np.isnan(model.covariance()))
    assert np.all(np.isnan(model.param_cb()))
    restored = type(model).from_dict(model.to_dict())
    np.testing.assert_array_equal(restored.beta, model.beta)
    assert np.isnan(restored.standard_errors()[0])

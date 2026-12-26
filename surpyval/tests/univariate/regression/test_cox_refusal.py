"""The Cox-type fits refuse data proven to have no maximum.

The truth is found here without the package: every direction that could
raise the likelihood without end is tried, in fractions. Where the
comparisons a fit makes are ``a'd <= 0`` (a unit at risk against a failure)
and ``a'd = 0`` (failures that have to be level), those directions are a
cone, and one of them raises the likelihood exactly where one of the cone's
edges does: an edge is fixed by as many of the comparisons held level as
there are covariates, less one (:func:`_separated`).
"""

import itertools
import re
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import surpyval
from surpyval import (
    CoxFrailty,
    CoxMixedEffects,
    CoxPH,
    FineGray,
    IntervalCoxPH,
    ProportionalOdds,
    SurpyvalData,
    WeibullFrailty,
    WeibullPH,
)
from surpyval._bootstrap import bootstrap_draws
from surpyval.recurrent import (
    AndersenGill,
    PanelCountMCF,
    PanelCountRegression,
    PrenticeWilliamsPeterson,
    WeiLinWeissfeld,
)
from surpyval.univariate.competing_risks import (
    CompetingRisksProportionalHazards,
)
from surpyval.univariate.landmark import LandmarkCox
from surpyval.univariate.regression import _baseline_runoff as joint
from surpyval.univariate.regression.proportional_hazards import (
    cox_npmle,
    cox_separation,
    interval_cox,
)
from surpyval.univariate.regression.proportional_hazards._cox_bootstrap import (  # noqa: E501
    cox_resampling,
)
from surpyval.univariate.regression.proportional_odds import (
    proportional_odds,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

NONE = "no finite maximum"
TIED = ("efron", "breslow")
TIES = TIED + ("exact", "kalbfleisch-prentice")


# -- the truth ----------------------------------------------------------------


def _null_space(rows, p):
    """A basis of the ``d`` with ``row'd = 0`` for every row."""
    rows, pivots = [list(row) for row in rows], []
    for j in range(p):
        at = len(pivots)
        k = next((i for i in range(at, len(rows)) if rows[i][j]), None)
        if k is None:
            continue
        rows[at], rows[k] = rows[k], rows[at]
        rows[at] = [a / rows[at][j] for a in rows[at]]
        for i in range(len(rows)):
            if i != at and rows[i][j]:
                times = rows[i][j]
                rows[i] = [a - times * b for a, b in zip(rows[i], rows[at])]
        pivots.append(j)
    basis = []
    for free in (j for j in range(p) if j not in pivots):
        d = [Fraction(int(j == free)) for j in range(p)]
        for row, j in zip(rows, pivots):
            d[j] = -row[free]
        basis.append(d)
    return basis


def _raises(below, level, p):
    """Whether some ``d`` has ``a'd <= 0`` for every ``a`` of ``below``, not
    all 0, and ``a'd = 0`` for every ``a`` of ``level``."""
    below = [list(row) for row in {tuple(row) for row in below if any(row)}]
    flat = _null_space(level + below, p)
    for size in range(p):
        for held in itertools.combinations(below, size):
            edge = _null_space(level + list(held) + flat, p)
            if len(edge) != 1:
                continue
            for sign in (1, -1):
                moves = [
                    sign * sum(a * d for a, d in zip(row, edge[0]))
                    for row in below
                ]
                if max(moves, default=0) <= 0 and min(moves, default=0) < 0:
                    return True
    return False


def _separated(x, Z, c, n=None, tl=None, strata=None, tied=True):
    """Whether the partial likelihood of the rows rises for ever."""
    size = len(x)
    n = [1] * size if n is None else list(n)
    tl = [-np.inf] * size if tl is None else list(tl)
    strata = [0] * size if strata is None else list(strata)
    Z = [
        [Fraction(repr(float(v))) for v in row]
        for row in np.reshape(Z, (size, -1)).tolist()
    ]
    p, below, level = len(Z[0]), [], []

    def less(i, k):
        return [a - b for a, b in zip(Z[i], Z[k])]

    for s in set(strata):
        rows = [i for i in range(size) if strata[i] == s and n[i] > 0]
        for t in {x[i] for i in rows if c[i] == 0}:
            dead = [i for i in rows if c[i] == 0 and x[i] == t]
            rest = [i for i in rows if tl[i] < t <= x[i] and i not in dead]
            if tied:
                level += [less(i, dead[0]) for i in dead[1:]]
            below += [less(i, k) for i in rest for k in dead]
    return _raises(below, level, p)


def _refuses(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit()
        except NoFiniteMaximumError:
            return True
    return False


# -- the exact test of the data -----------------------------------------------


@pytest.mark.parametrize("tie_method", ["breslow", "kalbfleisch-prentice"])
def test_every_small_sample_of_one_covariate(tie_method):
    """Every sample of up to four units with ages 1 to 3, each failed or
    censored, and a covariate of 0, 1 or 2."""
    units = list(itertools.product((1.0, 2.0, 3.0), (0, 1), (0.0, 1.0, 2.0)))
    count = {True: 0, False: 0}
    for size in (2, 3, 4):
        for sample in itertools.combinations_with_replacement(units, size):
            x, c, z = zip(*sample)
            truth = _separated(x, z, c, tied=tie_method == "breslow")
            found = cox_separation.proven_runoff(
                np.array(x),
                np.array(z),
                np.array(c),
                np.ones(size),
                np.zeros(size),
                None,
                tie_method,
            )
            assert (found is not None) == truth, sample
            count[truth] += 1
    assert min(count.values()) > 1000


def _random_rows(rng, kind):
    p, size = int(rng.integers(1, 4)), int(rng.integers(3, 9))
    if kind == "whole":
        Z = rng.integers(0, 3, (size, p)).astype(float)
    elif kind == "decimals":
        Z = np.round(rng.normal(size=(size, p)), 1)
    else:
        # Far from 0 and in units far apart: centring or scaling rounds
        Z = np.round(rng.integers(0, 3, (size, p)) * 0.1 + 2020, 1)
        Z = Z * np.array([1.0, 1e4, 1e-3])[:p]
    x = rng.integers(1, 6, size).astype(float)
    c = (rng.random(size) < 0.4).astype(int)
    n = rng.integers(int(rng.random() > 0.3), 3, size).astype(float)
    late = rng.random(size) < 0.4
    tl = np.where(late, np.maximum(x - rng.integers(1, 4, size), 0), 0.0)
    strata = rng.integers(0, 2, size) * int(rng.random() < 0.4)
    return x, Z, c, n, tl, strata


@pytest.mark.parametrize("kind", ["whole", "decimals", "far"])
def test_random_rows_of_every_kind(kind):
    """Late entry, strata, ties, counts (some 0) and up to three
    covariates."""
    rng = np.random.default_rng(1)
    count = {True: 0, False: 0}
    for _ in range(1000):
        x, Z, c, n, tl, strata = _random_rows(rng, kind)
        for tie_method in ("breslow", "kalbfleisch-prentice"):
            truth = _separated(x, Z, c, n, tl, strata, tie_method == "breslow")
            found = cox_separation.proven_runoff(
                x, Z, c, n, tl, strata, tie_method
            )
            assert (found is not None) == truth, (x, Z.tolist(), c, n, tl)
            count[truth] += 1
    assert min(count.values()) > 500


def test_a_covariate_just_short_of_separating_is_not_proven_to():
    """One survivor on the wrong side by less than the linear programme's
    tolerance: there is a best coefficient, though a far one, and the fit
    says what it finds of it."""
    x, c = np.array([1.0, 2.0, 3.0, 3.0, 3.0]), np.array([0, 0, 1, 1, 1])
    z = np.array([[0.0], [0.0], [1.0], [1.0], [-1e-9]])
    args = c, np.ones(5), np.zeros(5)
    assert not _separated(x, z, c)
    assert cox_separation.proven_runoff(x, z, *args) is None
    with pytest.warns(UserWarning, match="No finite maximum"):
        assert CoxPH.fit(x, z, c=c).maximum == "no finite maximum"
    z[-1] = 0.0
    assert cox_separation.proven_runoff(x, z, *args) is not None


def test_decimals_are_read_as_written():
    """0.1 + 0.2 is 0.3, which it is not in binary: the two failures at age
    1 are level in the sum of the covariates, and the survivors below."""
    Z = np.array([[0.1, 0.2], [0.3, 0.0], [0.1, 0.0], [0.0, 0.2]])
    assert Z[0].sum() != Z[1].sum()
    x, c = np.array([1.0, 1.0, 2.0, 2.0]), np.array([0, 0, 1, 1])
    assert _separated(x, Z, c)
    direction, alone = cox_separation.proven_runoff(
        x, Z, c, np.ones(4), np.zeros(4)
    )
    assert not alone and direction.tolist() == [1.0, 1.0]


def test_a_constant_or_repeated_covariate_is_no_run_off():
    x, c = np.arange(1.0, 7.0), np.array([0, 0, 1, 0, 1, 1])
    z = np.array([0.3, -1.0, 0.2, 0.8, 1.1, -0.4])
    rows = c, np.ones(6), np.zeros(6)
    for Z in (np.ones((6, 1)), np.column_stack([z, z])):
        assert cox_separation.proven_runoff(x, Z, *rows) is None
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = CoxPH.fit(x, np.column_stack([z, z, np.ones(6)]), c=c)
    assert np.isnan(model.params).tolist() == [False, True, True]


# -- the fits refuse exactly those data ---------------------------------------


@pytest.mark.parametrize("fitter", ["cox", "weighted", "fine-gray"])
def test_the_fits_refuse_exactly_the_separated_samples(fitter):
    """Though the data are asked only where the search looks suspicious."""
    rng = np.random.default_rng(20261225)
    count = {True: 0, False: 0}
    while sum(count.values()) < 250:
        p = int(rng.integers(1, 4))
        size = int(rng.integers(p + 3, 14))
        Z = (
            rng.integers(0, 3, (size, p)).astype(float)
            if rng.random() < 0.5
            else np.round(rng.normal(size=(size, p)), 1)
        )
        x = rng.integers(1, 9, size).astype(float)
        c = (rng.random(size) < 0.45).astype(int)
        if fitter == "cox":
            tie_method = TIES[int(rng.integers(0, 4))]
            tl = np.maximum(x - rng.integers(1, 9, size), 0.0)
            strata = rng.integers(0, 2, size)
            if c.all():
                continue
            truth = _separated(
                x, Z, c, tl=tl, strata=strata, tied=tie_method in TIED
            )
            refused = _refuses(
                lambda: CoxPH.fit(
                    x, Z, c=c, tl=tl, strata=strata, tie_method=tie_method
                )
            )
        elif fitter == "weighted":
            if c.all():
                continue
            truth = _separated(x, Z, c)
            w = rng.uniform(0.2, 3, size)
            refused = _refuses(lambda: CoxPH.fit(x, Z, c=c, w=w))
        else:
            e = np.where(rng.random(size) < 0.6, "a", "b").astype(object)
            e[c == 1] = None
            if "a" not in e:
                continue
            # A competing failure stays at risk to the end
            truth = _separated(
                np.where(e == "b", np.inf, x), Z, np.where(e == "a", 0, 1)
            )
            refused = _refuses(lambda: FineGray.fit(x, Z, e, event="a"))
        assert refused == truth, (x, Z.tolist(), c)
        count[truth] += 1
    assert min(count.values()) > 40


# -- the models with a baseline to fit ----------------------------------------


def _curve_truth(failed_by, running_at, Z):
    """Whether units that had failed by one step and were running at another
    can be told apart for ever: each unit running at or after the step a
    unit had failed by is compared with it."""
    Z = [[Fraction(repr(v)) for v in row] for row in Z.tolist()]
    below = [
        [a - b for a, b in zip(Z[j], Z[i])]
        for i in range(len(Z))
        for j in range(len(Z))
        if 0 < failed_by[i] <= running_at[j]
    ]
    return _raises(below, [], len(Z[0]))


def test_odds_refuse_exactly_the_separated_samples():
    """Failures and running units, all seen from the start: a failure is
    held where it is at its own age."""
    rng = np.random.default_rng(3)
    count = {True: 0, False: 0}
    while sum(count.values()) < 150:
        p, size = int(rng.integers(1, 3)), int(rng.integers(5, 11))
        Z = rng.integers(0, 3, (size, p)).astype(float)
        x = rng.integers(1, 8, size).astype(float)
        c = (rng.random(size) < 0.4).astype(int)
        if c.all() or np.linalg.matrix_rank(np.c_[np.ones(size), Z]) <= p:
            continue
        step = np.searchsorted(np.unique(x[c == 0]), x, side="right")
        truth = _curve_truth(np.where(c == 0, step, 0), step, Z)
        assert truth == _separated(x, Z, c)
        assert _refuses(lambda: ProportionalOdds.fit(x, Z, c=c)) == truth
        count[truth] += 1
    assert min(count.values()) > 30


def _rises(value, d, rng):
    """That ``value``, a likelihood of the coefficients with the baseline at
    its best, rises along ``d`` from two places drawn at random."""
    for _ in range(2):
        start = 0.5 * rng.normal(size=d.size)
        path = [value(start + s * d) for s in (0.0, 0.5, 1.0)]
        assert path[0] < path[1] < path[2]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("model", ["interval", "causes", "odds"])
def test_the_likelihood_rises_along_the_direction(model, late):
    """Wherever interval-censored rows, those of two causes or a proportional
    odds fit are refused, the likelihood with its baseline fitted anew rises
    along the direction named."""
    rng = np.random.default_rng(20261226)
    seen = 0
    for _ in range(400):
        p, size = int(rng.integers(1, 3)), int(rng.integers(6, 12))
        Z = rng.integers(0, 3, (size, p)).astype(float)
        low = rng.integers(0, 6, size).astype(float)
        c = np.where(rng.random(size) < 0.4, 1, 2)
        x = np.column_stack([low, low + rng.integers(1, 4, size)])
        x[c == 1] = np.column_stack([low + 1, np.full(size, np.inf)])[c == 1]
        tl = np.floor(x[:, 0] * rng.random(size)) if late else np.zeros(size)
        e = np.where(rng.random(size) < 0.6, "a", "b").astype(object)
        e[c == 1] = None
        fits = {
            "interval": lambda: IntervalCoxPH.fit(x, Z, tl=tl),
            "causes": lambda: CoxPH.fit(x, Z, c=c, e=e, tl=tl),
            "odds": lambda: ProportionalOdds.fit(
                x[:, 0] + 1, Z, c=np.where(c == 1, 1, 0), tl=tl
            ),
        }
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fits[model]()
        except NoFiniteMaximumError as error:
            runoff, said = error.runoff, str(error)
        except ValueError:
            continue
        else:
            continue
        if runoff.level:
            assert said.startswith("No single best fit")
            continue
        d = np.asarray(runoff.direction, dtype=float)
        if model == "interval":
            data = interval_cox._validate(x, Z, None, None, tl)
            lik = interval_cox._Fit(data, np.arange(p), 1e-10).lik

            def value(b):
                return interval_cox.profile(lik, b, lik.start()).value

        elif model == "causes":
            rows, causes, single = cox_npmle.parse(
                x, Z, c, None, tl, None, e, "refuse"
            )
            K = len(causes)
            lik = cox_npmle._Fit(rows, K, np.arange(p), 1e-10).lik
            k = [f"cause {cause!r}" in said for cause in causes].index(True)
            d = np.concatenate([d * (j == k) for j in range(K)])

            def value(b):
                b = b.reshape(K, p)
                start = lik.start(b)
                return cox_npmle.engine.profile(lik, b, start, tol=1e-10).value

        else:
            assert runoff.lengthens
            rows = proportional_odds._validate(
                x[:, 0] + 1, Z, (c == 1).astype(int), None, tl
            )
            lik = proportional_odds._POLikelihood(*rows)
            start = lik.start(rows[0], rows[2], rows[3])

            def value(b):
                return proportional_odds._inner(lik, b, start, 1e-12)[1][
                    "value"
                ]

        _rises(value, d, rng)
        seen += 1
        if seen == 12:
            break
    assert seen == 12


INF = np.inf


@pytest.mark.parametrize("model", ["interval", "npmle", "pseudo", "MLE"])
def test_groups_seen_at_different_ages_have_no_single_best_fit(model):
    """One group known to 1 and 2 alone, the other to 3 and 4: the curve
    between takes up any difference, so every coefficient from some point on
    fits exactly as well, and none better. (The likelihood does not keep
    rising, and the refusal does not say so.)"""
    z = np.array([[1.0], [1.0], [0.0], [0.0]])
    x = np.array([[0, 1], [2, INF], [0, 3], [4, INF]])
    i, ages, n = [1, 2, 3, 4], [1, 1, 3, 3], [1, 2, 1, 3]
    fit = {
        "interval": lambda: IntervalCoxPH.fit(x, z),
        "npmle": lambda: CoxPH.fit(x, z, c=[2, 1, 2, 1]),
        "pseudo": lambda: PanelCountRegression.fit(ages, z, n, i=i),
        "MLE": lambda: PanelCountRegression.fit(ages, z, n, i=i, how="MLE"),
    }[model]
    with pytest.raises(NoFiniteMaximumError) as caught:
        fit()
    said = str(caught.value)
    assert said.startswith("No single best fit: whatever fits best")
    assert "towards +infinity, never fits worse" in said
    assert "keeps increasing" not in said and "same ages" in said
    if model == "interval":
        data = interval_cox._validate(x, z, None, None, None)
        lik = interval_cox._Fit(data, np.arange(1), 1e-10).lik
        best = [
            interval_cox.profile(lik, np.array([b]), lik.start()).value
            for b in (0.0, 1.0, 2.0, 4.0)
        ]
        np.testing.assert_allclose(best, 4 * np.log(0.5), atol=1e-9)
    # The same ages for both, and it is a run-off or a fit
    if model in ("pseudo", "MLE"):
        both = dict(x=[1, 1, 1, 1], Z=z, i=i)
        assert np.isfinite(
            PanelCountRegression.fit(n=[1, 2, 1, 3], **both).params
        ).all()
        with pytest.raises(NoFiniteMaximumError, match="keeps increasing"):
            PanelCountRegression.fit(n=[1, 2, 0, 0], **both)


@pytest.mark.parametrize(
    "x, tl, z, e, best",
    [
        (
            [(0, 1), (0, 5), (3, 4), (3, INF), (0, 1), (0, 6)],
            [0, 0, 1, 0, 0, 0],
            [-1, 0, -1, -1, -1, -1],
            None,
            -1.9095425,
        ),
        (
            [(0, 5), (2, 5), (2, INF), (2, INF), (0, 6), (0, 4)],
            None,
            [0, 1, 1, 1, 1, 1],
            [None, "B", None, None, "B", "A"],
            -1.9095425,
        ),
        (
            [(2, INF), (0, 5), (0, 2), (3, 6), (0, 3)],
            None,
            [1, 0, 0, 1, 1],
            [None, "A", "B", "A", "A"],
            -3.8883065,
        ),
    ],
    ids=["late entry", "a cause unknown", "every cause known"],
)
def test_a_failure_past_every_running_unit_proves_no_rise(x, tl, z, e, best):
    """The curve is best infinite where no unit is known to have run through,
    so a failure that may lie there gains nothing by its covariate: the
    likelihood is level (the value of it is from another program)."""
    x, z = np.array(x, dtype=float), np.array(z, dtype=float)[:, None]
    c = np.where(np.isinf(x[:, 1]), 1, 2)
    kw = {} if e is None else {"e": np.array(e, object), "masked": "include"}
    with pytest.raises(NoFiniteMaximumError) as caught:
        CoxPH.fit(x, z, c=c, tl=tl, **kw)
    said = str(caught.value)
    assert said.startswith("No single best fit"), said
    assert "keeps increasing" not in said
    rows, causes, _ = cox_npmle.parse(
        x, z, c, None, tl, None, kw.get("e"), "include"
    )
    K = len(causes)
    lik = cox_npmle._Fit(rows, K, np.arange(1), 1e-10).lik
    way = float(caught.value.runoff.direction[0])
    for far in (1.0, 3.0):
        b = np.zeros((K, 1))
        b[0] = far * way
        value = cox_npmle.engine.profile(lik, b, lik.start(b), tol=1e-10).value
        assert value == pytest.approx(best, abs=1e-5)


def test_a_unit_with_no_event_counts_at_its_last_inspection():
    """For the likelihood of the counts between inspections it is level; the
    pseudo-likelihood has a term for each inspection, and rises."""
    i, x = [0, 0, 1, 2], [2.0, 3.0, 3.0, 1.0]
    z, n = [[1.0], [1.0], [1.0], [2.0]], [0, 0, 2, 1]
    with pytest.raises(NoFiniteMaximumError, match="No single best fit"):
        PanelCountRegression.fit(x, z, n, i=i, how="MLE")
    with pytest.raises(NoFiniteMaximumError, match="keeps increasing"):
        PanelCountRegression.fit(x, z, n, i=i, how="pseudo")


def _rises_or_level(failed_by, running_at, v):
    """Whether some curve that keeps every unit from falling lets one rise:
    the lowest and the highest curves allowed are tried."""
    failed = [(k, -a) for k, a in zip(failed_by, v) if k > 0]
    ran = [(k, -a) for k, a in zip(running_at, v) if k > 0]
    steps = range(1, max(k for k, _ in failed + ran) + 1)
    low = {
        t: max((a for k, a in failed if k <= t), default=None) for t in steps
    }
    top = {t: min((a for k, a in ran if k >= t), default=None) for t in steps}
    for g in (low, top):
        for (k, a), other, sign in [(q, top, 1) for q in failed] + [
            (q, low, -1) for q in ran
        ]:
            compared = other[k] is not None
            if compared and g[k] is not None and sign * (g[k] - a) > 0:
                return True
    return False


def test_when_the_curve_can_hold_every_unit():
    """The test of a rise against the two extreme curves, on random steps
    and every direction that they allow."""
    rng = np.random.default_rng(4)
    count = {True: 0, False: 0}
    while min(count.values()) < 100:
        size = int(rng.integers(2, 6))
        failed_by, running_at = rng.integers(0, 4, (2, size))
        v = rng.integers(0, 3, size)
        pairs = [
            (v[i], v[j])
            for i in range(size)
            for j in range(size)
            if 0 < failed_by[i] <= running_at[j]
        ]
        if any(a < b for a, b in pairs) or not any(a > b for a, b in pairs):
            continue
        rows, rises = joint.curve_rows(
            failed_by, running_at, v[:, None].astype(float)
        )
        truth = _rises_or_level(failed_by, running_at, v)
        assert rises(rows[1][:, 0]) == truth, (failed_by, running_at, v)
        count[truth] += 1


def test_nothing_to_compare_is_no_refusal():
    """No unit is known to have been running at or after a failure."""
    x, c = np.array([1.0, 2.0, 2.0]), np.array([1, -1, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = IntervalCoxPH.fit(x, [[0.0], [1.0], [0.0]], c=c)
    assert model.params.size == 1


def test_a_failure_that_may_lie_in_the_last_atom_is_no_proof_of_a_rise():
    allowed = np.ones(2, dtype=bool)
    fails = np.array([0]), np.array([0]), np.array([0])
    runs = np.array([1]), np.array([0]), np.array([0])
    Z = np.array([[1.0], [0.0]])
    for sure in (True, False):
        rows, rises = joint.atom_rows(
            fails, runs, Z, allowed, np.array([sure])
        )
        assert rises(rows[1][:, 0]) == sure


def test_a_rival_that_cannot_strike_later_is_no_proof():
    """The failures of cause b, at 6, are level with every unit that ran
    through that age. The one unit below them failed of cause a between 4
    and 6, but cause a strikes at 5 at the latest, so b's hazard at 6 does
    not touch its chance: the likelihood is level along the direction."""
    e = np.array(["a", "a", "b", None, None], dtype=object)
    x = np.array([[4, 6], [5, 5], [6, 6], [7, np.inf], [6, np.inf]])
    c = np.array([2, 0, 0, 1, 1])
    Z = np.array([[1.0], [2.0], [2.0], [2.0], [2.0]])
    rows, causes, _ = cox_npmle.parse(x, Z, c, None, None, None, e, "refuse")
    s = cox_npmle.engine.build(
        rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, 2
    )
    b = causes.index("b")
    struck = np.flatnonzero(s.allowed[causes.index("a")])
    assert struck.max() < np.flatnonzero(s.allowed[b]).min()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CoxPH.fit(x, Z, c=c, e=e)
    except NoFiniteMaximumError as error:
        assert "cause 'b'" not in str(error)


def test_a_curve_that_need_not_rise_is_no_proof():
    """A unit that failed in one of two atoms, of which only the second has a
    unit below it: the curve may rise in the first alone."""
    Z = np.array([[1.0], [0.0]])
    fails = np.array([0]), np.array([0]), np.array([1])
    runs = np.array([1]), np.array([1]), np.array([1])
    rows, rises = joint.atom_rows(fails, runs, Z, np.ones(3, dtype=bool))
    v = rows[1][:, 0]
    assert not rises(v)
    fails = np.array([0]), np.array([1]), np.array([1])
    rows, rises = joint.atom_rows(fails, runs, Z, np.ones(3, dtype=bool))
    assert rises(rows[1][:, 0])


@pytest.mark.parametrize("how", ["pseudo", "MLE"])
def test_panel_counts_refuse_exactly_the_separated_samples(how):
    rng = np.random.default_rng(8)
    count = {True: 0, False: 0}
    while sum(count.values()) < 100:
        units, p = int(rng.integers(4, 8)), int(rng.integers(1, 3))
        Z = rng.integers(0, 3, (units, p)).astype(float)
        if np.linalg.matrix_rank(np.c_[np.ones(units), Z]) <= p:
            continue
        i = np.repeat(np.arange(units), 2)
        x = np.tile([1.0, 2.0], units) * np.repeat(
            rng.integers(1, 3, units), 2
        )
        n = rng.poisson(0.5, 2 * units)
        if not n.any():
            continue
        # A unit with events by an inspection is held at its mean there; one
        # with none was not above it
        so_far = np.concatenate([np.cumsum(n[i == k]) for k in range(units)])
        step = np.searchsorted(np.unique(x), x) + 1
        truth = _curve_truth(np.where(so_far > 0, step, 0), step, Z[i])
        refused = _refuses(
            lambda: PanelCountRegression.fit(x, Z[i], n, i=i, how=how)
        )
        assert refused == truth, (x, Z.tolist(), n)
        count[truth] += 1
    assert min(count.values()) > 20


# -- what is said, and that it helps ------------------------------------------


def _two_groups():
    """Forty units, half of them on a drug, on which nothing failed; with
    their age, four strata's worth of groups and a cause of failure."""
    rng = np.random.default_rng(5)
    drug = np.repeat([0.0, 1.0], 20)
    age = np.round(rng.normal(size=40), 2)
    life = np.round(10 * rng.weibull(1.5, 40), 1) + 0.1
    x = np.minimum(life, np.where(drug == 1, 8, 12))
    c = np.where((drug == 1) | (life > 12), 1, 0)
    e = np.where(np.arange(40) % 3 == 0, "wear", "shock").astype(object)
    e[c == 1] = None
    Z = pd.DataFrame({"age": age, "drug": drug})
    return x, Z, c, e, np.arange(40) % 8


X, Z_DRUG, C, E, GROUPS = _two_groups()
RUNS = r"the coefficient of 'drug' runs off to -infinity"
LOWEST = r"has the lowest value of 'drug' among"

FITS = {
    "CoxPH": lambda: CoxPH.fit(X, Z_DRUG, c=C),
    "strata": lambda: CoxPH.fit(X, Z_DRUG, c=C, strata=GROUPS % 2),
    "late entry": lambda: CoxPH.fit(X, Z_DRUG, c=C, tl=0.3 * X),
    "weights": lambda: CoxPH.fit(X, Z_DRUG, c=C, w=1.0 + GROUPS),
    "breslow": lambda: CoxPH.fit(X, Z_DRUG, c=C, tie_method="breslow"),
    "exact": lambda: CoxPH.fit(X, Z_DRUG, c=C, tie_method="exact"),
    "kp": lambda: CoxPH.fit(X, Z_DRUG, c=C, tie_method="kp"),
    "time_interaction": lambda: CoxPH.fit(
        X, Z_DRUG, c=C, time_interaction={"age": "log"}
    ),
    "causes": lambda: CoxPH.fit(X, Z_DRUG, e=E, c=C),
    "left censored": lambda: CoxPH.fit(
        X, Z_DRUG, c=np.where((C == 0) & (X < 2), -1, C)
    ),
    "IntervalCoxPH": lambda: IntervalCoxPH.fit(_inspected(), Z_DRUG),
    "ProportionalOdds": lambda: ProportionalOdds.fit(X, Z_DRUG, c=C),
    "FineGray": lambda: FineGray.fit(X, Z_DRUG, E, c=C, event="wear"),
    "Fine-Gray causes": lambda: CompetingRisksProportionalHazards.fit(
        X, Z_DRUG, E, c=C, model="Fine-Gray"
    ),
    "CoxFrailty": lambda: CoxFrailty.fit(X, Z_DRUG, c=C, groups=GROUPS),
    "lognormal": lambda: CoxFrailty.fit(
        X, Z_DRUG, c=C, groups=GROUPS, family="lognormal"
    ),
    "CoxMixedEffects": lambda: CoxMixedEffects.fit(
        X, Z_DRUG, groups=GROUPS, c=C
    ),
}


def _inspected():
    """The failures known to the whole month."""
    return np.column_stack(
        [np.floor(X), np.where(C == 0, np.floor(X) + 1, np.inf)]
    )


@pytest.mark.parametrize("name", FITS)
def test_the_refusal_names_the_covariate_and_its_way(name):
    runs = RUNS
    if name == "ProportionalOdds":
        # (its coefficients are on the odds of surviving)
        runs = runs.replace("-inf", r"\+inf")
    with pytest.raises(NoFiniteMaximumError) as caught:
        FITS[name]()
    said = str(caught.value)
    pytest.raises(ValueError, FITS[name])
    assert re.search(runs, said) and re.search(LOWEST, said), said
    assert "leave the covariate out" in said
    assert "'age'" not in said


def test_two_columns_and_a_combination_are_told_apart():
    x, c = np.arange(1.0, 7.0), np.array([0, 0, 0, 0, 1, 1])
    either = [[1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [0, 0]]
    message = (
        r"coefficients of column 0 of Z and column 1 of Z run off together, "
        r"in the proportion 1 : 1 \(none does alone\).*highest value of 1 x "
        r"column 0 of Z \+ 1 x column 1 of Z among"
    )
    with pytest.raises(NoFiniteMaximumError, match=message):
        CoxPH.fit(x, either, c=c)
    both = [[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 2]]
    message = (
        r"coefficient of column 0 of Z runs off to \+infinity and the "
        r"coefficient of column 1 of Z runs off to -infinity"
    )
    with pytest.raises(NoFiniteMaximumError, match=message):
        CoxPH.fit(x, both, c=c)


def _finite(model):
    beta = np.asarray(getattr(model, "beta", model.params), dtype=float)
    return bool(np.all(np.isfinite(beta)) and np.max(np.abs(beta)) < 15)


def test_every_way_out_works_on_the_refused_data():
    """Each fit that a refusal names, on the very data, has finite
    estimates; and Firth's tests the covariate."""
    kept = {"penalizer": 0.1}
    firth = CoxPH.fit(X, Z_DRUG, c=C, firth=True)
    assert _finite(firth) and firth.p_values[1] < 0.001
    assert np.all(np.isfinite(firth.firth.lower))
    assert np.all(np.isfinite(firth.firth.upper))
    assert firth.likelihood_ratio_test()["p_value"] < 0.01
    for strata in (GROUPS % 2, None):
        for tl in (0.3 * X, None):
            args = {"c": C, "strata": strata, "tl": tl}
            assert _finite(CoxPH.fit(X, Z_DRUG, firth=True, **args))
            assert _finite(CoxPH.fit(X, Z_DRUG, **args, **kept))
    assert _finite(CoxPH.fit(X, Z_DRUG, c=C, w=1.0 + GROUPS, **kept))
    assert _finite(
        CompetingRisksProportionalHazards.fit(X, Z_DRUG, E, c=C, **kept)
    )
    alone = np.where(E == "wear", 0, 1)
    assert _finite(CoxPH.fit(X, Z_DRUG, c=alone, firth=True))
    assert _finite(FineGray.fit(X, Z_DRUG, E, c=C, event="wear", **kept))
    assert _finite(ProportionalOdds.fit(X, Z_DRUG, c=C, **kept))
    assert _finite(WeibullPH.fit(_inspected(), Z_DRUG, **kept))
    left = np.where((C == 0) & (X < 2), -1, C)
    assert _finite(WeibullPH.fit(X, Z_DRUG, c=left, **kept))
    assert _finite(WeibullFrailty.fit(X, Z_DRUG, c=C, groups=GROUPS, **kept))


def test_a_prior_works_on_the_refused_data():
    prior = {"drug": surpyval.Normal.from_params([0.0, 1.0])}
    with pytest.warns(UserWarning, match="rests on its prior"):
        model = CoxPH.fit_bayes(X, Z_DRUG, c=C, priors=prior)
    assert -5 < model.params[1] < -0.5


def test_time_varying_rows_and_their_ways_out():
    ident, start = np.repeat(np.arange(40), 2), np.zeros(80)
    start[1::2] = 0.5 * X
    stop, c = np.repeat(X, 2), np.ones(80, int)
    stop[::2], c[1::2] = 0.5 * X, C
    Z = np.repeat(Z_DRUG.to_numpy(), 2, axis=0)
    Z[1::2, 0] += 0.5
    with pytest.raises(NoFiniteMaximumError, match="fit_tvc.*penalizer"):
        CoxPH.fit_tvc(ident, start, stop, c, Z)
    assert _finite(CoxPH.fit_tvc(ident, start, stop, c, Z, penalizer=0.1))
    assert _finite(CoxPH.fit(stop, Z, c=c, tl=start, firth=True))


@pytest.mark.parametrize(
    "fitter", [AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld]
)
def test_recurrent_events_in_one_group_alone(fitter):
    """Twenty items, half of them of a make that had no event."""
    rng = np.random.default_rng(2)
    rows = []
    for item in range(20):
        make = float(item >= 10)
        if not make:
            rows.append((item, 2 + round(rng.random(), 1), 0, make))
        rows.append((item, 6 + round(rng.random(), 1), int(make), make))
        rows.append((item, 8.0, 1, make))
    df = pd.DataFrame(rows, columns=["i", "x", "c", "make"])
    df["load"] = np.round(rng.normal(size=20), 1)[df["i"]]
    df = df[~((df["x"] < 8) & (df["c"] == 1))]
    Z = df[["load", "make"]]
    message = "coefficient of 'make' runs off to -infinity.*every event has"
    with pytest.raises(NoFiniteMaximumError, match=message) as caught:
        fitter.fit(df["x"], Z, i=df["i"], c=df["c"])
    assert ("firth" in str(caught.value)) == (fitter is AndersenGill)
    start = df.groupby("i")["x"].shift(fill_value=0.0)
    firth = CoxPH.fit(df["x"], Z, c=df["c"], tl=start, firth=True)
    assert _finite(firth)


def test_a_landmark_fit_says_it_in_its_own_terms():
    data = SurpyvalData(X, c=C, Z=Z_DRUG)
    message = "of 'drug'.*every failure within the window.*landmark_kaplan"
    with pytest.raises(NoFiniteMaximumError, match=message):
        LandmarkCox.fit(data, at=[0, 1], horizon=5, varying=[])


def test_panel_counts_of_a_group_with_none():
    i = np.repeat(np.arange(12), 2)
    x = np.tile([2.0, 5.0], 12)
    make = (i >= 6).astype(float)
    n = np.where(make == 1, 0, np.tile([1, 2, 0, 1], 6))
    Z = pd.DataFrame({"make": make})
    message = "of 'make' runs off to -infinity.*PanelCountMCF"
    with pytest.raises(NoFiniteMaximumError, match=message):
        PanelCountRegression.fit_from_df(
            Z.assign(x=x, n=n, i=i), "x", "make", "n", "i"
        )
    mean = PanelCountMCF.fit(x[make == 0], n[make == 0], i=i[make == 0])
    assert mean.mcf([5.0])[0] > 1


def test_a_case_cohort_sample_is_refused_not_verified():
    """It gave a coefficient of -37 and said "verified"."""
    subcohort = (np.arange(40) % 2 == 0) | (C == 1)
    for method in ("prentice", "self-prentice", "lin-ying", "barlow"):
        with pytest.raises(NoFiniteMaximumError, match=RUNS):
            CoxPH.fit_case_cohort(
                X, Z_DRUG, subcohort, 100, c=C, method=method
            )
        model = CoxPH.fit_case_cohort(
            X, Z_DRUG[["age"]], subcohort, 100, c=C, method=method
        )
        assert _finite(model)


def test_matched_sets_whose_case_is_always_the_exposed():
    case, sets = np.tile([1, 0, 0], 6), np.repeat(np.arange(6), 3)
    rng = np.random.default_rng(1)
    Z = np.column_stack([case, np.round(rng.normal(size=18), 1)])
    message = "every case has the highest value of column 0.*matched set"
    with pytest.raises(NoFiniteMaximumError, match=message):
        CoxPH.fit_nested_case_control(Z, case, sets)
    firth = CoxPH.fit(np.ones(18), Z, c=1 - case, strata=sets, firth=True)
    assert _finite(firth)


# -- a penalty that leaves the covariate alone --------------------------------


@pytest.mark.parametrize("penalizer", [0.0, [0.1, 0.0]])
def test_a_separating_covariate_without_a_penalty_is_refused(penalizer):
    """The Cox fit gave a coefficient of -36 and said "verified", with no
    warning."""
    match = RUNS + ".*Give it a penalizer above 0"
    for fit in (
        lambda **k: CoxPH.fit(X, Z_DRUG, c=C, **k),
        lambda **k: CoxPH.fit(X, Z_DRUG, c=C, strata=GROUPS % 2, **k),
        lambda **k: CoxPH.fit(X, Z_DRUG, c=C, w=1.0 + GROUPS, **k),
        lambda **k: FineGray.fit(X, Z_DRUG, E, c=C, event="wear", **k),
    ):
        with pytest.raises(NoFiniteMaximumError, match=match):
            fit(penalizer=penalizer)
        assert _finite(fit(penalizer=[0.0, 0.1]))
    with pytest.raises(NoFiniteMaximumError, match="Give it a penalizer"):
        ProportionalOdds.fit(X, Z_DRUG, c=C, penalizer=penalizer)


# -- callers that fit a Cox model inside --------------------------------------


def test_where_a_fit_is_wanted_all_the_same():
    """A caller that counts such fits has the model at its limit, whose
    likelihood is the highest there is: a likelihood-ratio test of the
    covariate stands on it."""
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = CoxPH.fit(X, Z_DRUG, c=C)
    assert model.maximum == "no finite maximum"
    assert np.isnan(model.standard_errors()[1])
    without = CoxPH.fit(X, Z_DRUG[["age"]], c=C)
    # Of the failures alone: the units on the drug drop out of every risk
    # set as the coefficient runs off
    off = Z_DRUG["drug"].to_numpy() == 0
    limit = CoxPH.fit(X[off], Z_DRUG[["age"]][off], c=C[off])
    assert model.neg_ll() == pytest.approx(limit.neg_ll(), abs=1e-6)
    assert 2 * (without.neg_ll() - model.neg_ll()) > 10


def test_a_bootstrap_counts_the_resamples_it_happens_in():
    """One unit on the drug failed, so many resamples have none: they are
    kept at their limit and counted, as they were."""
    c = C.copy()
    c[np.flatnonzero(Z_DRUG["drug"] == 1)[0]] = 0
    model = CoxPH.fit(X, Z_DRUG, c=c)
    draws = cox_resampling(model)
    fits = bootstrap_draws(
        draws, lambda fit: np.array([fit.maximum == NONE]), 40, 1
    )
    assert fits.values.shape[0] == 40
    assert 5 < fits.values.sum() < 30
    assert fits.no_maximum == fits.values.sum()


@pytest.mark.parametrize("fitter", [CoxPH, LandmarkCox])
def test_a_fold_without_a_groups_only_failure_is_scored(fitter):
    """One unit on the drug failed: the fit without its fold has none, and
    is scored at its limit, as before."""
    from surpyval.metrics import dynamic_auc

    c = C.copy()
    c[np.flatnonzero(Z_DRUG["drug"] == 1)[0]] = 0
    data = SurpyvalData(X, c=c, Z=Z_DRUG)
    with pytest.warns(UserWarning, match="No finite maximum"):
        score = dynamic_auc(
            fitter, data, at=[0.5], horizon=5, cross_validate=5, random_state=1
        )
    assert np.all(np.isfinite(score.scores["estimate"]))


def test_screening_ranks_a_covariate_that_separates():
    with pytest.warns(UserWarning, match="1 of 2 marginal fits warned"):
        kept = surpyval.sure_screening(CoxPH.fit, X, Z_DRUG, d=1, c=C)
    assert kept.kept == ["drug"]


def test_a_score_that_orders_every_failure_has_no_finite_d():
    from surpyval.metrics import concordance_index, royston_d

    x = np.arange(1.0, 11.0)
    with pytest.raises(NoFiniteMaximumError, match="D has no finite value"):
        royston_d(x, np.zeros(10), -x)
    assert concordance_index(x, np.zeros(10), -x) in (0.0, 1.0)


def test_the_calibration_curve_says_it_in_its_own_terms():
    from surpyval.diagnostics.calibration import calibration_curve

    x = np.arange(1.0, 21.0)
    with pytest.raises(ValueError, match="calibration model.*separate"):
        calibration_curve(x / 21, x, t0=5.0)

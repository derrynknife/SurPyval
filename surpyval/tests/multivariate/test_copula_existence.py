"""Whether a copula fit's likelihood is proven to have a maximum
(``copula._existence``), and the proofs for a Gaussian copula with censored
rows (``_proof_gaussian``) and a dependence that follows covariates
(``_proof_dependence``)."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.multivariate import (
    AMH,
    Clayton,
    CopulaRegression,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    StudentT,
)
from surpyval.multivariate.parametric.copula import (
    _existence,
    _proof_dependence,
    _proof_gaussian,
)
from surpyval.multivariate.parametric.copula._existence import maximum_exists
from surpyval.multivariate.parametric.copula._regression_engine import (
    Dependence,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

W = surv.Weibull
MARGINS = [W.from_params([10 * (d + 1), 2]) for d in range(4)]


class Uniform:
    """A margin that leaves the values as they are."""

    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


SQUARE = [Uniform(), Uniform()]


# -- a maximum exists ---------------------------------------------------------
@pytest.mark.parametrize(
    "family, theta",
    [
        (Clayton, 2.0),
        (Gumbel, 1.8),
        (Joe, 1.8),
        (Frank, -4.0),
        (AMH, 0.5),
        (Gaussian, 0.5),
        (Independence, None),
    ],
    ids=lambda p: getattr(p, "name", ""),
)
def test_ordinary_pairs_have_a_maximum(family, theta):
    params = [] if theta is None else [theta]
    x = family.from_params(params, MARGINS[:2]).random(60, random_state=1)
    assert maximum_exists(family.fit(x, margins=[W, W])).exists is True


def test_a_model_that_was_not_fitted_is_not_known():
    model = Clayton.from_params([2.0], MARGINS[:2])
    assert maximum_exists(model).exists is None


def test_rows_that_like_the_limit_have_none():
    x, c = np.array([[5, 12], [9, 4], [3, 6.0]]), np.ones((3, 2))
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for family in (Clayton, StudentT):
            model = family.fit(x, c=c, margins=MARGINS[:2])
            assert maximum_exists(model).exists is False


ORDER = np.array([0.2, 0.4, 0.6, 0.8])


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("family", [Clayton, Gumbel, Joe, Frank, Gaussian])
def test_one_row_that_the_limit_rules_out_is_enough(family, rotation):
    """All pairs at one probability but for a row, seen in one series, which
    says that the other is not there; and without it."""
    if rotation:
        if not family.rotatable:
            pytest.skip("not rotated")
        family = family.rotated(rotation)
    other = 1.0 - ORDER if rotation in (90, 270) else ORDER
    # (exact, so that 1 - u is)
    u = np.column_stack([ORDER, other])
    u = np.round(u * 64) / 64
    c = np.zeros(u.shape, int)
    turned = rotation in (90, 270)
    dims, n = _dims(family, u, c), np.ones(4)
    stage = _existence.copula_stage
    start = np.array([0.5 if family.bounds[0][1] else 2.0])
    assert stage(family, dims, n, start).exists is False
    # the last at least a little higher, or lower where they are opposite
    u[-1, 1] += -0.125 if turned else 0.125
    c[-1, 1] = -1 if turned else 1
    dims = _dims(family, u, c)
    found = stage(family, dims, n, start)
    assert found.exists is True
    values = [-family.neg_ll([t], dims, n) for t in _towards(family, turned)]
    assert np.all(np.diff(values) < 0)


def _towards(family, turned):
    if family.bounds[0][1] is not None:
        gap = np.array([1e-3, 1e-4, 1e-5])
        return (gap - 1.0) if turned else (1.0 - gap)
    return [50.0, 100.0, 200.0]


# -- the Student-t ------------------------------------------------------------
@pytest.mark.parametrize("turned", [False, True])
def test_a_student_t_with_mostly_tied_rows_is_refused(turned):
    """Six rows on the line and two off it: the likelihood rises with the
    correlation once nu is small, and does not at any nu with six off it."""
    tied = np.array([0.125, 0.25, 0.375, 0.5, 0.625, 0.75])
    u = np.r_[np.column_stack([tied, tied]), [[0.2, 0.6], [0.8, 0.5]]]
    if turned:
        u[:, 1] = 1.0 - u[:, 1]  # (exact for these)
        u[-2:, 1] = [0.25, 0.4375]
    sign = -1.0 if turned else 1.0
    dims = _dims(StudentT, u)

    def value(gap, nu, n):
        return -StudentT.neg_ll([sign * (1.0 - gap), nu], dims, n)

    n = np.ones(8)
    values = [value(gap, 0.2, n) for gap in (1e-4, 1e-7, 1e-10)]
    assert np.all(np.diff(values) > 5)
    with pytest.raises(NoFiniteMaximumError, match="outnumber the others"):
        StudentT.fit(u, margins=SQUARE)
    # as many off the line, by their counts
    n[-2:] = 3
    assert _existence.mostly_tied(StudentT, dims, n) is None
    values = [value(gap, 0.2, n) for gap in (1e-4, 1e-7, 1e-10)]
    assert np.all(np.diff(values) < 0)


def _dims(family, u, c=None):
    c = np.zeros(u.shape, int) if c is None else c
    out = np.full(len(u), np.inf)
    return [
        family._prepare_dim(
            SQUARE[0], u[:, d], c[:, d], u[:, d], u[:, d], -out, out
        )
        for d in range(2)
    ]


def test_a_student_t_better_than_every_gaussian_has_a_maximum():
    x = StudentT.from_params([0.5, 2.0], MARGINS[:2]).random(
        300, random_state=2
    )
    model = StudentT.fit(x, margins=[W, W])
    assert maximum_exists(model).exists is True


def test_a_student_t_that_runs_to_the_gaussian_is_not_settled():
    x = Gaussian.from_params([0.5], MARGINS[:2]).random(200, random_state=3)
    with pytest.warns(UserWarning, match="Gaussian copula"):
        model = StudentT.fit(x, margins=[W, W])
    assert model.maximum == "no finite maximum"
    found = maximum_exists(model)
    assert found.exists is None and "and the Gaussian" in found.why


# -- margins and copula together --------------------------------------------
def test_the_most_on_a_line():
    rng = np.random.default_rng(0)
    n = np.ones(9)
    points = np.r_[
        np.column_stack([np.arange(5.0), 3 - 2 * np.arange(5.0)]),
        rng.normal(size=(4, 2)),
    ]
    assert _existence.most_on_a_line(points, n) == 5
    points[5] = points[0]
    n[5] = 3
    assert _existence.most_on_a_line(points, n) == 8
    # upright, and flat
    for d in (0, 1):
        points = rng.normal(size=(9, 2))
        points[:4, d] = 2.0
        assert _existence.most_on_a_line(points, np.ones(9)) == 4
    # a large set is taken in blocks: never too few
    points = rng.normal(size=(1000, 2))
    points[::10, 1] = points[::10, 0]
    most = _existence.most_on_a_line(points, np.ones(1000))
    assert 100 <= most < 200


@pytest.mark.parametrize(
    "family", [Clayton, Gumbel, Joe, AMH], ids=lambda f: f.name
)
def test_margins_fitted_with_the_copula_have_a_maximum(family):
    x = Clayton.from_params([0.8], MARGINS[:2]).random(25, random_state=4)
    c = np.zeros(x.shape, int)
    c[:4, 0] = 1
    model = family.fit(x, c=c, margins=[W, W], how="MLE")
    assert maximum_exists(model).exists is True


def test_what_is_not_known_of_margins_fitted_with_the_copula():
    x = Clayton.from_params([0.8], MARGINS[:2]).random(25, random_state=4)
    data = Clayton.fit(x, margins=[W, W]).data

    def known(family, margins, data=data):
        fitted = family.fit(data.x, margins=margins).margins
        return _existence.joint(family, fitted, data).exists

    assert known(Clayton, [W, W])
    assert known(Clayton.rotated(180), [W, W])
    # two kinds of law put more than a line's rows where u = v
    assert known(Clayton, [W, surv.LogNormal]) is None
    # a Frank reaches u + v = 1, a line where the law is symmetric
    assert known(Frank, [W, W]) is None
    assert known(Frank, [surv.LogNormal] * 2)
    assert known(Gaussian, [surv.LogLogistic] * 2)
    assert known(Clayton, [surv.Gamma] * 2) is None
    # three rows: two are on a line
    few = Clayton.fit(x[:3], margins=MARGINS[:2]).data
    assert known(Clayton, [W, W]) and (
        _existence.joint(Clayton, MARGINS[:2], few).exists is None
    )


# -- the Gaussian of more series, some rows censored -------------------------
@pytest.mark.parametrize("structure", ["unstructured", "exchangeable"])
def test_a_gaussian_with_a_few_censored_rows_is_proven(structure):
    truth = Gaussian.from_params([0.5, 0.4, 0.6], MARGINS[:3])
    x = np.asarray(truth.random(150, random_state=1))
    c = np.zeros(x.shape, int)
    end = np.sort(x.max(axis=1))[-5]
    c[x > end] = 1
    model = Gaussian.fit(
        np.minimum(x, end), c=c, margins=[W] * 3, structure=structure
    )
    assert c.any() and model.maximum == "verified"
    assert 0 <= model.maximum_gap < 4 * PROVEN_WITHIN
    assert maximum_exists(model).exists is True
    # Nothing random is higher, near or far
    dims = model.copula._prepared(model.margins, model.data)
    n = model.data.n
    best = -model.copula.neg_ll(model.params, dims, n)
    rng = np.random.default_rng(2)
    size = model.params.size
    for _ in range(200):
        step = rng.normal(size=size) * rng.choice([1e-4, 0.02, 0.3])
        r = model.params + step
        if model.copula._cholesky(r) is not None:
            assert -model.copula.neg_ll(r, dims, n) <= best + PROVEN_WITHIN


def test_a_censored_row_curves_up_by_half_of_tr_m2_at_most():
    """The lemma of ``_proof_gaussian``; some do curve up."""
    rng = np.random.default_rng(5)
    family = Gaussian.fit(
        Gaussian.from_params([0.1] * 3, MARGINS[:3]).random(20, 1),
        margins=MARGINS[:3],
    ).copula
    highest = -np.inf
    for _ in range(300):
        A = rng.normal(size=(3, 4))
        S = A @ A.T
        R = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
        if np.linalg.eigvalsh(R)[0] < 0.05:
            continue
        E = np.zeros((3, 3))
        E[np.triu_indices(3, 1)] = rng.normal(size=3)
        E = E + E.T
        M2 = np.trace(np.linalg.solve(R, E) @ np.linalg.solve(R, E))
        c = np.zeros((1, 3), int)
        c[0, : rng.integers(1, 4)] = 1
        u = rng.uniform(0.02, 0.98, (1, 3))
        dims = [
            family._prepare_dim(
                SQUARE[0],
                *(a[:, d] for a in (u, c, u, u)),
                [-np.inf],
                [np.inf],
            )
            for d in range(3)
        ]
        h = 2e-3 / np.sqrt(M2)
        f = [
            family._rows_loglik(
                [(R + s * h * E)[i, j] for i, j in family.pairs], dims
            )[0]
            for s in (-1, 0, 1)
        ]
        highest = max(highest, (f[0] - 2 * f[1] + f[2]) / h**2 / M2)
    assert 0.1 < highest < 0.5 + 1e-4


def test_no_row_is_above_its_ceiling():
    """A row observed in one series alone can be far likelier than the chance
    of what it says of another without that series."""
    rng = np.random.default_rng(6)
    family = Gaussian.fit(
        Gaussian.from_params([0.1] * 3, MARGINS[:3]).random(20, 1),
        margins=MARGINS[:3],
    ).copula
    c = np.array([[0, -1, 1], [1, 0, 2], [-1, -1, 0], [-1, 2, 1], [2, -1, -1]])
    u = rng.uniform(0.01, 0.9, (5, 3))
    u[0] = 0.02, 0.03, 0.001
    dims = [
        family._prepare_dim(
            SQUARE[0],
            *(a[:, d] for a in (u, c, u, u + 0.05)),
            [-np.inf] * 5,
            [np.inf] * 5,
        )
        for d in range(3)
    ]
    rows = _proof_gaussian.Rows(dims, np.ones(5))
    ceiling = np.log(rows.chance)
    assert list(rows.k) == [1, 1, 1, 0, 0]
    assert np.all(ceiling[:3] == 0) and np.all(ceiling[3:] < 0)
    top = np.full(5, -np.inf)
    for _ in range(300):
        A = rng.normal(size=(3, 3))
        S = A @ A.T
        R = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
        if np.linalg.eigvalsh(R)[0] < 0.01:
            continue
        value = family._rows_loglik([R[i, j] for i, j in family.pairs], dims)
        assert np.all(value <= ceiling + 1e-9)
        top = np.maximum(top, value)
    # (the first was once held to be at most log(0.03))
    assert top[0] > np.log(0.03) + 1


def test_many_censored_rows_are_not_proven():
    truth = Gaussian.from_params([0.5, 0.4, 0.6], MARGINS[:3])
    x = np.asarray(truth.random(60, random_state=1))
    c = (x > 15).astype(int)
    model = Gaussian.fit(np.minimum(x, 15), c=c, margins=MARGINS[:3])
    assert model.maximum == "not proven"
    assert maximum_exists(model).exists is True
    # no row observed in every series
    c[:, 0] = 1
    dims = model.copula._prepared(MARGINS[:3], model.data)
    dims[0]["c"] = c[:, 0]
    assert _proof_gaussian.exists(dims, model.data.n) is None


# -- a dependence that follows covariates -----------------------------------
def regression(family, x, groups, **options):
    return CopulaRegression.fit(
        x,
        copula=family,
        margins=[W, W],
        how="IFM",
        Z_dependence=groups,
        **options,
    )


@pytest.mark.parametrize("family", [Clayton, Gumbel, Frank, Gaussian])
def test_the_two_stage_regressions_are_proven_on_request(family):
    x = np.r_[
        Clayton.from_params([1.0], MARGINS[:2]).random(60, random_state=1),
        Clayton.from_params([3.0], MARGINS[:2]).random(60, random_state=2),
    ]
    load = np.tile([[0.0], [1.0], [2.0]], (40, 1))
    # one parameter, the margins with a covariate
    model = CopulaRegression.fit(
        x,
        Z=[load, load],
        copula=family,
        margins=[surv.WeibullPH] * 2,
        how="IFM",
    )
    assert model.maximum == "not proven" and model.maximum_exists is True
    found = model.maximum_check()
    assert found.status == "proven" and found.gap < 5 * PROVEN_WITHIN
    # two groups, each with its own
    group = np.repeat([[0.0], [1.0]], 60, axis=0)
    model = regression(family, x, group)
    assert model.maximum_check().status == "proven"
    dims = [
        family._prepare_dim(m, *model.data.dimension(d))
        for d, m in enumerate(model.margins)
    ]
    dep, n = model._dependence, model.data.n
    best = -dep.neg_ll(model.params[:2], dims, n)
    rng = np.random.default_rng(3)
    for _ in range(200):
        g = model.params[:2] + rng.normal(size=2) * rng.choice([0.01, 1.0])
        with np.errstate(all="ignore"):
            assert -dep.neg_ll(g, dims, n) <= best + 3 * PROVEN_WITHIN
    # fitted all together it is not
    assert CopulaRegression.fit(
        x, copula=family, margins=[W, W], Z_dependence=group
    ).maximum == ("not proven")


def test_a_regression_on_rows_that_like_the_limit_is_refused():
    # each row observed in one series, the other beyond an earlier age
    x = np.array([[9, 3], [10, 4], [3, 9], [4, 10.0]])
    c = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
    options = {"copula": Clayton, "margins": [W, W], "how": "IFM"}
    with pytest.raises(NoFiniteMaximumError, match="same order"):
        CopulaRegression.fit(x, c=c, **options)


@pytest.mark.parametrize("family", [Frank, Gaussian])
def test_a_covariate_on_the_dependence_is_proven_on_request(family):
    rng = np.random.default_rng(1)
    z = np.column_stack([np.ones(40), rng.normal(size=40)])
    eta = z @ ([2.0, 1.5] if family is Frank else [0.5, 0.3])
    theta = eta if family is Frank else np.tanh(eta)
    u = np.array([np.ravel(family.sample_uv(1, [t], rng)) for t in theta])
    c = np.zeros(u.shape, int)
    if family is Gaussian:
        c[:6, 1] = 1
    dims, n = _dims(family, u, c), np.ones(40)
    dep = Dependence(family, z, ["a", "b"])
    start = [1.0, 1.0] if family is Frank else [0.4, 0.2]
    found = _proof_dependence.prove(family, dims, n, z, start)
    assert found.exists and 0 <= found.short_by <= PROVEN_WITHIN
    best = -dep.neg_ll(found.entries, dims, n)
    size = 3.0 if family is Frank else 0.5
    for _ in range(400):
        g = found.entries + rng.normal(size=2) * rng.choice([1e-3, 0.1, size])
        with np.errstate(all="ignore"):
            assert -dep.neg_ll(g, dims, n) <= best + found.short_by


# -- what a theorem asks of the fit is asked first -------------------------
def _pairs(series=2):
    return Clayton.from_params([1.5], MARGINS[:series]).random(
        40, random_state=1
    )


def _entered(x):
    """Every series watched from 0.5 on."""
    return np.stack([np.full(x.shape, 0.5), np.full(x.shape, np.inf)], 2)


@pytest.mark.parametrize(
    "margins, options, exists",
    [
        # both are fitted again with the copula, one that was given too
        ([W, W], {}, True),
        ([W, MARGINS[1]], {}, True),
        # no location and scale of its own, a shift, a parameter held, laws
        # of two kinds, late entry, more than two series
        ([surv.Exponential, surv.Exponential], {}, None),
        ([surv.Weibull, surv.LogNormal], {}, None),
        ("offset", {}, None),
        ("held", {}, None),
        ([W, W], {"t": True}, None),
        ([W, W, W], {}, None),
    ],
)
def test_a_joint_fit_that_the_theorem_does_not_cover(margins, options, exists):
    x = _pairs(3 if margins == [W] * 3 else 2)
    if margins == "offset":
        margins = [W.fit(x[:, 0], offset=True), W]
    elif margins == "held":
        margins = [W.fit(x[:, 0], fixed={"beta": 2.0}), W]
    if options:
        options = {"t": _entered(x)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Clayton.fit(x, margins=margins, how="MLE", **options)
    found = maximum_exists(model)
    assert found.exists is exists
    assert found.theorem == ("proofs/copulas: Theorem 14" if exists else "")


def test_a_joint_fit_counts_its_rows_by_weight():
    # Seven rows, no three on a line, until one of them counts for ten
    x = _pairs()[:7]
    n = np.ones(7)
    for weight, exists in ((1, True), (10, None)):
        n[0] = weight
        model = Clayton.fit(x, n=n, margins=[W, W], how="MLE")
        assert maximum_exists(model).exists is exists


def test_late_entry_and_the_gaussian_of_more_series():
    x = _pairs(3)
    model = Gaussian.fit(x, t=_entered(x), margins=MARGINS[:3])
    assert maximum_exists(model).exists is None


def test_a_window_that_leaves_room_for_perfect_dependence():
    x = _pairs()
    model = Clayton.fit(x, t=_entered(x), margins=MARGINS[:2])
    # (one row is ruled out, and the windows' masses stay above a number)
    found = maximum_exists(model)
    assert found.exists is True and found.theorem.endswith("Theorem 1")
    # late entry of the first series at a probability above all that the
    # second is watched at: the window's mass falls too
    t = _entered(x)
    t[:, 0, 0], t[:, 1, 1] = 9.0, 5.0
    dims = Clayton._prepared(
        MARGINS[:2],
        surv.multivariate.MultivariateSurpyvalData(
            np.array([[12.0, 3.0]]), t=t[:1]
        ),
    )
    assert not _existence.rules_out(dims, [1.0])


@pytest.mark.parametrize("series", [2, 3])
def test_an_answer_names_the_theorem_that_gives_it(series):
    def of(x, c):
        x, c = np.array(x, float), np.array(c)
        if series == 3:  # (of which nothing is said)
            x = np.column_stack([x, np.zeros(len(x)) + 1e-9])
            c = np.column_stack([c, np.ones(len(c), int)])
        with fit_anyway():
            model = Clayton.fit(x, c=c, margins=[Uniform()] * series)
        return maximum_exists(model)

    def named(found):
        return found.exists, found.theorem

    one = "proofs/copulas: Theorem 1"
    # a row that perfect dependence rules out; rows that it does not
    assert named(of([[0.2, 0.6]], [[0, 0]])) == (True, one)
    assert named(of([[0.2, 0.2]], [[0, 0]])) == (False, one)
    # rows that point both ways: the values decide
    x, c = [[0.6, 0.4], [0.2, 0.9], [0.2, 0.9]], [[-1, 1], [1, 1], [-1, -1]]
    found = of(x, c)
    assert found.exists is None or found.theorem.endswith("Theorem 5")

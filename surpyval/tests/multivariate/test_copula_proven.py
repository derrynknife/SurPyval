"""A copula fit's ``maximum == "verified"``: the copula's parameter is
proven to be the likeliest for the margins held, and data proven to have no
such maximum are refused (``copula._proof``, ``copula._curvature``)."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.multivariate import (
    AMH,
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    StudentT,
    Vine,
)
from surpyval.multivariate.parametric.copula import _proof
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

W = surv.Weibull
MARGINS = [W.from_params([10 * (d + 1), 2]) for d in range(3)]
FAMILIES = [
    (Clayton, 2.0, 0),
    (Clayton, 1.0, 90),
    (Gumbel, 1.8, 0),
    (Gumbel, 1.8, 270),
    (Joe, 1.8, 180),
    (Frank, 4.0, 0),
    (Frank, -4.0, 0),
    (AMH, 0.6, 0),
    (Gaussian, 0.5, 0),
]
IDS = [f"{f.name}{r}{'-' * (p < 0)}" for f, p, r in FAMILIES]


class Uniform:
    """A margin that leaves the values as they are."""

    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def dims_of(model):
    return model.copula._prepared(model.margins, model.data)


def sample(family, theta, rotation, rows, censored):
    x = np.asarray(
        family.from_params([theta], MARGINS[:2], rotation=rotation).random(
            rows, random_state=3
        )
    )
    if not censored:
        return x, None
    stop = np.random.default_rng(4).uniform(4, 35, x.shape)
    return np.minimum(x, stop), (x > stop).astype(int)


@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("family, theta, rotation", FAMILIES, ids=IDS)
def test_an_ordinary_fit_is_proven(family, theta, rotation, censored):
    x, c = sample(family, theta, rotation, 80, censored)
    model = family.fit(x, c=c, margins=[W, W], rotation=rotation)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap < 3 * PROVEN_WITHIN
    # No other parameter is likelier, on a grid of its own
    dims = dims_of(model)
    best = -model.copula.neg_ll(model.params, dims, model.data.n)
    low, high = model.copula.bounds[0]
    if high is not None:
        grid = np.tanh(np.linspace(-5, 5, 201))
    else:
        grid = np.geomspace(1e-4, 60, 200)
        grid = np.r_[-grid, grid] if low is None else low + grid
    with np.errstate(all="ignore"):
        others = [-model.copula.neg_ll([t], dims, model.data.n) for t in grid]
    assert np.nanmax(others) <= best + PROVEN_WITHIN
    # ... and the label is kept by a saved model
    again = type(model).from_dict(model.to_dict())
    assert (again.maximum, again.maximum_gap) == (
        "verified",
        model.maximum_gap,
    )


def test_many_rows_are_put_in_boxes():
    x, c = sample(Gumbel, 1.8, 0, 1500, True)
    model = Gumbel.fit(x, c=c, margins=[W, W])
    assert _proof.Problem(Gumbel, dims_of(model), model.data.n).boxed
    assert model.maximum == "verified"


def test_the_higher_of_two_peaks_is_found():
    """One pair against the dependence of five: peaks at theta = 1 and at
    1.47, 0.029 higher."""
    u = np.array([[0.912, 0.11]] + [[0.64, 0.728]])
    margins = [Uniform(), Uniform()]
    for init in (1.0001, 3.0):
        model = Gumbel.fit(u, n=[1, 5], margins=margins, init=[init])
        assert model.maximum == "verified"
        assert model.params[0] == pytest.approx(1.466, abs=0.02)
        assert -model.neg_ll() == pytest.approx(0.0293, abs=1e-4)


@pytest.mark.parametrize("family", [Clayton, Gumbel, Joe])
def test_a_best_fit_at_independence_is_proven(family):
    x, _ = sample(Frank, -6.0, 0, 60, False)
    with pytest.warns(UserWarning, match="independence copula"):
        model = family.fit(x, margins=[W, W])
    assert model.maximum == "verified"
    assert model.params[0] == pytest.approx(
        float(family is not Clayton), abs=1e-6
    )


def test_an_edge_of_the_amh_is_proven():
    x, _ = sample(Clayton, 6.0, 0, 60, False)
    model = AMH.fit(x, margins=[W, W])
    assert model.params[0] == 1.0 and model.maximum == "verified"


UP = [Clayton, Gumbel, Joe, Frank, Gaussian, StudentT]


@pytest.mark.parametrize("family", UP)
def test_one_probability_for_both_series_is_refused(family):
    x = np.array([[1, 10], [2, 30], [3, 31], [5, 70.0]])
    km = [surv.KaplanMeier, surv.KaplanMeier]
    with pytest.raises(NoFiniteMaximumError, match="grows without bound"):
        family.fit(x, margins=km)
    # The other way round, for a family that reaches it
    u = np.array([0.25, 0.5, 0.625])  # (1 - u is exact)
    pairs = np.column_stack([u, 1 - u])
    if -1 in family.dependence_limits:
        with pytest.raises(NoFiniteMaximumError, match="add up to 1"):
            family.fit(pairs, margins=[Uniform(), Uniform()])


@pytest.mark.parametrize("family", UP)
def test_rows_censored_in_both_series_alone_are_refused(family):
    x = np.array([[5, 12], [9, 4], [3, 6.0]])
    c = np.ones((3, 2))
    with pytest.raises(NoFiniteMaximumError, match="same order"):
        family.fit(x, c=c, margins=MARGINS[:2])
    # (a caller that makes many fits still gets one)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isfinite(family.fit(x, c=c, margins=MARGINS[:2]).params[0])


def test_a_rotation_is_refused_on_its_own_side():
    u = np.array([0.25, 0.5, 0.625])
    pairs = np.column_stack([u, 1 - u])
    dims = [
        Clayton._prepare_dim(
            Uniform(),
            pairs[:, d],
            np.zeros(3),
            u,
            u,
            0 * u - np.inf,
            u + np.inf,
        )
        for d in (0, 1)
    ]
    n = np.ones(3)
    assert _proof.runs_off(Clayton, dims, n) is None
    assert _proof.runs_off(Clayton.rotated(180), dims, n) is None
    assert _proof.runs_off(Clayton.rotated(270), dims, n) == "unbounded-"


def test_one_pair_apart_is_not_refused():
    u = np.array([[0.2, 0.2], [0.5, 0.5], [0.7, 0.7000001]])
    margins = [Uniform(), Uniform()]
    dims = [
        Clayton._prepare_dim(
            margins[d],
            u[:, d],
            np.zeros(3),
            u[:, d],
            u[:, d],
            np.full(3, -np.inf),
            np.full(3, np.inf),
        )
        for d in (0, 1)
    ]
    assert _proof.runs_off(Clayton, dims, np.ones(3)) is None


def test_the_independence_copula_has_no_stage_of_its_own():
    x, _ = sample(Frank, 2.0, 0, 40, False)
    fitted = Independence.fit(x, margins=[W, W])
    assert fitted.maximum == "verified"
    known = Independence.fit(x, margins=MARGINS[:2])
    assert known.maximum == "not applicable" and known.maximum_gap is None


def test_an_unproven_margin_leaves_the_fit_unproven():
    x, _ = sample(Clayton, 2.0, 0, 40, False)
    given = W.fit(x[:, 1])
    assert Clayton.fit(x, margins=[W, given]).maximum == "verified"
    joint = Clayton.fit(x, margins=[W, W], how="MLE")
    assert joint.maximum == "not proven" and joint.maximum_gap is None


@pytest.mark.parametrize("structure", ["unstructured", "exchangeable"])
def test_a_gaussian_of_three_series_is_proven(structure):
    truth = Gaussian.from_params([0.5, 0.2, 0.4], MARGINS)
    x = np.asarray(truth.random(150, random_state=0))
    model = Gaussian.fit(x, margins=[W] * 3, structure=structure)
    assert model.maximum == "verified" and model.maximum_gap < 1e-6


def test_a_correlation_far_from_the_scores_is_not_proven():
    """Scores spread far less than a normal's: the likelihood has several
    peaks, and the test on the fit says that it cannot tell."""
    z = 0.3 * np.random.default_rng(0).normal(size=(50, 3))
    R, short = _proof.prove_correlation(z, np.ones(50), np.eye(3), False)
    assert short is None and np.array_equal(R, np.eye(3))


def test_a_vine_is_proven_where_its_likelihood_is_a_sum():
    truth = Gaussian.from_params([0.5, 0.2, 0.4], MARGINS)
    x = np.asarray(truth.random(150, random_state=0))
    fit = {"margins": [W] * 3, "order": [0, 1, 2]}
    one = Vine.fit(x, families=[[Clayton, Gaussian], [Independence]], **fit)
    assert one.maximum == "verified"
    two = Vine.fit(x, families=[[Clayton, Gaussian], [Frank]], **fit)
    assert two.maximum == "not proven" and two.maximum_gap is None


def test_a_search_that_stops_far_out_goes_on_to_the_peak():
    """Every likelihood used to stand at a floor (1e-300) far out, flat, and
    a search that stopped there was called proven, 14,463 below the peak."""
    u = np.array([[0.907, 0.774], [0.123, 0.139], [0.158, 0.507]])
    family = Joe.rotated(180)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = family.fit(u, margins=[Uniform(), Uniform()])
    dims = dims_of(model)
    assert model.params[0] == pytest.approx(2.63, abs=0.05)
    assert _proof.Problem(family, dims, model.data.n).value(9999.0)[0] < -9e3
    found = _proof.prove(family, dims, model.data.n, 9999.0)
    assert found.theta == pytest.approx(2.63, abs=0.05)
    assert found.short_by < PROVEN_WITHIN


def test_a_row_that_is_not_known_proves_nothing(monkeypatch):
    x, _ = sample(Clayton, 2.0, 0, 30, False)
    model = Clayton.fit(x, margins=[W, W])
    rows = type(Clayton)._rows_loglik

    def unknown(self, params, dims, known=None):
        if known is not None:
            known[0] = False
        return rows(self, params, dims)

    monkeypatch.setattr(type(Clayton), "_rows_loglik", unknown)
    dims = dims_of(model)
    assert _proof.Problem(Clayton, dims, model.data.n).value(2.0) == (
        -np.inf,
        np.inf,
    )
    found = _proof.prove(Clayton, dims, model.data.n, model.params[0])
    assert found.short_by is None


def test_a_proof_stops_at_the_work_allowed(monkeypatch):
    """Counted, not timed: a proof given up leaves the search's answer."""
    x, c = sample(Clayton, 2.0, 0, 60, True)
    model = Clayton.fit(x, c=c, margins=[W, W])
    monkeypatch.setattr(_proof, "_WORK", 60_000)
    fewer = Clayton.fit(x, c=c, margins=[W, W])
    assert (model.maximum, fewer.maximum) == ("verified", "not proven")
    np.testing.assert_allclose(fewer.params, model.params, rtol=1e-3)


@pytest.mark.filterwarnings("ignore")
def test_one_odd_pair_among_nearly_equal_ones_is_not_floored_away():
    """300 pairs a thousandth apart and one far off, whose own term at the
    search's answer (rho = 0.99992) is -44,258 and was counted as -690.78."""
    r = np.random.default_rng(1)
    a = 100 * r.weibull(2, 300)
    b = a * np.exp(1e-3 * r.normal(size=300))
    x = np.column_stack([np.r_[a, 20.0], np.r_[b, 190.0]])
    model = Gaussian.fit(x, margins=[W, W])
    assert model.maximum == "verified"
    assert model.params[0] == pytest.approx(0.9775, abs=1e-3)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("family", [Joe, Frank, Clayton, Gumbel])
@pytest.mark.parametrize("count", [20, 300, 3000])
def test_a_floored_pair_gives_no_false_proof(family, count):
    """A nearly equal pair counted many times and one far apart, from starts
    at both ends."""
    u = np.array([[0.4, 0.4001], [0.05, 0.9]])
    dims = [
        family._prepare_dim(
            Uniform(),
            u[:, d],
            np.zeros(2),
            u[:, d],
            u[:, d],
            np.full(2, -np.inf),
            np.full(2, np.inf),
        )
        for d in (0, 1)
    ]
    n = np.array([count, 1])
    for start in (1.5, 40.0, 5000.0):
        found = _proof.prove(family, dims, n, start)
        if found.short_by is None:
            continue
        problem = _proof.Problem(family, dims, n)
        grid = np.geomspace(1e-3, 3000, 400) + (family in (Joe, Gumbel))
        with np.errstate(all="ignore"):
            values = [problem.value(t)[0] for t in grid]
            here = problem.value(abs(found.theta))[0]
        assert max(values) <= here + PROVEN_WITHIN


def test_nearly_equal_scores_do_not_cancel():
    """Pairs 1e-11 apart: the sum of ``(a - b)^2`` from the squares and the
    products was rounding, and gave a proof at ``rho = 1 - 1e-16``."""
    u = np.array([0.3, 0.45, 0.8])
    dims = [
        Gaussian._prepare_dim(
            Uniform(), x, 0 * u, x, x, 0 * u - np.inf, 0 * u + np.inf
        )
        for x in (u, u + 1e-11)
    ]
    assert 0 < _proof.Problem(Gaussian, dims, np.ones(3)).apart[0, 0] < 1e-19
    found = _proof.prove(Gaussian, dims, np.ones(3), 1 - 1e-16)
    assert found.short_by is None


def test_equal_probabilities_at_the_clip_are_not_ties():
    """Beyond both margins' tails two values are clipped to the same
    probability: that is not a tie, and refuses nothing."""
    x = np.array([[0.2, 0.2], [1e-12, 1e-14]])
    dims = [
        Clayton._prepare_dim(
            Uniform(),
            x[:, d],
            np.zeros(2),
            x[:, d],
            x[:, d],
            np.full(2, -np.inf),
            np.full(2, np.inf),
        )
        for d in (0, 1)
    ]
    assert dims[0]["u"][1] == dims[1]["u"][1]
    assert _proof.runs_off(Clayton, dims, np.ones(2)) is None


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("family, best", [(Joe, 16.546), (Gumbel, 14.27)])
def test_one_unit_known_to_two_intervals_far_off(family, best):
    """Its likelihood was a difference of masses, rounding of about 1e-17
    where it is far smaller, and gave a proof 3.08 below the best."""
    r = np.random.default_rng(23)
    n = int(r.integers(80, 200))
    a = 100 * r.weibull(2, n)
    b = a * np.exp(10 ** r.uniform(-2.3, -1.5) * r.normal(size=n))
    lo = np.column_stack([np.r_[a, 36.476], np.r_[b, 154.989]])
    hi = np.column_stack([np.r_[a, 58.361], np.r_[b, 201.486]])
    c = np.zeros((n + 1, 2), dtype=int)
    c[-1] = 2
    model = family.fit(lo, c=c, xl=lo, xr=hi, margins=[W, W])
    assert model.params[0] == pytest.approx(best, abs=0.02)
    dims = dims_of(model)
    here = model.copula.neg_ll(model.params, dims, model.data.n)
    for factor in (0.5, 0.8, 0.95, 1.05, 1.3, 2.0):
        there = model.copula.neg_ll(factor * model.params, dims, model.data.n)
        assert there > here


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("family", [Frank, Joe, Clayton, Gumbel])
def test_a_likelier_answer_not_proven_passes_the_checks_itself(
    family, monkeypatch
):
    x, _ = sample(Clayton, 2.0, 0, 60, False)
    kind = type(family)
    monkeypatch.setattr(
        kind, "_proven", lambda self, m, d, t: (t + 1.0, None), raising=False
    )
    model = family.fit(x, margins=[W, W])
    assert model.maximum == "unverified"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("spread", [0.0, 1e-9, 1e-6])
@pytest.mark.parametrize("seed", range(4))
def test_a_nearly_perfect_gaussian_with_intervals_is_fitted(seed, spread):
    """The proof's search went to a correlation that rounds to -1, where the
    mass of a box divided by 0."""
    r = np.random.default_rng(seed)
    u = np.r_[r.uniform(0.1, 0.9, 10), 0.3, 0.6]
    v = np.clip(1 - u + spread * r.normal(size=12), 0.01, 0.99)
    x = np.column_stack([u, v])
    lo, hi = x.copy(), x.copy()
    lo[10:] -= 0.05
    hi[10:] += 0.05
    c = np.zeros((12, 2), dtype=int)
    c[10:] = 2
    margins = [Uniform(), Uniform()]
    # (one in exactly opposite orders is refused, as it has no maximum)
    with fit_anyway():
        model = Gaussian.fit(x, c=c, xl=lo, xr=hi, margins=margins)
    assert -1 < model.params[0] < -0.9
    problem = _proof.Problem(Gaussian, dims_of(model), model.data.n)
    assert problem.value(-23.4) == (-np.inf, np.inf)


@pytest.mark.parametrize(
    "family, rotation, u, v, theta, off",
    [
        (Joe, 180, 1.2575834818281357e-10, 1.1233630681433144e-10, 251.93)
        + (2.35e-4,),
        (AMH, 0, 6.461999093041698e-07, 6.46202745590548e-07)
        + (0.9999999581647422, 3.3e-10),
    ],
    ids=["Joe180", "AMH"],
)
def test_the_allowance_for_rounding_covers_the_worst_rows_found(
    family, rotation, u, v, theta, off
):
    """Rows an independent reader found, off by more than was allowed: a
    turned series next to 0 (``1 - u`` is rounded, and a power ``theta``
    multiplies it), and the AMH's upper quadrant next to ``theta = 1``."""
    family = family.rotated(rotation)
    c = 0 if rotation else 1
    dims = [
        {
            "c": np.array([c]),
            "logf": np.zeros(1),
            "ul": np.zeros(1),
            "ur": np.ones(1),
            "has_trunc": False,
            **{k: np.array([w]) for k in ("u", "ulo", "uhi")},
        }
        for w in (u, v)
    ]
    _, allowed = _proof.Problem(family, dims, np.ones(1)).value(theta)
    assert off < allowed


@pytest.mark.parametrize("ranks", [False, True])
def test_a_row_that_touches_the_line_is_no_reason_to_refuse(ranks):
    """One row on ``v = 1 - u`` and one, censored in both, whose quadrant only
    touches it: the last digit of ``1 - 0.7`` put a part of the line inside,
    and the fit was refused. The maximum is at 3.7762 (log-likelihood -1.40260,
    against -1.75281 far out on the negative side)."""
    p = np.array([[0.35, 0.65], [0.3, 0.7]])
    if ranks:
        p = np.array([[9.0, 11.0], [7.0, 13.0]]) / 20
    margin = W.from_params([1.0, 1.0])
    model = Frank.fit(
        -np.log1p(-p), c=np.array([[0, 0], [1, 1]]), margins=[margin] * 2
    )
    assert model.params[0] > 0
    if not ranks:
        assert model.params[0] == pytest.approx(3.7762, abs=1e-3)

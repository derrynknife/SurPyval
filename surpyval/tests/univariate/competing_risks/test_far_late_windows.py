"""Competing risks with a row in a window and a unit that entered long after
the others had failed: its survival to there rounds to 0, and the likelihood
was infinite and every bound nan."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from autograd import grad

import surpyval as sp
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)
from surpyval.univariate.competing_risks.parametric._joint_bayes import (
    JointCompetingRisksTarget,
)
from surpyval.univariate.competing_risks.regression import (
    _interval_likelihood as with_covariates,
)
from surpyval.univariate.regression.kinds import PROPORTIONAL_HAZARD

X = [4, 4.6, 5, 5.3, 5.8, 6.1, 6.4, 7, 3.1, 5.6, 6.7, 8.2, 7.5, 7.5]
C = [0, 0, 2] + [0] * 9 + [1, 1]
E = ["A", "B"] * 6 + [None, None]
Z = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0]
#: Units that entered at 60: (low, high, c, cause, covariate)
LATE = [
    (60.5, 60.5, -1, "A", 1),
    (60.1, 60.5, 2, "B", 0),
    (60.5, 60.5, -1, None, 1),
    (60.01, 60.01, 0, "A", 0),
    (60.01, 60.01, 1, None, 1),
]


def arrays(late=()):
    low, high = np.array(X, dtype=float), np.array(X, dtype=float)
    low[2], high[2] = 4.8, 5.4
    x = np.column_stack([low, high])
    extra = np.array([row[:2] for row in late]).reshape(-1, 2)
    cause = np.array([*E, *(row[3] for row in late)], dtype=object)
    return (
        np.concatenate([x, extra]),
        cause,
        np.array([*C, *(row[2] for row in late)]),
        np.array([0.0] * len(X) + [60.0] * len(late)),
        np.array([*Z, *(row[4] for row in late)], dtype=float)[:, None],
    )


def likelihood(late=()):
    x, e, c, tl, _ = arrays(late)
    t = np.column_stack([tl, np.full(len(c), np.inf)])
    dists = [sp.Weibull, sp.Weibull]
    return joint.prepare(["A", "B"], dists, x, c, np.ones(len(c)), e, t)


@pytest.mark.parametrize("row", LATE, ids=lambda row: f"{row[2]}-{row[3]}")
@pytest.mark.parametrize(
    "theta", [(8.0, 3.4, 7.5, 6.0), (6.0, 12.0, 7.0, 17.0), (9, 2.4, 8.9, 2.8)]
)
def test_a_late_unit_against_60_digits(row, theta):
    mpmath = pytest.importorskip("mpmath")
    M = mpmath.mpf

    def log_chance(theta):
        a, p, b, q = theta

        def H(u):
            return (u / a) ** p + (u / b) ** q

        def rate(u, of):
            life, shape = ((a, p), (b, q))[of]
            return shape / life * (u / life) ** (shape - 1)

        low, high, c, cause = row[:4]
        start = M(60) if c == -1 else M(low)
        gone = H(M(60)) - H(start)
        if c == 1:
            return gone
        if c == 0:
            return gone + mpmath.log(rate(start, 0))
        if cause is None:
            return gone + mpmath.log1p(-mpmath.exp(H(start) - H(M(high))))
        of = "AB".index(cause)
        reach = 120 / (rate(start, 0) + rate(start, 1))
        reach = min(M(high) - start, reach)
        return gone + mpmath.log(
            mpmath.quad(
                lambda v: rate(start + v, of)
                * mpmath.exp(H(start) - H(start + v)),
                [reach * k / 12 for k in range(13)],
            )
        )

    theta = np.array(theta, dtype=float)
    others, data = likelihood(), likelihood([row])
    others.adapt(theta)
    data.adapt(theta)
    ours = joint.neg_ll(theta, others) - joint.neg_ll(theta, data)
    slopes = grad(joint.neg_ll)(theta, others) - grad(joint.neg_ll)(
        theta, data
    )
    with mpmath.workdps(60):
        at, step = [M(float(v)) for v in theta], M(10) ** -15
        right = float(log_chance(at))
        by = []
        for j in range(4):
            up = [v + (step if i == j else 0) for i, v in enumerate(at)]
            down = [v - (step if i == j else 0) for i, v in enumerate(at)]
            by.append(float((log_chance(up) - log_chance(down)) / 2 / step))
    assert ours == pytest.approx(right, rel=1e-11, abs=1e-11)
    assert slopes == pytest.approx(by, rel=1e-10, abs=1e-10)


def test_a_far_unit_beside_windows_with_nodes_at_tiny_ages():
    """Those have the logs of their weights, a line for each window: the far
    unit's is left out of them too."""
    theta = np.array([1.0, 0.004, 0.5, 30.0])
    n = np.ones(4)
    x = np.array([[0.4, 0.4], [0.5, 0.5], [0.3, 0.6], [60.5, 60.5]])
    c, tl = np.array([-1, 0, 2, -1]), np.array([0.0, 0.0, 0.0, 60.0])
    e = np.array(["A", "B", "A", "A"], dtype=object)
    dists = [sp.Weibull, sp.Weibull]

    def neg_ll(rows):
        t = np.column_stack([tl, np.full(4, np.inf)])[rows]
        data = joint.prepare(
            ["A", "B"], dists, x[rows], c[rows], n[rows], e[rows], t
        )
        data.adapt(theta)
        assert any(cause.by_log for cause in data.rows)
        return joint.neg_ll(theta, data)

    # (the far one is sure to fail at once, and of its cause but for the
    # share of the hazards at 60)
    rates = [
        shape / life * (60.0 / life) ** (shape - 1)
        for life, shape in (theta[:2], theta[2:])
    ]
    far = -np.log(rates[0] / (rates[0] + rates[1]))
    together, alone = neg_ll(np.arange(4)), neg_ll(np.arange(3))
    assert together == pytest.approx(alone + far, rel=1e-10)


@pytest.mark.parametrize("dist", ["Weibull", "Gumbel"])
def test_a_fit_with_a_late_unit(dist):
    """A unit found failed from a cause not known says nothing there."""

    def fit(late):
        x, e, c, tl, _ = arrays(late)
        return sp.ParametricCompetingRisks.fit(
            x, e, c=c, tl=tl, dist=getattr(sp, dist)
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*fewer than 10 events")
        warnings.simplefilter("error", append=True)
        alone, unknown, known = fit([]), fit([LATE[2]]), fit([LATE[0]])
    assert unknown.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-8)
    assert unknown.cb([5.0], on="sf") == pytest.approx(
        alone.cb([5.0], on="sf"), abs=1e-4
    )
    # (which cause it was says something)
    assert alone.neg_ll() < known.neg_ll() < alone.neg_ll() + 2
    assert known.maximum == alone.maximum
    assert np.isfinite(known.cb([5.0], on="sf")).all()


@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_a_regression_with_late_units(kind):
    """At coefficients of 0 it is the likelihood without covariates; and a
    fit with a unit that says nothing is the fit without it."""
    from surpyval.univariate.competing_risks.regression import (
        _interval_likelihood as regression,
    )

    def fit(late):
        x, e, c, tl, z = arrays(late)
        return sp.ParametricCompetingRisksRegression.fit(
            x, z, e, c=c, tl=tl, model=getattr(sp, kind)(sp.Weibull)
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*fewer than 10 events")
        warnings.simplefilter("error", append=True)
        alone, unknown = fit([]), fit([LATE[2]])
        assert np.isfinite(fit([LATE[0]]).neg_ll())
    assert unknown.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-8)

    x, e, c, tl, z = arrays(LATE)
    n = np.ones(len(c))
    fitters = dict.fromkeys("AB", getattr(sp, kind)(sp.Weibull))
    inits = dict.fromkeys("AB")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        causes, _ = regression.starts(
            ["A", "B"], fitters, inits, x, z, e, c, n, tl
        )
    data = regression.JointRegression(causes, x, z, c, n, e, tl)
    theta = np.array([9.0, 2.4, 8.9, 2.8])
    params = [[*theta[:2], 0.0], [*theta[2:], 0.0]]
    data.adapt(params)
    plain = likelihood(LATE)
    plain.adapt(theta)
    assert data.neg_ll(params) == pytest.approx(
        joint.neg_ll(theta, plain), rel=1e-10
    )


def test_the_bayesian_likelihood_is_the_same():
    from surpyval.univariate.competing_risks.parametric._joint_bayes import (
        JointCompetingRisksTarget,
    )

    x, e, c, tl, _ = arrays(LATE)
    t = np.column_stack([tl, np.full(len(c), np.inf)])
    dists = [sp.Weibull, sp.Weibull]
    n = np.arange(1.0, len(c) + 1)
    target = JointCompetingRisksTarget(["A", "B"], dists, x, c, n, e, t)
    data = joint.prepare(["A", "B"], dists, x, c, n, e, t)
    points = np.array(
        [
            (8.0, 3.4, 7.5, 6.0),
            (6.0, 12.0, 7.0, 17.0),
            (9.0, 2.4, 8.9, 2.8),
            (30.0, 1.2, 20.0, 1.0),
        ]
    )
    right = []
    for theta in points:
        data.adapt(theta)
        right.append(-joint.neg_ll(theta, data))
    assert target.log_lik(points) == pytest.approx(right, rel=1e-9)
    assert target.unit_log_lik(points) @ target.unit_counts() == (
        pytest.approx(right, rel=1e-9)
    )


def test_a_bayesian_fit_with_a_late_unit():
    """It was refused for its priors, which had nothing to do with it."""
    prior = {
        "alpha": sp.Gamma.from_params([4, 0.5]),
        "beta": sp.Gamma.from_params([4, 1.0]),
    }

    def fit(late):
        x, e, c, tl, _ = arrays(late)
        return sp.ParametricCompetingRisks.fit_bayes(
            x,
            e,
            c=c,
            tl=tl,
            dist=sp.Weibull,
            priors={"A": prior, "B": prior},
        ).sf([5.0])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert fit([LATE[2]]) == pytest.approx(fit([]), abs=1e-4)
        assert fit([LATE[0]]) == pytest.approx(fit([]), abs=0.05)


@pytest.mark.slow
def test_a_run_off_with_rows_far_out_ends_unverified():
    """Eleven units, of which one cause's likelihood goes on rising as its
    mean falls without end. Rows are far out there, and the search
    went on along the ridge until it took a point of it for a maximum."""
    x = [
        [3.34, 3.34],
        [3.251, 4],
        [7.3, 7.3],
        [2.12, 2.12],
        [6, 7],
        [4.07, 4.07],
        [5, 6],
        [1.08, 1.08],
        [10.78, 10.78],
        [2.52, 2.52],
        [2, 3],
    ]
    cause = ["A", "B", "B", None, "A", "A", "A", "B", None, "B", "A"]
    c = [0, 2, 0, 1, 2, -1, 2, 0, 1, -1, 2]
    tl = [0, 3.219, 3.548, 0, 1.21, 3.096, 0, 0, 0.176, 0, 1.284]
    with pytest.warns(UserWarning, match="competing-risks fit"):
        model = sp.ParametricCompetingRisks.fit(
            x, np.array(cause, dtype=object), c=c, tl=tl, dist=sp.Normal
        )
    assert model.maximum == "unverified"
    assert model.neg_ll() == pytest.approx(26.5719, abs=1e-3)


#: A window in which another cause strikes soon after its start: the causes'
#: laws, which of them the failure is from, the window, the age of entry, and
#: the log of its chance by mpmath 1.4 at 40 digits
STRUCK = {
    "of #2435": (
        [("Weibull", 2.644, 20.304), ("Normal", 5.675, 0.637)],
        *(1, (2.833, 6.191), 2.833, -13.78656074418731),
    ),
    "a cause in its early tail": (
        [
            ("Gamma", 10.3267, 1.645),
            ("Weibull", 1.4936, 10.0478),
            ("LogNormal", 1.7358, 0.1853),
        ],
        *(2, (2.2784, 9.4917), None, -87.5025053971652),
    ),
    "a steep other cause": (
        [("Gamma", 16.8429, 2.4859), ("Weibull", 1.0167, 18.2746)],
        *(0, (0.4941, 4.8719), 0.4941, -19.89166424304902),
    ),
    "a share too small to tell from 1": (
        [("LogNormal", 1.6424, 0.5035), ("Normal", 7.2598, 0.2332)],
        *(1, (0.7613, 5.1646), 0.5919, -44.17210939463532),
    ),
}


@pytest.mark.parametrize("fit", ["likelihood", "regression", "Bayes"])
@pytest.mark.parametrize("case", STRUCK.values(), ids=STRUCK)
def test_a_window_in_which_another_cause_strikes_first(case, fit):
    # The nodes were spread over the window, past all of the chance: the log
    # was -inf or, of the regression at a coefficient of 0, -4382.9, -3129,
    # -4e7 and -45.4
    laws, which, window, entry, right = case
    dists = [getattr(sp, name) for name, *_ in laws]
    params = [[float(v) for v in law] for _, *law in laws]
    names = ["A", "B", "C"][: len(laws)]
    x, c, n = np.array([window]), np.array([2]), np.ones(1)
    e = np.array([names[which]], dtype=object)
    tl = np.array([-np.inf if entry is None else entry])
    if fit == "regression":
        causes = [
            with_covariates.Cause(
                name,
                SimpleNamespace(kind=PROPORTIONAL_HAZARD, distribution=dist),
                sp.PH(dist),
                float(dist.support[0]),
                *(None, np.zeros(3), [0, 1, 2], [], ["", "", ""]),
            )
            for name, dist in zip(names, dists)
        ]
        data = with_covariates.JointRegression(
            causes, x, np.zeros((1, 1)), c, n, e, tl
        )
        by = [[*p, 0.0] for p in params]
        data.adapt(by)
        found = -data.neg_ll(by)
    else:
        rows = (x, c, n, e, np.column_stack([tl, [np.inf]]))
        theta = np.concatenate(params)
        if fit == "Bayes":
            target = JointCompetingRisksTarget(names, dists, *rows)
            found = target.log_lik(theta[None])[0]
        else:
            data = joint.prepare(names, dists, *rows)
            data.adapt(theta)
            found = -joint.neg_ll(theta, data)
    within = 1e-5 if fit == "Bayes" else 1e-9
    assert found == pytest.approx(right, abs=within)


@pytest.mark.parametrize("shape", [0.0005, 0.003, 0.01, 0.1])
@pytest.mark.parametrize("scales", [(5.0, 8.0), (0.4, 0.7, 7.6)])
def test_the_bayesian_chance_of_ages_too_small_for_a_number(scales, shape):
    # Of Weibulls with one shape each cause has its share of the failures at
    # every age. The log was up to 0.5 too high (#2436)
    names = ["A", "B", "C"][: len(scales)]
    target = JointCompetingRisksTarget(
        names,
        [sp.Weibull] * len(names),
        *(np.array([[3.0, 3.0]]), np.array([-1]), np.ones(1)),
        *(np.array(["A"], dtype=object), np.array([[0.0, np.inf]])),
    )
    theta = np.ravel([[scale, shape] for scale in scales])
    H = (3.0 / np.array(scales)) ** shape
    right = np.log(H[0] / H.sum()) + np.log(-np.expm1(-H.sum()))
    assert target.log_lik(theta[None])[0] == pytest.approx(right, abs=1e-5)

"""Left- and interval-censored rows in ``ParametricCompetingRisks``.

A unit found failed from cause ``k`` in ``(a, b]`` contributes
``CIF_k(b) - CIF_k(a)`` (over ``S(tl)`` with entry at ``tl``), which ties
the causes together, so the causes are fitted jointly. References:

- R 4.6.2 (``scripts/reference/
  reference_r_parametric_competing_risks_interval.R``, whose printed values
  are typed in below): the same likelihood written out in base R, its
  integrals by ``integrate()`` and its maximum by ``optim``, with
  numDeriv's Hessian for the covariance. No R package fits this model
  (flexsurv, cmprsk and mstate take exact times; icenReg has no competing
  risks);
- the probability of a window against :meth:`cif` (adaptive quadrature),
  its additivity over a split window, and its limit at a point (the
  sub-density, ``iif``);
- a single cause, where the model is the univariate fit to the same
  interval-censored data;
- the joint likelihood at the cause-by-cause estimate of data without
  windows, where it is the sum of the causes' likelihoods.
"""

import json
import pickle
import warnings

import autograd.numpy as anp
import numpy as np
import pandas as pd
import pytest
from autograd import grad, hessian
from scipy.integrate import quad
from scipy.stats import norm

import surpyval as sp
from surpyval import Weibull
from surpyval.univariate.competing_risks import (
    CompetingRisks,
    ParametricCompetingRisks,
)
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)

X = np.array(
    [4.74, 1.3, 8.49, 3.92, 0.21, 3.05, 3.64, 4.46, 1.57, 16.35, 0.13,
     10.95, 2.94, 4.03, 4.13, 6.08, 10.66, 4.59, 0.53, 0.95, 6.69, 4.62,
     0.88, 7.28, 2.93, 0.07, 12.74, 0.14, 4.81, 3.84, 4.74, 3.39, 19.74,
     5.85, 4.18, 5.85, 2.86, 7.08, 14.88, 15.95]
)  # fmt: skip
CAUSE = np.array(
    [0, 2, 1, 0, 2, 0, 1, 1, 2, 0, 0, 1, 1, 2, 1, 1, 1, 2, 0, 2, 2, 2, 1,
     1, 0, 2, 1, 2, 1, 2, 0, 0, 1, 0, 0, 2, 2, 1, 1, 1]
)  # fmt: skip
E = np.array([None if c == 0 else int(c) for c in CAUSE], dtype=object)


def _inspected():
    """The R reference's data: every other unit (from the first) found
    failed at an inspection every 2 time units, in ``(2j, 2j + 2]``
    (left censored at 2 for the first); the rest as observed."""
    insp = (np.arange(X.size) % 2 == 0) & (CAUSE != 0)
    hi = 2 * np.ceil(X / 2)
    lo = hi - 2
    x = np.column_stack(
        [np.where(insp, np.where(lo == 0, hi, lo), X), np.where(insp, hi, X)]
    )
    c = np.where(CAUSE == 0, 1, np.where(insp, np.where(lo == 0, -1, 2), 0))
    return x, c


# R 4.6.2: the joint maximum-likelihood fit (see the module docstring).
R_PARAMS = np.array([11.55636769, 1.996203052, 27.40924665, 0.6489515089])
R_NEG_LL = 91.2826406541
R_COV = np.array(
    [
        [2.1071492, -0.015818773, 0.019935895, -3.2035268e-05],
        [-0.015818773, 0.12591987, 0.0069100829, 0.00013474312],
        [0.019935895, 0.0069100829, 245.01301, -1.7832559],
        [-3.2035268e-05, 0.00013474312, -1.7832559, 0.029539203],
    ]
)
R_CIF = {
    1: np.array([0.09158746087, 0.2757064604, 0.5244156922]),
    2: np.array([0.2428291086, 0.329584336, 0.3811016568]),
}


@pytest.fixture(scope="module")
def model():
    x, c = _inspected()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return ParametricCompetingRisks.fit(x, E, c=c, dist=Weibull)


def _brute_neg_ll(model, x, c, e, tl=None):
    """The negative log-likelihood of the data at the model, from its own
    ``cif`` (adaptive quadrature), ``iif`` and ``sf``: an independent
    computation of every row's contribution."""
    xl, xr = (x[:, 0], x[:, 1]) if np.ndim(x) == 2 else (x, x)
    tl = np.full(xl.size, -np.inf) if tl is None else np.asarray(tl, float)
    ll = 0.0
    for i in range(xl.size):
        if c[i] == 1:
            ll += np.log(model.sf(xl[i]))
        elif c[i] == 0:
            ll += np.log(model.iif(xl[i], e[i]))
        else:
            a = tl[i] if c[i] == -1 else xl[i]
            low = model.cif(a, e[i]) if np.isfinite(a) else 0.0
            ll += np.log(model.cif(xr[i], e[i]) - low)
        if np.isfinite(tl[i]):
            ll -= np.log(model.sf(tl[i]))
    return -ll


# ---------------------------------------------------------------------------
# Against R
# ---------------------------------------------------------------------------
def test_matches_r_estimates_and_likelihood(model):
    # The likelihood is flat along cause 2's scale (standard error 16 on
    # 27), so optim's answer is only as close as its tolerance; the two
    # agree to 5e-8.
    np.testing.assert_allclose(model.params, R_PARAMS, rtol=1e-5)
    assert model.neg_ll() == pytest.approx(R_NEG_LL, abs=1e-7)
    assert model.maximum == "not proven"


def test_matches_r_covariance(model):
    # numDeriv's Richardson Hessian of integrate()'s likelihood against
    # autograd's of the quadrature: agreement to 1e-3 relative.
    np.testing.assert_allclose(model.covariance(), R_COV, rtol=1e-3)
    # The windows tie the causes: the terms between them are not 0.
    assert abs(model.covariance()[0, 2]) > 1e-3


def test_matches_r_cumulative_incidence(model):
    for k in (1, 2):
        np.testing.assert_allclose(
            model.cif([4.0, 8.0, 15.0], k), R_CIF[k], rtol=2e-6
        )


def test_likelihood_is_every_rows_contribution(model):
    x, c = _inspected()
    assert model.neg_ll() == pytest.approx(
        _brute_neg_ll(model, x, c, E), rel=1e-9
    )


# ---------------------------------------------------------------------------
# The window probability
# ---------------------------------------------------------------------------
SPECS = [
    {"a": (sp.Weibull, [10.0, 2.0]), "b": (sp.Weibull, [15.0, 0.5])},
    {"a": (sp.LogNormal, [2.0, 0.2]), "b": (sp.Gamma, [0.5, 0.05])},
    {"a": (sp.Normal, [10.0, 3.0]), "b": (sp.Weibull, [12.0, 2.0])},
    {
        "a": (sp.Weibull, [10.0, 6.0]),
        "b": (sp.Weibull, [15.0, 0.3]),
        "c": (sp.LogLogistic, [20.0, 3.0]),
    },
]
WINDOWS = [(-np.inf, 5.0), (-np.inf, 1000.0), (2.0, 5.0), (1e-6, 50.0)]
WINDOWS += [(0.001, 0.002), (9.0, 1e4), (12.0, 12.01)]


def _probabilities(spec, cause, windows):
    """``joint.window_probability`` of ``windows`` of ``cause``, with the
    quadrature set at the truth, in the order given."""
    causes = sorted(spec)
    dists = [spec[k][0] for k in causes]
    theta = np.concatenate([spec[k][1] for k in causes])
    out = []
    for a, b in windows:
        left = not np.isfinite(a)
        x = np.array([[b, b] if left else [a, b]])
        data = joint.prepare(
            causes,
            dists,
            x,
            np.array([-1 if left else 2]),
            np.ones(1),
            np.array([cause], dtype=object),
            np.array([[-np.inf, np.inf]]),
        )
        data.adapt(theta)
        i = causes.index(cause)
        params = joint.split(theta, data.sizes)
        out.append(
            float(joint.window_probability(i, data.rows[i], data, params)[0])
        )
    return np.array(out)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: "-".join(sorted(s)))
def test_window_probability_is_the_cif_difference(spec):
    model = ParametricCompetingRisks.from_fitted(
        {k: d.from_params(p) for k, (d, p) in spec.items()}
    )
    for k in spec:
        got = _probabilities(spec, k, WINDOWS)
        ref = np.array(
            [
                model.cif(b, k) - (model.cif(a, k) if np.isfinite(a) else 0)
                for a, b in WINDOWS
            ]
        )
        # cif holds to about 1e-10; this quadrature to about 1e-12.
        np.testing.assert_allclose(got, ref, rtol=1e-8)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: "-".join(sorted(s)))
def test_window_probability_adds_over_a_split(spec):
    # P(a, c] = P(a, b] + P(b, c], and a left-censored row from the start
    # is the window (start, b] split anywhere.
    for k in spec:
        whole, first, second = _probabilities(
            spec, k, [(2.0, 9.0), (2.0, 4.5), (4.5, 9.0)]
        )
        assert whole == pytest.approx(first + second, rel=1e-10)
        left, below, above = _probabilities(
            spec, k, [(-np.inf, 9.0), (-np.inf, 3.0), (3.0, 9.0)]
        )
        assert left == pytest.approx(below + above, rel=1e-10)


# Windows (0, 3] of causes with shapes near 0, many of whose failures are at
# ages below 1e-300. The chances are from mpmath 1.4 at 40 digits: the
# integral over z = log H_i(u) of exp(z - exp(z) - H_j(u(z))).
NEAR_ZERO = [
    ([10, 0.01, 5, 2.0], [0.6270845446760802, 0.1131646268455873]),
    ([10, 0.03, 5, 0.02], [0.37976181887213, 0.47858319164928337]),
    ([10, 0.001, 5, 0.003], [0.5422018237063064, 0.322092305284044]),
    ([1e40, 0.005, 10, 0.02], [0.41193258122510923, 0.3883078735377725]),
]


@pytest.mark.parametrize("theta, chances", NEAR_ZERO, ids=str)
def test_failures_at_ages_too_small_for_a_number_are_counted(theta, chances):
    # They were left out: up to two thirds of the chance.
    spec = {k: (sp.Weibull, p) for k, p in zip("ab", (theta[:2], theta[2:]))}
    for k, right in zip("ab", chances):
        got = _probabilities(spec, k, [(-np.inf, 3.0), (0.0, 3.0)])
        np.testing.assert_allclose(got, right, rtol=1e-11)


@pytest.mark.parametrize(
    "spec",
    [
        {"a": (sp.LogLogistic, [10, 0.01]), "b": (sp.Weibull, [5, 0.01])},
        {"a": (sp.LogNormal, [1, 300.0]), "b": (sp.LogNormal, [2, 400.0])},
        {"a": (sp.Gamma, [0.003, 0.1]), "b": (sp.Gamma, [0.01, 1.0])},
        {"a": (sp.Normal, [1, 1.0]), "b": (sp.Weibull, [5, 0.005])},
    ],
    ids=lambda s: "-".join(d.name for d, _ in s.values()),
)
def test_the_causes_chances_add_up_where_ages_are_too_small(spec):
    # Of a failure of any cause by 3: 1 - S(3), which needs no integral.
    # (The hazards of these laws are powers of the age only in the limit.
    # The errors of the causes, up to 4e-6 each, all but cancel here.)
    got = sum(_probabilities(spec, k, [(-np.inf, 3.0)])[0] for k in spec)
    gone = 1.0 - np.prod(
        [d.sf(np.array([3.0]), *p)[0] for d, p in spec.values()]
    )
    assert got == pytest.approx(gone, rel=1e-6)


def test_neg_ll_of_a_fit_with_shapes_near_0():
    # Issue 2382. Both causes have the same law, so each has half of the
    # failures in any window.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(
            [[0, 1], [0, 1], [2, 2], [2, 2]],
            ["a", "b", None, None],
            c=[2, 2, 1, 1],
            dist=Weibull,
        )
    assert model.params[1] < 0.02
    H1, H2 = Weibull.Hf(np.array([1.0, 2.0]), *model.params[:2])
    # (the scales run off towards 1e308: it is the hazards that agree)
    other = Weibull.Hf(np.array([1.0, 2.0]), *model.params[2:])
    np.testing.assert_allclose([H1, H2], other, rtol=1e-9)
    right = -2 * np.log(-np.expm1(-2 * H1) / 2) + 4 * H2
    assert model.neg_ll() == pytest.approx(right, rel=1e-10)


def _found_by_1_and_by_1000():
    """Two causes, most of whose failures were found at the first of two
    inspections, at 1 and at 1000; 20 units were still running."""
    x = [[0, 1], [1, 1000], [0, 1], [1, 1000], [1000, 1000]]
    e = ["b", "b", "a", "a", None]
    return x, e, [2, 2, 2, 2, 1], [20, 5, 10, 10, 20]


def test_a_fit_with_a_shape_near_0_leaves_its_start():
    # Issue 2395. The slope of the density in the scale overflowed at the
    # window's smallest ages, so the search could not take one step: the
    # answer was the causes' own fits, 0.38 of the log-likelihood lower.
    x, e, c, n = _found_by_1_and_by_1000()
    model = ParametricCompetingRisks.fit(x, e, c=c, n=n, dist=Weibull)
    assert model.maximum == "not proven"

    def neg_ll(theta):
        # (cif is right at these shapes: they are above 0.03)
        at = ParametricCompetingRisks.from_fitted(
            {
                "a": Weibull.from_params(theta[:2]),
                "b": Weibull.from_params(theta[2:]),
            }
        )
        chances = [
            at.cif(hi, k) - at.cif(lo, k) for (lo, hi), k in zip(x, e[:4])
        ]
        return -np.dot(n[:4], np.log(chances)) - 20 * np.log(at.sf(1000.0))

    best = neg_ll(model.params)
    assert model.neg_ll() == pytest.approx(best, abs=1e-8)
    assert best < 97.4070 < 97.7883
    # (the best answer: every way from it is down)
    for i in range(4):
        for by in (0.99, 1.01):
            other = np.array(model.params)
            other[i] *= by
            assert neg_ll(other) > best
    assert np.all(np.isfinite(model.standard_errors()))


@pytest.mark.parametrize(
    "theta",
    [[10, 0.01, 5, 0.004], [1e40, 0.005, 10, 0.02], [10, 0.08, 1e6, 0.04]],
    ids=str,
)
def test_the_likelihoods_slope_is_a_number_where_a_shape_is_near_0(theta):
    # Issue 2395, against differences of the likelihood with the nodes set
    # anew at each point.
    data = joint.prepare(
        ["a", "b"],
        [Weibull, Weibull],
        np.array([[3.0, 3.0], [3.0, 3.0]]),
        np.array([-1, -1]),
        np.ones(2),
        np.array(["a", "b"], dtype=object),
        np.array([[-np.inf, np.inf]] * 2),
    )

    def at(logs):
        data.adapt(np.exp(logs))
        return float(joint.neg_ll(np.exp(logs), data))

    logs = np.log(np.array(theta, dtype=float))
    data.adapt(np.exp(logs))
    slope = grad(lambda v: joint.neg_ll(anp.exp(v), data))(logs)
    step = 1e-4 * np.eye(4)
    differences = [(at(logs + h) - at(logs - h)) / 2e-4 for h in step]
    np.testing.assert_allclose(slope, differences, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize(
    "law", [Weibull, sp.LogLogistic], ids=lambda d: d.name
)
@pytest.mark.parametrize("age", [1e-120, 1e-200, 1e-300])
def test_derivatives_at_ages_near_the_smallest_number(law, age):
    # In the logs of the scale a and the shape b, with z = b log(x / a): to
    # within H, next to 0 here, log H = z and log f = log b - log x + z.
    # The derivatives of each of these are exact, and of g = exp(l) they
    # are g l' and g (l'' + l' l').
    def log_H(v):
        return anp.exp(v[1]) * (np.log(age) - v[0])

    def log_f(v):
        return v[1] - np.log(age) + log_H(v)

    x, at = np.array([age]), np.log(np.array([1e5, 0.06]))
    near = 1e4 * float(law.Hf(x, *np.exp(at))[0])
    for name, right in (("Hf", log_H), ("df", log_f)):

        def value(v):
            return getattr(law, name)(x, anp.exp(v[0]), anp.exp(v[1]))[0]

        g, slope = np.exp(right(at)), grad(right)(at)
        close = {"rtol": 1e-9 + near, "atol": 0}
        np.testing.assert_allclose(value(at), g, **close)
        np.testing.assert_allclose(grad(value)(at) / g, slope, **close)
        np.testing.assert_allclose(
            hessian(value)(at) / g,
            hessian(right)(at) + np.outer(slope, slope),
            **close,
        )


@pytest.mark.parametrize(
    "spec",
    [
        {"a": (sp.LogNormal, [1.1, 0.5]), "b": (sp.LogNormal, [2e6, 4e6])},
        {"a": (sp.LogNormal, [1.1, 0.5]), "b": (sp.LogNormal, [1e10, 2e10])},
        {
            "a": (sp.Weibull, [5.4, 1.1]),
            "b": (sp.LogLogistic, [8.7e307, 0.00195]),
        },
    ],
    ids=["sigma 4e6", "sigma 2e10", "scale 9e307"],
)
def test_a_law_that_spreads_out_without_end_keeps_its_chances(spec):
    # Every age that its quantile gives rounds to 0 or to inf, so no node
    # of the window from 0 was left: a chance of 0 and neg_ll of inf.
    windows = [(0.0, 3.0), (3.0, 6.0)]
    a, b = (_probabilities(spec, k, windows) for k in spec)
    S = [
        np.prod([d.sf(np.array([t]), *p)[0] for d, p in spec.values()])
        for t in (3.0, 6.0)
    ]
    np.testing.assert_allclose(a + b, [1 - S[0], S[0] - S[1]], rtol=1e-6)
    # (b is over by 1e-200 or never comes: a's failures are those of the
    # units that b leaves)
    dist, p = spec["b"]
    left = 1.0 - dist.ff(np.array([1e-20, 3.0]), *p)
    own = spec["a"][0].ff(np.array([3.0]), *spec["a"][1])[0]
    assert left[1] * own * (1 - 1e-9) <= a[0] <= left[0] * own * (1 + 1e-9)


# The window (0, 3] of a Weibull(5, s) and a LogLogistic(8, s), each cause by
# itself: mpmath 1.4.1 at 50 digits, over the log of the hazard (the two add
# up to 1 - S(3) to 1e-49).
@pytest.mark.parametrize(
    "shape, chances, within",
    [
        (0.5, [0.4335049397452543, 0.28064941797098175], 1e-11),
        (0.05, [0.46123185017559765, 0.34550628365900576], 1e-11),
        # (the power of the age is not exact for the LogLogistic)
        (0.005, [0.46321157124652396, 0.3519267183286686], 5e-6),
    ],
)
def test_each_cause_by_itself_beside_another_law(shape, chances, within):
    # In the sum over the causes an error in how they share it cancels.
    spec = {
        "a": (sp.Weibull, [5, shape]),
        "b": (sp.LogLogistic, [8, shape]),
    }
    got = [_probabilities(spec, k, [(-np.inf, 3.0)])[0] for k in spec]
    np.testing.assert_allclose(got, chances, rtol=within)


def _log_normal_window(own, other, lo, hi):
    """The chance of a failure in ``(lo, hi]`` of a LogNormal cause beside
    another: over the quantile z of its own log age, in closed form up to
    where the other's survival starts to fall, and by quadrature on it."""
    (m, s), (M, T) = own, other
    ends = [-40.0 if lo == 0 else (np.log(lo) - m) / s, (np.log(hi) - m) / s]
    falls = (M - m) / s + T / s * np.arange(-9.0, 40.0, 1.0)
    cuts = np.unique(np.clip(np.r_[ends, falls], *ends))
    whole = min(max(falls[0], ends[0]), ends[1])
    total = norm.cdf(whole) - norm.cdf(ends[0])
    for a, b in zip(cuts[:-1], cuts[1:]):
        if a >= whole:
            total += quad(
                lambda z: norm.pdf(z) * norm.sf((m + s * z - M) / T),
                *(a, b),
                epsabs=0,
                epsrel=1e-11,
            )[0]
    return total


def test_a_cause_found_only_in_the_first_window_has_a_likelihood():
    # neg_ll was inf: its own best law is "at once or never".
    x = [[0, 2], [0, 2], [2, 4], [4, 6], [6, 6]]
    e, n = ["a", "b", "b", "b", None], [17, 9, 8, 13, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(
            x, e, c=[2, 2, 2, 2, 1], n=n, dist=sp.LogNormal
        )
    a, b = model.models["a"].params, model.models["b"].params
    chances = [_log_normal_window(a, b, 0, 2)]
    chances += [_log_normal_window(b, a, lo, hi) for lo, hi in x[1:4]]
    late = [norm.sf((np.log(6) - m) / s) for m, s in (a, b)]
    own = -np.dot(n[:4], np.log(chances)) - 3 * np.sum(np.log(late))
    assert model.neg_ll() == pytest.approx(own, rel=1e-8)
    # (79.3474 at the law that the search used to end at)
    assert own < 79.34


def test_a_search_from_next_to_at_once_or_never_is_not_kept():
    # Cause a alone is a LogNormal of sigma 9e4, from which the search ran
    # to a sigma of 1e73 with mu as it was: 0.11 lower than from a milder
    # start.
    x = [[0.0, 1.0], [0.0, 1.0], [2.0, 5.0], [50.0, 50.0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(
            x,
            ["a", "b", "b", None],
            c=[2, 2, 2, 1],
            n=[6, 6, 1, 1],
            dist=sp.LogNormal,
        )
    assert model.neg_ll() < 16.8409


# Thousands of units, nearly all of whose failures were found at the first
# inspection: ages, the windows of a's and of b's failures, how many of each,
# and how many were running at the last age.
MANY = {
    "Weibull": (
        [0, 3.5382, 7.0763, 17.6908, 35.3815, 106.1445, 353.8151],
        ([0, 1, 2, 3, 4, 5], [0, 2, 3, 4, 5]),
        ([834, 2, 3, 2, 5, 4], [3780, 3, 2, 2, 4], 1487),
    ),
    "LogNormal": (
        [0, 6.3, 12.7, 31.7, 63.4, 190.1, 633.7],
        ([0, 1, 2, 4, 5], [0, 5]),
        ([1930, 1, 1, 1, 1], [1452, 2], 823),
    ),
}


@pytest.mark.parametrize("law", MANY)
def test_a_peak_of_thousands_of_flat_lives_is_not_taken_for_a_ridge(law):
    # At the peak rounding keeps each step at about 1e-10: twenty of them,
    # twice, were taken for a way along a ridge, and it was "unverified".
    ages, (a, b), (n_a, n_b, running) = MANY[law]
    x = [[ages[i], ages[i + 1]] for i in a + b] + [[ages[-1]] * 2]
    e = ["a"] * len(a) + ["b"] * len(b) + [None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ParametricCompetingRisks.fit(
            x,
            e,
            c=[2] * len(a + b) + [1],
            n=n_a + n_b + [running],
            dist=getattr(sp, law),
        )
    assert model.maximum == "not proven"


def test_a_fit_that_spreads_out_without_end_has_its_likelihood():
    x = [[0, 3], [6, 9], [0, 3], [0, 3], [3, 6], [0, 3], [3, 6]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(
            x, list("babaaaa"), c=[2] * 7, dist=sp.LogNormal
        )
    # (as b spreads out the likelihood nears its limit, 9.78956, by an
    # integral over the log of the age with mpmath 1.4.1)
    assert 9.78956 < model.neg_ll() < 9.7932


def test_the_slope_beside_a_cause_with_next_to_no_early_failures():
    # Its cumulative hazard at the first age is 6e-298, whose square, by
    # which the slope was divided, is 0: the search did not leave its start.
    x = [[0, 3], [0, 3], [3, 6], [9, 12], [0, 3]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(
            x, list("aaaab"), c=[2] * 5, dist={"a": Weibull, "b": sp.LogNormal}
        )
    assert model.neg_ll() < 8.0399


def test_window_probability_at_a_point_is_the_sub_density():
    # An exact failure at t is the limit of the window (t - eps, t]
    # scaled by 1 / eps: the sub-density h_k(t) S(t), iif.
    spec = SPECS[0]
    model = ParametricCompetingRisks.from_fitted(
        {k: d.from_params(p) for k, (d, p) in spec.items()}
    )
    for k in spec:
        for t in (0.5, 6.0, 20.0):
            eps = 1e-7 * t
            p = _probabilities(spec, k, [(t - eps, t)])[0]
            assert p / eps == pytest.approx(model.iif(t, k), rel=1e-6)


# ---------------------------------------------------------------------------
# Against the univariate fit and the cause-by-cause fit
# ---------------------------------------------------------------------------
def test_one_cause_is_the_univariate_interval_fit():
    x, c = _inspected()
    e = np.where(CAUSE == 0, None, "fail").astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ParametricCompetingRisks.fit(x, e, c=c, dist=Weibull)
        uni = Weibull.fit(x=x, c=c)
    np.testing.assert_allclose(model.params, uni.params, rtol=1e-6)
    assert model.neg_ll() == pytest.approx(uni.neg_ll(), abs=1e-8)
    np.testing.assert_allclose(model.covariance(), uni.covariance(), rtol=1e-4)
    assert model.bic() == pytest.approx(uni.bic(), abs=1e-6)


def test_without_windows_the_joint_likelihood_is_the_causes_sum():
    # The joint likelihood's exact, censored and entry terms, at the
    # cause-by-cause estimate of data without windows.
    tl = np.where((np.arange(X.size) % 4 == 0) & (X > 1), 0.5, 0.0)
    model = ParametricCompetingRisks.fit(X, E, tl=tl, dist=Weibull)
    assert model._joint is None
    c = np.where(CAUSE == 0, 1, 0)
    t = np.column_stack([tl, np.full(X.size, np.inf)])
    data = joint.prepare(
        [1, 2], [Weibull, Weibull], X, c, np.ones(X.size), E, t
    )
    assert float(joint.neg_ll(model.params, data)) == pytest.approx(
        model.neg_ll(), rel=1e-12
    )


def test_without_windows_the_fit_is_cause_by_cause():
    model = ParametricCompetingRisks.fit(X, E, dist=Weibull)
    assert model._joint is None
    for k in (1, 2):
        own = Weibull.fit(X, c=np.where(CAUSE == k, 0, 1))
        np.testing.assert_array_equal(model.models[k].params, own.params)
    assert "joint" not in model.to_dict()


def test_left_censored_rows_with_entry():
    # A unit entering at tl and found failed at x contributes
    # (CIF_k(x) - CIF_k(tl)) / S(tl).
    x, c = _inspected()
    tl = np.where((np.arange(X.size) % 3 == 0) & (x[:, 0] > 1), 0.5, 0.0)
    tl = np.where(c == -1, 0.5, tl)
    model = ParametricCompetingRisks.fit(x, E, c=c, tl=tl, dist=Weibull)
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(
        _brute_neg_ll(model, x, c, E, tl), rel=1e-9
    )


# ---------------------------------------------------------------------------
# Every bound and the comparison values
# ---------------------------------------------------------------------------
def test_bounds_contain_the_estimate(model):
    t = np.array([2.0, 6.0, 15.0])
    for k in (1, 2):
        band = model.cb(t, k)
        F = model.cif(t, k)
        assert np.all((band[:, 0] < F) & (F < band[:, 1]))
        net = model.cb(t, k, on="sf")
        S = model.sf(t, event=k)
        assert np.all((net[:, 0] < S) & (S < net[:, 1]))
    for on, f in (("sf", model.sf), ("ff", model.ff), ("Hf", model.Hf)):
        band = model.cb(t, on=on)
        assert np.all((band[:, 0] < f(t)) & (f(t) < band[:, 1]))


def test_all_cause_bound_carries_the_terms_between_causes(model):
    # The bound on log H by the delta method with the full covariance and
    # the Weibull cumulative hazard's analytic gradient.
    t = np.array([3.0, 8.0])
    a1, b1, a2, b2 = model.params
    grad = []
    for alpha, beta in ((a1, b1), (a2, b2)):
        z = (t / alpha) ** beta
        grad += [-beta / alpha * z, z * np.log(t / alpha)]
    grad = np.array(grad)
    H = model.Hf(t)
    sd = np.sqrt(np.einsum("it,ij,jt->t", grad, model.covariance(), grad)) / H
    z95 = norm.ppf(0.975)
    expected = np.column_stack([H * np.exp(-z95 * sd), H * np.exp(z95 * sd)])
    np.testing.assert_allclose(model.cb(t, on="Hf"), expected, rtol=1e-6)


def test_net_bound_is_the_cause_block(model):
    # A cause's net function depends on its parameters alone: its Wald
    # bound uses its block of the joint covariance.
    np.testing.assert_array_equal(
        model.models[1].covariance(), model.covariance()[:2, :2]
    )


# ---------------------------------------------------------------------------
# Likelihood-ratio and bootstrap bounds on a cause's net functions
# ---------------------------------------------------------------------------
LR_TIMES = np.array([1.0, 4.0, 8.0, 15.0])


def test_lr_net_bound_with_one_cause_is_the_univariate_lr_bound():
    # One cause: the joint likelihood is the univariate interval-censored
    # likelihood, so the profile bounds are the univariate fit's.
    x, c = _inspected()
    e = np.where(CAUSE == 0, None, "fail").astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ParametricCompetingRisks.fit(x, e, c=c, dist=Weibull)
        uni = Weibull.fit(x=x, c=c)
        for on in ("sf", "ff", "Hf"):
            for bound in ("two-sided", "lower", "upper"):
                np.testing.assert_allclose(
                    model.cb(
                        LR_TIMES, "fail", on=on, bound=bound, method="lr"
                    ),
                    uni.cb(LR_TIMES, on=on, bound=bound, method="lr"),
                    rtol=1e-5,
                    err_msg=f"{on} {bound}",
                )


def test_lr_cif_with_one_cause_is_the_univariate_lr_bound_on_ff():
    # One cause: its cumulative incidence is the univariate ff, and the
    # all-cause survival the univariate sf, over the same likelihood.
    x, c = _inspected()
    e = np.where(CAUSE == 0, None, "fail").astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisks.fit(x, e, c=c, dist=Weibull)
        uni = Weibull.fit(x=x, c=c)
    t = LR_TIMES[1:3]
    np.testing.assert_allclose(
        model.cb(t, "fail", method="lr"),
        uni.cb(t, on="ff", method="lr"),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        model.cb(t, on="sf", method="lr"),
        uni.cb(t, on="sf", method="lr"),
        rtol=1e-5,
    )


def test_lr_net_bound_is_on_the_edge_of_the_profile_likelihood(model):
    # The bounds on cause 1's net cumulative hazard at t, checked by an
    # independent profile: hold H_1(t) at a value (the scale given by the
    # shape), maximise over the other three parameters, and read the
    # deviance. At each bound it is the critical value 1.96^2; halfway to
    # the estimate it is below it.
    from scipy.optimize import minimize

    t = 8.0
    lo, hi = model.cb(t, 1, on="Hf", method="lr")
    H_hat = float(model.Hf(t, event=1))
    assert lo < H_hat < hi
    data = model._joint_state["data"]
    theta = model._joint_state["theta"]
    nll_hat = joint.neg_ll(theta, data)

    def deviance(H):
        def nll(v):
            beta1, a2, b2 = np.exp(v)
            alpha1 = t / H ** (1.0 / beta1)
            return joint.neg_ll(np.array([alpha1, beta1, a2, b2]), data)

        v0 = np.log(theta[1:])
        res = minimize(
            nll,
            v0,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
        )
        return 2.0 * (res.fun - nll_hat)

    crit = norm.ppf(0.975) ** 2
    for end in (lo, hi):
        assert deviance(end) == pytest.approx(crit, abs=1e-4)
        assert deviance(0.5 * (end + H_hat)) < crit - 0.5


def test_lr_net_bounds_are_one_band_and_contain_the_estimate(model):
    for k in (1, 2):
        S = model.sf(LR_TIMES, event=k)
        sf = model.cb(LR_TIMES, k, on="sf", method="lr")
        assert np.all((sf[:, 0] < S) & (S < sf[:, 1]))
        np.testing.assert_allclose(
            model.cb(LR_TIMES, k, on="ff", method="lr"),
            1.0 - sf[:, ::-1],
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            model.cb(LR_TIMES, k, on="Hf", method="lr"),
            -np.log(sf[:, ::-1]),
            rtol=1e-10,
        )
        # One side at alpha is the end of the two-sided bound at 2 alpha.
        np.testing.assert_allclose(
            model.cb(LR_TIMES, k, on="sf", bound="lower", method="lr"),
            model.cb(LR_TIMES, k, on="sf", alpha_ci=0.1, method="lr")[:, 0],
            rtol=1e-6,
        )
        # Wider than the 90% band at 95%.
        narrow = model.cb(LR_TIMES, k, on="sf", alpha_ci=0.1, method="lr")
        assert np.all((sf[:, 0] < narrow[:, 0]) & (narrow[:, 1] < sf[:, 1]))
    # Before any failure can happen there is nothing to bound.
    np.testing.assert_array_equal(
        model.cb([0.0], 1, on="sf", method="lr"), [[1.0, 1.0]]
    )


def test_bootstrap_resamples_the_units_and_refits_jointly():
    # The first refit is the joint fit of the first resample, drawn as the
    # docstring says: a multinomial draw of the units over the rows.
    from surpyval.utils.rng import as_generator

    x, c = _inspected()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ParametricCompetingRisks.fit(x, E, c=c, dist=Weibull)
    band = model.cb(
        LR_TIMES, 1, on="sf", method="bootstrap", n_boot=20, random_state=3
    )
    refits = model._boot_refits[(20, 3)]
    assert len(refits.fits) == 20
    drawn = as_generator(3).multinomial(X.size, np.full(X.size, 1 / X.size))
    keep = drawn > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = ParametricCompetingRisks.fit(
            x[keep], E[keep], c=c[keep], n=drawn[keep], dist=Weibull
        )
    np.testing.assert_allclose(
        refits.fits[0].model.params, first.params, rtol=1e-6
    )
    # The refits are reused: the other cause and other functions read them.
    again = model.cb(
        LR_TIMES, 1, on="ff", method="bootstrap", n_boot=20, random_state=3
    )
    np.testing.assert_allclose(again, 1.0 - band[:, ::-1], rtol=1e-12)
    assert model._boot_refits[(20, 3)] is refits
    S = model.sf(LR_TIMES, event=1)
    assert np.all((band[:, 0] <= S) & (S <= band[:, 1]))
    assert np.all((0 <= band) & (band <= 1))
    # The same seed gives the same bounds from a fresh fit.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh = ParametricCompetingRisks.fit(x, E, c=c, dist=Weibull)
    np.testing.assert_array_equal(
        fresh.cb(
            LR_TIMES, 1, on="sf", method="bootstrap", n_boot=20, random_state=3
        ),
        band,
    )


def test_lr_and_bootstrap_need_the_data(model):
    back = ParametricCompetingRisks.from_dict(model.to_dict())
    for method in ("lr", "bootstrap"):
        for event, on in ((1, "sf"), (1, "cif"), (None, "sf")):
            with pytest.raises(ValueError, match="from_dict") as err:
                back.cb(5.0, event, on=on, method=method)
            assert f"method={method!r}" in str(err.value)
            assert "method='wald'" in str(err.value)
        with pytest.raises(ValueError, match="from_dict"):
            back.rmtl(1, tau=5.0, method=method)


def test_standard_errors_and_information_criteria(model):
    np.testing.assert_allclose(
        model.standard_errors(), np.sqrt(np.diag(model.covariance()))
    )
    failures = np.sum(CAUSE != 0)
    assert model.aic() == pytest.approx(2 * 4 + 2 * model.neg_ll())
    assert model.bic() == pytest.approx(
        2 * model.neg_ll() + 4 * np.log(failures)
    )
    assert model.log_likelihood == -model.neg_ll()


def test_with_params_is_a_model_without_a_fit(model):
    other = model.with_params(model.params)
    assert other._joint is None
    np.testing.assert_allclose(
        other.cif([4.0, 8.0], 1), model.cif([4.0, 8.0], 1)
    )


def test_serialisation_keeps_the_joint_fit(model):
    d = json.loads(json.dumps(model.to_dict()))
    back = ParametricCompetingRisks.from_dict(d)
    np.testing.assert_array_equal(back.covariance(), model.covariance())
    assert back.neg_ll() == model.neg_ll()
    assert back.bic() == model.bic()
    np.testing.assert_array_equal(
        back.cb([4.0, 8.0], 2), model.cb([4.0, 8.0], 2)
    )
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.covariance(), model.covariance())


def test_a_joint_save_is_schema_4(model):
    # The joint fit's dict carries schema 4 (v0.27), and its covariance,
    # with the terms between causes, comes back exactly through JSON.
    d = json.loads(json.dumps(model.to_dict()))
    assert d["schema"] == 4
    assert "joint" in d
    back = sp.from_dict(d)
    cov = model.covariance()
    assert np.any(cov[:2, 2:] != 0)
    np.testing.assert_array_equal(back.covariance(), cov)


def test_an_ordinary_save_keeps_its_schema():
    # A fit cause by cause has no "joint" entry and keeps the schema older
    # readers load: its dict is exactly the one written before.
    model = ParametricCompetingRisks.fit(X, E, dist=Weibull)
    d = model.to_dict()
    assert "joint" not in d
    assert d["schema"] == 1
    assert json.loads(json.dumps(d)) == d


def test_a_reader_of_schema_3_refuses_a_joint_save(model, monkeypatch):
    # 0.26 reads up to schema 3: it refuses a joint fit saved now, asking
    # for an upgrade, rather than drop the covariance between causes.
    from surpyval import serialisation

    d = model.to_dict()
    ordinary = ParametricCompetingRisks.fit(X, E, dist=Weibull).to_dict()
    monkeypatch.setattr(serialisation, "SCHEMA_VERSION", 3)
    with pytest.raises(ValueError, match="Upgrade surpyval") as info:
        sp.from_dict(d)
    assert "reads schema versions up to 3" in str(info.value)
    # The ordinary save is still read there
    assert isinstance(sp.from_dict(ordinary), ParametricCompetingRisks)


def test_fit_from_df_with_windows(model):
    x, c = _inspected()
    df = pd.DataFrame({"lo": x[:, 0], "hi": x[:, 1], "e": E, "c": c})
    from_df = ParametricCompetingRisks.fit_from_df(
        df, None, "e", c_col="c", xl_col="lo", xr_col="hi"
    )
    np.testing.assert_allclose(from_df.params, model.params, rtol=1e-9)


def test_flags_derived_from_the_windows(model):
    # Without c, a row [xl, xr] with xl < xr is interval censored, one
    # with no lower end left censored, as every fit derives them.
    x, c = _inspected()
    x = np.where(
        (c == -1)[:, None], np.column_stack([-np.inf * x[:, 0], x[:, 1]]), x
    )
    derived = ParametricCompetingRisks.fit(x, E, dist=Weibull)
    np.testing.assert_allclose(derived.params, model.params, rtol=1e-9)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
def test_an_exact_failure_needs_its_cause_a_window_does_not():
    # a window from an unknown cause is the all-cause survival over it
    # (tests/bayes/test_competing_risks_bayes_windows_more.py)
    with pytest.raises(ValueError, match="needs its cause"):
        ParametricCompetingRisks.fit(
            [[1.0, 1.0], [2.0, 3.0], [4.0, 4.0]],
            [1, 2, None],
            c=[0, 2, 0],
        )


def test_refuses_other_estimation_methods():
    x, c = _inspected()
    with pytest.raises(ValueError, match="use how='MLE'"):
        ParametricCompetingRisks.fit(x, E, c=c, how="MPS")


def test_refuses_a_discrete_distribution():
    x, c = _inspected()
    with pytest.raises(ValueError, match="continuous distributions only"):
        ParametricCompetingRisks.fit(x, E, c=c, dist=sp.Geometric)


def test_refuses_an_infinite_upper_end():
    # [xl, inf] is a unit right censored at xl, with no cause.
    with pytest.raises(ValueError, match="right censored at xl"):
        ParametricCompetingRisks.fit(
            [[1.0, 1.0], [2.0, np.inf], [4.0, 4.0]], [1, 1, 2], c=[0, 2, 0]
        )


@pytest.mark.parametrize(
    "fit",
    [
        lambda x, Z, e, c: sp.FineGray.fit(x, Z, e, c=c),
        lambda x, Z, e, c: sp.CompetingRisksProportionalHazards.fit(
            x, Z, e, c=c
        ),
    ],
    ids=[
        "FineGray",
        "CompetingRisksProportionalHazards",
    ],
)
def test_regressions_refuse_windows_saying_what_to_use(fit):
    x, c = _inspected()
    Z = np.linspace(-1.0, 1.0, X.size)[:, None]
    with pytest.raises(ValueError, match=r"CoxPH\.fit\(x, Z, c=c, e=e\)"):
        fit(x, Z, E, c)


def test_pseudo_cif_refuses_windows_saying_what_to_use():
    x, c = _inspected()
    for xs in (x, x[:, 1]):
        with pytest.raises(ValueError, match=r"CompetingRisks\.fit"):
            sp.pseudo_cif(xs, E, 4.0, 1, c=c)


def test_non_parametric_takes_left_censored_rows_by_the_npmle():
    # CompetingRisks takes the windows too, by the non-parametric
    # maximum-likelihood estimate; a cause's net survival then names the
    # parametric model.
    model = CompetingRisks.fit([1.0, 2.0, 3.0], [1, 2, 1], c=[0, -1, 0])
    assert model.estimator == "NPMLE"
    with pytest.raises(ValueError, match="ParametricCompetingRisks"):
        model.sf([2.0], event=1)


def test_joint_derivatives_agree_with_finite_differences(model):
    # autograd's gradient and Hessian of the joint likelihood (with the
    # quadrature held as the fit left it) against central differences.
    from autograd import grad, hessian

    x, c = _inspected()
    t = np.column_stack([np.full(X.size, -np.inf), np.full(X.size, np.inf)])
    data = joint.prepare(
        [1, 2], [Weibull, Weibull], x, c, np.ones(X.size), E, t
    )
    theta = model.params
    data.adapt(theta)
    f = lambda v: joint.neg_ll(v, data)  # noqa: E731
    h = 1e-5 * np.abs(theta)
    step = np.diag(h)
    fd_grad = np.array(
        [(f(theta + s) - f(theta - s)) / (2 * hj) for s, hj in zip(step, h)]
    )
    g = grad(f)
    fd_hess = np.array(
        [(g(theta + s) - g(theta - s)) / (2 * hj) for s, hj in zip(step, h)]
    )
    np.testing.assert_allclose(grad(f)(theta), fd_grad, atol=1e-6)
    np.testing.assert_allclose(
        hessian(f)(theta), fd_hess, rtol=1e-5, atol=1e-8
    )

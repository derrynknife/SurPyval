"""The inverse survival function ``isf``: the time at which the survival
function is ``s``.

The values themselves are checked against 50-digit references far into
the tails in ``tests/reference/test_tails.py``; here, that it inverts
``sf`` (``isf(sf(t)) == t``, deep in the upper tail where ``qf`` cannot
go), agrees with ``qf(1 - s)`` where ``1 - s`` is exact, and that a
model's ``isf`` follows its offset, limited failure population and zero
inflation as its ``qf`` does.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp

EPS = np.finfo(float).eps

CONTINUOUS = [
    (sp.Weibull, (10.0, 3.0)),
    (sp.Weibull, (10.0, 0.5)),
    (sp.Exponential, (0.1,)),
    (sp.Rayleigh, (3.0,)),
    (sp.Gumbel, (5.0, 2.0)),
    (sp.GumbelLEV, (5.0, 2.0)),
    (sp.Logistic, (5.0, 2.0)),
    (sp.LogLogistic, (10.0, 3.0)),
    (sp.Normal, (5.0, 2.0)),
    (sp.LogNormal, (2.0, 0.5)),
    (sp.Gamma, (2.5, 0.5)),
    (sp.Gamma, (1e3, 1e-6)),
    (sp.Beta, (2.0, 3.0)),
    (sp.Beta4, (3.0, 4.0, 2.0, 3.0)),
    (sp.Uniform, (0.0, 10.0)),
    (sp.ExpoWeibull, (10.0, 2.0, 1.5)),
    (sp.Hypoexponential, (1.0, 2.0)),
]
S = np.array([0.9, 0.5, 1e-3, 1e-8, 1e-16, 1e-30, 1e-100, 1e-200, 1e-300])


def _id(case):
    dist, params = case
    return f"{dist.name}{params}"


@pytest.mark.parametrize("case", CONTINUOUS, ids=_id)
def test_isf_inverts_sf(case):
    """sf(isf(s)) is s to the rounding of the time: a relative error in
    ``t`` of ``eps`` moves ``log sf`` by ``eps t h(t)``."""
    dist, params = case
    t = dist.isf(S, *params)
    sf = dist.sf(t, *params)
    keep = np.isfinite(t) & (sf > 0) & (t > 0)
    h = dist.hf(t[keep], *params)
    allowed = 8 * EPS * np.maximum(1.0, t[keep] * h)
    err = np.abs(np.log(sf[keep]) - np.log(S[keep]))
    assert np.all(err <= allowed), (err, allowed)


# The round trip below also carries the error of ``sf``, which it assumes
# is a few ulps. The gamma survival function at shape 1e3 was SciPy's
# ``gammaincc``, 5.5e3 ulps (1.2e-12) from the 50-digit value at s = 1e-30,
# and isf(sf(t)) was 10 ulps from t there; it is now the saddle-point
# prefactor with Temme's expansion, and isf is polished on it (#1300).
@pytest.mark.parametrize("case", CONTINUOUS, ids=_id)
def test_isf_of_sf_gives_back_the_time(case):
    """isf(sf(t)) == t deep in the upper tail, to the conditioning of
    ``isf`` (``1 / (t h(t))`` per relative error of ``s``)."""
    dist, params = case
    t = dist.isf(S, *params)
    keep = np.isfinite(t) & (dist.sf(t, *params) > 0) & (t > 0)
    t = t[keep]
    back = dist.isf(dist.sf(t, *params), *params)
    h = dist.hf(t, *params)
    allowed = 8 * EPS * np.abs(t) * np.maximum(1.0, 1.0 / (np.abs(t) * h))
    assert np.all(np.abs(back - t) <= allowed)


# t with Q(1000, 1e-6 t) = s for each s of S, by mpmath at 50 digits
# (findroot on log Q, the regularised upper incomplete gamma).
GAMMA_LARGE_SHAPE_ISF = [
    959693932.72883330741,
    999666686.42696518206,
    1100578098.2933146098,
    1187748813.4679806072,
    1282626549.5836436893,
    1407188640.1575391091,
    1830846962.0466365579,
    2280126849.3444182829,
    2666752073.3019953148,
]


def test_gamma_isf_at_a_large_shape_against_mpmath():
    """Gamma.isf at shape 1e3 is within 8 ulps of the 50-digit inverse
    down to s = 1e-300 (6.2 at most, at s = 1e-30)."""
    t = sp.Gamma.isf(S, 1e3, 1e-6)
    true = np.array(GAMMA_LARGE_SHAPE_ISF)
    assert np.all(np.abs(t - true) <= 8 * EPS * true), (t - true) / true / EPS


@pytest.mark.parametrize("case", CONTINUOUS, ids=_id)
def test_isf_is_qf_of_the_complement(case):
    """Where ``1 - s`` is exact (``s >= 1/2``) isf(s) is qf(1 - s)."""
    dist, params = case
    s = np.array([0.5, 0.6, 0.9, 0.999, 1 - 1e-12])
    np.testing.assert_allclose(
        dist.isf(s, *params), dist.qf(1 - s, *params), rtol=1e-12
    )
    s = np.array([0.4, 0.1, 1e-3])
    np.testing.assert_allclose(
        dist.isf(s, *params), dist.qf(1 - s, *params), rtol=1e-10
    )


@pytest.mark.parametrize("case", CONTINUOUS, ids=_id)
def test_isf_at_the_ends_and_missing(case):
    dist, params = case
    lo, hi = dist.qf(np.array([0.0, 1.0]), *params)
    out = dist.isf([1.0, 0.0, np.nan], *params)
    assert out[0] == lo and out[1] == hi and np.isnan(out[2])
    with pytest.warns(UserWarning):
        assert np.isnan(dist.isf(1.5, *params))


@pytest.mark.parametrize(
    "dist, params",
    [
        (sp.Poisson, (4.0,)),
        (sp.Geometric, (0.3,)),
        (sp.Binomial, (20, 0.3)),
        (sp.NegativeBinomial, (3.0, 0.4)),
        (sp.DiscreteWeibull, (0.9, 1.5)),
        (sp.BetaGeometric, (2.0, 3.0)),
    ],
)
def test_discrete_isf_is_the_first_point_reached(dist, params):
    """The smallest k with sf(k) <= s, also where s is below 1e-16."""
    s = np.array([0.9, 0.5, 0.1, 1e-5, 1e-20])
    k = dist.isf(s, *params)
    assert np.all(dist.sf(k, *params) <= s)
    assert np.all(dist.sf(k - 1, *params) > s)


def test_model_isf_is_the_distribution_isf():
    model = sp.Weibull.from_params([10, 3])
    s = np.array([0.5, 1e-10, 1e-300])
    assert np.array_equal(model.isf(s), sp.Weibull.isf(s, 10, 3))
    assert model.isf(1e-300) == sp.Weibull.isf(1e-300, 10, 3)
    assert np.ndim(model.isf(0.3)) == 0


@pytest.mark.parametrize(
    "options",
    [
        dict(gamma=2.0),
        dict(lfp_p=0.6),
        dict(f0=0.1),
        dict(gamma=2.0, lfp_p=0.6, f0=0.1),
    ],
)
def test_model_isf_follows_the_options(options):
    """isf is qf(1 - s) where 1 - s is exact; sf(isf(s)) is s where
    the model's survival reaches it; inf at or below 1 - p, 0 at or
    above 1 - f0."""
    model = sp.Weibull.from_params([10, 3], **options)
    s = np.array([1.0, 0.97, 0.9, 0.75, 0.5])
    np.testing.assert_allclose(model.isf(s), model.qf(1 - s), rtol=1e-12)
    s = np.array([0.45, 0.42, 0.3, 1e-8, 1e-300])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = model.isf(s)
    never = 1 - model.lfp_p
    assert np.all(np.isinf(t[s <= never]))
    reached = s > never
    np.testing.assert_allclose(model.sf(t[reached]), s[reached], rtol=1e-11)
    if model.f0:
        assert np.all(model.isf([1.0, 1 - model.f0]) == 0.0)


def test_model_isf_refuses_a_probability_outside_the_unit_interval():
    model = sp.Weibull.from_params([10, 3], lfp_p=0.6)
    with pytest.warns(UserWarning):
        out = model.isf([-0.1, 0.5, 1.2])
    assert np.isnan(out[0]) and np.isnan(out[2]) and np.isfinite(out[1])


# The quantiles solved numerically, against their solvers as they were
# before #1898 (``_solver_reference``, run one value at a time): each value,
# asked alone or in an array, by ``qf`` or ``isf``, is that value bit for
# bit. Parameter sets where the InverseGaussian's Newton misses and its
# bisection and polish run (1, 1e4), (3.7, 1e8) and (0.1, 1e-6), and
# probabilities into both tails.
def _probabilities_1898():
    rng = np.random.default_rng(1898)
    return np.sort(
        np.concatenate(
            [
                rng.uniform(0, 1, 30),
                10 ** -rng.uniform(1, 300, 15),
                1 - 10 ** -rng.uniform(1, 16, 15),
                [5e-324, 1e-300, 2.1e-11, 0.5, 1 - 1e-16],
            ]
        )
    )


def _same_1898(got, want, what):
    got, want = np.asarray(got, float), np.asarray(want, float)
    same = (got == want) | (np.isnan(got) & np.isnan(want))
    assert same.all(), (what, np.flatnonzero(~same), got[~same], want[~same])


@pytest.mark.parametrize(
    "mu, lam",
    [(10.0, 20.0), (1.0, 1e4), (3.7, 1e8), (0.1, 1e-6), (1.0, 0.05)],
)
def test_issue_1898_inverse_gaussian_quantiles_are_as_before(mu, lam):
    from surpyval.tests.univariate.parametric import (
        _solver_reference as reference,
    )

    p = _probabilities_1898()
    ig = sp.InverseGaussian
    with np.errstate(all="ignore"):
        want_qf = np.array(
            [
                reference.ig_solve(
                    ig, np.array([v]), np.array([1 - v]), mu, lam
                )[0]
                for v in p
            ]
        )
        want_isf = np.array(
            [
                reference.ig_solve(
                    ig, np.array([1 - v]), np.array([v]), mu, lam
                )[0]
                for v in p
            ]
        )
        _same_1898(ig.qf(p, mu, lam), want_qf, "qf, an array")
        _same_1898([ig.qf(v, mu, lam) for v in p], want_qf, "qf, alone")
        _same_1898(ig.isf(p, mu, lam), want_isf, "isf, an array")
        _same_1898([ig.isf(v, mu, lam) for v in p], want_isf, "isf, alone")


@pytest.mark.parametrize("Q", [2.0, 0.3, 0.05, -0.08, 1e-4, 30.0, -5.0])
def test_issue_1898_generalized_gamma_quantiles_are_as_before(Q):
    from surpyval.tests.univariate.parametric import (
        _solver_reference as reference,
    )
    from surpyval.univariate.parametric.distributions import (
        generalized_gamma,
    )

    p = _probabilities_1898()
    with np.errstate(all="ignore"):
        want = np.array(
            [
                reference.gg_std_quantile(np.array([v]), np.array([1 - v]), Q)[
                    0
                ]
                for v in p
            ]
        )
        _same_1898(
            generalized_gamma._std_quantile(p, 1 - p, Q), want, "an array"
        )
        _same_1898(
            [generalized_gamma._std_quantile(v, 1 - v, Q) for v in p],
            want,
            "alone",
        )
        # and through the model's qf: x = exp(mu + sigma w)
        mu, sigma = 2.0, 3.0
        _same_1898(
            sp.GeneralizedGamma.qf(p, mu, sigma, Q),
            [sp.GeneralizedGamma.qf(v, mu, sigma, Q) for v in p],
            "qf, an array against alone",
        )


@pytest.mark.parametrize(
    "rates", [(0.5, 1.5), (0.5, 1.5, 3.0), (1.0, 1.0000001)]
)
def test_issue_1898_hypoexponential_quantiles_are_as_before(rates):
    from surpyval.tests.univariate.parametric import (
        _solver_reference as reference,
    )

    p = _probabilities_1898()
    with np.errstate(all="ignore"):
        want = np.array(
            [reference.hypo_qf(np.array([v]), *rates)[0] for v in p]
        )
        _same_1898(sp.Hypoexponential.qf(p, *rates), want, "an array")
        _same_1898(
            [sp.Hypoexponential.qf(v, *rates) for v in p], want, "alone"
        )

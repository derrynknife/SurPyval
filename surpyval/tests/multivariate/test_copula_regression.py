"""A copula whose margins, or whose dependence, follow covariates
(``CopulaRegression``), checked against the joint distribution written out
by hand here, and against the fits it must reduce to: the separate
univariate regressions at independence, and the copula fit without
covariates. Sample sizes, seeds and tolerances were set before the results
were seen."""

import itertools
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, multivariate_normal, norm

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    CopulaRegression,
    CopulaRegressionModel,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    MultivariateSurpyvalData,
    StudentT,
    Vine,
)
from surpyval.multivariate.parametric.copula._regression_engine import (
    RowTheta,
    neg_ll_gradient_of,
    neg_ll_of,
    search,
)

ONE_PARAMETER = [Clayton, Gumbel, Frank, Joe, AMH, Gaussian]


# -- the joint distribution by hand ----------------------------------------
def weibull_ph(x, z, alpha, beta, b):
    return 1 - np.exp(-((x / alpha) ** beta) * np.exp(b * z))


def lognormal_aft(x, z, mu, sigma, b):
    return norm.cdf((np.log(x * np.exp(b * z)) - mu) / sigma)


def weibull_po(x, z, alpha, beta, b):
    # The odds of survival are multiplied by exp(b z), the package's sign
    s = np.exp(-((x / alpha) ** beta))
    return (1 - s) / ((1 - s) + np.exp(b * z) * s)


BY_HAND = {
    "WeibullPH": weibull_ph,
    "LogNormalAFT": lognormal_aft,
    "WeibullPO": weibull_po,
}
MARGIN_PARAMS = {
    "WeibullPH": (10.0, 2.0, 0.6),
    "LogNormalAFT": (2.5, 0.5, -0.4),
    "WeibullPO": (12.0, 1.7, 0.8),
}


def clayton(u, v, th):
    return (u**-th + v**-th - 1) ** (-1 / th)


def gumbel(u, v, th):
    return np.exp(-(((-np.log(u)) ** th + (-np.log(v)) ** th) ** (1 / th)))


def frank(u, v, th):
    a = np.expm1(-th * u) * np.expm1(-th * v) / np.expm1(-th)
    return -np.log1p(a) / th


def joe(u, v, th):
    a, b = (1 - u) ** th, (1 - v) ** th
    return 1 - (a + b - a * b) ** (1 / th)


def amh(u, v, th):
    return u * v / (1 - th * (1 - u) * (1 - v))


def gaussian(u, v, rho):
    return multivariate_normal.cdf(
        [norm.ppf(u), norm.ppf(v)],
        mean=[0, 0],
        cov=[[1, rho], [rho, 1]],
        abseps=1e-13,
        releps=1e-13,
    )


COPULA_BY_HAND = {
    "Clayton": (clayton, 1.7),
    "Gumbel": (gumbel, 1.6),
    "Frank": (frank, 3.5),
    "Joe": (joe, 1.8),
    "AMH": (amh, 0.6),
    "Gaussian": (gaussian, 0.55),
}


def simulate(family, theta, size, seed, coefs=(0.5, -0.4), z=None):
    """Pairs of Weibull lives with proportional hazards on one shared
    covariate: ``(x, Z)``."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(size, 1)) if z is None else z
    theta = np.broadcast_to(theta, size)
    uv = np.array([np.ravel(family.sample_uv(1, [t], rng)) for t in theta])
    H = -np.log1p(-uv)
    x1 = 10 * (H[:, 0] * np.exp(-coefs[0] * Z[:, 0])) ** (1 / 2.0)
    x2 = 20 * (H[:, 1] * np.exp(-coefs[1] * Z[:, 0])) ** (1 / 3.0)
    return np.column_stack([x1, x2]), Z


def censored_at(x, ends=(13.0, 25.0)):
    ends = np.asarray(ends)
    return np.minimum(x, ends), (x > ends).astype(int)


PH = [sp.WeibullPH, sp.WeibullPH]


@pytest.fixture(scope="module")
def pairs():
    x, Z = simulate(Clayton, 2.0, 150, 11)
    x, c = censored_at(x)
    return x, Z, c


@pytest.fixture(scope="module")
def model(pairs):
    x, Z, c = pairs
    return CopulaRegression.fit(x, Z=[Z, Z], c=c, copula=Clayton, margins=PH)


@pytest.fixture(scope="module")
def follows(pairs):
    x, Z, c = pairs
    return CopulaRegression.fit(
        x, Z=[Z, Z], c=c, copula=Clayton, margins=PH, Z_dependence=Z
    )


# -- the likelihood ----------------------------------------------------------
def row_likelihood(H, codes, x, ranges, h, window=None):
    """The likelihood of one row from the joint distribution ``H(x1,
    x2)`` alone: each observed series' derivative by a central difference
    (Richardson's, of steps ``h`` and ``h / 2``), each censored one's mass
    by differences of ``H``: a value censored on one side is inside its
    truncation ``window`` (#2441)."""

    def terms(d):
        low, big = (None, 1e6) if window is None else window[d]
        code = codes[d]
        if code == 1:
            return [(1.0, big), (-1.0, x[d])]
        if code == -1:
            return [(1.0, x[d])] + ([] if low is None else [(-1.0, low)])
        if code == 2:
            return [(1.0, ranges[d][1]), (-1.0, ranges[d][0])]
        s = h * x[d]
        out = []
        for step, weight in ((s, -1 / 3), (s / 2, 4 / 3)):
            out += [
                (weight / (2 * step), x[d] + step),
                (-weight / (2 * step), x[d] - step),
            ]
        return out

    return sum(a * b * H(p, q) for a, p in terms(0) for b, q in terms(1))


@pytest.mark.parametrize("follow", [False, True], ids=["one", "follows"])
@pytest.mark.parametrize("name", list(COPULA_BY_HAND))
def test_the_likelihood_is_the_joint_distributions(name, follow):
    """Every pair of censoring codes, with and without truncation, on
    different covariates and different kinds of regression."""
    cop, theta = COPULA_BY_HAND[name]
    family = {f.name: f for f in ONE_PARAMETER}[name]
    kinds = list(itertools.permutations(BY_HAND, 2))
    x, ranges = np.array([8.0, 13.0]), [(6.0, 11.0), (9.0, 16.0)]
    window = [(3.0, 30.0), (4.0, 40.0)]
    worst = 0.0
    for i, codes in enumerate(itertools.product((0, 1, -1, 2), repeat=2)):
        first, second = kinds[i % len(kinds)]
        z = (0.7, -1.2)
        F = [BY_HAND[first], BY_HAND[second]]
        P = [MARGIN_PARAMS[first], MARGIN_PARAMS[second]]
        link = {
            "Clayton": lambda e: np.exp(e),
            "Gumbel": lambda e: 1 + np.exp(e),
            "Joe": lambda e: 1 + np.exp(e),
            "Frank": lambda e: e,
            "AMH": np.tanh,
            "Gaussian": np.tanh,
        }[name]
        entries, zd = [theta], 1.0
        th = theta
        if follow:
            entries, zd = [0.4, 0.3], 0.9
            th = link(0.4 + 0.3 * zd)

        def H(a, b, F=F, P=P, th=th):
            u, v = F[0](a, z[0], *P[0]), F[1](b, z[1], *P[1])
            lo, hi = 1e-15, 1 - 1e-15
            return cop(np.clip(u, lo, hi), np.clip(v, lo, hi), th)

        for truncated in (False, True):
            want = row_likelihood(
                H, codes, x, ranges, 2e-3, window if truncated else None
            )
            if truncated:
                (a, b), (p, q) = window
                want /= H(b, q) - H(a, q) - H(b, p) + H(a, p)
            rng = np.random.default_rng(3)
            # A fit to other data gives the layout; the row is then put
            # in it with the parameters above
            other = 5 + 10 * rng.weibull(2.0, (12, 2))
            base = CopulaRegression.fit(
                other,
                Z=[rng.normal(size=(12, 1)), rng.normal(size=(12, 1))],
                copula=Independence,
                margins=[getattr(sp, first), getattr(sp, second)],
            )
            t = np.array([window]) if truncated else None
            data = _one_row(x, codes, ranges, t)
            got = _row_ll(base, family, entries, zd, follow, P, z, data)
            worst = max(worst, abs(np.exp(got) / want - 1))
    # Richardson's differences in two directions of numbers near 1
    assert worst < 1e-6


def _one_row(x, codes, ranges, t):
    codes = np.array([codes])
    interval = codes == 2
    lo = np.array([[r[0] for r in ranges]])
    hi = np.array([[r[1] for r in ranges]])
    return MultivariateSurpyvalData(
        np.array([x]),
        c=codes,
        t=t,
        xl=np.where(interval, lo, x),
        xr=np.where(interval, hi, x),
    )


def _row_ll(base, family, entries, zd, follow, P, z, data):
    from surpyval.multivariate.parametric.copula._regression_engine import (
        Dependence,
    )

    names = ["dependence: intercept", "dependence: coef_0"]
    dependence = Dependence(
        family,
        np.array([[1.0, zd]]) if follow else None,
        names if follow else None,
    )
    one = CopulaRegressionModel(
        dependence,
        entries,
        [m.with_params(p) for m, p in zip(base.margins, P)],
        data=data,
        Z=[np.array([[z[0]]]), np.array([[z[1]]])],
    )
    layout = one._parameter_layout()
    return -neg_ll_of(layout, data)(layout.values)


# -- what it reduces to ------------------------------------------------------
def test_at_independence_the_fit_is_the_separate_regressions(pairs):
    x, Z, c = pairs
    other = np.random.default_rng(5).normal(size=(len(x), 2))
    model = CopulaRegression.fit(
        x,
        Z=[Z, other],
        c=c,
        copula=Independence,
        margins=[sp.WeibullPH, sp.LogNormalAFT],
    )
    first = sp.WeibullPH.fit(x[:, 0], Z, c=c[:, 0])
    second = sp.LogNormalAFT.fit(x[:, 1], other, c=c[:, 1])
    np.testing.assert_array_equal(
        model.params, np.r_[first.params, second.params]
    )
    assert model.neg_ll() == pytest.approx(
        first.neg_ll() + second.neg_ll(), rel=1e-10
    )
    want = np.r_[first.standard_errors(), second.standard_errors()]
    np.testing.assert_allclose(model.standard_errors(), want, rtol=1e-3)
    joint = model.sf([9.0, 15.0], [[0.5], [0.5, 1.0]])
    apart = first.sf(9.0, [0.5]) * second.sf(15.0, [0.5, 1.0])
    np.testing.assert_allclose(joint, np.ravel(apart)[0], rtol=1e-9)


@pytest.mark.parametrize("how", ["MLE", "IFM"])
@pytest.mark.parametrize("family", ONE_PARAMETER, ids=lambda f: f.name)
def test_without_covariates_it_is_the_copula_fit(family, how):
    theta = COPULA_BY_HAND[family.name][1]
    x, _ = simulate(family, theta, 120, 21, coefs=(0.0, 0.0))
    x, c = censored_at(x)
    margins = [sp.Weibull, sp.Weibull]
    ours = CopulaRegression.fit(
        x, c=c, copula=family, margins=margins, how=how
    )
    theirs = family.fit(x, c=c, margins=margins, how=how)
    assert ours.neg_ll() == pytest.approx(theirs.neg_ll(), abs=1e-5)
    want = np.r_[theirs.params, theirs.margins[0].params]
    want = np.r_[want, theirs.margins[1].params]
    se = theirs.standard_errors(margins=True)
    assert np.all(np.abs(ours.params - want) < 1e-2 * se)
    np.testing.assert_allclose(ours.standard_errors(), se, rtol=2e-2)


def test_a_constant_covariate_is_aliased(pairs):
    x, Z, c = pairs
    ones = np.ones((len(x), 1))
    with pytest.warns(UserWarning, match="alias|constant|determine"):
        model = CopulaRegression.fit(
            x, Z=[ones, ones], c=c, copula=Clayton, margins=PH
        )
    assert np.isnan(model.params[[3, 6]]).all()
    assert model.k == 5
    plain = Clayton.fit(x, c=c, margins=[sp.Weibull] * 2, how="MLE")
    assert model.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-5)
    assert np.isnan(model.standard_errors()[[3, 6]]).all()
    np.testing.assert_allclose(
        model.sf([9.0, 15.0], [[1.0], [1.0]]),
        plain.sf([9.0, 15.0]),
        rtol=1e-3,
    )
    with pytest.warns(RuntimeWarning, match="do not determine"):
        assert np.isnan(model.param_cb("margin 0: coef_0")).all()


def test_the_two_stage_fit_keeps_the_separate_regressions(pairs, model):
    x, Z, c = pairs
    ifm = CopulaRegression.fit(
        x, Z=[Z, Z], c=c, copula=Clayton, margins=PH, how="IFM"
    )
    for d in (0, 1):
        alone = sp.WeibullPH.fit(x[:, d], Z, c=c[:, d])
        np.testing.assert_array_equal(ifm.margins[d].params, alone.params)
    assert ifm.neg_ll() > model.neg_ll()
    assert ifm.param_cb("theta").shape == (2,)
    with pytest.raises(ValueError, match="does not maximise the joint"):
        ifm.param_cb("theta", method="lr")


# -- the estimates -----------------------------------------------------------
@pytest.mark.parametrize(
    "family, theta",
    [(Clayton, 2.0), (Gumbel, 1.8), (Frank, 5.0)],
    ids=["Clayton", "Gumbel", "Frank"],
)
def test_it_recovers_a_known_truth(family, theta):
    x, Z = simulate(family, theta, 1500, 31)
    x, c = censored_at(x)
    model = CopulaRegression.fit(x, Z=[Z, Z], c=c, copula=family, margins=PH)
    truth = np.array([theta, 10, 2, 0.5, 20, 3, -0.4])
    assert model.maximum == "not proven"
    assert np.all(np.abs(model.params - truth) < 3.5 * model.standard_errors())


def test_it_recovers_a_dependence_that_follows_a_covariate():
    rng = np.random.default_rng(41)
    z = np.round(rng.uniform(-1, 1, (1500, 1)), 2)
    x, Z = simulate(Clayton, np.exp(0.3 + 0.9 * z[:, 0]), 1500, 42, z=z)
    x, c = censored_at(x)
    model = CopulaRegression.fit(
        x, Z=[Z, Z], c=c, copula=Clayton, margins=PH, Z_dependence=Z
    )
    truth = np.array([0.3, 0.9, 10, 2, 0.5, 20, 3, -0.4])
    assert model.maximum == "not proven"
    assert np.all(np.abs(model.params - truth) < 3.5 * model.standard_errors())
    np.testing.assert_allclose(
        model.dependence([[0.5]]),
        np.exp(model.params[0] + 0.5 * model.params[1]),
    )


def test_the_covariates_units_and_origin_do_not_matter(pairs, follows):
    x, Z, c = pairs
    moved = 50 + 1000 * Z
    other = CopulaRegression.fit(
        x,
        Z=[moved, moved],
        c=c,
        copula=Clayton,
        margins=PH,
        Z_dependence=moved,
    )
    assert other.neg_ll() == pytest.approx(follows.neg_ll(), abs=1e-6)
    np.testing.assert_allclose(
        other.params[[1, 4, 7]] * 1000, follows.params[[1, 4, 7]], atol=1e-4
    )
    point = ([9.0, 15.0], [[0.5], [0.5]], [0.5])
    there = ([9.0, 15.0], [[550.0], [550.0]], [550.0])
    np.testing.assert_allclose(other.sf(*there), follows.sf(*point), rtol=1e-4)
    np.testing.assert_allclose(other.cb(*there), follows.cb(*point), rtol=1e-3)


def test_counts_are_repetition_and_the_order_does_not_matter(pairs):
    x, Z, c = (a[:60] for a in pairs)
    n = np.random.default_rng(1).integers(1, 4, 60)
    fit = dict(copula=Frank, margins=PH)
    counted = CopulaRegression.fit(x, Z=[Z, Z], c=c, n=n, **fit)
    again = np.random.default_rng(2).permutation(np.repeat(np.arange(60), n))
    z = Z[again]
    repeated = CopulaRegression.fit(x[again], Z=[z, z], c=c[again], **fit)
    assert counted.neg_ll() == pytest.approx(repeated.neg_ll(), abs=1e-7)
    np.testing.assert_allclose(counted.params, repeated.params, rtol=1e-4)
    np.testing.assert_allclose(counted.bic(), repeated.bic(), rtol=1e-9)


# -- predictions -------------------------------------------------------------
def test_the_predictions_are_the_joint_distributions(model):
    known = model.with_params([1.7, 10, 2, 0.6, 12, 1.7, -0.3])
    x, z = np.array([8.0, 9.0]), 0.5
    F1 = weibull_ph(x[0], z, 10, 2, 0.6)
    F2 = weibull_ph(x[1], z, 12, 1.7, -0.3)
    C = clayton(F1, F2, 1.7)
    Z = [[z], [z]]
    joint = 1 - F1 - F2 + C
    np.testing.assert_allclose(known.ff(x, Z), C, rtol=1e-9)
    np.testing.assert_allclose(known.sf(x, Z), joint, rtol=1e-9)
    np.testing.assert_allclose(known.margins[0].sf(x[0], [z]), 1 - F1)
    np.testing.assert_allclose(
        known.sf_given_survival(x, Z), joint / (1 - F1), rtol=1e-9
    )
    np.testing.assert_allclose(
        known.sf_given_survival(x, Z, given_dim=1), joint / (1 - F2), rtol=1e-9
    )
    h = 1e-5
    dF2 = clayton(F1 + h, F2, 1.7) - clayton(F1 - h, F2, 1.7)
    dF1 = clayton(F1, F2 + h, 1.7) - clayton(F1, F2 - h, 1.7)
    np.testing.assert_allclose(
        known.sf_given_failure(x, Z), 1 - dF2 / (2 * h), rtol=1e-7
    )
    np.testing.assert_allclose(
        known.sf_given_failure(x, Z, given_dim=1), 1 - dF1 / (2 * h), rtol=1e-7
    )
    h = 1e-3
    corners = [
        float(known.ff([x[0] + a * h, x[1] + b * h], Z))
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
    ]
    density = (corners[0] - corners[1] - corners[2] + corners[3]) / (4 * h * h)
    np.testing.assert_allclose(known.pdf(x, Z), density, rtol=1e-5)
    np.testing.assert_allclose(known.kendall_tau(), 1.7 / 3.7)


def test_draws_follow_the_joint_distribution(follows):
    known = follows.with_params([0.4, 0.8, 10, 2, 0.6, 12, 1.7, -0.3])
    size = 20000
    x = known.random(size, [[0.5], [0.5]], [1.0], random_state=7)
    p = float(known.sf([8.0, 9.0], [[0.5], [0.5]], [1.0]))
    seen = np.mean((x[:, 0] > 8) & (x[:, 1] > 9))
    assert abs(seen - p) < 4 * np.sqrt(p * (1 - p) / size)
    Z = np.linspace(-1, 1, 10)[:, None]
    assert known.random(10, [Z, Z], Z, random_state=1).shape == (10, 2)


def test_the_shapes_of_a_prediction(follows):
    Z, zd = [[0.5], [0.5]], [0.5]
    assert np.ndim(follows.sf([5.0, 9.0], Z, zd)) == 0
    points = [[5.0, 9.0], [6.0, 9.0], [np.nan, 9.0]]
    out = follows.sf(points, Z, zd)
    assert out.shape == (3,) and np.isnan(out[2]) and out[0] > out[1]
    rows = np.array([[0.0], [0.5], [1.0]])
    many = follows.sf([5.0, 9.0], [rows, rows], rows)
    assert many.shape == (3,)
    np.testing.assert_allclose(many[1], out[0])
    assert follows.sf(np.empty((0, 2)), Z, zd).shape == (0,)
    assert follows.cb(points[:2], Z, zd).shape == (2, 2)
    assert follows.kendall_tau(rows).shape == (3,)
    assert follows.kendall_tau_cb(rows).shape == (3, 2)
    rho = follows.spearman_rho_cb(rows)
    assert rho.shape == (3, 2)
    assert np.all(rho[:, 0] < follows.spearman_rho(rows))


# -- the bounds --------------------------------------------------------------
@pytest.mark.parametrize("name", ["theta", "margin 0: coef_0"])
def test_the_likelihood_ratio_bounds_are_the_profiles(model, name):
    """At each end the likelihood, maximised over the others, is lower by
    half the chi-squared quantile."""
    layout = model._parameter_layout()
    i = layout.names.index(name)
    held = np.arange(layout.size) == i
    drops = []
    for end in model.param_cb(name, method="lr"):
        start = layout.values.copy()
        start[i] = end
        at = search(layout, model.data, start, model.covariance(), held)
        drops.append(2 * (at.neg_ll - model.neg_ll()))
    np.testing.assert_allclose(drops, chi2.ppf(0.95, 1), rtol=1e-3)


@pytest.mark.parametrize("family", [Clayton, Gumbel, Frank, Joe, AMH])
@pytest.mark.parametrize("follow", [False, True], ids=["one", "follows"])
def test_the_searches_gradient_is_the_likelihoods(pairs, family, follow):
    """Taken for every parameter together, the differences are those of
    the likelihood taken one point at a time."""
    x, Z, c = (a[:60] for a in pairs)
    model = CopulaRegression.fit(
        x,
        Z=[Z, Z],
        c=c,
        copula=family,
        margins=[sp.WeibullPH, sp.WeibullAFT],
        Z_dependence=Z if follow else None,
    )
    layout = model._parameter_layout()
    cov = model.covariance()
    gradient = neg_ll_gradient_of(layout, model.data, cov)
    f = neg_ll_of(layout, model.data)
    # (off the maximum, where the gradient is not nought)
    at = layout.values * 1.03 + 0.01
    h = 1e-6 * np.maximum(np.abs(at), 1.0)
    by_hand = [(f(at + e) - f(at - e)) / (2 * e.sum()) for e in np.diag(h)]
    np.testing.assert_allclose(gradient(at), by_hand, rtol=1e-5, atol=1e-5)


def test_the_searches_gradient_at_independence(model):
    """A parameter for each row is not taken at independence, which a
    bound's search reaches: the gradient must not ask for one there."""
    layout = model._parameter_layout()
    gradient = neg_ll_gradient_of(layout, model.data, model.covariance())
    f = neg_ll_of(layout, model.data)
    at = layout.values.copy()
    at[0] = 1e-300
    h = 1e-6 * np.maximum(np.abs(at), 1.0)
    h[0] = 0.0
    by_hand = [(f(at + e) - f(at - e)) / (2 * e.sum()) for e in np.diag(h)[1:]]
    np.testing.assert_allclose(gradient(at)[1:], by_hand, rtol=1e-5, atol=1e-5)


def test_the_bounds_of_every_kind_hold_the_estimate(pairs):
    # (60 pairs: the BCa interval refits once for each)
    x, Z, c = (a[:60] for a in pairs)
    model = CopulaRegression.fit(x, Z=[Z, Z], c=c, copula=Clayton, margins=PH)
    options = dict(n_boot=40, random_state=3)
    point = ([9.0, 15.0], [[0.5], [0.5]])
    for method in ("wald", "lr", "bootstrap", "bca"):
        for bounds, estimate in (
            (
                model.param_cb("margin 0: coef_0", method=method, **options),
                model.params[3],
            ),
            (model.cb(*point, method=method, **options), model.sf(*point)),
            (
                model.kendall_tau_cb(method=method, **options),
                model.kendall_tau(),
            ),
        ):
            assert bounds.shape == (2,)
            assert bounds[0] < estimate < bounds[1], method


def _rho_by_hand(copula, theta):
    """Spearman's rho, ``12`` times the mean of ``C(u, v)`` less 3."""
    x, w = np.polynomial.legendre.leggauss(200)
    x, w = (x + 1) / 2, w / 2
    u, v = np.meshgrid(x, x)
    with np.errstate(all="ignore"):
        return 12 * float(w @ copula(u, v, theta) @ w) - 3


@pytest.mark.parametrize("family", ["Clayton", "Gaussian"])
def test_the_bounds_of_spearman_s_rho_are_the_parameter_s(pairs, family):
    """Rho rises with the parameter, whose bounds are its own carried
    through: by Pearson's formula for the Gaussian copula, by the integral
    of the copula for Clayton's."""
    x, Z, c = (a[:60] for a in pairs)
    model = CopulaRegression.fit(
        x,
        Z=[Z, Z],
        c=c,
        copula={"Clayton": Clayton, "Gaussian": Gaussian}[family],
        margins=PH,
    )
    name = model.parameter_names[0]

    def rho(theta):
        if family == "Gaussian":
            return 6 / np.pi * np.arcsin(theta / 2)
        return _rho_by_hand(clayton, theta)

    assert model.spearman_rho() == pytest.approx(
        rho(model.params[0]), abs=1e-5
    )
    options = dict(n_boot=40, random_state=3)
    for method in ("wald", "lr"):
        ends = model.param_cb(name, method=method)
        got = model.spearman_rho_cb(method=method)
        np.testing.assert_allclose(got, [rho(t) for t in ends], atol=1e-5)
        upper = model.spearman_rho_cb(
            alpha_ci=0.025, bound="upper", method=method
        )
        assert np.ndim(upper) == 0
        assert upper == pytest.approx(got[1], rel=1e-5)
    for method in ("bootstrap", "bca"):
        low, high = model.spearman_rho_cb(method=method, **options)
        assert low < model.spearman_rho() < high


def test_the_bounds_of_spearman_s_rho_of_other_shapes():
    # a rotated copula's rho falls as its parameter rises
    x, Z = simulate(Clayton.rotated(90), 1.5, 80, 7)
    model = CopulaRegression.fit(
        x, Z=[Z, Z], copula=Clayton.rotated(90), margins=PH
    )
    ends = model.param_cb("theta")
    got = model.spearman_rho_cb()
    np.testing.assert_allclose(
        got, [-_rho_by_hand(clayton, t) for t in ends[::-1]], atol=1e-4
    )
    assert got[0] < model.spearman_rho() < got[1] < 0
    lower = model.spearman_rho_cb(alpha_ci=0.025, bound="lower")
    assert lower == pytest.approx(got[0])
    alone = CopulaRegression.fit(x, Z=[Z, Z], copula=Independence, margins=PH)
    np.testing.assert_array_equal(alone.spearman_rho_cb(), [0.0, 0.0])


def test_a_marginal_bound_is_the_joint_one_at_the_others_start(model):
    low, high = model.cb([9.0, 0.0], [[0.5], [0.5]])
    alone = float(np.ravel(model.margins[0].sf(9.0, [0.5]))[0])
    assert low < alone < high


# -- the ends of a family's range --------------------------------------------
def test_dependence_of_the_other_sign_ends_at_independence():
    x, Z = simulate(Frank, -4.0, 120, 51)
    with pytest.warns(UserWarning, match="independence copula"):
        model = CopulaRegression.fit(x, Z=[Z, Z], copula=Clayton, margins=PH)
    assert model.params[0] == 0.0 and model.maximum == "not proven"
    alone = [sp.WeibullPH.fit(x[:, d], Z) for d in (0, 1)]
    for d in (0, 1):
        np.testing.assert_array_equal(model.margins[d].params, alone[d].params)
    se = model.standard_errors()
    assert np.isnan(se[0]) and np.isfinite(se[1:]).all()
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(model.param_cb("theta")).all()


def test_a_dependence_that_runs_to_an_end_says_so():
    # Independent where z = 0, by the design, and dependent where z = 1
    rng = np.random.default_rng(61)
    z = np.repeat([[0.0], [1.0]], 80, axis=0)
    x, _ = simulate(Clayton, 3.0, 160, 62, coefs=(0.0, 0.0), z=z)
    rank = np.argsort(np.argsort(x[:80, 0]))
    x[:80, 1] = np.sort(x[:80, 1])[::-1][rank]
    x[:80, 1] *= np.exp(rng.normal(size=80) * 0.05)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = CopulaRegression.fit(
            x,
            copula=Clayton,
            margins=[sp.Weibull, sp.Weibull],
            Z_dependence=z,
        )
    assert model.maximum == "no finite maximum"


def test_perfect_dependence_has_no_maximum():
    x, Z = simulate(Clayton, 2.0, 40, 71)
    x[:, 1] = 2 * x[:, 0]
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = CopulaRegression.fit(x, Z=[Z, Z], copula=Clayton, margins=PH)
    assert model.maximum == "no finite maximum"


# -- the data ----------------------------------------------------------------
def test_a_row_with_a_missing_covariate_is_dropped(pairs):
    x, Z, c = (a[:60].copy() for a in pairs)
    gone = Z.copy()
    gone[3] = np.nan
    fit = dict(copula=Frank, margins=PH)
    with pytest.warns(UserWarning, match="Dropped 1 of 60"):
        model = CopulaRegression.fit(x, Z=[Z, gone], c=c, **fit)
    keep = np.arange(60) != 3
    z = Z[keep]
    want = CopulaRegression.fit(x[keep], Z=[z, z], c=c[keep], **fit)
    np.testing.assert_array_equal(model.params, want.params)


def test_a_series_not_observed_is_right_censored_at_0(pairs):
    """Its rows then say of the pair what the other series says alone."""
    x, Z, c = (a[:60].copy() for a in pairs)
    base = CopulaRegression.fit(x, Z=[Z, Z], c=c, copula=Frank, margins=PH)
    layout = base._parameter_layout()
    x[5, 1], c[5, 1] = 0.0, 1
    data = MultivariateSurpyvalData(x[5:6], c=c[5:6])
    one = base.with_params(layout.values)
    one.data, one.Z = data, [Z[5:6], Z[5:6]]
    ll = -neg_ll_of(one._new_layout(), data)(layout.values)
    alone = base.margins[0]
    want = alone.sf if c[5, 0] else alone.df
    np.testing.assert_allclose(
        ll, np.log(np.ravel(want(x[5, 0], Z[5]))[0]), rtol=1e-7
    )
    x[5, 1] = np.nan
    with pytest.raises(ValueError, match="right censored at 0"):
        CopulaRegression.fit(x, Z=[Z, Z], c=c, copula=Frank, margins=PH)


def test_a_dataframe_names_the_coefficients(pairs):
    x, Z, c = (a[:60] for a in pairs)
    df = pd.DataFrame(
        {"a": x[:, 0], "b": x[:, 1], "ca": c[:, 0], "cb": c[:, 1]}
    )
    df["load"], df["size"] = Z[:, 0], np.arange(60) % 7
    named = CopulaRegression.fit_from_df(
        df,
        x_cols=["a", "b"],
        c_cols=["ca", "cb"],
        Z_cols=[["load"], ["load", "size"]],
        Z_dependence_cols="load",
        copula=Frank,
        margins=[sp.WeibullPH, sp.WeibullAFT],
    )
    assert named.parameter_names == [
        "dependence: intercept",
        "dependence: load",
        "margin 0: alpha",
        "margin 0: beta",
        "margin 0: load",
        "margin 1: alpha",
        "margin 1: beta",
        "margin 1: load",
        "margin 1: size",
    ]
    arrays = CopulaRegression.fit(
        x,
        Z=[Z, df[["load", "size"]].to_numpy(dtype=float)],
        c=c,
        Z_dependence=Z,
        copula=Frank,
        margins=[sp.WeibullPH, sp.WeibullAFT],
    )
    np.testing.assert_array_equal(named.params, arrays.params)
    at = df.iloc[:3]
    np.testing.assert_allclose(
        named.sf(x[:3], [at, at], at),
        arrays.sf(x[:3], [Z[:3], at[["load", "size"]].to_numpy(float)], Z[:3]),
    )
    draws = named.kendall_tau_cb(
        at, method="bootstrap", n_boot=5, random_state=1
    )
    assert draws.shape == (3, 2)


# -- saving ------------------------------------------------------------------
@pytest.mark.parametrize("which", ["model", "follows"])
def test_it_is_saved_and_restored(which, request):
    fitted = request.getfixturevalue(which)
    zd = {} if which == "model" else {"Z_dependence": [0.5]}
    point = ([9.0, 15.0], [[0.5], [0.5]])
    for back in (
        sp.from_json(fitted.to_json()),
        pickle.loads(pickle.dumps(fitted)),
    ):
        assert back.parameter_names == fitted.parameter_names
        np.testing.assert_array_equal(back.params, fitted.params)
        assert back.sf(*point, **zd) == fitted.sf(*point, **zd)
        np.testing.assert_allclose(
            back.cb(*point, **zd), fitted.cb(*point, **zd)
        )
        assert back.bic() == fitted.bic() and back.maximum == fitted.maximum
    back = sp.from_json(fitted.to_json())
    for method in ("lr", "bootstrap"):
        with pytest.raises(ValueError, match="dictionary"):
            back.param_cb(back.parameter_names[0], method=method)
    assert "Copula Regression" in repr(back)


# -- refusals ----------------------------------------------------------------
@pytest.mark.parametrize(
    "change, match",
    [
        ({"copula": StudentT}, "one parameter"),
        ({"copula": Vine}, "Vine"),
        ({"copula": None}, "copula is the family"),
        ({"copula": "clayton"}, "copula must be"),
        ({"margins": None}, "margins gives"),
        ({"margins": [sp.WeibullPH]}, "margins gives"),
        ({"margins": [sp.CoxPH, sp.WeibullPH]}, "semi-parametric"),
        ({"margins": ["Weibull", sp.WeibullPH]}, "must be"),
        ({"margins": [sp.Weibull, sp.WeibullPH]}, "takes none"),
        ({"Z": None}, r"Z=\[Z1, Z2\]"),
        ({"Z": np.ones((60, 1))}, r"Z=\[Z1, Z2\]"),
        ({"Z": [np.ones((60, 1)), None]}, "is None"),
        ({"Z": [np.ones((59, 1)), np.ones((60, 1))]}, "one row"),
        ({"Z_dependence": np.ones(60)}, "constant"),
        ({"how": "both"}, "how"),
        ({"init": -1.0}, "init"),
        ({"w": np.ones(60)}, "w"),
    ],
)
def test_what_is_not_covered_is_refused(pairs, change, match):
    x, Z, c = (a[:60] for a in pairs)
    call = dict(Z=[Z, Z], c=c, copula=Clayton, margins=PH)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=match):
            CopulaRegression.fit(x, **{**call, **change})


def test_three_series_and_fitted_margins_are_refused(pairs, model):
    x, Z, c = pairs
    with pytest.raises(ValueError, match="two series"):
        CopulaRegression.fit(
            np.column_stack([x, x[:, 0]]),
            Z=[Z, Z],
            copula=Clayton,
            margins=PH,
        )
    with pytest.raises(ValueError, match="already fitted"):
        CopulaRegression.fit(
            x,
            Z=[Z, Z],
            copula=Clayton,
            margins=[model.margins[0], sp.WeibullPH],
        )
    with pytest.raises(ValueError, match="no fit_bayes"):
        CopulaRegression.fit_bayes(x)


def test_a_prediction_asks_for_its_covariates(model, follows):
    with pytest.raises(ValueError, match=r"Z=\[Z1, Z2\]"):
        model.sf([5.0, 9.0], [0.5])
    with pytest.raises(ValueError, match="leave it out"):
        model.sf([5.0, 9.0], [[0.5], [0.5]], [1.0])
    with pytest.raises(ValueError, match="Z_dependence"):
        follows.kendall_tau()
    with pytest.raises(ValueError, match="given_dim"):
        model.sf_given_failure([5.0, 9.0], [[0.5], [0.5]], given_dim=2)
    with pytest.raises(ValueError, match="one row per point"):
        model.sf([[5.0, 9.0]] * 3, [np.ones((2, 1)), [0.5]])


# -- rows too unlikely for a float -------------------------------------------
@pytest.mark.parametrize("family", [Clayton, Gumbel, Frank, Joe, AMH])
@pytest.mark.parametrize("codes", [(0, 0), (0, 1), (2, 0), (2, -1), (1, 1)])
def test_rows_taken_together_are_the_rows_one_by_one(family, codes):
    """With covariates on the dependence each row has its own parameter. The
    rows are the copula's own at that parameter, those past the range of a
    float included, and as well known."""
    rng = np.random.default_rng(81)
    theta = np.exp(rng.uniform(np.log(1.5), np.log(400.0), 40))
    if family is AMH:
        theta = rng.uniform(0.1, 0.99, 40)
    ends = np.sort(1 / (1 + np.exp(-rng.uniform(-15, 15, (2, 40, 2)))), axis=2)
    dims = [
        {
            "c": np.full(40, code),
            "u": end[:, 0],
            "ulo": end[:, 0],
            "uhi": end[:, 1],
            "logf": np.zeros(40),
            "has_trunc": False,
        }
        for code, end in zip(codes, ends)
    ]
    together = np.ones(40, dtype=bool)
    found = family._pair_loglik([RowTheta.of(theta)], *dims, together)
    for i in range(40):
        one = [{**d} for d in dims]
        for d in one:
            for key in ("c", "u", "ulo", "uhi", "logf"):
                d[key] = d[key][[i]]
        alone = np.ones(1, dtype=bool)
        ll = family._pair_loglik([float(theta[i])], *one, alone)
        assert found[i] == pytest.approx(float(ll[0]), rel=1e-9, abs=1e-9)
        assert together[i] == alone[0]


def test_at_independence_the_label_is_the_regressions_own():
    x, Z = simulate(Clayton, 2.0, 80, 52)
    model = CopulaRegression.fit(
        x, Z=[Z, Z], copula=Independence, margins=[sp.ExponentialPH] * 2
    )
    alone = [sp.ExponentialPH.fit(x[:, d], Z) for d in (0, 1)]
    assert {m.maximum for m in alone} == {model.maximum}
    if model.maximum == "verified":
        assert model.maximum_gap == sum(m.maximum_gap for m in alone)
    back = sp.from_json(model.to_json())
    assert back.maximum == model.maximum
    assert back.maximum_gap == model.maximum_gap

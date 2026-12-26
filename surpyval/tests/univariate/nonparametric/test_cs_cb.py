"""``NonParametric.cs_cb``: bounds on the conditional survival (#1822).

The Wald bound is ``cb``'s interval formed on the window's own variance,
the estimator's variance terms over ``(given, given + x]`` (Greenwood's
for the Kaplan-Meier). Checked against Greenwood's formula by hand on the
6-MP remission data, against ``cb`` before the first failure, against a
fit to the units still at risk after ``given`` (left truncated there),
against ``Parametric.cs_cb``'s shapes, and the refusals and the
bootstrap.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import chi2, norm

import surpyval as sp

# The 6-MP arm of Freireich et al. (1963), weeks in remission, as in
# Klein and Moeschberger (2003), Table 1.1: c = 1 is censored.
MP6_X = np.array(
    [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32]
    + [34, 35],
    dtype=float,
)
MP6_C = np.array(
    [0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1]
)

ESTIMATORS = (sp.KaplanMeier, sp.NelsonAalen, sp.FlemingHarrington)
ON = ("sf", "ff", "Hf")
BOUNDS = ("two-sided", "lower", "upper")


def _greenwood_window(x, c, given, end):
    """The Kaplan-Meier estimate of the units at risk after ``given`` at
    ``end`` and Greenwood's sum over the window, from the definition, in
    exact arithmetic."""
    S, var = Fraction(1), Fraction(0)
    for t in sorted(set(x[(c == 0) & (x > given) & (x <= end)])):
        r = int(np.sum(x >= t))
        d = int(np.sum((x == t) & (c == 0)))
        S *= Fraction(r - d, r)
        var += Fraction(d, r * (r - d))
    return float(S), float(var)


@pytest.mark.parametrize(
    "given, x", [(6.0, 10.0), (6.0, 16.0), (10.0, 13.0), (0.0, 7.0)]
)
def test_kaplan_meier_greenwood_by_hand(given, x):
    S, var = _greenwood_window(MP6_X, MP6_C, given, given + x)
    z = norm.ppf(0.975)
    # cb's default scale, log(-log): S ** exp(+-z sd / log S)
    sd = np.sqrt(var)
    lower = S ** np.exp(-z * sd / np.log(S))
    upper = S ** np.exp(z * sd / np.log(S))
    model = sp.KaplanMeier.fit(MP6_X, MP6_C)
    assert model.cs(x, given) == pytest.approx(S, rel=1e-14)
    np.testing.assert_allclose(
        model.cs_cb(x, given), [lower, upper], rtol=1e-12
    )
    # plain: S +- z S sd
    np.testing.assert_allclose(
        model.cs_cb(x, given, bound_type="plain"),
        [S - z * S * sd, S + z * S * sd],
        rtol=1e-12,
    )


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("on", ON)
@pytest.mark.parametrize("bound", BOUNDS)
def test_before_the_first_failure_it_is_cb(estimator, on, bound):
    model = estimator.fit(MP6_X, MP6_C)
    q = np.array([0.0, 3.0, 6.0, 6.5, 12.0, 22.0, 29.0])
    for given in (0.0, 5.5):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = model.cs_cb(q, given, on=on, bound=bound)
            want = model.cb(q + given, on=on, bound=bound)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("bound_type", ("log", "logit", "arcsine", "peto"))
def test_before_the_first_failure_every_scale(bound_type):
    model = sp.KaplanMeier.fit(MP6_X, MP6_C)
    q = np.array([6.0, 13.0, 23.0])
    np.testing.assert_array_equal(
        model.cs_cb(q, 0, bound_type=bound_type),
        model.cb(q, bound_type=bound_type),
    )


def _truncated(estimator, x, c, given, **kw):
    keep = x > given
    w = kw.pop("w", None)
    if w is not None:
        kw["w"] = w[keep]
    return estimator.fit(x[keep], c[keep], tl=np.full(keep.sum(), given), **kw)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("given", (6.0, 9.5, 13.0, 22.0))
@pytest.mark.parametrize("on", ON)
def test_it_is_the_fit_to_the_units_at_risk_after_given(estimator, given, on):
    # The same numbers at risk and of events over the window, so the same
    # estimate and the same variance terms.
    model = estimator.fit(MP6_X, MP6_C)
    after = _truncated(estimator, MP6_X, MP6_C, given)
    q = np.array([0.5, 1.0, 4.0, 7.0, 10.0])
    q = q[given + q <= MP6_X.max()]
    np.testing.assert_allclose(
        model.cs_cb(q, given, on=on),
        after.cb(given + q, on=on),
        rtol=1e-12,
        atol=1e-15,
    )


def test_a_window_to_where_every_unit_at_risk_fails_is_filled_as_cb():
    # No censoring: the Kaplan-Meier reaches 0 at the last time, where
    # Greenwood's variance is undefined; cb fills its bounds there.
    x = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 9.0])
    model = sp.KaplanMeier.fit(x)
    after = _truncated(sp.KaplanMeier, x, np.zeros(6, int), 2.0)
    q = np.array([1.0, 3.0, 7.0])
    got = model.cs_cb(q, 2.0)
    np.testing.assert_allclose(got, after.cb(2.0 + q), rtol=1e-12)
    assert got[-1, 0] == 0.0


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_weighted_robust_variance_of_the_window(estimator):
    rng = np.random.default_rng(3)
    x = np.round(rng.weibull(1.5, 40) * 10, 1)
    c = (rng.random(40) < 0.3).astype(int)
    w = rng.uniform(0.5, 2.0, 40)
    model = estimator.fit(x, c, w=w)
    q = np.array([0.5, 2.0, 5.0])
    np.testing.assert_array_equal(model.cs_cb(q, 0.0), model.cb(q))
    given = 4.0
    after = _truncated(estimator, x, c, given, w=w)
    np.testing.assert_allclose(
        model.cs_cb(q, given), after.cb(given + q), rtol=1e-10
    )


def test_edges():
    model = sp.KaplanMeier.fit([1.0, 2.0, 4.0, 5.0, 7.0])
    # no failure in (2, 3.5]: the estimate, 1
    np.testing.assert_array_equal(model.cs_cb(1.5, 2.0), [1.0, 1.0])
    np.testing.assert_array_equal(model.cs_cb(0.0, 2.0), [1.0, 1.0])
    # the estimate at given is 0: nan, as cs
    assert np.isnan(model.cs(0.0, 7.0))
    assert np.isnan(model.cs_cb(0.0, 7.0)).all()
    # past the data: nan with cb's warning
    with pytest.warns(UserWarning, match="cs_cb: the confidence bounds"):
        assert np.isnan(model.cs_cb(5.0, 4.0)).all()
    with pytest.raises(ValueError, match="at or above 0"):
        model.cs_cb(-1.0, 2.0)
    with pytest.raises(ValueError, match="'on'"):
        model.cs_cb(1.0, 2.0, on="hf")


def test_shapes_as_parametric():
    np_model = sp.KaplanMeier.fit(MP6_X, MP6_C)
    p_model = sp.Weibull.fit(MP6_X, MP6_C)
    for x, given in (
        (3.0, 6.0),
        ([1.0, 3.0, 5.0], 6.0),
        ([1.0, 3.0, 5.0], [[6.0], [10.0]]),
        ([[1.0], [2.0]], [6.0, 7.0, 9.0]),
    ):
        for bound in BOUNDS:
            got = np_model.cs_cb(x, given, bound=bound)
            want = p_model.cs_cb(x, given, bound=bound)
            assert np.shape(got) == np.shape(want)
            assert np.ndim(got) == np.ndim(want)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("on", ON)
def test_one_sided_is_an_end_of_the_two_sided_at_twice_alpha(estimator, on):
    model = estimator.fit(MP6_X, MP6_C)
    q = np.array([2.0, 5.0, 10.0])
    two = model.cs_cb(q, 6.0, alpha_ci=0.2, on=on)
    lower = model.cs_cb(q, 6.0, alpha_ci=0.1, bound="lower", on=on)
    upper = model.cs_cb(q, 6.0, alpha_ci=0.1, bound="upper", on=on)
    np.testing.assert_allclose(lower, two[:, 0], rtol=1e-14)
    np.testing.assert_allclose(upper, two[:, 1], rtol=1e-14)


def test_the_likelihood_ratio_is_the_binomial_one_without_censoring():
    # 7 of the 12 units alive after 4 outlive 9: the binomial's
    # -2 log ratio at an end is the quantile
    x = np.array([1, 2, 3, 4, 5, 6, 6.5, 7, 9, 10, 11, 12, 13, 14, 15, 16.0])
    model = sp.KaplanMeier.fit(x)
    ends = model.cs_cb(5.0, 4.0, method="lr", alpha_ci=0.1)
    out = 7 / 12
    for p in ends:
        ratio = 2 * (7 * np.log(out / p) + 5 * np.log((1 - out) / (1 - p)))
        assert ratio == pytest.approx(chi2.ppf(0.9, 1), rel=1e-9)
    assert ends[0] < out < ends[1]


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("on", ON)
def test_the_likelihood_ratio_of_the_units_left(estimator, on):
    # the window's failures alone bear on it: cb's bound for the units
    # still at risk after given, entering there
    model = estimator.fit(MP6_X, MP6_C)
    given, q = 7.0, np.array([0.5, 3.0, 9.0, 16.0])
    left = MP6_X > given
    later = estimator.fit(
        MP6_X[left], MP6_C[left], tl=np.full(left.sum(), 7.0)
    )
    for bound, alpha in zip(BOUNDS, (0.1, 0.05, 0.05)):
        np.testing.assert_allclose(
            model.cs_cb(
                q, given, alpha_ci=alpha, bound=bound, on=on, method="lr"
            ),
            later.cb(
                given + q, on=on, alpha_ci=alpha, bound=bound, method="lr"
            ),
            rtol=1e-10,
        )
    # and before the first failure, cb's own
    np.testing.assert_allclose(
        model.cs_cb(10.0, 0.0, on=on, method="lr"),
        model.cb(10.0, on=on, method="lr"),
    )


def test_a_likelihood_ratio_where_every_unit_left_fails():
    # the estimate of the window is 0: its bound is open to 0 below only
    model = sp.KaplanMeier.fit(np.arange(1.0, 9.0))
    lower, upper = model.cs_cb(4.0, 4.0, method="lr")
    assert lower == 0 and 0 < upper < 1
    # (4 of 4 failed: upper ** 4 ends the binomial's interval)
    assert (1 - upper) ** 4 == pytest.approx(np.exp(-chi2.ppf(0.95, 1) / 2))
    assert np.all(np.isnan(model.cs_cb(1.0, 8.0, method="lr")))


def test_refusals():
    model = sp.KaplanMeier.fit(MP6_X, MP6_C)
    with pytest.raises(ValueError, match="offers 'wald', 'lr' and 'boot"):
        model.cs_cb(1.0, 6.0, method="no-such")
    with pytest.raises(ValueError, match="no exact bound"):
        model.cs_cb(1.0, 6.0, method="exact")
    turnbull = sp.Turnbull.fit(
        xl=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        xr=[2.0, 4.0, 5.0, 6.0, 7.0, 9.0, 10.0, np.inf],
    )
    with pytest.raises(ValueError, match="fractional masses") as err:
        turnbull.cs_cb(2.0, 3.0)
    assert "Use method='bootstrap'" in str(err.value)
    with pytest.raises(ValueError, match="ratio of the survival at two") as e:
        turnbull.cs_cb(2.0, 3.0, method="lr")
    assert "Use method='bootstrap'" in str(e.value)
    weighted = sp.KaplanMeier.fit(MP6_X, MP6_C, w=np.linspace(1, 2, 21))
    with pytest.raises(ValueError, match="empirical likelihood counts units"):
        weighted.cs_cb(1.0, 6.0, method="lr")
    bounds = turnbull.cs_cb(
        2.0, 3.0, method="bootstrap", n_boot=50, random_state=0
    )
    assert bounds[0] <= turnbull.cs(2.0, 3.0) <= bounds[1]


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_bootstrap_is_seeded_and_holds_the_estimate(estimator):
    model = estimator.fit(MP6_X, MP6_C)
    q = np.array([1.0, 4.0, 10.0])
    a = model.cs_cb(q, 6.0, method="bootstrap", n_boot=100, random_state=7)
    b = model.cs_cb(q, 6.0, method="bootstrap", n_boot=100, random_state=7)
    np.testing.assert_array_equal(a, b)
    est = model.cs(q, 6.0)
    assert np.all(a[:, 0] <= est) and np.all(est <= a[:, 1])
    # 'ff' and 'Hf' are the survival's bounds mapped
    ff = model.cs_cb(
        q, 6.0, method="bootstrap", n_boot=100, random_state=7, on="ff"
    )
    np.testing.assert_allclose(ff, 1.0 - a[:, ::-1])
    # before the first failure the refits are cb's
    np.testing.assert_array_equal(
        model.cs_cb(q, 0.0, method="bootstrap", n_boot=50, random_state=2),
        model.cb(q, method="bootstrap", n_boot=50, random_state=2),
    )

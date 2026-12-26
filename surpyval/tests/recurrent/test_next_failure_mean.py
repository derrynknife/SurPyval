"""The mean time to a unit's next failure, and its chance of none, for the
Poisson processes (``NextFailureAnswersMixin``) and Jelinski-Moranda.

The references are mpmath's quadrature of exp(-(Lambda(a + x) -
Lambda(a))) with each model's cumulative intensity written out here, not
the package's formulas."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from surpyval.recurrent import (
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GoelOkumoto,
    InflectionS,
    JelinskiMoranda,
    MusaOkumoto,
    RayleighDefects,
    SplineNHPP,
    YamadaDelayedS,
)
from surpyval.recurrent.parametric.next_failure_answers import (
    scaled_upper_gamma,
)

mp = pytest.importorskip("mpmath")

#: Each model's cumulative intensity, written out (mpmath numbers)
CIF = {
    "HPP": lambda t, lam: lam * t,
    "CrowAMSAA": lambda t, alpha, beta: (t / alpha) ** beta,
    "Duane": lambda t, a, b: b * t**a,
    "CoxLewis": lambda t, alpha, beta: mp.exp(alpha)
    * (mp.exp(beta * t) - 1)
    / beta,
    "MusaOkumoto": lambda t, lam0, theta: mp.log(1 + lam0 * theta * t) / theta,
}
FITTERS = {
    "HPP": HPP,
    "CrowAMSAA": CrowAMSAA,
    "Duane": Duane,
    "CoxLewis": CoxLewis,
    "MusaOkumoto": MusaOkumoto,
}


def exact_mean(name, params, age):
    """The integral of the next failure's survival function, in 40 digits:
    the time ahead is mapped to (0, 1) as x = s u / (1 - u), with s within
    a factor 2 of the time to the first expected failure, so the
    quadrature sees the whole tail."""
    cif = CIF[name]
    with mp.workdps(40):
        a = mp.mpf(age)
        p = [mp.mpf(v) for v in params]
        base = cif(a, *p)
        # the scale: about the time to the first expected failure
        s = mp.mpf(2) ** -60
        while cif(a + s, *p) - base < 1:
            s *= 2

        def integrand(u):
            if u >= 1:
                return mp.mpf(0)
            x = s * u / (1 - u)
            ahead = cif(a + x, *p) - base
            # e^-250 is far below 40 digits; mpmath would otherwise work
            # out exp(-e^(huge)) to every digit, which takes forever
            if ahead > 250:
                return mp.mpf(0)
            return mp.exp(-ahead) * s / (1 - u) ** 2

        return float(mp.quad(integrand, [0, mp.mpf("0.5"), mp.mpf("0.9"), 1]))


CASES = [
    ("HPP", [0.1], [0.0, 50.0]),
    ("CrowAMSAA", [10.0, 0.5], [0.0, 3.0, 1000.0]),
    ("CrowAMSAA", [10.0, 1.0], [0.0, 7.0, 1e5]),
    ("CrowAMSAA", [10.0, 2.0], [0.0, 10.0, 100.0]),
    ("CrowAMSAA", [10.0, 5.0], [0.0, 10.0, 40.0]),
    ("Duane", [0.7, 0.3], [0.0, 5.0, 500.0]),
    ("Duane", [1.8, 0.02], [0.0, 5.0, 50.0]),
    ("CoxLewis", [-2.0, 0.05], [0.0, 10.0, 100.0]),
    ("CoxLewis", [-2.0, 1e-4], [0.0, 10.0]),
    ("MusaOkumoto", [2.0, 0.5], [0.0, 10.0, 1000.0]),
]


@pytest.mark.parametrize("name, params, ages", CASES)
def test_the_mean_is_the_integral_of_the_survival_function(name, params, ages):
    model = FITTERS[name].from_params(params)
    got = model.next_failure_mean(age=ages)
    for value, age in zip(got, ages):
        assert value == pytest.approx(exact_mean(name, params, age), rel=1e-10)


@pytest.mark.parametrize("name, params, ages", CASES)
def test_the_mean_is_that_of_next_failure_sf(name, params, ages):
    """The issue's check: numerical integration of the package's own
    ``next_failure_sf`` to 1e-8."""
    model = FITTERS[name].from_params(params)
    got = model.next_failure_mean(age=ages)
    for value, age in zip(got, ages):
        scale = value
        integral, _ = quad(
            lambda u: float(
                model.next_failure_sf(scale * u / (1 - u), age=[age])[0]
            )
            * scale
            / (1 - u) ** 2,
            0.0,
            1.0,
            limit=400,
            epsabs=0.0,
            epsrel=1e-12,
        )
        assert value == pytest.approx(integral, rel=1e-8)


def test_an_old_unit_of_a_power_law_and_a_shape_of_1():
    """u = (a / alpha)^beta of 1e12 keeps every digit: the mean is then
    1/lambda(a) times 1 - (1 - 1/beta)/u + ... At beta = 1 it is alpha at
    every age."""
    model = CrowAMSAA.from_params([1.0, 2.0])
    age = 1e6
    u = age**2
    s = 0.5
    series = 1 + (s - 1) / u + (s - 1) * (s - 2) / u**2
    expected = 1.0 / (2.0 * age) * series
    assert model.next_failure_mean(age=[age])[0] == pytest.approx(
        expected, rel=1e-14
    )
    flat = CrowAMSAA.from_params([7.0, 1.0])
    assert flat.next_failure_mean(age=[0.0, 1.0, 1e10]) == pytest.approx(
        [7.0, 7.0, 7.0], rel=1e-13
    )


def test_cox_lewis_joins_the_constant_rate_as_its_slope_falls_to_0():
    alpha, age = -2.0, 10.0
    values = [
        CoxLewis.from_params([alpha, b]).next_failure_mean(age=[age])[0]
        for b in (1e-3, 1e-6, 1e-9, 1e-12, 0.0)
    ]
    rate = [np.exp(alpha + b * age) for b in (1e-3, 1e-6, 1e-9, 1e-12, 0.0)]
    # (the mean is below 1 / lambda(a) by about b / lambda(a)^2 there)
    for value, r, b in zip(values, rate, (1e-3, 1e-6, 1e-9, 1e-12, 0.0)):
        assert value == pytest.approx(1 / r, rel=3 * b / r + 1e-14)
    # a falling intensity: a finite count over all time, an infinite mean
    falling = CoxLewis.from_params([alpha, -1e-6])
    assert np.isinf(falling.next_failure_mean(age=[age])[0])


@pytest.mark.parametrize(
    "model",
    [
        GoelOkumoto.from_params([30.0, 0.01]),
        YamadaDelayedS.from_params([30.0, 0.02]),
        InflectionS.from_params([30.0, 0.02, 2.0]),
        RayleighDefects.from_params([30.0, 50.0]),
        MusaOkumoto.from_params([2.0, 1.0]),
        MusaOkumoto.from_params([2.0, 3.0]),
    ],
)
def test_a_finite_count_or_a_heavy_tail_has_no_mean(model):
    assert np.all(np.isinf(model.next_failure_mean(age=[0.0, 100.0])))


def test_the_chance_of_no_further_failure():
    """The issue's numbers: Goel-Okumoto a = 30, b = 0.01, at 200, 400
    and 600; exactly exp(-30 e^(-0.01 a))."""
    model = GoelOkumoto.from_params([30.0, 0.01])
    ages = np.array([200.0, 400.0, 600.0])
    got = model.next_failure_none(age=ages)
    assert got.round(4) == pytest.approx([0.0172, 0.5773, 0.9283])
    assert got == pytest.approx(np.exp(-30 * np.exp(-0.01 * ages)), rel=1e-13)
    # where failures go on without limit, there is no chance of none
    assert CrowAMSAA.from_params([10.0, 0.5]).next_failure_none(
        age=[1e9]
    ) == pytest.approx([0.0])


def test_the_quadrature_of_a_model_without_a_closed_form():
    """The generic path against the closed forms (it is used by the clocks
    and change points), and its refusal of a logarithmic count."""
    for name, params, ages in CASES[1:9]:
        model = FITTERS[name].from_params(params)
        closed = model.next_failure_mean(age=ages)
        generic = [
            model._integrated_mean(a, np.asarray(params, float)) for a in ages
        ]
        assert generic == pytest.approx(closed, rel=1e-9)
    slow = MusaOkumoto.from_params([2.0, 2.0])
    with pytest.raises(ValueError, match="more slowly than the time"):
        slow._integrated_mean(10.0, np.array([2.0, 2.0]))


def test_the_fitted_items_by_default():
    rng = np.random.default_rng(20261225)
    times = np.cumsum(rng.exponential(5.0, 30))
    seen = times[times < 120]
    x = np.append(seen, 120.0)
    c = np.append(np.zeros(len(seen)), 1)
    model = CrowAMSAA.fit(x, c=c)
    assert model.next_failure_mean() == pytest.approx(
        model.next_failure_mean(age=[120.0])
    )


def test_jelinski_moranda():
    model = JelinskiMoranda.from_params([20, 0.01], n=15)
    assert model.next_failure_mean() == pytest.approx(1 / (0.01 * 5))
    done = JelinskiMoranda.from_params([20, 0.01], n=20)
    assert np.isinf(done.next_failure_mean())


def test_scaled_upper_gamma_against_mpmath():
    with mp.workdps(30):
        for s in (0.0, 0.2, 0.5, 1.0, 3.0):
            for u in (0.0, 1e-3, 1.0, 29.9, 30.0, 31.0, 300.0, 1e8):
                if s == 0 and u == 0:
                    continue
                exact = mp.exp(u) * mp.gammainc(s, u)
                assert float(scaled_upper_gamma(s, u)) == pytest.approx(
                    float(exact), rel=1e-13
                )


@pytest.mark.parametrize(
    "alpha, beta",
    [(10.0, 0.16), (10.0, 0.5), (50.0, 1.0), (50.0, 2.5), (100.0, 9.0)],
)
def test_a_straight_spline_has_the_power_laws_mean(alpha, beta):
    # A spline with no bend is the power law, whose mean is written out in
    # ``exact_mean``: the spline's integral is by its own rule, cut at its
    # knots, so the knots are put inside the stretch it integrates over
    knots = np.log([0.1 * alpha, alpha, 3.0 * alpha])
    params = [-beta * np.log(alpha), beta, 0.0]
    model = SplineNHPP(knots=knots).from_params(params)
    # (not far past ``alpha``: there the count ahead is the small
    # difference of two large ones, to fewer digits than asked here)
    ages = [0.0, 1e-9, alpha, 3.0 * alpha]
    expected = [exact_mean("CrowAMSAA", [alpha, beta], a) for a in ages]
    assert np.allclose(
        model.next_failure_mean(age=ages), expected, rtol=1e-9, atol=0.0
    )


def test_a_bent_splines_mean_from_an_age_just_above_0():
    # Adaptive quadrature over the whole stretch, as was used, was 6.6% off
    # here: the mass is in the first 1e-5 of the range. The reference is cut
    # into pieces that each hold a smooth part of the integrand
    knots = [2.2737, 3.7184, 4.9443, 5.064, 5.261]
    params = [1.5523, 0.2843, 0.0272, -0.0129, -0.0222]
    model = SplineNHPP(knots=knots).from_params(params)
    cif, age = model.dist.cif, 1e-9
    base = cif(age, *params)

    def chance_of_none(x):
        return np.exp(-(cif(age + x, *params) - base))

    levels = model.dist.inv_cif(
        base + np.array([1e-3, 0.3, 1, 2, 4, 8, 16, 30, 45, 60]), *params
    )
    cuts = np.unique(np.r_[0.0, levels - age, np.exp(knots) - age])
    cuts = cuts[(cuts >= 0) & (cuts <= levels[-1] - age)]
    expected = sum(
        quad(chance_of_none, a, b, epsabs=0.0, epsrel=1e-12, limit=400)[0]
        for a, b in zip(cuts, cuts[1:])
    )
    assert model.next_failure_mean(age=[age])[0] == pytest.approx(
        expected, rel=1e-9
    )


def test_a_splines_upper_lr_bound_reaches_a_point_of_its_region():
    # One system, 8 rows. The region holds slopes past the last knot near
    # 0.021, where the mean is 1e24 times the estimate: the upper bound was
    # nan (the search failed from every start). ``inside`` is a point of the
    # region, found by a search of its own, so the bound is no less than the
    # mean there
    x = [3.6392, 8.7233, 16.726, 20.6446, 23.9666, 27.0804, 46.7278, 51.3371]
    model = SplineNHPP(knots=2).fit(x=x, i=[0] * 8, c=[0] * 7 + [1])
    inside = [-2.4994413, 1.2401015, -1.666411, 2.3977301]
    deviance = 2.0 * (
        model._neg_ll(np.array(inside)) - model._neg_ll(model._mle)
    )
    assert deviance < 3.8414
    there = model.dist.from_params(inside).next_failure_mean(age=[x[-1]])[0]
    assert there > 1e25
    lower, upper = model.next_failure_mean_cb(age=[x[-1]], method="lr")[0]
    assert there <= upper < 10.0 * there
    assert lower == pytest.approx(3.93156, rel=1e-4)


def test_a_splines_lr_bound_past_every_double_is_inf():
    # The region holds splines that flatten so far past the last knot that
    # the mean is beyond the largest double; and its lower end is a time, not
    # the 0 that a search on exp(-estimate / mean) underflows to
    x = [0.38, 0.85, 2.02, 116.56]
    model = SplineNHPP(knots=1).fit(x=x, i=[0] * 4, c=[0] * 3 + [1])
    lower, upper = model.next_failure_mean_cb(age=[x[-1]], method="lr")[0]
    assert upper == np.inf
    assert lower == pytest.approx(136.22, rel=1e-3)


def test_a_splines_mean_on_a_long_record_that_levels_off():
    # 1,100 failures that all but stop, so the count at the last knot is
    # large and its slope small: count ** (1 / slope) passes the largest
    # double, and the mean was inf. 4.18435 by a 60-digit quadrature
    n, late = 1100, 40
    early = -np.log1p(-(np.arange(n) + 0.5) / n)
    x = np.sort(np.r_[early, np.geomspace(6.0, 29.0, late)])
    x = np.r_[x[x < 30.0], 30.0]
    c = np.r_[np.zeros(len(x) - 1), 1]
    model = SplineNHPP(knots=1).fit(x, c=c)
    assert model.next_failure_mean(age=[30.0])[0] == pytest.approx(
        4.18434979, rel=1e-6
    )
    lower, upper = model.next_failure_mean_cb(age=[30.0], method="lr")[0]
    assert lower == pytest.approx(2.20810940, rel=1e-4)
    assert upper == pytest.approx(11.35704703, rel=1e-4)


@pytest.mark.parametrize("count", [1e2, 1e3, 1.1e3, 1e4, 1e6])
def test_a_splines_tail_against_mpmath(count):
    # Past the last knot Lambda(t) = count t^slope (from t = 1), and the
    # tail's integral of exp(-(Lambda(t) - count)) is
    # e^count count^(-1 / slope) Gamma(1 / slope, count) / slope
    dist = SplineNHPP(knots=np.log([0.1, 1.0]))
    for slope in [1e-3, 0.0054, 0.01, 0.05, 0.3, 1.0, 5.0]:
        with mp.workdps(60):
            s, u = 1 / mp.mpf(slope), mp.mpf(count)
            exact = u + mp.log(mp.gammainc(s, u)) - s * mp.log(u) + mp.log(s)
        got = dist._log_tail(1.0, count, [float(np.log(count)), slope])
        assert got == pytest.approx(float(exact), abs=1e-9), slope


def test_a_splines_lr_bound_reaches_an_end_along_the_falling_edge():
    # The greatest mean of the region is at splines whose slope touches 0
    # between two knots; the search stopped short of it (2,384 to 2,507 by
    # machine). ``inside`` rises and is in the region, found by a search of
    # its own, so the bound is no less than the mean there
    x = [6488.5, 1565.2, 5059.5, 5179.2, 5826.7, 5995.2, 7840.8, 8348.3]
    x += [8821.4, 9096.1, 9378.9, 3863.8, 5939.4, 5755.3, 6496.1, 6006.8]
    x += [9276.9, 9646.1]
    i = [1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 5, 5, 5]
    c = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1]
    model = SplineNHPP(knots=4).fit(x, i, c)
    inside = [-13.14775077, 1.36380873, -53.17900736]
    inside += [99.88713166, -26.60733884, -84.50567644]
    inside = model._mle + 0.9999 * (np.array(inside) - model._mle)
    deviance = 2.0 * (model._neg_ll(inside) - model._neg_ll(model._mle))
    assert deviance < 3.8414
    there = model.dist.from_params(inside).next_failure_mean(age=[5859.0])[0]
    assert there > 2890.0
    lower, upper = model.next_failure_mean_cb(age=[5859.0], method="lr")[0]
    assert there <= upper < 1.01 * there
    assert lower == pytest.approx(756.94, rel=1e-4)


# Data on which an end was inf by rounding (past 1e16 times the estimate) or
# short: (knots, alpha_ci, x, i, c, {age: natural logs of [lower, upper]})
_FAR_ENDS = {
    "seven": (
        1, 0.01,
        [0.24327, 0.3035, 0.57564, 0.86981, 0.32651, 0.70459, 0.78995],
        [1, 1, 1, 1, 2, 2, 2], [0, 0, 0, 1, 0, 0, 1],
        {0.8817: (-2.7489, 139.6206)},
    ),
    "fifteen": (
        2, 0.01,
        [5865.2, 9766.8, 819, 7759, 4.5756, 7043.7, 8528.8, 526.07, 758.74,
         7501.2, 8183.5, 421.74, 913.2, 5710.3, 6373.5],
        [1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 6, 6],
        [0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1],
        {0.0: (7.3508, 53.8233)},
    ),
    "nineteen": (
        4, 0.05,
        [0.11152, 0.21099, 0.26241, 0.30282, 0.35469, 0.46015, 0.47511,
         0.53543, 0.656, 0.022474, 0.21073, 0.31184, 0.3642, 0.46907,
         0.49127, 0.53353, 0.54328, 0.61516, 0.84645],
        [1] * 9 + [2] * 10, [0] * 8 + [1] + [0] * 9 + [1],
        {0.0: (-3.2462, 85.5359), 0.07036: (-2.9501, 85.8902)},
    ),
    "two units": (
        1, 0.01, [1.7901, 40.977, 7793.9, 1273.1, 2307.8, 2380.6, 8864],
        [1, 1, 1, 2, 2, 2, 2], [0, 0, 1, 0, 0, 0, 1],
        {
            0.0: (4.5172, 69.7691),
            2404.0: (7.5649, 71.8233),
            2839.0: (7.6157, 71.8337),
        },
    ),
    "five": (
        1, 0.01, [0.4465, 0.49811, 0.57956, 0.72577, 0.95464], [1] * 5,
        [0, 0, 0, 0, 1], {2.903: (-5.9695, 287.5768)},
    ),
    # The estimate itself far out: the lower end was too high
    "short below, four": (
        1, 0.05, [0.0109, 0.0999, 0.118, 0.913, 91.3, 91.3, 91.3],
        [2, 1, 2, 1, 1, 2, 3], [0, 0, 0, 0, 1, 1, 1],
        {91.3: (8.51241, np.inf)},
    ),
    "short below, six": (
        2, 0.01,
        [0.000877, 0.0906, 0.242, 0.424, 0.721, 0.764, 76.4, 76.4, 76.4],
        [3, 3, 2, 3, 2, 3, 1, 2, 3], [0, 0, 0, 0, 0, 0, 1, 1, 1],
        {76.4: (5.61064, np.inf)},
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_FAR_ENDS))
def test_a_splines_lr_bound_far_past_the_estimate(name):
    knots, alpha_ci, x, i, c, expected = _FAR_ENDS[name]
    model = SplineNHPP(knots=knots).fit(x, i, c)
    cb = model.next_failure_mean_cb(
        age=list(expected), alpha_ci=alpha_ci, method="lr"
    )
    assert_allclose(np.log(cb), list(expected.values()), rtol=0, atol=2e-3)


def test_a_splines_lr_bound_that_is_inf():
    x = [31.9, 164, 243, 478, 956, 956, 956]
    model = SplineNHPP(knots=1).fit(
        x, [1, 3, 3, 2, 1, 2, 3], [0, 0, 0, 0, 1, 1, 1]
    )
    # (an infinite end is not one to confirm: no warning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower, upper = model.next_failure_mean_cb(
            age=[956.0], alpha_ci=0.01, method="lr"
        )[0]
    assert upper == np.inf
    assert np.isfinite(lower)

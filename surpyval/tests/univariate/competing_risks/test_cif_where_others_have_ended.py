"""The cumulative incidence of a cause whose mass lies far below F_k(t) on
the probability scale (#1766): where the other causes have ended, or
nearly, before the cause's own mass, or change sharply there. The
integral over [0, F_k(t)] in p could miss that part, returning 0 or less
than at an earlier time; the lowest subinterval of the adaptive rule over
it, which holds everything below the rule's lowest node, is now taken on
log p.

The references are mpmath's quadrature, at 40 digits, of the incidence on
the time scale, int_0^t f_k(s) S_o(s) ds: a different formula and a
different integrator (tanh-sinh, maxdegree 10, breakpoints every 0.05 up
to the support's busy end, then at decades), recorded here. The LogNormal
and Gamma causes were also checked with Gauss-Legendre at breakpoints
every 0.025: the two agree to within 2e-12."""

import math
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import (
    ParametricCompetingRisks,
    _assembly,
)
from surpyval.univariate.competing_risks.parametric import (
    parametric_competing_risks as pcr,
)

# The integrator's own target is 1e-11 relative (epsrel); seen: within
# 2e-12, mostly within 1e-14.
RTOL = 1e-11

W = sp.Weibull.from_params

# (cause k, the other cause, times, mpmath's incidence of k at each)
CASES = {
    # The example of #1766: cif(100) was 0, cif(5) about 1e-6.
    "issue": (
        W([100.0, 3.0]),
        W([1.0, 3.0]),
        [1.0, 5.0, 10.0, 100.0, 1e4],
        [6.321202945875203e-7] + [9.9999900000099996e-7] * 4,
    ),
    "further apart": (
        W([1e4, 3.0]),
        W([1.0, 3.0]),
        [1.0, 5.0, 100.0, 1e4, 1e6],
        [6.3212055882829338e-13] + [9.9999999999899991e-13] * 4,
    ),
    # A steep cause: its mass decades of p below where the other ends.
    "shape 10": (
        W([100.0, 10.0]),
        W([1.0, 3.0]),
        [5.0, 8.0, 10.0, 100.0, 1e4],
        [9.2605282681255479e-20] * 5,
    ),
    "lognormal cause": (
        sp.LogNormal.from_params([5.0, 0.3]),
        W([1.0, 3.0]),
        [2.0, 5.0, 10.0, 1e3],
        [2.9634091458968551e-50] + [2.6351944519342764e-48] * 3,
    ),
    "gamma cause": (
        sp.Gamma.from_params([50.0, 1.0]),
        W([1.0, 3.0]),
        [5.0, 10.0, 100.0],
        [3.6517825852056434e-52] * 3,
    ),
    # The other cause's support ends (at 6).
    "bounded": (
        W([10.0, 1.5]),
        sp.Uniform.from_params([0.5, 6.0]),
        [0.5, 0.75, 1.0, 2.31, 3.0, 4.0, 6.0, 50.0],
        [
            0.011118072161658003,
            0.020114044979560033,
            0.030170329941594357,
            0.088117974332877268,
            0.11632688384545405,
            0.14899069180385563,
            0.17598119455637165,
            0.17598119455637165,
        ],
    ),
    # Kinks inside the range, where the other cause's support starts (an
    # adaptive rule's error estimate can miss one inside an interval).
    # Times at, just after and well past the start;
    # "early start" asks a tiny incidence and a large one in one call.
    "late start": (
        W([10.0, 1.5]),
        sp.Uniform.from_params([2.0, 30.0]),
        [2.0, 2.5, 5.0, 20.0, 40.0],
        [
            0.085559356392782977,
            0.11721428500935333,
            0.28610461769018384,
            0.7345293243895588,
            0.74725531836712138,
        ],
    ),
    "early start": (
        W([10.0, 1.5]),
        sp.Uniform.from_params([0.001, 6.0]),
        [0.0015, 0.002, 0.005, 6.0],
        [
            1.837079565590525e-6,
            2.8282621507042952e-6,
            1.1176483337427535e-5,
            0.16171442678213247,
        ],
    ),
    # A steep drop of the other cause just before t, where the integrand
    # is still above 1/2 at F_k(t) (the second independent review).
    "steep normal": (
        sp.Exponential.from_params([0.1]),
        sp.Normal.from_params([5.0, 0.01]),
        [4.97, 4.98, 4.99, 5.0, 5.003, 5.05, 6.0],
        [
            3.916467836422089e-01,
            3.922499031624919e-01,
            3.928118994351634e-01,
            3.932272178494877e-01,
            3.933073782143462e-01,
            3.934690369897023e-01,
            3.934690370219609e-01,
        ],
    ),
    # The other cause's survival falls double-exponentially.
    "gumbel": (
        W([50.0, 2.0]),
        sp.Gumbel.from_params([2.0, 1.0]),
        [1.0, 3.0, 10.0, 100.0],
        [
            0.00030563428468273402,
            0.0013111882808833087,
            0.0013594871429263346,
            0.0013594871429263346,
        ],
    ),
    # Tails that never reach 0 but are tiny where the cause's mass is.
    "lognormal tail": (
        W([1e3, 3.0]),
        sp.LogNormal.from_params([0.0, 0.25]),
        [10.0, 100.0, 1e3],
        [1.3247847571887572e-9] * 3,
    ),
    "loglogistic tail": (
        W([1e3, 3.0]),
        sp.LogLogistic.from_params([1.0, 8.0]),
        [10.0, 100.0, 1e3],
        [
            1.2751572676269959e-9,
            1.2751632675521229e-9,
            1.2751632676119751e-9,
        ],
    ),
    # A cure fraction on the other cause: its survival ends at 1 - lfp_p,
    # a step far below F_k(t). The reference uses lfp_p as the double
    # 1 - 1e-12 holds (1 - lfp_p = 9.999778782798785e-13), not 1 - 10**-12.
    "cure near 1": (
        W([100.0, 3.0]),
        sp.Weibull.from_params([1.0, 3.0], lfp_p=1 - 1e-12),
        [10.0, 100.0],
        [9.9999900099947808e-7, 9.9999963210657526e-7],
    ),
    "cure one half": (
        W([100.0, 3.0]),
        sp.Weibull.from_params([1.0, 3.0], lfp_p=0.5),
        [10.0, 100.0],
        [0.00050025008281250465, 0.31606077941377883],
    ),
}


def _model(name):
    k, other = CASES[name][:2]
    return ParametricCompetingRisks.from_fitted({"k": k, "o": other})


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_incidence_matches_mpmath(name):
    times, want = CASES[name][2:]
    model = _model(name)
    # one time at a time (each step of a likelihood-ratio search), and
    # all at once
    one = np.array([model.cif(t, "k") for t in times])
    np.testing.assert_allclose(one, want, rtol=RTOL, atol=0)
    np.testing.assert_allclose(
        model.cif(np.array(times), "k"), want, rtol=RTOL, atol=0
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_incidence_does_not_fall_in_t(name):
    # Non-decreasing, to the integrator's relative accuracy: on a plateau
    # two times' values can differ in their last digits.
    model = _model(name)
    t = np.geomspace(0.05, 1e6, 120)
    for values in (
        np.array([model.cif(v, "k") for v in t]),
        model.cif(t, "k"),
    ):
        assert np.all(values > 0)
        assert np.all(np.diff(values) >= -RTOL * values[1:])


def test_a_zero_inflated_cause_matches_its_closed_form():
    # A mass f0 = 0.2 of cause k at 0 makes its quantile flat below
    # p = 0.2, a kink in the integrand there. With Weibull shapes 2 the
    # incidence is f0 + (1 - f0) l_k / (l_k + l_o) (1 - e^-(l_k + l_o) t^2),
    # l = alpha^-2.
    k = sp.Weibull.from_params([10.0, 2.0], f0=0.2)
    model = ParametricCompetingRisks.from_fitted({"k": k, "o": W([5.0, 2.0])})
    lk, lo = 1 / 100, 1 / 25
    t = np.geomspace(1e-3, 100, 200)
    exact = 0.2 - 0.8 * lk / (lk + lo) * np.expm1(-(lk + lo) * t**2)
    np.testing.assert_allclose(model.cif(t, "k"), exact, rtol=RTOL)
    one = np.array([model.cif(v, "k") for v in t])
    np.testing.assert_allclose(one, exact, rtol=RTOL)
    assert np.all(np.diff(one) >= -RTOL * one[1:])
    assert model.cif(np.inf, "k") == pytest.approx(0.36, rel=RTOL)


def test_three_causes_with_a_steep_gumbel():
    # (the second independent review's random sweep) mpmath at 30 digits
    # on the time scale, with breakpoints every s/10 around the drop.
    model = ParametricCompetingRisks.from_fitted(
        {
            "c0": sp.Gumbel.from_params(
                [-0.009512572255518357, 0.007711420694040698]
            ),
            "c1": sp.Gumbel.from_params(
                [-12.711737076472831, 17.26673473945323]
            ),
            "c2": sp.Weibull.from_params(
                [0.010321331763566328, 0.4324165022671202],
                gamma=0.0014121570885015488,
                lfp_p=0.7160068629064897,
            ),
        }
    )
    t = np.array([-0.07197, -0.03, -0.01, 0.0])
    want = [
        0.87498192182375783,
        0.87560499447755216,
        0.87582546899602201,
        0.87585273256956988,
    ]
    np.testing.assert_allclose(model.cif(t, "c1"), want, rtol=RTOL, atol=0)
    one = [model.cif(v, "c1") for v in t]
    np.testing.assert_allclose(one, want, rtol=RTOL, atol=0)


def test_a_zero_inflated_cause_where_the_other_has_nearly_ended():
    # The other cause's survival at 0 is about 3e-68, so the integrand is
    # far below 1 everywhere, and the cause's continuous part sits in a
    # sliver just above f0. The reference: the atom f0 S_o(0) in closed
    # form plus mpmath of the continuous part (30 digits), as the review
    # computed it.
    model = ParametricCompetingRisks.from_fitted(
        {
            "k": sp.LogLogistic.from_params(
                [0.04765741345218727, 3.22585715649118],
                f0=0.19294529676080305,
            ),
            "o": sp.Gumbel.from_params(
                [-0.03832923427513075, 0.007595262828055526]
            ),
        }
    )
    want = 5.8182306281497406e-69
    for t in (1e-2, 1.0):
        assert model.cif(t, "k") == pytest.approx(want, rel=RTOL)
    np.testing.assert_allclose(
        model.cif(np.array([1e-2, 1.0]), "k"), want, rtol=RTOL, atol=0
    )


def test_a_cliff_to_a_cure_plateau_and_a_discrete_cause():
    # (the third independent review) The other cause's survival falls
    # from 1 to its cure fraction 0.1 within a hair of t = 0.4: with a
    # Uniform(0, 1) cause, CIF(t) = 0.1 t + 0.9 (a / b) P(1 / b, (t / a)^b)
    # with P the lower incomplete gamma, a = 0.4, b = 1e4 (mpmath, 40
    # digits). A discrete cause jumps at each count: Poisson(5) against
    # Weibull(4, 20) is sum_{x <= t} pmf(x) S_o(x).
    cliff = ParametricCompetingRisks.from_fitted(
        {
            "k": sp.Uniform.from_params([0.0, 1.0]),
            "o": sp.Weibull.from_params([0.4, 1e4], lfp_p=0.9),
        }
    )
    t = np.array([0.399, 0.4, 0.401, 0.5, 1.0])
    want = [
        3.989999999999995e-01,
        3.999713256224519e-01,
        4.000792237963385e-01,
        4.099792237963385e-01,
        4.599792237963385e-01,
    ]
    np.testing.assert_allclose(cliff.cif(t, "k"), want, rtol=RTOL, atol=0)
    one = [cliff.cif(v, "k") for v in t]
    np.testing.assert_allclose(one, want, rtol=RTOL, atol=0)
    np.testing.assert_allclose(
        cliff.cif(t, "k") + cliff.cif(t, "o"), cliff.ff(t), rtol=RTOL
    )
    counts = ParametricCompetingRisks.from_fitted(
        {
            "k": sp.Poisson.from_params([5.0]),
            "o": sp.Weibull.from_params([4.0, 20.0]),
        }
    )
    t = np.array([2.0, 5.0, np.inf])
    want = [
        1.246519391605013e-01,
        3.291322226299669e-01,
        3.291322226299669e-01,
    ]
    np.testing.assert_allclose(counts.cif(t, "k"), want, rtol=RTOL, atol=0)


@pytest.mark.parametrize("name", ["issue", "bounded", "cure one half"])
def test_the_causes_still_sum_to_the_all_cause_ff(name):
    model = _model(name)
    t = np.array([0.5, 1.0, 3.0, 10.0, 100.0])
    total = model.cif(t, "k") + model.cif(t, "o")
    np.testing.assert_allclose(total, model.ff(t), rtol=RTOL)


def test_other_causes_that_end_before_the_cause_starts():
    # g is 0 everywhere on [0, F_k]: the incidence is exactly 0, and the
    # per-point scale of the log-p part is 0 at every probe (where 0 / 0
    # would give NaN).
    for k in (
        sp.Uniform.from_params([10.0, 20.0]),
        sp.Weibull.from_params([10.0, 3.0], gamma=5.0),
    ):
        model = ParametricCompetingRisks.from_fitted(
            {"k": k, "o": sp.Uniform.from_params([0.0, 1.0])}
        )
        assert model.cif(15.0, "k") == 0.0
        np.testing.assert_array_equal(
            model.cif(np.array([5.0, 15.0, 30.0]), "k"), 0.0
        )


def test_no_warning():
    model = _model("shape 10")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cif(100.0, "k")
        model.cif(np.array([1.0, 100.0]), "k")


def test_the_fourth_review_cases():
    # A cliff to a cure plateau just below F_k(t) (the closed form as in
    # the test above, a = 0.4, b = 1e5, cure 0.001; mpmath, 40 digits),
    # and another cause with an f0 and an offset gamma: its survival
    # jumps to 1 - f0 at 0 and falls from gamma = 2, so with a standard
    # normal cause CIF(t) = Phi(0) + 0.7 (Phi(t) - 1/2) for 0 <= t <= 2.
    cliff = ParametricCompetingRisks.from_fitted(
        {
            "k": sp.Uniform.from_params([0.0, 1.0]),
            "o": sp.Weibull.from_params([0.4, 1e5], lfp_p=0.999),
        }
    )
    t = 0.40456375838926173
    want = 0.40000225724411463
    assert cliff.cif(t, "k") == pytest.approx(want, rel=RTOL)
    assert cliff.cif(np.array([t, 0.5]), "k")[0] == pytest.approx(
        want, rel=RTOL
    )
    jump = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Normal.from_params([0.0, 1.0]),
            "o": sp.Weibull.from_params([3.0, 2.0], f0=0.3, gamma=2.0),
        }
    )
    assert jump.cif(0.0135, "a") == pytest.approx(
        0.50376989003903579, rel=RTOL
    )


def test_a_discrete_cause_in_a_vector_call():
    # The integrand is constant between the counts, at some points over a
    # whole piece; scipy's error estimate overflowed on that next to a
    # point with values near 1e-300 there. The reference is the exact sum
    # of pmf(x) S_o(x) over x <= t (mpmath, 40 digits), which is now what
    # is taken (#1781; the integral was 4.3e-10 off at t = 5).
    model = ParametricCompetingRisks.from_fitted(
        {
            "k": sp.Geometric.from_params([0.01]),
            "o": sp.Weibull.from_params([3.0, 3.0]),
        }
    )
    want = [
        0.016997718527151334812,
        0.021603750141129991491,
        0.021606969031098552868,
    ]
    got = model.cif(np.array([2.0, 5.0, 100.0]), "k")
    np.testing.assert_allclose(got, want, rtol=RTOL)
    assert np.all(np.diff(got) >= 0)


# Vector calls (#1766, the parent's ruling of 12 Dec 2026): each time is
# integrated on its own, so a vector call is its single calls, bit for
# bit. These vectors broke earlier versions that integrated the times
# together: a time whose incidence is far below the others' was held to
# the largest value's accuracy.
VECTOR_CASES = {
    # Weibull(1e4, 3) with Weibull(1, 3, gamma=0.5)
    "two weibulls": (
        {
            "k": W([1e4, 3.0]),
            "o": sp.Weibull.from_params([1.0, 3.0], gamma=0.5),
        },
        np.geomspace(0.4, 1e4, 60),
    ),
    # a random three-cause model (#1781's generator, seed 202, trial 8)
    "three causes": (
        {
            "o1": sp.Exponential.from_params([11.08317698831323]),
            "k": W([455.9594572505744, 15.82865084793049]),
            "o2": sp.Weibull.from_params(
                [0.2313645153593387, 4.191902106726306],
                gamma=0.1042579773317399,
            ),
        },
        np.array([0.6232649073696188, 1.869794724660646]),
    ),
    # the same generator, seed 3, trial 44: an incidence of 2.2e-28
    "lognormal": (
        {
            "k": sp.LogNormal.from_params(
                [6.1364705264293935, 0.3266259981900084]
            ),
            "o1": sp.Normal.from_params(
                [-16.708062658103177, 7.15159346376269]
            ),
            "o2": sp.LogNormal.from_params(
                [-0.08946420042310994, 2.065303170782955],
                gamma=0.5854804840401518,
            ),
        },
        np.sort(
            np.concatenate(
                [np.geomspace(1e-3, 1e5, 40), -np.geomspace(1e-2, 1e4, 8)]
            )
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(VECTOR_CASES))
def test_a_vector_call_is_its_single_calls_bit_for_bit(name):
    causes, times = VECTOR_CASES[name]
    model = ParametricCompetingRisks.from_fitted(causes)
    np.testing.assert_array_equal(
        model.cif(times, "k"), [model.cif(t, "k") for t in times]
    )


def test_vector_cases_match_mpmath():
    # mpmath at 40 digits on the time scale, int_0^t f_k(s) prod S_j(s) ds,
    # the densities and survivals written out (breakpoints at the offset
    # and every 0.25 or 0.02 after it); an independent Gauss-Legendre
    # quadrature agrees to 8e-14. Before, the vectors gave 3.1e-10 (the
    # two Weibulls, where dev gave 3.7e-13) and 2.6e-5.
    causes, _ = VECTOR_CASES["two weibulls"]
    model = ParametricCompetingRisks.from_fitted(causes)
    times = np.array([322.97795353586497, 1274.981041591805])
    np.testing.assert_allclose(
        model.cif(times, "k"), 3.1488525730960833222e-12, rtol=RTOL, atol=0
    )
    causes, times = VECTOR_CASES["three causes"]
    model = ParametricCompetingRisks.from_fitted(causes)
    np.testing.assert_allclose(
        model.cif(times, "k"),
        [1.6756927649798643291e-51, 1.6756927649870966685e-51],
        rtol=RTOL,
        atol=0,
    )


def test_an_incidence_below_the_absolute_floor_is_0_at_once(monkeypatch):
    # The true value is 1.42e-326 (mpmath, 40 digits), below the absolute
    # floor of an incidence (1e-11 of the smallest normal double), so the
    # incidence is 0, as on dev, in a fraction of a second (it took 10 s,
    # the log part of the integral run to the integrator's limit on
    # subnormal values, and gave 5e-324).
    model = ParametricCompetingRisks.from_fitted(
        {
            "o": sp.LogNormal.from_params(
                [-2.2132550082910316, 0.19501450636094692],
                gamma=0.06664006082427486,
            ),
            "k": sp.Gamma.from_params(
                [69.87529945820303, 0.0013495488880302824]
            ),
        }
    )
    # "At once" is counted, not timed (a clock measures the machine):
    # the integrand's evaluations, 735 on arm64 under numpy 2.4.6 and
    # 2.5.5; without the floor the integrator ran to its limit, 346,437
    # (34 s). 5,000 leaves the integrator's adaptive steps room to move
    # with the platform's last bits and fails that by a factor of 70.
    # (The integrator's steps are scipy's quad_vec's, rebuilt to share the
    # evaluations over a vector call's times, #1898: each node it
    # evaluates is counted, as each call of the integrand was.)
    import surpyval.univariate.competing_risks._assembly as assembly

    evaluations = [0]
    integrate = assembly._quad_vec_points

    def counted(f, *args, **kwargs):
        def g(job, u):
            evaluations[0] += np.size(u)
            return f(job, u)

        return integrate(g, *args, **kwargs)

    monkeypatch.setattr(assembly, "_quad_vec_points", counted)
    assert model.cif(19337.187037783624, "k") == 0.0
    assert 0 < evaluations[0] <= 5000


def test_a_regression_vector_call_is_its_single_calls_bit_for_bit():
    from surpyval import ParametricCompetingRisksRegression

    rng = np.random.default_rng(7)
    Z = rng.normal(size=(300, 2))
    t_a = rng.weibull(2.0, 300) * 10 * np.exp(-0.4 * Z[:, 0])
    t_b = np.exp(rng.normal(2.0 + 0.3 * Z[:, 1], 0.5, 300))
    t_c = rng.exponential(30, 300)
    x = np.minimum(np.minimum(t_a, t_b), t_c).round(4)
    e = np.where((t_a < t_b) & (t_a < t_c), "a", np.where(t_b < t_c, "b", "c"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisksRegression.fit(x, Z, e)
    times = np.array([0.0, 1e-6, 1e-3, 0.1, 1.0, 3.0, 7.0, 15.0, 1e3, np.inf])
    row = [-3.0, 3.0]
    np.testing.assert_array_equal(
        model.cif(times, [row], "c"),
        [model.cif(float(t), [row], "c") for t in times],
    )


def test_a_subnormal_incidence_is_kept():
    # Uniform(100, 101) with Exponential(rate 7.07): the incidence by 101
    # is exp(-707) (1 - exp(-7.07)) / 7.07, 1.270610593855836e-308 (closed
    # form, mpmath at 40 digits), below the smallest normal double; it is
    # given to the precision of the number, not taken as 0.
    model = ParametricCompetingRisks.from_fitted(
        {
            "k": sp.Uniform.from_params([100.0, 101.0]),
            "o": sp.Exponential.from_params([7.07]),
        }
    )
    assert model.cif(101.0, "k") == pytest.approx(
        1.270610593855836e-308, rel=1e-12
    )


# An incidence tiny next to F_k(t), with a steep fall of the integrand
# inside a piece (#1781): the adaptive rule's first pass is held to 1e-13 in
# u = p / F_k, which was up to 9.9e-6 of the incidence here; a second pass
# holds what lies between the pieces' ends to the incidence itself.
# (causes, time, reference): a composite 24-point Gauss-Legendre quadrature
# on the time scale, breakpoints at many quantiles of each cause and the
# supports' ends, unchanged when every segment is halved (mpmath agrees to
# 2e-14 on the last; for the uniform cause, mpmath at 40 digits agrees to
# 1e-16).
REMAINDER = {
    "weibull, lognormal and normal": (
        {
            "k": W([100.0, 3.0]),
            "o1": sp.LogNormal.from_params([-8.0, 1.5]),
            "o2": sp.Normal.from_params([20.0, 0.2]),
        },
        60.324088025917675,
        9.409559114283309e-13,
    ),
    "weibull, loglogistic and offset weibull": (
        {
            "k": W([2.0, 3.0]),
            "o1": sp.LogLogistic.from_params([1e-10, 1.2]),
            "o2": sp.Weibull.from_params([0.05, 30.0], gamma=1.0),
        },
        3.153660249817682,
        2.1533908067252367e-13,
    ),
    "uniform, loglogistic and normal": (
        {
            "k": sp.Uniform.from_params([0.0, 1.0]),
            "o1": sp.LogLogistic.from_params([1e-9, 1.5]),
            "o2": sp.Normal.from_params([0.6, 0.001]),
        },
        0.9307692307692308,
        2.4183175025691457e-09,
    ),
    "lognormal and offset weibull": (
        {
            "k": sp.LogNormal.from_params([5.0, 0.3]),
            "o": sp.Weibull.from_params([1.0, 3.0], gamma=2.0),
        },
        5.629185745413674,
        2.6845325313834822e-36,
    ),
}


@pytest.mark.parametrize("name", sorted(REMAINDER))
def test_issue_1781_a_small_incidence_with_a_steep_fall(name):
    causes, t, reference = REMAINDER[name]
    model = ParametricCompetingRisks.from_fitted(causes)
    assert model.cif(t, "k") == pytest.approx(reference, rel=RTOL)
    # a vector call is its single calls, and the incidence does not fall
    # (it fell by up to 1e-5 of itself, at 185 of 299 steps)
    times = np.linspace(0.3 * t, 1.5 * t, 60)
    got = model.cif(times, "k")
    single = [model.cif(v, "k") for v in times]
    np.testing.assert_array_equal(got, single)
    assert np.all(np.diff(got) >= -RTOL * got[1:])


def test_issue_1781_the_plateau_past_a_steep_fall():
    # In the uniform model above the incidence is its plateau for t > 0.61
    # (it was up to 7.2e-9 off).
    causes, _, reference = REMAINDER["uniform, loglogistic and normal"]
    model = ParametricCompetingRisks.from_fitted(causes)
    t = [0.8095, 0.8726666666666667, 0.9200416666666666, 0.9674166666666666]
    np.testing.assert_allclose(model.cif(t, "k"), reference, rtol=RTOL, atol=0)


COUNTS_1781 = {
    "geometric": (sp.Geometric.from_params([0.01]), W([3.0, 3.0])),
    "geometric, wide": (sp.Geometric.from_params([0.01]), W([10.0, 2.0])),
    "poisson": (sp.Poisson.from_params([50.0]), W([60.0, 3.0])),
    "limited failures": (
        sp.Geometric.from_params([0.1], lfp_p=0.6),
        W([10.0, 2.0]),
    ),
    "a mass at 0": (
        sp.NegativeBinomial.from_params([3.0, 0.4], f0=0.2),
        W([10.0, 2.0]),
    ),
    "offset": (sp.Geometric.from_params([0.1], gamma=2.0), W([10.0, 2.0])),
    "limited failures, the other lasting": (
        sp.Geometric.from_params([0.1], lfp_p=0.07),
        W([1e9, 1.0]),
    ),
}


@pytest.mark.parametrize("name", COUNTS_1781)
def test_issue_1781_a_cause_on_counts_is_its_sum(name):
    # sum_{x <= t} pmf(x) S_o(x): the integral had a jump at every count,
    # and was up to 8.8e-6 off (the first two, at t = 50).
    cause, other = COUNTS_1781[name]
    model = ParametricCompetingRisks.from_fitted({"k": cause, "o": other})
    t = np.array([0.0, 3.0, 7.0, 50.0, 400.0, np.inf])
    x = np.arange(0.0, 2000.0)
    terms = np.asarray(cause.df(x)) * np.asarray(other.sf(x))
    want = [math.fsum(terms[x <= v]) for v in t]
    got = model.cif(t, "k")
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-300)
    np.testing.assert_array_equal(got, [model.cif(v, "k") for v in t])


def test_issue_1781_too_many_counts_are_integrated(monkeypatch):
    # Past the most counts taken the integral is used, as before, for that
    # time alone.
    model = ParametricCompetingRisks.from_fitted(
        {"k": sp.Geometric.from_params([0.01]), "o": W([300.0, 3.0])}
    )
    want = model.cif([5.0, 900.0], "k")
    monkeypatch.setattr(_assembly, "_MOST_COUNTS", 256)
    got = model.cif([5.0, 900.0], "k")
    assert got[0] == want[0]
    assert got[1] == pytest.approx(want[1], rel=1e-5)


def test_issue_1781_a_cause_against_one_on_counts():
    # The other cause's survival steps at every count: between two counts
    # it is constant, so the incidence is a sum of differences of F_k.
    cause = W([5.0, 1.2])
    counts = sp.Poisson.from_params([4.0])
    model = ParametricCompetingRisks.from_fitted({"k": cause, "o": counts})
    for t in (3.5, 12.0):
        x = np.arange(0.0, np.floor(t) + 1.0)
        steps = cause.ff(np.minimum(x + 1.0, t)) - cause.ff(x)
        want = math.fsum(steps * counts.sf(x))
        assert model.cif(t, "k") == pytest.approx(want, rel=RTOL)
        assert model.cif(t, "k") + model.cif(t, "o") == pytest.approx(
            model.ff(t), rel=RTOL
        )


NARROW_1781 = {
    "normal": sp.Normal.from_params([86.0, 0.001]),
    "steep weibull": W([86.0, 1e5]),
    "limited failures": sp.Weibull.from_params([86.0, 1e5], lfp_p=0.6),
    "a mass at 0": sp.LogNormal.from_params([np.log(86.0), 1e-5], f0=0.2),
}


@pytest.mark.parametrize("name", NARROW_1781)
def test_issue_1781_a_narrow_fall_beside_an_ordinary_incidence(name):
    # Nearly all the other cause's failures are at 86: the rule could pass
    # over that fall in silence (the first model gave 0.49676886 at 191,
    # and less at 192). The reference is F_k times the other cause's
    # survival before and after the fall, and a Gauss-Legendre rule of its
    # own over the fall.
    cause, other = W([100.0, 2.5]), NARROW_1781[name]
    model = ParametricCompetingRisks.from_fitted({"k": cause, "o": other})
    start, end = (float(other.sf(v)) for v in (43.0, 172.0))
    lo, hi = other.qf(1 - start + (start - end) * np.array([1e-14, 1 - 1e-14]))
    nodes, weights = np.polynomial.legendre.leggauss(40)
    cuts = np.linspace(lo, hi, 41)
    half = np.diff(cuts) / 2
    x = (cuts[:-1] + half)[:, None] + half[:, None] * nodes
    f = np.asarray(cause.df(x.ravel())) * np.asarray(other.sf(x.ravel()))
    fall = math.fsum(f * (half[:, None] * weights).ravel())
    F_lo, F_hi = float(cause.ff(lo)), float(cause.ff(hi))
    t = np.concatenate([[60.0], np.linspace(87.0, 400.0, 60)])
    want = start * F_lo + fall + end * (np.asarray(cause.ff(t)) - F_hi)
    want[0] = start * float(cause.ff(60.0))
    got = model.cif(t, "k")
    np.testing.assert_allclose(got, want, rtol=RTOL)
    assert np.all(np.diff(got) >= -RTOL * got[1:])
    np.testing.assert_array_equal(got, [model.cif(v, "k") for v in t])
    np.testing.assert_allclose(got + model.cif(t, "o"), model.ff(t), rtol=RTOL)


def test_issue_1781_a_narrow_fall_in_a_regression():
    # As above, at one covariate row: the causes' incidences add up to the
    # all-cause ff, and do not fall in time.
    rng = np.random.default_rng(1781)
    Z = rng.uniform(0, 1, (80, 1))
    a = 100 * rng.weibull(2.5, 80)
    b = 86 + 1e-3 * rng.normal(size=80)
    fitted = sp.ParametricCompetingRisksRegression.fit(
        np.minimum(a, b),
        Z,
        np.where(a < b, "k", "o"),
        model={"k": sp.WeibullPH, "o": sp.NormalPH},
    )
    t = np.linspace(85.0, 300.0, 80)
    at = [[0.4]]
    k = fitted.cif(t, at, "k")
    np.testing.assert_allclose(
        k + fitted.cif(t, at, "o"), fitted.ff(t, at), rtol=RTOL
    )
    assert np.all(np.diff(k) >= -RTOL * k[1:])
    np.testing.assert_array_equal(k, [fitted.cif(v, at, "k") for v in t])


EARLY_1781 = {
    # (the first: 6.465746e-05 at 128, and less than at 127)
    "steep weibull": (W([100.0, 1.3]), {"o": W([0.06, 380.0])}),
    "two falls": (
        sp.LogNormal.from_params([-0.6, 1.7]),
        {
            "o1": sp.Weibull.from_params([0.215, 400.0], lfp_p=0.756),
            "o2": W([0.856, 400.0]),
        },
    ),
}


@pytest.mark.parametrize("name", EARLY_1781)
def test_issue_1781_a_steep_fall_early_in_the_causes_life(name):
    # A fall that is not narrow beside F_k where it lies is, beside F_k at
    # a later time, the range of the integral. With no other cause left
    # after it, the incidence is one number at every later time: int f_k
    # S_o, by a Gauss-Legendre rule of the test's own between many
    # quantiles of the other causes.
    cause, others = EARLY_1781[name]
    model = ParametricCompetingRisks.from_fitted({"k": cause, **others})
    p = np.concatenate([np.geomspace(1e-16, 0.5, 60), np.linspace(0.5, 1, 60)])
    p = np.concatenate([p[:-1], 1 - np.geomspace(1e-15, 0.01, 40)])
    cuts = [np.geomspace(1e-14, 2.0, 400)]
    cuts += [np.asarray(m.qf(p * float(m.lfp_p))) for m in others.values()]
    cuts = np.unique(np.concatenate(cuts))
    cuts = cuts[(cuts > 0) & (cuts <= 2.0)]
    nodes, weights = np.polynomial.legendre.leggauss(24)
    half = np.diff(cuts) / 2
    x = ((cuts[:-1] + half)[:, None] + half[:, None] * nodes).ravel()
    f = np.asarray(cause.df(x), dtype=float)
    for m in others.values():
        f = f * np.asarray(m.sf(x), dtype=float)
    want = math.fsum(f * (half[:, None] * weights).ravel())
    t = np.linspace(1.5, 200.0, 200)
    got = model.cif(t, "k")
    np.testing.assert_allclose(got, want, rtol=RTOL)
    np.testing.assert_array_equal(
        got[::20], [model.cif(v, "k") for v in t[::20]]
    )


def test_issue_1781_only_a_fall_narrow_in_the_range_is_split():
    # Only a fall the rule could pass over is split at: an ordinary model
    # is integrated as it was, at the same cost. The range is F_k at the
    # time asked for, so the same fall can be split at one time only.
    cause = W([100.0, 2.5])
    upper = np.asarray(cause.ff([8.0, 100.0]))

    def splits(other):
        p = pcr._break_points(cause, [other], upper)
        return np.sum((p > 0) & (p < upper[:, None]), axis=1).tolist()

    assert splits(W([86.0, 5.0])) == [0, 0]
    assert splits(NARROW_1781["normal"]) == [0, 2]
    assert splits(W([5.0, 5.0])) == [0, 2]

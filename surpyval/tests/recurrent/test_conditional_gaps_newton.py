"""
Past the quantile limit, ``conditional_gaps`` inverts the cumulative
hazard by Newton's method with the hazard rate, kept inside a bracket.
It must agree with the bracketing solver it replaced (to rounding), with
mpmath roots, and take few evaluations of ``H`` and ``h`` per draw.

The mpmath roots are from ``scripts/reference/conditional_gaps_mpmath.py``
(50 digits), typed in here.

The gaps of a model built with a hazard ratio, alone or with an offset or
a limited-failure proportion, are those of its own cumulative hazard,
against closed forms (#1904).
"""

from collections import Counter
from typing import Any

import numpy as np
import pytest

import surpyval as surv
from surpyval.recurrent.renewal import renewal_model
from surpyval.recurrent.renewal.renewal_model import (
    _bracket_and_solve,
    _invert_cumulative_hazard,
    _lifetime_functions,
    conditional_gaps,
)

# (lifetime, v, u, x) with H(x) = H(v) - log(u), from
# scripts/reference/conditional_gaps_mpmath.py.
ROOTS = [
    ("mixture", 5000.0, 0.9, 5006.083250453805),
    ("mixture", 5000.0, 0.3, 5068.441559907095),
    ("mixture", 5000.0, 0.01, 5250.267639985795),
    ("lognormal", 40000.0, 0.9, 40474.95812352477),
    ("lognormal", 40000.0, 0.3, 45712.40643137095),
    ("lognormal", 40000.0, 0.01, 65642.0900602999),
    ("lognormal", 100000.0, 0.5, 106907.69680713824),
    ("normal", 40.0, 0.9, 40.03128511027553),
    ("normal", 40.0, 0.3, 40.3556155469713),
    ("normal", 40.0, 0.01, 41.33881869606884),
]


def _mixture() -> surv.MixtureModel:
    model = surv.MixtureModel(surv.Weibull, m=2)
    model.params = np.array([[60.0, 0.8], [2000.0, 3.5]])
    model.w = np.array([0.25, 0.75])
    return model


class _WeibullWithoutRate:
    """A lifetime with ``Hf``, ``qf`` and ``df`` but no ``hf``: the
    hazard rate comes from ``exp(log f + H)``."""

    dist = surv.Weibull

    def __init__(self, alpha: float, beta: float) -> None:
        self.alpha, self.beta = alpha, beta

    def Hf(self, x: Any) -> np.ndarray:
        return (np.asarray(x, dtype=float) / self.alpha) ** self.beta

    def df(self, x: Any) -> Any:
        return surv.Weibull.df(x, self.alpha, self.beta)

    def qf(self, p: Any) -> Any:
        return surv.Weibull.qf(p, self.alpha, self.beta)


class _WeibullWithLogDensity(_WeibullWithoutRate):
    """As ``_WeibullWithoutRate``, with ``log_df``, which stays finite
    where the density underflows."""

    def log_df(self, x: Any) -> Any:
        return surv.Weibull.log_df(x, self.alpha, self.beta)


LIFETIMES = {
    "mixture": (_mixture(), 5000.0),
    "lognormal": (surv.LogNormal.from_params([5, 0.8]), 40000.0),
    "lognormal far": (surv.LogNormal.from_params([5, 0.8]), 100000.0),
    "normal": (surv.Normal.from_params([10, 3]), 40.0),
    "gumbel": (surv.Gumbel.from_params([10, 3]), 40.0),
    "gamma": (surv.Gamma.from_params([2, 0.1]), 500.0),
    "weibull decreasing": (surv.Weibull.from_params([10, 0.5]), 4000.0),
    "weibull increasing": (surv.Weibull.from_params([10, 2.0]), 300.0),
    "loglogistic": (surv.LogLogistic.from_params([10, 3]), 1e5),
    "exponential": (surv.Exponential.from_params([0.1]), 300.0),
    # H(v) = 32, where the density (1e-14) has not underflowed.
    "no hf": (_WeibullWithoutRate(10.0, 2.5), 40.0),
    # H(v) = 1e4: the density underflows, its log does not.
    "no hf, log_df": (_WeibullWithLogDensity(10.0, 2.5), 400.0),
    "offset": (surv.Weibull.from_params([10, 2.0], gamma=5.0), 300.0),
}

U = np.random.default_rng(20261105).uniform(size=50)


def _targets(lifetime: Any, v: float) -> tuple:
    hazard, _, both = _lifetime_functions(lifetime)
    ages = np.full(U.size, v)
    return hazard, both, ages, hazard(ages) - np.log(U)


@pytest.mark.parametrize("name,v,u,x", ROOTS)
def test_newton_draw_matches_the_mpmath_root(name, v, u, x):
    lifetime = {
        "mixture": _mixture(),
        "lognormal": surv.LogNormal.from_params([5, 0.8]),
        "normal": surv.Normal.from_params([10, 3]),
    }[name]
    gap = conditional_gaps(lifetime, np.array([v]), np.array([u]))[0]
    # To 1e-13 relative in the age reached. The draw starts from the
    # double H(v), whose own rounding moves the root by up to about
    # eps * H / (x h): 3e-15 for the LogNormal here.
    assert v + gap == pytest.approx(x, rel=1e-13)


@pytest.mark.parametrize("name", sorted(LIFETIMES))
def test_newton_matches_the_bracketing_solver(name):
    lifetime, v = LIFETIMES[name]
    hazard, both, ages, target = _targets(lifetime, v)
    assert both is not None
    assert np.all(target > renewal_model._QF_HAZARD_LIMIT)
    old = _bracket_and_solve(hazard, ages, target)
    together = _invert_cumulative_hazard(hazard, ages, target, both=both)
    one_by_one = np.array(
        [
            _invert_cumulative_hazard(
                hazard, ages[k : k + 1], target[k : k + 1], both=both
            )[0]
            for k in range(U.size)
        ]
    )
    # Both solve to rounding: 1e-13 relative leaves room for an H as
    # flat as the LogNormal's far tail (x h / H about 0.1), where an eps
    # in H is 1e-15 in x.
    np.testing.assert_allclose(together, old, rtol=1e-13)
    # The one-draw path takes the vectorised path's steps: equal to
    # rounding, not to the bit, since numpy's vectorised loops round the
    # last bit differently for 1 and for 50 elements on some CPUs.
    np.testing.assert_allclose(one_by_one, together, rtol=1e-13)


def _count(monkeypatch: Any) -> Counter:
    calls: Counter = Counter()
    original = renewal_model._lifetime_functions

    def counting(lifetime: Any) -> tuple:
        hazard, quantile, both = original(lifetime)

        def counted_hazard(x: Any) -> Any:
            calls["H"] += 1
            return hazard(x)

        def counted_both(x: Any, H: Any = None) -> Any:
            calls["both"] += 1
            assert both is not None
            return both(x, H)

        return counted_hazard, quantile, counted_both

    monkeypatch.setattr(renewal_model, "_lifetime_functions", counting)
    # A mixture's one draw takes the same steps on floats (_MixtureOne).
    one = renewal_model._MixtureOne
    for name, key in (("H", "H"), ("both", "both")):

        def counted_one(
            self: Any, x: Any, _f: Any = getattr(one, name), _k: str = key
        ) -> Any:
            calls[_k] += 1
            return _f(self, x)

        monkeypatch.setattr(one, name, counted_one)
    return calls


@pytest.mark.parametrize("name", sorted(LIFETIMES))
def test_newton_takes_few_evaluations(name, monkeypatch):
    lifetime, v = LIFETIMES[name]
    calls = _count(monkeypatch)
    for u in U:
        conditional_gaps(lifetime, np.array([v]), np.array([u]))
    # Per draw: H at v, then the hazard pair at v and at each Newton
    # point. The bracketing solver took 12 to 15 evaluations of H.
    assert calls["H"] == U.size
    assert calls["both"] <= 5 * U.size
    assert max(calls.values()) / U.size <= 5
    per_draw = (calls["H"] + calls["both"]) / U.size
    assert per_draw <= 6


def test_newton_draws_are_deterministic_and_vectorise():
    lifetime = _mixture()
    ages = np.full(U.size, 5000.0)
    first = conditional_gaps(lifetime, ages, U)
    again = conditional_gaps(lifetime, ages, U)
    np.testing.assert_array_equal(first, again)
    one = [
        conditional_gaps(lifetime, np.array([5000.0]), np.array([u]))[0]
        for u in U
    ]
    # One at a time: equal to rounding in the age reached (the gap is a
    # difference of ages near 5000), not to the bit, since numpy's
    # vectorised loops round the last bit differently for 1 and for 50
    # elements on some CPUs.
    np.testing.assert_allclose(ages + first, ages + one, rtol=1e-13)


@pytest.mark.parametrize("name", ["weibull", "mixture"])
def test_issue_1912_a_scalar_age_and_draw_give_a_scalar_gap(name):
    lifetime = (
        _mixture() if name == "mixture" else surv.Weibull.from_params([10, 2])
    )
    gap = conditional_gaps(lifetime, 5.0, 0.5)
    assert np.ndim(gap) == 0
    assert (
        float(gap)
        == conditional_gaps(lifetime, np.array([5.0]), np.array([0.5]))[0]
    )


def _huge_lives() -> dict:
    mixture = surv.MixtureModel(surv.Weibull, m=2)
    mixture.params = np.array([[1e300, 0.1], [1e302, 0.1]])
    mixture.w = np.array([0.25, 0.75])
    return {
        "weibull": surv.Weibull.from_params([1e300, 0.1]),
        "weibull, no hf": _WeibullWithoutRate(1e300, 0.1),
        "lognormal": surv.LogNormal.from_params([0, 300]),
        "mixture": mixture,
    }


@pytest.mark.parametrize("age", [0.0, 5.0])
@pytest.mark.parametrize("name", sorted(_huge_lives()))
def test_issue_1912_a_gap_past_the_largest_float_is_infinite(name, age):
    # The Weibull's is 1e300 * (-log u) ** 10, 1.5e313 at u = 1e-9.
    lifetime = _huge_lives()[name]
    draws = np.array([1e-9, 0.5, 1e-300])
    gaps = conditional_gaps(lifetime, np.full(3, age), draws)
    np.testing.assert_array_equal(np.isinf(gaps), [True, False, True])
    assert conditional_gaps(lifetime, age, 1e-9) == np.inf


@pytest.mark.parametrize("life", [1.2e308, 1.5e308, 1.79e308])
def test_issue_1912_a_gap_past_the_last_doubling_is_found(life):
    # Doubling from 1 passes the largest float after 9e307. The closed
    # form is H(life) = (life / alpha) ** beta.
    lifetime = _WeibullWithoutRate(1e295, 0.1)
    target = lifetime.Hf(np.array([life]))
    hazard = _lifetime_functions(lifetime)[0]
    found = _bracket_and_solve(hazard, np.zeros(1), target)
    np.testing.assert_allclose(found, life, rtol=1e-13)
    gap = conditional_gaps(lifetime, 0.0, np.exp(-target[0]))
    np.testing.assert_allclose(gap, life, rtol=1e-12)


def test_a_lifetime_without_a_rate_is_bracketed():
    # A non-parametric lifetime's hf is the jumps of a step function, not
    # a rate: no Newton steps.
    km = surv.KaplanMeier.fit([1.0, 2.0, 3.0, 4.0, 5.0])
    assert _lifetime_functions(km)[2] is None


def test_past_a_bounded_support_newton_hands_over_to_bracketing():
    lifetime = surv.Beta.from_params([2.0, 3.0])
    ages = np.array([0.999, 0.999999])
    hazard, both, _, _ = _targets(lifetime, 0.5)
    target = hazard(ages) - np.log(np.array([0.5, 1e-30]))
    new = _invert_cumulative_hazard(hazard, ages, target, both=both)
    old = _bracket_and_solve(hazard, ages, target)
    np.testing.assert_allclose(new, old, rtol=1e-13)
    assert np.all((new > ages) & (new <= 1.0))


@pytest.mark.parametrize(
    "lifetime,age",
    [
        (_WeibullWithoutRate(10.0, 2.5), 40.0),
        (_WeibullWithLogDensity(10.0, 2.5), 400.0),
    ],
)
def test_newton_without_hf_matches_the_weibull_closed_form(lifetime, age):
    alpha, beta = 10.0, 2.5
    ages = np.full(U.size, age)
    gaps = conditional_gaps(lifetime, ages, U)
    target = (ages / alpha) ** beta - np.log(U)
    exact = alpha * target ** (1 / beta)
    np.testing.assert_allclose(ages + gaps, exact, rtol=1e-14)


# --- a model's own hazard ratio (#1904) ---------------------------------
#
# The gap ``x`` at age ``a`` solves ``H(a + x) - H(a) = -log(u)`` with the
# model's ``H``, its hazard ratio included. The references are closed
# forms (and scipy's normal tail for the LogNormal), not surpyval's own
# functions. ``u`` near 0 takes the Newton path, the others the quantile.
HR_AGES = np.array([0.0, 0.0, 0.0, 300.0, 300.0, 300.0, 2000.0, 2000.0])
HR_U = np.array([1e-300, 0.5, 1 - 1e-12, 1e-9, 0.5, 1 - 1e-9, 0.3, 0.999])
EPS = np.finfo(float).eps


def _assert_gaps(gaps, exact, ages, H_end, h_end):
    """``gaps`` against the closed form ``exact`` to the accuracy the
    draw documents, the same for a model without a hazard ratio: below
    ``_QF_HAZARD_LIMIT`` the quantile function carries an error of about
    ``eps * exp(H)`` in ``H`` (``H_end`` and the hazard rate ``h_end``
    at the gap's end turn it into time), and ``end - age`` one of about
    ``eps * end``; past it, Newton's method is good to rounding."""
    end = ages + exact
    with np.errstate(over="ignore"):
        quantile = np.where(
            H_end <= renewal_model._QF_HAZARD_LIMIT,
            4 * EPS * np.exp(H_end) / h_end,
            0.0,
        )
    tol = 1e-12 * np.abs(exact) + 4 * EPS * end + quantile
    assert np.all(np.abs(gaps - exact) <= tol), (gaps, exact, tol)


def _weibull_case(alpha, beta, hr, gamma, ages, u):
    """Weibull(alpha, beta) with hazard ratio ``hr`` and offset ``gamma``
    is Weibull(alpha * hr ** (-1 / beta), beta) shifted by ``gamma``:
    with ``z = ((a - gamma) / scale) ** beta`` the gap is ``(a - gamma)
    * ((1 + E / z) ** (1 / beta) - 1)``, or ``scale * E ** (1 / beta)``
    from the offset's age (``E = -log u``). Returns the gaps and ``H``
    and ``h`` at their ends."""
    scale = alpha * hr ** (-1.0 / beta)
    energy = -np.log(u)
    t = np.maximum(ages - gamma, 0.0)
    out = np.empty_like(t)
    young = t == 0
    out[young] = gamma - ages[young] + scale * energy[young] ** (1 / beta)
    z = (t[~young] / scale) ** beta
    out[~young] = t[~young] * np.expm1(np.log1p(energy[~young] / z) / beta)
    life = (ages + out - gamma) / scale
    return out, life**beta, beta / scale * life ** (beta - 1)


@pytest.mark.parametrize("gamma", [0.0, 100.0])
@pytest.mark.parametrize("hr", [4.0, 0.25])
def test_issue_1904_weibull_gaps_carry_the_hazard_ratio(hr, gamma):
    model = surv.Weibull.from_params([1000.0, 2.0], hr=hr, gamma=gamma)
    gaps = conditional_gaps(model, HR_AGES, HR_U)
    exact, H_end, h_end = _weibull_case(1000.0, 2.0, hr, gamma, HR_AGES, HR_U)
    _assert_gaps(gaps, exact, HR_AGES, H_end, h_end)


def test_issue_1904_the_issue_s_example():
    # Weibull(1000, 2) with hr = 4 is Weibull(500, 2): [832.55, 584.96]
    # (the base model's gaps) before the fix.
    model = surv.Weibull.from_params([1000.0, 2.0], hr=4.0)
    gaps = conditional_gaps(model, np.array([0.0, 300.0]), np.full(2, 0.5))
    expected = np.array(
        [500.0 * np.sqrt(np.log(2.0)), 500.0 * np.sqrt(0.36 + np.log(2.0))]
    ) - np.array([0.0, 300.0])
    np.testing.assert_allclose(gaps, expected, rtol=1e-13)
    np.testing.assert_allclose(gaps, [416.27730558, 213.11479723], rtol=1e-9)


def test_issue_1904_exponential_gaps_carry_the_hazard_ratio():
    # Exponential(rate) with hr is Exponential(hr * rate): memoryless.
    rate = 0.01 * 2.0
    model = surv.Exponential.from_params([0.01], hr=2.0)
    gaps = conditional_gaps(model, HR_AGES, HR_U)
    exact = -np.log(HR_U) / rate
    end = HR_AGES + exact
    _assert_gaps(gaps, exact, HR_AGES, rate * end, np.full(end.shape, rate))


def test_issue_1904_lognormal_gaps_carry_the_hazard_ratio():
    # S = S0 ** hr, so log S0(a + x) = log S0(a) + log(u) / hr, with
    # log S0(t) = log_ndtr(-(log t - mu) / sigma), inverted by ndtri_exp.
    from scipy.special import log_ndtr, ndtri_exp
    from scipy.stats import norm

    mu, sigma, hr = 5.0, 1.0, 3.0
    model = surv.LogNormal.from_params([mu, sigma], hr=hr)
    gaps = conditional_gaps(model, HR_AGES, HR_U)
    with np.errstate(divide="ignore"):
        log_s_age = log_ndtr(-(np.log(HR_AGES) - mu) / sigma)
    log_s_end = log_s_age + np.log(HR_U) / hr
    end = np.exp(mu - sigma * ndtri_exp(log_s_end))
    z = (np.log(end) - mu) / sigma
    h_end = hr * np.exp(norm.logpdf(z) - log_ndtr(-z)) / (sigma * end)
    _assert_gaps(gaps, end - HR_AGES, HR_AGES, -hr * log_s_end, h_end)


def test_issue_1904_lfp_gaps_carry_the_hazard_ratio():
    # S = (1 - p + p * S0) ** hr with S0 the Weibull's: from age a the
    # gap ends where 1 - p + p * S0 = (1 - p + p * S0(a)) * u ** (1 / hr),
    # and never (inf) where that is below 1 - p.
    alpha, beta, p, hr = 1000.0, 2.0, 0.9, 2.0
    model = surv.Weibull.from_params([alpha, beta], lfp_p=p, hr=hr)
    ages = np.array([0.0, 0.0, 300.0, 300.0, 2000.0])
    u = np.array([0.5, 1 - 1e-9, 0.7, 0.005, 0.99])
    gaps = conditional_gaps(model, ages, u)
    base = 1 - p + p * np.exp(-((ages / alpha) ** beta))
    s0_end = (base * u ** (1 / hr) - (1 - p)) / p
    finite = s0_end > 0
    assert not finite[3]  # a unit that never fails: an infinite gap
    assert np.isinf(gaps[3])
    life = np.sqrt(-np.log(s0_end[finite]))  # (end / alpha) ** (beta / 2)
    end = alpha * life ** (2 / beta)
    exact = end - ages[finite]
    mixed = 1 - p + p * s0_end[finite]
    H_end = -hr * np.log(mixed)
    h_end = hr * p * beta / alpha * life ** (2 * (beta - 1) / beta)
    h_end = h_end * s0_end[finite] / mixed
    _assert_gaps(gaps[finite], exact, ages[finite], H_end, h_end)


def test_issue_1911_a_bayesian_fit_s_gaps_are_its_predictive_ones():
    # The predictive of the conjugate Exponential is a Lomax of shape 5
    # and scale 1250, S(t) = (1 + t / 1250) ** -5. [185.50, 185.50,
    # 616.20], the gaps at the posterior median rate, before the fix.
    model = surv.Exponential.fit_bayes(
        [100, 250, 400],
        priors={"failure_rate": surv.Gamma.from_params([2.0, 500.0])},
    )
    v, u = np.array([0.0, 100.0, 300.0]), np.array([0.5, 0.5, 0.1])
    gaps = conditional_gaps(model, v, u)
    np.testing.assert_allclose(
        gaps, (1250 + v) * (u ** (-1 / 5) - 1), rtol=1e-12
    )
    np.testing.assert_allclose(gaps, [185.87, 200.74, 906.58], atol=0.005)


def test_issue_1911_a_weibull_bayesian_fit_s_gaps_solve_its_own_hazard():
    model = surv.Weibull.fit_bayes([31.0, 62, 75, 98, 120, 144, 171, 230])
    v, u = np.array([0.0, 100.0, 300.0]), np.array([0.5, 0.5, 0.1])
    gaps = conditional_gaps(model, v, u)
    np.testing.assert_allclose(
        model.Hf(v + gaps) - model.Hf(v), -np.log(u), rtol=1e-9
    )

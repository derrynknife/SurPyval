"""The Wald bound of a CoxPH (NPMLE) fit's curve (#1650): offered for
right-truncated exact times with one cause and no estimated covariate,
where the NPMLE is the product-limit estimator of the distribution in
reversed time (Lynden-Bell 1971) with Greenwood's variance (Keiding and
Gill 1990, Section 3a and Theorem 5.1, time reversed as in Section 3b;
Lagakos, Barraj and De Gruttola 1988). Refused elsewhere, naming the
bootstrap.

Reference values from R's survival (the counting-process Kaplan-Meier in
reversed time), by ``scripts/reference/reference_r_truncated_product_
limit.R`` (R 4.3.3, survival 3.5.8), recorded below with their source.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

import surpyval as sp

_T = [2.291, 2.114, 0.666, 1.684, 0.145, 0.556, 0.071, 3.612, 6.455, 7.201]
_T += [4.33, 8.163, 2.942, 4.157, 0.262, 0.393, 2.126, 1.082, 3.39, 1.213]
_T += [6.289, 0.806, 1.936, 0.311, 1.212, 0.258, 1.863, 7.781, 4.148, 5.964]
_R = [7.145, 7.025, 1.2, 1.72, 5.563, 6.623, 13.544, 7.429, 12.187, 8.565]
_R += [8.048, 10.914, 9.352, 12.741, 13.841, 1.83, 2.665, 3.088, 11.236]
_R += [11.217, 13.906, 13.998, 3.191, 10.334, 13.628, 2.454, 9.221, 13.659]
_R += [11.504, 9.468]
T, R = np.array(_T), np.array(_R)
# The ties set: the times down to a quarter, plus 0.01.
T_TIES = np.floor(T * 4) / 4 + 0.01

# survfit(Surv(M - R, M - T, 1) ~ 1, conf.type = "log-log"), M = 100, read
# at u = M - t: (t, F, Greenwood se of log F, lower, upper), 95%.
R_DISTINCT = [
    (
        8.0,
        0.94117647058823528,
        0.060633906259083242,
        0.65017890185557936,
        0.99149910556614951,
    ),
    (
        7.0,
        0.83370649297781396,
        0.10502100630210073,
        0.56892295741260113,
        0.94303861092956054,
    ),
    (
        5.0,
        0.70206862566552752,
        0.14456082739572798,
        0.45474550520775092,
        0.85318473109324777,
    ),
    (
        3.0,
        0.49557785341096078,
        0.2130906772688709,
        0.2800749787617543,
        0.67892401384017953,
    ),
    (
        2.0,
        0.36814354824814227,
        0.25994001019481061,
        0.18941250054579659,
        0.54872313310649612,
    ),
    (
        1.0,
        0.20708074588957998,
        0.35089081557606189,
        0.087419072474932719,
        0.3615240307958808,
    ),
    (
        0.5,
        0.13805383059305329,
        0.42270547667517788,
        0.049348439632837381,
        0.27168729393337104,
    ),
    (
        0.1,
        0.023008971765508882,
        1.0059886944417034,
        0.0017262768248988852,
        0.1068507100894935,
    ),
]
R_TIES = [
    (
        7.9,
        0.94444444444444442,
        0.057166195047502949,
        0.66639016833533016,
        0.99198292367400587,
    ),
    (
        7.2,
        0.88888888888888884,
        0.083333333333333329,
        0.62417426555346323,
        0.97099528363470267,
    ),
    (
        5.2,
        0.70914127423822704,
        0.14048787173725408,
        0.46496660056468669,
        0.85704991617479998,
    ),
    (
        3.2,
        0.50057031122698392,
        0.21034886742464717,
        0.28490621231449825,
        0.6829101368108732,
    ),
    (
        2.2,
        0.43382760306338614,
        0.23345889634632055,
        0.23587728258420684,
        0.6170412224774533,
    ),
    (
        1.2,
        0.28842384599269072,
        0.29659667858857675,
        0.13745650186139602,
        0.45887152739708603,
    ),
    (
        0.7,
        0.19228256399512714,
        0.36005035261257856,
        0.07969442988459681,
        0.34140113524784593,
    ),
    (
        0.2,
        0.048070640998781784,
        0.710377544983259,
        0.0082154129650248344,
        0.14683962411153742,
    ),
]


def _fit(times, truncation, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.CoxPH.fit(
            times, np.zeros((len(times), 1)), tr=truncation, **kwargs
        )


@pytest.mark.parametrize(
    "times, reference",
    [(T, R_DISTINCT), (T_TIES, R_TIES)],
    ids=["distinct", "ties"],
)
def test_wald_is_r_survival_in_reversed_time(times, reference):
    model = _fit(times, R)
    t, F, se, lower, upper = (np.array(v) for v in zip(*reference))
    F_hat, var = model._keiding_gill(t)
    assert_allclose(F_hat, F, rtol=1e-13)
    assert_allclose(np.sqrt(var), se, rtol=1e-13)
    # (the fit's own estimate is the same, to the NPMLE solver's
    # tolerance; the bound is computed from the closed form, the exact
    # NPMLE)
    assert_allclose(np.ravel(model.ff(t, [0])), F, rtol=1e-6)
    out = model.cb(t, [0], on="ff", method="wald")
    assert_allclose(out, np.column_stack([lower, upper]), rtol=1e-12)


def test_the_product_limit_and_greenwood_in_exact_arithmetic():
    # F(t) = prod_{s > t} (1 - d/N), var log F = sum_{s > t} d/(N(N-d)),
    # N(s) = #{T <= s <= R}, by hand in fractions.
    times = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    trunc = [3.0, 6.0, 4.0, 5.0, 8.0, 7.0, 6.5]
    model = _fit(times, trunc)
    s = sorted(set(times))
    d = {u: times.count(u) for u in s}
    N = {u: sum(1 for a, b in zip(times, trunc) if a <= u <= b) for u in s}
    for t in (1.5, 2.5, 3.5, 5.5):
        later = [u for u in s if u > t]
        F = Fraction(1)
        V = Fraction(0)
        for u in later:
            F *= 1 - Fraction(d[u], N[u])
            V += Fraction(d[u], N[u] * (N[u] - d[u]))
        F_hat, var = model._keiding_gill(np.array([t]))
        assert F_hat[0] == pytest.approx(float(F), rel=1e-15)
        assert var[0] == pytest.approx(float(V), rel=1e-15)


def test_without_truncation_it_is_the_empirical_distribution():
    # With every truncation time past the data, F-hat is the empirical
    # distribution function and Greenwood's variance of log F-hat is
    # (1 - F) / (n F): the binomial variance F (1 - F) / n by the delta
    # method, exactly.
    times = np.array([0.4, 1.1, 1.7, 2.3, 2.9, 3.6, 4.2, 5.0])
    model = _fit(times, np.full(times.size, 50.0))
    n = times.size
    for t in (0.5, 2.0, 3.0, 4.5):
        F_hat, var = model._keiding_gill(np.array([t]))
        F = Fraction(int(np.sum(times <= t)), n)
        assert F_hat[0] == pytest.approx(float(F), rel=1e-15)
        assert var[0] == pytest.approx(float((1 - F) / (n * F)), rel=1e-14)


def test_scales_sides_and_edges():
    model = _fit(T, R)
    t = np.array([0.01, 1.0, 3.0, 9.0, np.nan])
    ff = model.cb(t, [0], on="ff", method="wald")
    sf = model.cb(t, [0], on="sf", method="wald")
    Hf = model.cb(t, [0], on="Hf", method="wald")
    # Before the first event F is 0, after the last 1: each its own bound.
    assert ff[0].tolist() == [0.0, 0.0] and ff[3].tolist() == [1.0, 1.0]
    assert np.all(np.isnan(ff[4]))
    # sf is 1 - F with the ends swapped; Hf is -log(1 - F)
    assert_allclose(sf[:4], 1.0 - ff[:4, ::-1], rtol=1e-15)
    assert_allclose(Hf[:3], -np.log1p(-ff[:3]), rtol=1e-15)
    # A one-sided bound at alpha is the end of the two-sided one at 2 alpha
    two = model.cb(3.0, [0], on="ff", method="wald", alpha_ci=0.1)
    lower = model.cb(3.0, [0], on="ff", method="wald", bound="lower")
    upper = model.cb(3.0, [0], on="ff", method="wald", bound="upper")
    assert_allclose([lower, upper], two, rtol=1e-14)
    # The interval is the delta method's on log(-log F)
    F, var = model._keiding_gill(np.array([3.0]))
    se = np.sqrt(var[0]) / abs(np.log(F[0]))
    z = norm.isf(0.025)
    assert_allclose(
        model.cb(3.0, [0], on="ff", method="wald"),
        [F[0] ** np.exp(z * se), F[0] ** np.exp(-z * se)],
        rtol=1e-14,
    )


def test_an_empty_inner_risk_set_has_no_maximum():
    # Keiding and Gill's (1990, Section 3a) empty inner risk set: the
    # likelihood has no maximum (their Section 4), and fit refuses.
    with pytest.raises(ValueError, match="no maximum"):
        _fit([1.0, 2.0, 3.0, 9.0], [5.0, 5.0, 5.0, 9.5])


@pytest.mark.parametrize(
    "build, why",
    [
        (
            lambda: sp.CoxPH.fit(T, np.linspace(0, 1, T.size)[:, None], tr=R),
            "Rennert and Xie 2022, Theorem 2",
        ),
        (
            lambda: sp.CoxPH.fit(
                T,
                np.zeros((T.size, 1)),
                c=(np.arange(T.size) % 5 == 0).astype(int),
                tr=R,
            ),
            "reversing time makes the censoring left censoring",
        ),
        (
            lambda: sp.CoxPH.fit(T, np.zeros((T.size, 1)), tl=T / 4, tr=R),
            "double truncation",
        ),
        (
            lambda: sp.CoxPH.fit(
                [
                    [0, 2],
                    [1, 3],
                    [2, 5],
                    [4, 6],
                    [3, 8],
                    [5, 5],
                    [7, 7],
                    [1, 4],
                    [2, 6],
                    [5, 9],
                ],
                [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                c=[2, 2, 2, 2, 2, 0, 1, 2, 2, 2],
            ),
            "n^(1/3)",
        ),
    ],
    ids=["covariate", "right-censored", "double", "interval"],
)
def test_refusals_say_why_and_name_the_bootstrap(build, why):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = build()
    with pytest.raises(ValueError) as error:
        model.cb(2.0, [0], method="wald")
    message = str(error.value)
    assert "CoxPH.cb has no Wald bound" in message
    assert why in message
    assert "method='bootstrap'" in message
    # the bootstrap it names runs
    out = model.cb(2.0, [0], n_boot=5, random_state=0)
    assert np.shape(out) == (2,)


def test_a_restored_model_refuses_and_says_why():
    model = type(_fit(T, R)).from_dict(_fit(T, R).to_dict())
    with pytest.raises(ValueError, match="keeps no data rows"):
        model.cb(2.0, [0], method="wald")


def test_nan_where_the_curve_is_nan():
    # Past the last determined time (max R) the curve is nan, and at a row
    # with a nan covariate: so is the bound, as the bootstrap's.
    model = _fit(T, R)
    out = model.cb(np.array([14.0, np.inf]), [0], on="ff", method="wald")
    assert np.all(np.isnan(out))
    assert np.all(np.isnan(model.cb(1.0, [np.nan], method="wald")))


def test_at_an_event_time_it_is_the_fitted_npmle():
    # F(t) = P(T <= t) includes the mass at t: the closed form at the event
    # times is the fitted NPMLE's (to the solver's tolerance).
    model = _fit(T_TIES, R)
    s = np.unique(T_TIES)
    F_hat, _ = model._keiding_gill(s)
    assert_allclose(F_hat, np.ravel(model.ff(s, [0])), rtol=1e-6)


def test_a_left_truncation_time_below_every_event_truncates_nothing():
    # tl = 0 (a common encoding of none) fits as no left truncation, and
    # keeps the Wald bound.
    plain = _fit(T, R)
    zero = _fit(T, R, tl=np.zeros(T.size))
    assert zero._curve_wald_regime() == "keiding-gill"
    np.testing.assert_array_equal(
        zero.cb(3.0, [0], method="wald"), plain.cb(3.0, [0], method="wald")
    )


def test_several_causes_and_the_untruncated_route_refuse_with_the_reason():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        causes = sp.CoxPH.fit(
            T,
            np.zeros((T.size, 1)),
            e=np.where(np.arange(T.size) % 2 == 0, "a", "b"),
            tr=R,
        )
        c = (np.arange(T.size) % 5 == 0).astype(int)
        masked = sp.CoxPH.fit(
            T,
            np.zeros((T.size, 1)),
            c=c,
            e=[None if k else "a" for k in c],
            masked="include",
        )
    with pytest.raises(ValueError, match="several causes"):
        causes.cb(2.0, [0], method="wald")
    # Masked causes, right-censored rows, no truncation: it is the
    # Kaplan-Meier estimate, and the refusal says so (not "truncation").
    with pytest.raises(ValueError) as error:
        masked.cb(2.0, [0], method="wald")
    assert "no truncation this fit is the Kaplan-Meier" in str(error.value)
    assert "under right truncation" not in str(error.value)

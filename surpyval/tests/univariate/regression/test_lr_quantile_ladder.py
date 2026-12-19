"""A WeibullAH's likelihood-ratio lower bound on ``qf(0.95)`` at extreme
levels (#1864).

The bound is the least 0.95 quantile (at the covariates ``[0, 0.1]``)
over the likelihood-ratio region; the region's extreme lies on the
model's support (the hazard at an observed failure falls to 0 there).
A bound must move out as the level shrinks; where the search cannot
establish the extreme it must say so. On ``dev`` the 9e-11 bound was
7.67467, inside the region and above the 1e-10 bound, with no warning.

The references are the first crossings of the profile of the quantile,
walked down from the estimate with each point's answer the next one's
start (continuation): ``alpha`` solved in closed form from ``H(q) =
-log 0.05``, ``H(t) = (t / alpha)**beta + t (0.1 coef_2)``, and the
negative log-likelihood (the model's own) minimised over ``beta``,
``coef_1`` and ``coef_2`` by Nelder-Mead from the previous point and two
starts drawn about it, the crossing bisected to 1e-9 of it and checked
by 24 starts more on each side (deviance at most 6e-8 from the critical
value). No minimiser of the package is used; the values hold to the
optimiser's tolerance, about 1e-8 of the bound, on every platform.
"""

import warnings

import numpy as np
import pytest

from surpyval.tests.conformance import registry as reg

#: The reference's first crossings, two-sided (``alpha_ci``: lower bound)
REFERENCE = {
    1e-9: 8.112660690,
    1e-10: 7.671670747,
    9e-11: 7.652477901,
    1e-12: 6.904287083,
}


@pytest.mark.slow
def test_weibull_ah_quantile_bound_is_the_extreme_or_warns():
    case = reg.CASE_BY_NAME["WeibullAH"]
    found = {}
    for alpha_ci in REFERENCE:
        model = case.fit(case.data())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cb = model.quantile_cb(
                np.array([0.95]), case.Z[4:5], alpha_ci=alpha_ci, method="lr"
            )
        warned = any("did not converge" in str(w.message) for w in caught)
        found[alpha_ci] = (float(np.asarray(cb).reshape(-1)[0]), warned)
    for alpha_ci, (value, warned) in found.items():
        # Never inside the region's extreme without saying so; and never
        # beyond it (to the reference's tolerance)
        assert value >= REFERENCE[alpha_ci] * (1 - 1e-7)
        if not warned:
            assert value == pytest.approx(REFERENCE[alpha_ci], rel=1e-7)
    settled = [found[a][0] for a in REFERENCE if not found[a][1]]
    assert np.all(np.diff(settled) <= 0)


# A WeibullAH's lower bounds on hf(2) at Z = [0, 1.8] (#1864, review of
# #1879). The extreme lies where the region's boundary meets the model's
# support (a hazard at a failure next to 0), where the deviance's
# differences in steps of 1e-8 are not finite; the search ended short
# there and passed the point as checked (dev: 0.0043501, 0.0060782,
# 8.6188e-5). Each case gives a witness, a point of the region (its
# deviance and support checked here with the model's own likelihood)
# with the hazard below the old bound, and a value the profile of the
# hazard puts outside the region (Nelder-Mead over beta, c0, c1 with
# alpha solved from hf, from the witness and starts about it), between
# which the bound must lie, and does not warn.
HF_CASES = [
    # (alpha_ci, bound, witness theta, its hf, a value outside)
    (
        0.05,
        "two-sided",
        [
            12.085344501076484,
            3.071923134893972,
            0.11306125755714522,
            -0.0010739030509255383,
        ],
        0.0041835,
        0.004183497,
    ),
    (
        0.05,
        "lower",
        [
            11.792177369194897,
            2.8336126387800706,
            0.10727037618622107,
            -0.001782355856141944,
        ],
        0.0060778,
        0.00607779,
    ),
    (
        1e-6,
        "lower",
        [
            13.45851117730008,
            5.420268058937394,
            0.1408449661860609,
            -8.076636020529046e-06,
        ],
        7.3605e-5,
        7.36e-5,
    ),
    # (#1879, review round 3) The two-sided 1e-6 bound ended where the
    # boundary meets the support's edge (a cumulative hazard at 0) and
    # passed as checked at 5.74882090e-5: two constraints at 0.73 and 0.82
    # of a cumulative hazard counted as active there, which left no
    # direction free to probe, though the hazard still fell along the
    # corner. The region's extreme, minimised by SLSQP from 32 starts
    # with the likelihood and support written here independently, is
    # 5.7488115938e-5; the witness is that minimum with the deviance
    # held 1e-7 below the critical value and every support constraint at
    # least 1e-10.
    (
        1e-6,
        "two-sided",
        [
            13.501153258612101,
            5.556739705479293,
            0.14152526919933547,
            -6.08862673445429e-06,
        ],
        5.748814796731e-05,
        5.74881e-5,
    ),
]


@pytest.mark.parametrize(
    "alpha_ci, bound, witness, witness_hf, outside", HF_CASES
)
def test_weibull_ah_hazard_bound_reaches_its_witness(
    alpha_ci, bound, witness, witness_hf, outside
):
    from surpyval._likelihood_ratio.search import critical_value
    from surpyval.univariate.regression._likelihood_ratio import lr_search

    case = reg.CASE_BY_NAME["WeibullAH"]
    model = case.fit(case.data())
    search = lr_search(model, reported=True)
    neg_ll = search._lr_problem().full_neg_ll
    theta = np.array(witness)
    deviance = 2.0 * (neg_ll(theta) - neg_ll(np.asarray(search.params)))
    assert deviance <= critical_value(alpha_ci, bound)
    assert np.all(np.asarray(search._lr_support()(theta)) >= 0)
    alpha, beta, c0, c1 = theta
    z = np.array([0.0, 1.8])
    hf = beta / alpha * (2.0 / alpha) ** (beta - 1) + z @ [c0, c1]
    assert hf == pytest.approx(witness_hf, rel=1e-9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cb = model.cb(
            np.array([2.0]),
            case.Z[:1],
            on="hf",
            method="lr",
            alpha_ci=alpha_ci,
            bound=bound,
        )
    lower = float(np.asarray(cb).reshape(-1)[0])
    warned = any("likelihood-ratio" in str(w.message) for w in caught)
    assert lower >= outside
    assert warned or lower <= witness_hf
    # Each is reached and checked: the search follows the corner of the
    # boundary and the support's edge out to the extreme (without the
    # probes' steps taken one after another, ``_crawl``, every case
    # stops short and warns)
    assert not warned


# A WeibullAH's bounds on ff(2), Hf(2) and sf(2) at Z = [0, 1.8] (#1879).
# An additive model's H can fall below 0 inside the region; a bound on a
# probability then ends at the end of its range, ff and Hf at 0 and sf
# at 1, and the searches' scale (-H) ends there (dev: 6.7e-5 and 7.14e-5,
# short, with no warning). Each witness is a point of the region (its
# deviance at least 1e-6 below the critical value and every support
# constraint at least 1e-9, checked here with the model's own likelihood)
# with H(2) < 0, found by SLSQP from 20 starts on a likelihood and
# support written independently of the package's. The 99% one-sided
# region is inside the two-sided one, so its witness is a point of both.
NEGATIVE_H = {
    (0.05, "lower"): [
        9.25865024192042,
        1.7458340621195925,
        0.06995405714457933,
        -0.019461532078482363,
    ],
    (0.01, "lower"): [
        8.047381148164183,
        1.5104164338200365,
        0.06072955113985969,
        -0.03478685411695761,
    ],
    (0.01, "two-sided"): [
        7.476203748601969,
        1.4588065062105233,
        0.05487580889574854,
        -0.04169171757031525,
    ],
}


def _in_region(model, theta, alpha_ci, bound):
    from surpyval._likelihood_ratio.search import critical_value
    from surpyval.univariate.regression._likelihood_ratio import lr_search

    search = lr_search(model, reported=True)
    neg_ll = search._lr_problem().full_neg_ll
    theta = np.asarray(theta, dtype=float)
    deviance = 2.0 * (neg_ll(theta) - neg_ll(np.asarray(search.params)))
    support = np.asarray(search._lr_support()(theta))
    return deviance <= critical_value(alpha_ci, bound) and np.all(support >= 0)


def _cumulative_hazard(theta, x=2.0, z=(0.0, 1.8)):
    alpha, beta, c0, c1 = theta
    return (x / alpha) ** beta + x * (z[0] * c0 + z[1] * c1)


@pytest.mark.parametrize("alpha_ci, bound", list(NEGATIVE_H))
def test_weibull_ah_probability_bounds_reach_the_end_of_their_range(
    alpha_ci, bound
):
    case = reg.CASE_BY_NAME["WeibullAH"]
    model = case.fit(case.data())
    witness = NEGATIVE_H[(alpha_ci, bound)]
    assert _in_region(model, witness, alpha_ci, bound)
    assert _cumulative_hazard(witness) < -1e-3
    side = {"ff": 0, "Hf": 0, "sf": -1}
    expected = {"ff": 0.0, "Hf": 0.0, "sf": 1.0}
    for on in ("ff", "Hf", "sf"):
        # (sf's bound at the range's end is its upper one)
        this = "upper" if (on == "sf" and bound == "lower") else bound
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cb = model.cb(
                np.array([2.0]),
                case.Z[:1],
                on=on,
                method="lr",
                alpha_ci=alpha_ci,
                bound=this,
            )
        value = float(np.asarray(cb).reshape(-1)[side[on]])
        assert value == expected[on]
        # (0.0, not -0.0)
        assert not np.signbit(value)


def test_weibull_ah_unsettled_probability_bound_warns():
    # At 1e-6 the region holds the 99% one-sided witness above (H(2) <
    # 0), so the lower bound on ff(2) is 0; where the search ends short
    # of it, it must say so.
    case = reg.CASE_BY_NAME["WeibullAH"]
    model = case.fit(case.data())
    witness = NEGATIVE_H[(0.01, "lower")]
    assert _in_region(model, witness, 1e-6, "lower")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cb = model.cb(
            np.array([2.0]),
            case.Z[:1],
            on="ff",
            method="lr",
            alpha_ci=1e-6,
            bound="lower",
        )
    value = float(np.asarray(cb).reshape(-1)[0])
    warned = any("did not converge" in str(w.message) for w in caught)
    assert value >= 0.0
    assert value == 0.0 or warned


def test_weibull_ah_positive_cumulative_hazard_bound_is_not_taken_to_0():
    # At Z = [0, 0] the cumulative hazard is (x / alpha)**beta > 0 at
    # every point of the region, so its lower bound is positive, however
    # small: at x = 0.1, 95% one-sided, about 8e-11 (dev 8.2765e-11). A
    # bound counts as the end of its range, 0, only within the probes'
    # resolution of it (1e-14 on this scale); a looser rule would report
    # 0 here.
    case = reg.CASE_BY_NAME["WeibullAH"]
    model = case.fit(case.data())
    Z = np.array([[0.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = float(
            np.ravel(
                model.cb(
                    np.array([0.1]),
                    Z,
                    on="Hf",
                    method="lr",
                    alpha_ci=0.05,
                    bound="lower",
                )
            )[0]
        )
    estimate = float(np.ravel(model.Hf(np.array([0.1]), Z))[0])
    assert 1e-11 < lower < estimate

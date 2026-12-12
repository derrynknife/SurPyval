"""The likelihood-ratio searches' check of a far root at 50 digits (#1690
step 2, ``surpyval._likelihood_ratio.precision``).

A root the walk finds far out (a parameter at it more than 1e8 times from
its estimate, or a denormal) is kept only where the profile deviance at
50 digits is the critical value: the maintainer's references are an
ExpoWeibull ``mu`` root at 5.07e13, which stands, and a NegativeBinomial
``r`` root at 5.7e15, which does not.
"""

import warnings

import numpy as np
import pytest

from surpyval._likelihood_ratio import precision
from surpyval.recurrent.software._likelihood_ratio import (
    littlewood_verrall_region,
)
from surpyval.tests._helpers import fresh_conformance_fit

CRIT_95 = 3.841458820694124


@pytest.mark.parametrize(
    "name",
    [
        "ExpoWeibull",
        "NegativeBinomial",
        "GeneralizedF",
        "Weibull",
        "Gamma",
        "LogNormal",
        "Weibull[offset]",
        "Gamma[offset]",
        "LogNormal[offset]",
    ],
)
def test_the_likelihood_at_50_digits_is_the_doubles_at_the_fit(name):
    # Each family's own functions at 50 digits, assembled over the data's
    # rows (``parametric_neg_ll``), give the likelihood the searches use,
    # for the plain searches and an offset model's own (offset searched)
    model = fresh_conformance_fit(name)
    searches = [model._lr_searches()]
    if model.offset:
        searches.append(model._lr_extended())
    for s in searches:
        neg_ll = s._lr_problem().mp_neg_ll()
        assert neg_ll is not None
        theta = np.asarray(s.params, dtype=float)
        got = float(neg_ll([precision.mpmath.mpf(v) for v in theta]))
        assert got == pytest.approx(s._lr_raw_neg_ll(theta), rel=1e-13)


def test_the_littlewood_verrall_likelihood_at_50_digits():
    model = fresh_conformance_fit("LittlewoodVerrall")
    region = littlewood_verrall_region(model)
    got = float(
        region.mp_neg_ll([precision.mpmath.mpf(v) for v in model.params])
    )
    assert got == pytest.approx(region.neg_ll(model.params), rel=1e-13)


def test_a_root_is_far_beyond_a_factor_of_1e8_or_at_a_denormal():
    hat = [2.0, 0.5, 0.0]
    assert not precision.is_far([2e7, 1e-8, 5.0], hat)
    assert precision.is_far([3e8, 0.5, 0.0], hat)
    # (falling towards 0 is not far for that alone: a frailty variance
    # at its edge; a denormal is)
    assert not precision.is_far([2.0, 4e-20, 0.0], hat)
    assert precision.is_far([2.0, 0.5, 2e8], hat)
    assert precision.is_far([2.0, 5e-324, 0.0], hat)


def test_the_expo_weibull_mu_root_at_5e13_stands():
    # The Frechet law's 4.2166 is above 3.84: the profile crosses on the
    # way to it, at 5.07e13, and at 50 digits the deviance there is the
    # critical value (3.84145880860 against 3.84145882069)
    model = fresh_conformance_fit("ExpoWeibull")
    bounds = model.param_cb("mu", alpha_ci=0.05, method="lr")
    assert bounds[1] == pytest.approx(5.07351348e13, rel=1e-8)
    assert not model._lr_searches().__dict__.get("_lr_rejected")


def test_an_expo_weibull_beta_root_the_doubles_lost_is_rejected():
    # Along the valley to the Frechet law alpha is near exp(-1 / beta),
    # e^-1107 at beta = 0.0052, below the doubles' 5e-324: the walk, its
    # alpha stuck there, read 40.47 and a crossing. At 50 digits the
    # profile there is 4.17903 (it tends to the Frechet's 4.2166), so the
    # root goes, and the side is the edge: the Frechet law, below the
    # critical value, is in the region
    model = fresh_conformance_fit("ExpoWeibull")
    with warnings.catch_warnings():
        # the edge by its limit: not an open side, no warning
        warnings.simplefilter("error")
        lower = model.param_cb(
            "beta", alpha_ci=1e-10, bound="lower", method="lr"
        )
    assert lower[0] == 0.0
    rejected = model._lr_searches().__dict__["_lr_rejected"]
    ((at, d50),) = rejected.values()
    assert at == pytest.approx(0.0052, rel=0.01)
    assert d50 == pytest.approx(4.17903, abs=1e-4)


def test_the_negative_binomial_r_root_at_5e15_is_rejected():
    # The walk that read 3.84 at r = 5.7e15, p 1 less 5.6e-16, which no
    # double holds: at 50 digits the profile there is the shifted
    # Poisson's 2.3450655, the limit it tends to. (The walk now stops on
    # reaching that limit, step 1; this is the check by itself.)
    model = fresh_conformance_fit("NegativeBinomial")
    s = model._lr_searches()
    coords, _ = s._lr_coords()
    kept, d50 = precision.check_root(
        s._lr_problem().mp_neg_ll(),
        [5.7e15, 1.0 - 5.6e-16],
        model.params,
        [1],
        coords,
        CRIT_95,
        1e-3,
    )
    assert not kept
    assert d50 == pytest.approx(2.3450655, abs=1e-6)


def test_a_root_near_the_estimate_is_not_checked():
    model = fresh_conformance_fit("NegativeBinomial")
    s = model._lr_searches()
    coords, _ = s._lr_coords()
    kept, d50 = precision.check_root(
        s._lr_problem().mp_neg_ll(),
        [2.0 * model.params[0], model.params[1]],
        model.params,
        [1],
        coords,
        CRIT_95,
        1e-3,
    )
    assert kept and np.isnan(d50)


def test_a_far_root_no_likelihood_at_50_digits_can_check_is_not_kept():
    # Only where proven: a far root of a model without a likelihood at 50
    # digits is not reported as a bound (its side is open, with a warning)
    model = fresh_conformance_fit("NegativeBinomial")
    coords, _ = model._lr_searches()._lr_coords()
    kept, d50 = precision.check_root(
        None, [5.7e15, 1.0 - 5.6e-16], model.params, [1], coords, CRIT_95, 1e-3
    )
    assert not kept and np.isnan(d50)
    # (a root near the estimate is kept unchecked, as for any model)
    kept, _ = precision.check_root(
        None,
        [2.0 * model.params[0], model.params[1]],
        model.params,
        [1],
        coords,
        CRIT_95,
        1e-3,
    )
    assert kept


def test_a_walk_stops_where_a_crossing_could_not_be_shown():
    # A model with no likelihood at 50 digits: beyond the far threshold
    # a crossing could not be checked, so the walk stops there (a
    # JointFrailty's flat alpha walked 80 steps to 5e16, and its side
    # search sought a crossing out to 1.8e308: 389 s for four bounds)
    from surpyval._likelihood_ratio.search import _lr_walk

    seen = []

    def deviance(w):
        seen.append(w)
        return 2.96 * (1.0 - np.exp(-abs(w)))

    status, w = _lr_walk(
        deviance, 0.0, 1.0, 1.0, 3.84, 1e308, far=lambda v: v > 1e8
    )
    assert status == "steps"
    assert 1e8 < w < 1.6e8 * 1.6
    assert len(seen) < 45

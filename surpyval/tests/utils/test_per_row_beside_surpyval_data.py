"""An argument given one per row beside a ``SurpyvalData`` is in the order
the caller gave the rows, whatever order the data holds them in.

``groups`` was not put back in that order, so ``WeibullFrailty`` on 150
lives gave ``theta`` 24.2 for 1.18, with no warning (#2277).
"""

import inspect

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.degradation import PATH_MODELS
from surpyval.tests._helpers import quietly
from surpyval.utils.surpyval_data import (
    _DATA_ARGUMENTS,
    _PER_ROW_ARGUMENTS,
    SurpyvalData,
)

RNG = np.random.default_rng(3)
N = 60
GROUPS = np.repeat(np.arange(12), 5)
FRAILTY = RNG.gamma(1.0, 1.0, 12)[GROUPS]
LIVES = 10 * (RNG.exponential(size=N) / FRAILTY) ** 0.5 + 0.1
C = (RNG.random(N) < 0.25).astype(int)
COUNTS = RNG.integers(1, 4, N)
SITES = np.array(["b", "a", "c"])[RNG.integers(0, 3, N)]

#: The fits whose groups are given beside the data, and what each reads
FITS = {
    "WeibullFrailty": lambda *a, **k: sp.WeibullFrailty.fit(*a, **k),
    "CoxFrailty": lambda *a, **k: sp.CoxFrailty.fit(*a, **k),
    "CoxMixedEffects": lambda *a, **k: sp.CoxMixedEffects.fit(*a, **k),
    "CoxMixedEffects, a term": lambda *a, groups, **k: (
        sp.CoxMixedEffects.fit(*a, random_effects=sp.RandomEffect(groups), **k)
    ),
    "CoxMixedEffects, two terms": lambda *a, groups, **k: (
        sp.CoxMixedEffects.fit(
            *a,
            random_effects=[sp.RandomEffect(groups), sp.RandomEffect(SITES)],
            **k,
        )
    ),
}


def _spread(model):
    if hasattr(model, "variance_components"):
        return model.variance_components()["variance"].to_numpy()
    return np.atleast_1d(model.theta)


@pytest.mark.parametrize("fit", FITS)
@pytest.mark.parametrize(
    "x, c, n",
    [
        (LIVES, None, None),
        (LIVES, C, None),
        # Tied rows are merged in the data, and rows are of several units
        (np.round(LIVES), C, None),
        (np.round(LIVES), C, COUNTS),
    ],
    ids=["failures", "censored", "ties", "ties and counts"],
)
def test_groups_follow_the_rows_as_given(fit, x, c, n):
    arrays = quietly(FITS[fit], x, c=c, n=n, groups=GROUPS)
    data = quietly(FITS[fit], SurpyvalData(x, c, n), groups=GROUPS)
    np.testing.assert_allclose(_spread(data), _spread(arrays), rtol=1e-9)


@pytest.mark.parametrize("kind", [list, np.asarray, pd.Series])
def test_labels_as_text_beside_late_entry(kind):
    labels = kind([f"site {g}" for g in GROUPS])
    tl = LIVES / 3
    fit = sp.CoxMixedEffects.fit
    arrays = quietly(fit, LIVES, c=C, tl=tl, groups=labels)
    data = quietly(fit, SurpyvalData(LIVES, C, tl=tl), groups=labels)
    np.testing.assert_allclose(_spread(data), _spread(arrays), rtol=1e-9)


@pytest.mark.parametrize("fit", ["WeibullFrailty", "CoxFrailty"])
def test_a_row_with_no_group_is_the_row_given(fit):
    groups = np.where(np.arange(N) % 7 == 0, np.nan, GROUPS)
    arrays = quietly(FITS[fit], LIVES, c=C, groups=groups)
    data = quietly(FITS[fit], SurpyvalData(LIVES, C), groups=groups)
    np.testing.assert_allclose(_spread(data), _spread(arrays), rtol=1e-9)


def test_groups_of_a_bayesian_fit():
    fit = sp.WeibullFrailty.fit_bayes
    arrays = quietly(fit, LIVES, c=C, groups=GROUPS)
    data = quietly(fit, SurpyvalData(LIVES, C), groups=GROUPS)
    ages = [2.0, 5.0, 10.0]
    np.testing.assert_allclose(data.sf(ages), arrays.sf(ages), rtol=1e-9)


def test_a_joint_model_s_readings():
    rng = np.random.default_rng(5)
    level, slope = rng.normal(1, 0.3, 40), rng.normal(0.5, 0.1, 40)
    x = 8 * rng.weibull(2, 40) + 1
    c = (x > 10).astype(int)
    x = np.minimum(x, 10)
    markers = [
        {t: a + b * t + rng.normal(0, 0.1) for t in (0.0, 0.5, 0.9)}
        for a, b in zip(level, slope)
    ]
    fitter = sp.JointPH(sp.Weibull, PATH_MODELS["linear"])
    arrays = quietly(fitter.fit, x, c=c, markers=markers)
    for name in ("markers", "m"):
        data = quietly(fitter.fit, SurpyvalData(x, c), **{name: markers})
        assert data.neg_ll() == pytest.approx(arrays.neg_ll(), rel=1e-9)
    # Readings matched by unit are not put in another order
    units = [f"u{k}" for k in range(40)]
    readings = sp.Measurements(dict(zip(units, markers)))
    data = quietly(fitter.fit, SurpyvalData(x, c, i=units), markers=readings)
    assert data.neg_ll() == pytest.approx(arrays.neg_ll(), rel=1e-9)
    # A model of several markers: each row's readings by marker's name
    several = sp.JointPH(sp.Weibull, {"wear": PATH_MODELS["linear"]})
    by_marker = [{"wear": row} for row in markers]
    data = quietly(several.fit, SurpyvalData(x, c), markers=by_marker)
    assert data.neg_ll() == pytest.approx(arrays.neg_ll(), rel=1e-6)


def test_groups_beside_rows_of_unknown_order_are_refused():
    # A part of sorted rows: which row is whose is not known
    part = SurpyvalData(LIVES, C)[np.arange(40)]
    with pytest.raises(ValueError, match="order is not known") as said:
        sp.WeibullFrailty.fit(part, groups=GROUPS[:40])
    assert "fit(x, c, n, t, groups=...)" in str(said.value)
    assert "constructor" not in str(said.value)


#: The arguments of the fits that are not one per row of the data
NOT_PER_ROW = set("""
    additive alpha_ci baseline_prior baseline_strength breakpoints carry_on
    center clock cls covariates df dist em event exclude family firth fixed
    hazard_covariates heuristic how hr importance include init integration
    knots l1_ratio lfp links m marker_reference marker_unit masked max_iter
    method metric model offset on_d_is_0 options path_covariates penalizer
    points priors profile proportional_baselines rank_weights reached
    return_table rr scale self set_lower_limit shared stages standardise
    step strata_censoring theta tie_method time_interaction
    time_varying_covariates tol transitions turnbull_algorithm
    turnbull_estimator unit variance zi
    """.split())


def _fits():
    """Every public fit that takes a SurpyvalData as its ``x``."""
    out = {}
    for name in sp.__all__:
        made = quietly(getattr, sp, name)
        for method in dir(type(made)) + dir(made):
            if not method.startswith(("fit", "_fit")):
                continue
            fit = getattr(made, method, None)
            if getattr(fit, "_accepts_surpyval_data", False):
                out[f"{name}.{method}"] = fit
        if getattr(made, "_accepts_surpyval_data", False):
            out[name] = made
    return out


def test_every_argument_of_a_fit_is_known_to_be_per_row_or_not():
    # A new argument that is one per row belongs in _PER_ROW_ARGUMENTS (or
    # it is paired with other rows, in silence); any other, in NOT_PER_ROW
    known = {"x", *_DATA_ARGUMENTS, *_PER_ROW_ARGUMENTS} | NOT_PER_ROW
    fits = _fits()
    assert len(fits) > 100
    new = {
        f"{name}({argument}=)"
        for name, fit in fits.items()
        for argument in set(inspect.signature(fit).parameters) - known
    }
    assert not new

"""The joint model on a natural spline path against R's ``JM`` on the Mayo
PBC trial.

R 4.3.3, ``JM`` 1.5.2, ``nlme`` 3.1.164 and ``survival`` 3.5.8:
``jointModel(lme(log(serBilir) ~ ns(year, 3), random = ~ year | id),
coxph(Surv(years, status2) ~ treated), timeVar = "year", method =
"weibull-PH-aGH")``, printed by
``scripts/reference/reference_r_joint_spline.R``.

SurPyval's ``JointPH(Weibull, SplinePath.natural(df=3), varying=("level",
"rate"))`` is the same model: it places its knots as ``ns(year, 3)`` does
(the 1/3 and 2/3 quantiles of every reading age, the boundary at their
range; the same to the last digit printed), its spline spans the same
curves as ``ns``'s columns and an intercept and is a line past the
boundary as ``ns`` is, and each patient's own level and rate are ``JM``'s
random intercept and slope. The parametrisations of the fleet's curve
differ (``ns``'s B-spline columns; SurPyval's level, rate and bends), so
``JM``'s curve is compared through its values at whole years, which give
SurPyval's parameters exactly (the curves are in one space).

``JM``'s search is run to tolerances of 1e-9 and 1e-12 (``tol1``,
``tol2``, ``tol3``) on its pseudo-adaptive 15-point Gauss-Hermite rule,
SurPyval's on its own adaptive rule, so they maximise the same likelihood
by different quadratures. The tolerances are those of the links'
comparison (``test_joint_links.py``) and the 1e-2 expected for the
association and the Weibull before the first run: every estimate within
0.15 of its standard error, the shared standard errors within 6%, the
log-likelihoods within 0.15, and the association, the Weibull's shape
and the spreads within 1e-2 (the Weibull's scale within 1e-2 of itself).
Found: every estimate within 0.04 standard errors (the largest the
rate's, from ``JM``'s curve), the standard errors within 0.05%, the
log-likelihoods 0.014 apart (SurPyval's the higher), the association
5.6e-4 apart and the scale 1.1e-3 of itself.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from surpyval import JointPH, Weibull
from surpyval.datasets import load_pbc2
from surpyval.degradation import SplinePath

# fmt: off
R = {
    "knots": (0.991129120578, 3.98368196255),
    "boundary": (0.0, 14.1057934509),
    "params": {
        "sd_level": 0.9891788376, "sd_rate": 0.1938525856,
        "corr_level_rate": 0.4396349099, "sd_noise": 0.3435674738,
        "alpha": 81.53942954, "beta": 1.000099102,
        "treated": 0.04767479812, "marker_effect": 1.249600532,
    },
    # the fleet's mean curve at 0, 1, ..., 14 years
    "curve": [
        0.5342820458, 0.6605143358, 0.8223627885, 1.015407246,
        1.225481346, 1.440843741, 1.658989865, 1.879614008, 2.102410461,
        2.327073513, 2.553297456, 2.780776579, 3.009205174, 3.238277529,
        3.467687937,
    ],
    "se": {"treated": 0.179759, "marker_effect": 0.0932032},
    "logLik": -1909.11069043,
}
# fmt: on


@pytest.fixture(scope="module")
def model():
    pbc = load_pbc2()
    pbc["y"] = np.log(pbc["serBilir"])
    patients = pd.DataFrame(
        [
            {
                "years": visits["years"].iloc[0],
                "censored": 1 - visits["status2"].iloc[0],
                "treated": float(visits["drug"].iloc[0] == "D-penicil"),
                "readings": dict(zip(visits["year"], visits["y"])),
            }
            for _, visits in pbc.groupby("id")
        ]
    )
    fitter = JointPH(
        Weibull, SplinePath.natural(df=3), varying=("level", "rate")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit_from_df(
            patients,
            x_col="years",
            c_col="censored",
            markers_col="readings",
            Z_cols=["treated"],
            hazard_covariates=["treated"],
            path_covariates=[],
            marker_reference=0.0,
        )


def test_the_knots_are_those_of_ns(model):
    assert model.path_model.knots == pytest.approx(R["knots"], abs=1e-11)
    assert model.path_model.boundary == pytest.approx(R["boundary"], abs=1e-9)


def test_the_spline_joint_model_agrees_with_jm(model):
    assert model.maximum == "not proven"
    estimates = dict(zip(model.parameter_names, model.params))
    se = dict(zip(model.parameter_names, model.standard_errors()))
    # JM's curve as SurPyval's parameters: its values at whole years on
    # SurPyval's basis (one column a parameter), solved exactly
    path = model.path_model
    names = path.parameter_names
    ages = np.arange(15.0)
    basis = np.column_stack(
        [path.path(ages, *np.eye(len(names))[k]) for k in range(len(names))]
    )
    solved, residual, *_ = np.linalg.lstsq(basis, R["curve"], rcond=None)
    assert np.max(np.abs(basis @ solved - R["curve"])) < 1e-9
    reference = dict(zip(names, solved)) | R["params"]
    assert sorted(reference) == sorted(model.parameter_names)
    for name, value in reference.items():
        gap = (estimates[name] - value) / se[name]
        assert abs(gap) < 0.15, (name, gap)
    for name in ("marker_effect", "beta", "sd_level", "sd_rate", "sd_noise"):
        assert estimates[name] == pytest.approx(reference[name], abs=1e-2)
    assert estimates["alpha"] == pytest.approx(reference["alpha"], rel=1e-2)
    for name, r_se in R["se"].items():
        assert se[name] == pytest.approx(r_se, rel=0.06), name
    assert -model.neg_ll() == pytest.approx(R["logLik"], abs=0.15)

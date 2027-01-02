"""The two peaks of a Gompertz regression on right-truncated data: one with a
hazard that falls with age, one with a hazard that rises (#2386)."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _along_the_shape as along

pytestmark = pytest.mark.filterwarnings("ignore:The data fit two sets")

GROUPS = [0, 1, 0, 1, 0, 1, 0, 1]
#: The regression, the ages, the covariate, the end of the window, a
#: log-likelihood that the fit has to reach, and that at which 0.37 stopped.
#: The first is the highest of 6 searches without slopes (12 for ``AH``) of a
#: likelihood written out apart from the package's
STOPPED_SHORT = {
    "PH, of the issue": (
        *("PH", [4, 3, 7, 25, 1, 25, 2, 3], GROUPS, 100),
        *(-23.1295, -23.8402),
    ),
    "PO, a steeper covariate": (
        "PO",
        [9, 1, 2, 29, 3, 48, 1, 9],
        [0.6, 0.1, -0.8, -0.6, 0.9, 0, -1.7, 0.8],
        100,
        *(-26.9208, -27.4001),
    ),
    "AH, of the issue": (
        *("AH", [1, 8, 1, 21, 2, 11, 4, 4], GROUPS, 30),
        *(-19.3777, -19.9412),
    ),
    "AH, 0 as the window ends": (
        *("AH", [2, 27, 10, 18, 36, 26, 83, 38, 7], [*GROUPS, 0], 100),
        *(-38.2284, -38.5028),
    ),
}


def _chance(kind, model, x, z, tr):
    """The log-likelihood at the parameters of ``model``, written out."""
    shape, rate, coef = model.params
    grown = np.expm1(shape * np.r_[x, tr]) / shape
    h, H = rate * np.exp(shape * np.r_[x, tr]), rate * grown
    total = 0.0
    for i, at in enumerate(z):
        if kind == "AH":
            own, all_of = h + coef * at, H + coef * at * np.r_[x, tr]
        else:
            own, all_of = h * np.exp(coef * at), H * np.exp(coef * at)
        if kind == "PO":
            # (the odds of survival times e^(z'b))
            f = np.exp(coef * at)
            ff = -np.expm1(-H) / (-np.expm1(-H) + f * np.exp(-H))
            df = f * h * np.exp(-H) / (-np.expm1(-H) + f * np.exp(-H)) ** 2
        else:
            ff, df = -np.expm1(-all_of), own * np.exp(-all_of)
        total += np.log(df[i] / ff[-1])
    return total


@pytest.mark.filterwarnings("ignore:The additive hazards fit ended")
@pytest.mark.parametrize("case", STOPPED_SHORT.values(), ids=STOPPED_SHORT)
def test_the_higher_of_two_peaks_is_the_fit(case):
    kind, x, z, tr, highest, stopped = case
    model = getattr(sp, kind)(sp.Gompertz).fit(x, np.c_[z], tr=tr)
    assert -model.neg_ll() > highest - 1e-4
    assert highest > stopped + 0.1
    own = _chance(kind, model, np.array(x, float), np.array(z, float), tr)
    assert -model.neg_ll() == pytest.approx(own, abs=1e-8)


def test_the_lower_peak_is_told_of():
    kind, x, z, tr, highest, stopped = STOPPED_SHORT["PH, of the issue"]
    model = sp.PH(sp.Gompertz).fit(x, np.c_[z], tr=tr)
    (other,) = model.other_peaks
    assert other.params[0] < 0 < model.params[0]
    assert highest - stopped == pytest.approx(other.below, abs=1e-3)


@pytest.mark.parametrize("unit", [1e-3, 1.0, 1e3])
def test_the_unit_of_age_decides_nothing(unit):
    kind, x, z, tr, highest, _ = STOPPED_SHORT["PH, of the issue"]
    ages = unit * np.array(x, dtype=float)
    model = sp.PH(sp.Gompertz).fit(ages, np.c_[z], tr=unit * tr)
    top = highest - len(x) * np.log(unit)
    assert -model.neg_ll() == pytest.approx(top, abs=1e-4)


@pytest.mark.parametrize(
    "dist, kw, fixed",
    [
        (sp.Weibull, dict(tr=50), {}),
        (sp.Gompertz, dict(tl=1), {}),
        (sp.Gompertz, dict(tr=50), {"shape": 0.1}),
    ],
)
def test_the_shape_is_followed_only_where_there_can_be_two(dist, kw, fixed):
    data = sp.SurpyvalData([5, 20, 35], **kw)
    assert along.shape_to_follow(dist, data, fixed) is None


def test_ages_all_alike_have_no_shape_to_follow():
    data = sp.SurpyvalData([5, 5, 5], tr=50)
    assert along.shape_to_follow(sp.Gompertz, data, {}) is None

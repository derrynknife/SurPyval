"""Cure and zero-inflated regressions of units each looked at once, at so few
ages that a fit gives every look the share that failed by then. No law can do
better, so there is nothing to warn of where the fit is the only one that
does (as many parameters as looks), and no single best fit where the model
has parameters to spare."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _looks(*looks):
    """``(x, c, Z, neg_ll)`` of looks ``(age, failed, running)``: with no
    covariates, and the highest likelihood there is."""
    x = np.concatenate([np.full(f + r, float(a)) for a, f, r in looks])
    c = np.concatenate([[-1] * f + [1] * r for _, f, r in looks])
    best = -sum(
        f * np.log(f / (f + r)) + r * np.log(r / (f + r)) for _, f, r in looks
    )
    return x, c.astype(int), np.zeros((x.size, 0)), best


@pytest.mark.parametrize(
    "fitter, looks",
    [
        # 0.5 (1 - exp(-0.2 x)) and 1 - 0.8 exp(-0.1 x), near enough
        (sp.ExponentialMixtureCure, [(3, 45, 155), (8, 80, 120)]),
        (sp.ExponentialPromotionTimeCure, [(3, 45, 155), (8, 80, 120)]),
        (sp.ExponentialZeroInflated, [(3, 81, 119), (8, 128, 72)]),
        (
            sp.WeibullMixtureCure,
            [(3, 16, 184), (6, 51, 149), (12, 104, 96)],
        ),
        (
            sp.LogNormalZeroInflated,
            [(3, 50, 150), (6, 80, 120), (12, 130, 70)],
        ),
    ],
    ids=lambda v: getattr(v, "name", ""),
)
def test_as_many_parameters_as_looks_is_the_maximum(fitter, looks):
    x, c, Z, best = _looks(*looks)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = fitter.fit(x, Z, c=c)
    assert m.maximum == "verified"
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN + 1e-9
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)
    for age, failed, running in looks:
        at = float(np.ravel(m.ff(float(age), np.zeros((1, 0))))[0])
        assert at == pytest.approx(failed / (failed + running), abs=1e-3)


@pytest.mark.parametrize(
    "fitter",
    [
        sp.WeibullMixtureCure,
        sp.LogNormalMixtureCure,
        sp.GammaPromotionTimeCure,
        sp.WeibullZeroInflated,
        sp.LogNormalZeroInflated,
    ],
    ids=lambda fitter: fitter.name,
)
def test_with_parameters_to_spare_no_fit_is_the_single_best(fitter):
    x, c, Z, best = _looks((5, 1, 2), (8, 2, 2))
    with pytest.raises(NoFiniteMaximumError) as refused:
        fitter.fit(x, Z, c=c)
    said = str(refused.value)
    assert said.startswith("No single best fit: ")
    assert "looked at 2 times" in said and "3 free parameters" in said
    with fit_anyway(), pytest.warns(UserWarning, match="equally well"):
        m = fitter.fit(x, Z, c=c)
    assert m.maximum == "unverified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)


def test_the_equal_fits_are_there():
    """Each value of the share has a Weibull that gives both looks theirs."""
    x, c, Z, best = _looks((5, 1, 2), (8, 2, 2))
    for share in (0.6, 0.8, 0.95):
        m = sp.WeibullMixtureCure.fit(x, Z, c=c, fixed={"lfp_p": share})
        assert m.maximum == "verified"
        assert m.neg_ll() == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize(
    "fitter",
    [sp.WeibullZeroInflated, sp.LogNormalZeroInflated],
    ids=lambda fitter: fitter.name,
)
def test_equal_shares_at_two_ages_are_only_a_limit(fitter):
    """A third had failed by 3, and by 5: no law gives both, and the ever
    steeper ones come as near as asked for."""
    x, c, Z, best = _looks((3, 1, 2), (5, 1, 2), (8, 3, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fitter.fit(x, Z, c=c)
    assert m.neg_ll() == pytest.approx(best, abs=1e-5)
    assert m.maximum == "no finite maximum"

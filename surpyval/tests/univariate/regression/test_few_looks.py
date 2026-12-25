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


def _grouped(*looks):
    """``(x, c, n, Z, neg_ll)`` of looks ``(Z, age, failed, all)``."""
    x = np.repeat([float(age) for _, age, _, _ in looks], 2)
    c = np.tile([-1, 1], len(looks))
    n = np.ravel([(f, every - f) for _, _, f, every in looks])
    Z = np.repeat([np.atleast_1d(z) for z, *_ in looks], 2, axis=0)
    best = -sum(
        f * np.log(f / every) + (every - f) * np.log(1 - f / every)
        for *_, f, every in looks
    )
    return x, c, n, Z, best


def test_a_search_that_ran_off_does_not_hide_the_fit():
    """The search ends at a scale of 3 million, 7 short of the shares; five
    parameters give the five looks theirs."""
    x, c, n, Z, best = _grouped(
        ((0, 0), 5.1, 1, 4),
        ((1, 0), 1.7, 26, 36),
        ((0, 1), 5.1, 4, 31),
        ((0, 1), 10.5, 6, 26),
        ((0, 1), 19.6, 14, 24),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.ZeroInflated(sp.LogNormal).fit(
            x, Z, c=c, n=n, covariates={"mu": [0, 1]}
        )
    assert m.maximum == "verified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)
    shares = [m.ff(5.1, [[0, 0]]), m.ff(1.7, [[1, 0]]), m.ff(10.5, [[0, 1]])]
    np.testing.assert_allclose(
        np.ravel(shares), [1 / 4, 26 / 36, 6 / 26], atol=1e-3
    )


def test_nor_that_there_are_many():
    x, c, n, _, _ = _grouped((0, 1.2, 1, 15), (0, 12.5, 4, 29))
    with pytest.raises(NoFiniteMaximumError, match="^No single best fit: "):
        sp.LogNormalMixtureCure.fit(
            x, np.zeros((4, 0)), c=c, n=n, tl=np.full(4, 0.21)
        )


def test_shares_in_proportion_are_reached_by_a_curve_of_fits():
    """Half as many failed in one group at both ages, so the share that can
    fail is any multiple: the likelihood does not keep increasing."""
    x, c, n, Z, best = _grouped(
        (0, 5, 20, 100), (0, 8, 40, 100), (1, 5, 10, 100), (1, 8, 20, 100)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.MixtureCure(sp.Weibull).fit(
            x, Z, c=c, n=n, covariates={"lfp_p": [0]}
        )
    assert m.maximum == "not proven"
    assert m.neg_ll() == pytest.approx(best, abs=1e-8)


def test_a_last_share_larger_by_a_hair():
    """40,000 of 100,000 by 5, and 40,001 by 8: a steep Weibull gives both."""
    x, c, n, _, best = _grouped(
        (0, 3, 20000, 100000), (0, 5, 40000, 100000), (0, 8, 40001, 100000)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.WeibullMixtureCure.fit(x, np.zeros((6, 0)), c=c, n=n)
    assert m.maximum == "verified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)
    # by hand: 1 - exp(-(5/a)^b) is 1 / 1.000025 of the same at 8 (nearly 1),
    # and 1 - exp(-(3/a)^b) half: (5/3)^b = log(40001) / log(2), near enough
    assert m.params[1] == pytest.approx(
        np.log(np.log(40001) / np.log(2)) / np.log(5 / 3), rel=0.01
    )


def _by_covariate(looks):
    """``(x, c, Z)`` of looks ``(covariate, age, failed, units)``."""
    x = np.concatenate([np.full(m, age) for _, age, _, m in looks])
    c = np.concatenate([[-1] * f + [1] * (m - f) for *_, f, m in looks])
    Z = np.concatenate([np.full((m, 1), z) for z, _, _, m in looks])
    return x, c, Z


@pytest.mark.parametrize(
    "held", [{"alpha": 5.95}, {"beta": 1.4}, {"lfp_p": 0.8}]
)
@pytest.mark.parametrize("at", [(1.18, 1.03), (11.8, 11.65)])
def test_a_held_parameter_and_a_covariate_far_from_0(held, at):
    """With a parameter held the covariates are not centred: coefficients of
    a size for their spread took every start tens away, and the fit said
    that there was no finite maximum."""
    looks = [(at[0], 2.6, 13, 37), (at[0], 14.1, 7, 9), (at[1], 14.7, 1, 15)]
    x, c, Z = _by_covariate(looks)
    fitter = sp.MixtureCure(sp.LogLogistic)
    covariates = {"lfp_p": [0], "alpha": [0], "beta": [0]}
    with pytest.raises(NoFiniteMaximumError, match="No single best fit"):
        fitter.fit(x, Z, c=c, covariates=covariates, fixed=held)


def test_the_one_best_fit_with_a_parameter_held_far_from_0():
    looks = [(60.0, 1.2, 7, 38), (60.0, 1.5, 6, 30), (60.0, 4.2, 4, 19)]
    looks += [(61.0, 1.5, 6, 16), (61.0, 4.2, 11, 28)]
    x, c, Z = _by_covariate(looks)
    w = np.repeat([1.86, 0.46, 2.83, 2.37, 2.39], [m for *_, m in looks])
    m = sp.MixtureCure(sp.Weibull).fit(
        x,
        Z,
        c=c,
        w=w,
        covariates={"lfp_p": [0], "alpha": [0], "beta": [0]},
        fixed={"beta": 0.64},
    )
    assert m.maximum == "verified"
    for z, age, failed, units in looks:
        at = float(np.ravel(m.ff(age, np.array([[z]])))[0])
        assert at == pytest.approx(failed / units, abs=1e-6)

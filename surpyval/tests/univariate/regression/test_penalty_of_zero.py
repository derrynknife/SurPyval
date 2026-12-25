"""A penalty of 0 holds nothing back: a covariate that separates the failures
from the units still running is refused as it is without a penalty.

Such a fit gave a coefficient of -232 with "unverified", or one of 40 with
"not proven" and no warning.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import PH
from surpyval.recurrent import ProportionalIntensityHPP
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _pumps():
    """Forty pumps, half of them with a new seal, of which none failed in
    the 12 months, and the load of each (a number about 0)."""
    rng = np.random.default_rng(3)
    seal = np.repeat([0.0, 1.0], 20)
    load = np.round(rng.normal(size=40), 3)
    life = 10 * rng.weibull(2.0, 40) * np.exp(-0.3 * load)
    c = ((life > 12) | (seal == 1)).astype(int)
    return np.round(np.minimum(life, 12), 3) + 0.01, seal, load, c


X, SEAL, LOAD, C = _pumps()
Z = np.column_stack([SEAL, LOAD])
UNIT = np.arange(40)


def _tvc(fitter):
    return lambda Z, **k: fitter.fit_tvc(UNIT, np.zeros(40), X, C, Z, **k)


def _plain(fitter, **given):
    return lambda Z, **k: fitter.fit(X, Z, c=C, **given, **k)


FITS = {
    "WeibullPH": _plain(sp.WeibullPH),
    "GammaPH": _plain(PH(sp.Gamma)),
    "WeibullAFT": _plain(sp.WeibullAFT),
    "NormalAFT": _plain(sp.NormalAFT),
    "WeibullPO": _plain(sp.WeibullPO),
    "RoystonParmarPH": _plain(sp.RoystonParmarPH),
    "WeibullPH.fit_tvc": _tvc(sp.WeibullPH),
    "WeibullAFT.fit_tvc": _tvc(sp.WeibullAFT),
    "WeibullDistributional": _plain(
        sp.WeibullDistributional, covariates={"alpha": [0, 1]}
    ),
    "WeibullMixtureCure": _plain(
        sp.WeibullMixtureCure, covariates={"lfp_p": [0, 1]}
    ),
    "WeibullFrailty": _plain(sp.WeibullFrailty, groups=UNIT % 10),
    "ProportionalIntensityHPP": lambda Z, **k: ProportionalIntensityHPP.fit(
        X, Z, i=UNIT, c=C, **k
    ),
}


@pytest.mark.parametrize("name", FITS)
def test_a_separated_covariate_that_the_penalty_leaves_alone(name):
    fit = FITS[name]
    with pytest.raises(NoFiniteMaximumError) as plain:
        fit(Z)
    for options in (
        {"penalizer": 0.0},
        {"penalizer": [0.0, 0.1]},
        {"penalizer": [0.0, 0.1], "l1_ratio": 1.0},
    ):
        with pytest.raises(NoFiniteMaximumError) as err:
            fit(Z, **options)
        said = str(err.value)
        assert "coef_0" in said and "coef_1" not in said
        assert "Give it a penalizer above 0" in said
        # the reason is that of the fit without a penalty
        assert said.split("Give it")[0] == str(plain.value).split("Merge")[0]
    # the penalty holds it back
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = fit(Z, penalizer=[0.1, 0.0])
    assert model.maximum == "not proven"
    assert np.all(np.abs(model.penalty.penalizer - [0.1, 0.0]) == 0)
    assert np.all(np.abs(model._penalised_coefficients()[1]) < 5)


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "WeibullPO"])
@pytest.mark.parametrize("late", [False, True])
def test_the_penalised_likelihood_has_no_top_there(name, late):
    """From the best fit with the first coefficient held at any value, a
    larger one is better: the penalty on the other feels nothing of it."""
    fitter = getattr(sp, name)
    tl = np.where(UNIT % 2 == 0, 0.005, 0.0) if late else None
    with pytest.raises(NoFiniteMaximumError, match="coef_0"):
        fitter.fit(X, Z, c=C, tl=tl, penalizer=[0.0, 0.1])
    # (the seal's coefficient shortens life in PH and AFT, not in PO)
    sign = 1.0 if name == "WeibullPO" else -1.0
    best = []
    for held in (4.0, 8.0, 12.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(X, Z, c=C, tl=tl, fixed={"coef_0": sign * held})
        best.append(model.neg_ll())
    assert best[0] > best[1] > best[2]


def test_a_separation_that_needs_the_penalised_column_is_fitted():
    """Neither column separates alone; the two together do, and the
    direction costs a penalty: there is a best fit, and it is found."""
    x = np.array([2.0, 3, 5, 6, 8, 9, 9, 9, 9, 9])
    c = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    a = np.array([0.0, 1, 0, 2, 1, 1, 0, 2, 3, 2])
    b = np.array([0.0, -1, 0, -2, -1, 0, 1, -1, -2, -1])
    both = np.column_stack([a, b])  # a + b is 0 where one failed, 1 elsewhere
    assert set((a + b)[c == 0]) == {0.0} and set((a + b)[c == 1]) == {1.0}
    with pytest.raises(NoFiniteMaximumError):
        sp.WeibullPH.fit(x, both, c=c)
    with pytest.raises(NoFiniteMaximumError):
        sp.WeibullPH.fit(x, both, c=c, penalizer=0.0)
    model = sp.WeibullPH.fit(
        x, both, c=c, penalizer=[0.0, 0.2], standardise=False
    )
    assert model.maximum == "not proven"

    def objective(p):
        alpha, beta, g, h = p
        z = g * a + h * b
        log_h = np.log(beta / alpha) + (beta - 1) * np.log(x / alpha) + z
        ll = np.sum(
            np.where(c == 0, log_h, 0.0) - (x / alpha) ** beta * np.exp(z)
        )
        return -ll / x.size + 0.2 * h**2 / 2

    best = np.asarray(model.params, dtype=float)
    for j in range(4):
        for step in (-1e-3, 1e-3):
            near = best.copy()
            near[j] += step
            assert objective(near) > objective(best)


def test_where_a_fit_is_wanted_all_the_same():
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("WeibullPH", "WeibullMixtureCure"):
            model = FITS[name](Z, penalizer=[0.0, 0.1])
            assert abs(model._penalised_coefficients()[1][0]) > 10


def test_the_adaptive_lasso_says_what_to_start_from():
    """Its weights are those of the fit without a penalty, unless others are
    given."""
    path = {"n_penalties": 3, "l1_ratio": 1.0}
    for fitter in (sp.WeibullPH, sp.CoxPH):
        with pytest.raises(NoFiniteMaximumError) as err:
            sp.penalty_path(fitter.fit, X, Z, c=C, adaptive=True, **path)
        said = str(err.value)
        assert "Give a ridge fit instead, adaptive=fit(" in said
        assert "penalizer above 0" not in said
        ridge = fitter.fit(X, Z, c=C, penalizer=0.1)
        sp.penalty_path(fitter.fit, X, Z, c=C, adaptive=ridge, **path)

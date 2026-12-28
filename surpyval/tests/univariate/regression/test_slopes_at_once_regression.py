"""A regression's likelihood at many parameter vectors together
(``regression._many_at_once``) is its fitter's at each alone, to the bit,
and so are the likelihood-ratio bounds found with it."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _likelihood_ratio as searches
from surpyval.univariate.regression._many_at_once import neg_ll_many

FITTERS = {
    "WeibullPH": sp.WeibullPH,
    "GompertzPH": sp.PH(sp.Gompertz),
    "LogNormalPH": sp.PH(sp.LogNormal),
    "ExpoWeibullPH": sp.PH(sp.ExpoWeibull),
    "WeibullAFT": sp.WeibullAFT,
    "LogNormalAFT": sp.AFT(sp.LogNormal),
    "GammaAFT": sp.AFT(sp.Gamma),
    "ExpoWeibullAFT": sp.AFT(sp.ExpoWeibull),
    "WeibullDistributional": sp.WeibullDistributional,
    "LogNormalDistributional": sp.LogNormalDistributional,
    "WeibullMixtureCure": sp.WeibullMixtureCure,
    "LogNormalMixtureCure": sp.LogNormalMixtureCure,
    "WeibullPromotionTime": sp.PromotionTimeCure(sp.Weibull),
}


def hexes(values):
    return [float(v).hex() for v in np.ravel(values)]


def data_of(n, seed):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n)])
    x = 10 * rng.weibull(1.5, n) * np.exp(-0.4 * Z[:, 0])
    return x, Z, (rng.random(n) < 0.3).astype(int), rng.integers(1, 3, n)


def fitted(name, n=40, seed=1):
    x, Z, c, weight = data_of(n, seed)
    if "Cure" in name or "Promotion" in name:
        # (a third never fail, and are seen to 60)
        never = np.arange(n) % 3 == 0
        x, c = np.where(never, 60.0, x), np.where(never, 1, c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FITTERS[name].fit(x, Z, c=c, n=weight)


@pytest.mark.parametrize("name", FITTERS)
def test_many_parameters_together_give_what_each_gives_alone(name):
    model = fitted(name)
    fitter, data = model.model, model.data
    many = neg_ll_many(fitter, data)
    rng = np.random.default_rng(20261228)
    best = np.asarray(model.params, dtype=float)
    given = {}
    for spread in (1e-5, 0.05, 1.0, 8.0):
        thetas = best * np.exp(spread * rng.normal(size=(200, best.size)))
        if name.endswith("Cure"):
            share = list(model.parameter_names).index("lfp_p")
            thetas[:, share] = np.minimum(thetas[:, share], 1.0)
        together = [
            v for i in range(0, 200, 8) for v in many(thetas[i : i + 8])
        ]
        given[spread] = np.mean([v is not None for v in together])
        with np.errstate(all="ignore"):
            for theta, value in zip(thetas, together):
                if value is not None:
                    alone = float(fitter.neg_ll(data, *theta))
                    assert value.hex() == alone.hex(), theta
    # (near the estimate nothing is left to be asked for alone)
    assert given[1e-5] == given[0.05] == 1.0


@pytest.mark.parametrize("name", ["GammaAFT", "WeibullDistributional"])
def test_the_bounds_are_those_of_one_after_the_other(name, monkeypatch):
    problem = searches.RegressionProblem
    plain = problem.neg_ll_many
    asked = []

    def counted(self, thetas):
        asked.append(len(thetas))
        return plain(self, thetas)

    def bounds():
        model = fitted(name)
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            found = [
                model.param_cb(model.parameter_names[-1], method="lr"),
                model.cb([5.0], [[0.2, 1.0]], on="sf", method="lr"),
            ]
        return [hexes(v) for v in found], [str(w.message) for w in told]

    monkeypatch.setattr(problem, "neg_ll_many", counted)
    together = bounds()
    monkeypatch.setattr(problem, "gives_many", lambda self: False)
    taken = len(asked)
    assert bounds() == together
    assert len(asked) == taken > 0

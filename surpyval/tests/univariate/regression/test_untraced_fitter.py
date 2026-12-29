"""The likelihood without autograd's looks at each operation, and without the
distribution's at each call (``regression._untraced_fitter``), is the
fitter's to the bit, wherever it is asked for."""

import pickle
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression._untraced_fitter import untraced

FITTERS = {
    "WeibullPH": sp.WeibullPH,
    "GumbelPH": sp.GumbelPH,
    "GompertzPH": sp.PH(sp.Gompertz),
    "GammaPH": sp.PH(sp.Gamma),
    "DiscreteWeibullPH": sp.PH(sp.DiscreteWeibull),
    "WeibullPO": sp.WeibullPO,
    "NormalPO": sp.PO(sp.Normal),
    "LogNormalPO": sp.PO(sp.LogNormal),
    "WeibullAFT": sp.WeibullAFT,
    "GammaAFT": sp.AFT(sp.Gamma),
    "NormalAFT": sp.AFT(sp.Normal),
    "WeibullAH": sp.AH(sp.Weibull),
    "Weibull life": sp.AcceleratedLife(
        sp.Weibull, sp.life_models.GeneralLogLinear
    ),
    "Gamma life": sp.AcceleratedLife(
        sp.Gamma, sp.life_models.GeneralLogLinear
    ),
    "WeibullDistributional": sp.WeibullDistributional,
    "WeibullMixtureCure": sp.WeibullMixtureCure,
    "GammaPromotionTime": sp.PromotionTimeCure(sp.Gamma),
}


def _fit(name, kind):
    rng = np.random.default_rng(4)
    n = 36
    Z = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n)])
    x = 10 * rng.weibull(1.5, n) * np.exp(-0.2 * Z[:, 0]) + 0.1
    c, more = (rng.random(n) < 0.3).astype(int), {}
    if "Cure" in name or "Promotion" in name:
        # (a third never fail, and are seen to 60)
        never = np.arange(n) % 3 == 0
        x, c = np.where(never, 60.0, x), np.where(never, 1, c)
    if name == "DiscreteWeibullPH":
        x = np.ceil(x)
    elif kind == "late":
        more = {"tl": np.where(np.arange(n) % 3 == 0, 0.0, 0.3 * x)}
    elif kind == "window":
        more = {"tl": 0.2 * x, "tr": np.maximum(60.0, 1.1 * x)}
    elif kind == "looked":
        c = np.where((np.arange(n) % 4 == 1) & (x < 60), -1, c)
        c = np.where((np.arange(n) % 4 == 2) & (x < 60), 2, c)
        x = np.column_stack([x, np.where(c == 2, 1.4 * x, x)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FITTERS[name].fit(x, Z=Z, c=c, **more)


@pytest.mark.parametrize("kind", ["seen", "late", "looked", "window"])
@pytest.mark.parametrize("name", FITTERS)
def test_the_likelihood_is_the_same_to_the_bit(name, kind):
    model = _fit(name, kind)
    fitter, data = model.model, model.data
    before = dict(vars(fitter))
    quick = untraced(fitter, data)
    assert vars(fitter) == before
    best = np.nan_to_num(np.asarray(model.params, dtype=float))
    rng = np.random.default_rng(20261228)
    with np.errstate(all="ignore"):
        for spread in (0.0, 1e-3, 0.3, 2.0, 8.0, 40.0):
            for _ in range(40):
                theta = best * np.exp(spread * rng.normal(size=best.size))
                if name == "WeibullMixtureCure":
                    theta[2] = min(theta[2], 1.0)
                there = float(fitter.neg_ll(data, *theta))
                assert float(quick.neg_ll(data, *theta)).hex() == there.hex()


def test_a_likelihood_that_differentiates_by_itself():
    """Given windows with next to no chance it takes slopes in the ages: it
    was a nan here."""
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(60, 1))
    x = 10 * rng.weibull(1.5, 60) + 0.1
    model = sp.PO(sp.LogNormal).fit(x, Z=Z, tr=np.full(60, 60.0), tl=0.2 * x)
    theta = (454.1945558243579, 0.0058411681429329405, -0.10340036365000564)
    there = float(model.model.neg_ll(model.data, *theta))
    assert np.isfinite(there)
    quick = untraced(model.model, model.data)
    assert float(quick.neg_ll(model.data, *theta)) == there


def test_a_link_of_the_users_own():
    def phi(Z, *params):
        return 1.0 + params[0] * np.asarray(Z)[:, 0] ** 2

    fitter = sp.ProportionalHazardsFitter(
        "Own", sp.Weibull, phi, "1 + b z^2", ((0, None),), {"b": 0}
    )
    model = _fit("WeibullPH", "seen")
    quick = untraced(fitter, model.data)
    theta = (9.0, 1.4, 0.3)
    ours = float(quick.neg_ll(model.data, *theta))
    assert ours == float(fitter.neg_ll(model.data, *theta))


def test_a_likelihood_put_in_its_place_is_asked(monkeypatch):
    """One that a test, or a user, gives the fitter."""
    model = _fit("WeibullPO", "seen")
    monkeypatch.setattr(model.model, "neg_ll", lambda data, *p: 7.0)
    assert lr_search(model, True).neg_ll(np.asarray(model.params)) == 7.0


def test_a_function_replaced_for_a_while_is_not_kept(monkeypatch):
    """The copies of one fitter are not those of the next."""
    from surpyval.univariate.regression import _likelihood

    model = _fit("WeibullPH", "window")
    theta = np.asarray(model.params, dtype=float)
    there = float(model.model.neg_ll(model.data, *theta))
    with monkeypatch.context() as patch:
        patch.setattr(
            _likelihood, "truncation_log_mass", lambda *a: np.zeros(1)
        )
        for_a_while = untraced(model.model, model.data)
        assert float(for_a_while.neg_ll(model.data, *theta)) != there
    after = untraced(model.model, model.data)
    assert float(after.neg_ll(model.data, *theta)) == there


def test_a_model_pickles_after_a_bound():
    model = _fit("WeibullPO", "seen")
    ends = model.param_cb("coef_0", method="lr")
    again = pickle.loads(pickle.dumps(model))
    assert again.param_cb("coef_0", method="lr").tolist() == ends.tolist()

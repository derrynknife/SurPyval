"""``param_cb`` on a coefficient the fit aliased checks what the asked
method checks on an estimated one, before it answers ``nan`` (#1985).

The aliased answer used to come first, so an ``n_boot`` of 0, -3 or 2.5
was refused on an estimated coefficient and answered with ``nan`` on an
aliased one. The models of the issue are here, by name and, where the
model bounds every coefficient at once (``name=None``), as a table; every
registered regression runs the same check in
``conformance/test_aliasing.py``.
"""

import functools
import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.recurrent import (
    CrowAMSAA,
    PanelCountRegression,
    ProportionalIntensityHPP,
    ProportionalIntensityNHPP,
)


def _survival():
    rng = np.random.default_rng(3)
    z, w = rng.normal(size=(2, 80))
    x = np.exp(1.0 + 0.5 * z + rng.normal(scale=0.5, size=80))
    c = (rng.uniform(size=80) < 0.2).astype(int)
    return x, c, z, w


def _aft(fitter):
    x, c, z, _ = _survival()
    return fitter.fit(x=x, Z=np.c_[z, z], c=c)


def _cox_aalen():
    x, c, z, w = _survival()
    return surv.CoxAalen.fit(x=x, Z=np.c_[w, z, z], c=c, additive=[0])


def _intensity(fitter, **options):
    x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 5, 18, 30, 50, 60.0]
    i = [1] * 6 + [2] * 5 + [3] * 5
    c = np.zeros(16, int)
    c[[5, 10, 15]] = 1
    z = np.array([0.0] * 6 + [1.0] * 5 + [0.5] * 5)
    return fitter.fit(x, np.c_[z, z], i=i, c=c, **options)


def _panel_count():
    x = [2, 5, 9, 3, 8, 4, 6, 10, 3, 7, 6, 9]
    n = [1, 0, 2, 1, 2, 0, 2, 1, 0, 1, 2, 1]
    i = [1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5]
    z = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1.0])
    return PanelCountRegression.fit(x, np.c_[z, z], n, i=i)


def _binomial():
    x = np.arange(8.0)
    return surv.BinomialRegression.fit(
        [0, 0, 1, 2, 2, 3, 4, 5], [8] * 8, np.c_[x, x]
    )


#: Each model: its fit with the last coefficient aliased and the one before
#: it estimated, the arguments ``param_cb`` needs, the methods that take
#: ``n_boot``, and whether it bounds every coefficient at ``name=None``.
MODELS = {
    "BuckleyJames": (
        lambda: _aft(surv.BuckleyJames),
        {},
        ("bootstrap",),
        True,
    ),
    "RankAFT": (lambda: _aft(surv.RankAFT), {}, ("bootstrap",), True),
    "CoxAalen": (_cox_aalen, {}, ("bootstrap",), True),
    "QuantileRegression": (
        lambda: _aft(surv.QuantileRegression),
        {"tau": 0.4},
        ("bootstrap",),
        True,
    ),
    "ProportionalIntensityHPP": (
        lambda: _intensity(ProportionalIntensityHPP),
        {},
        ("bootstrap", "bca", "parametric_bootstrap"),
        False,
    ),
    "ProportionalIntensityNHPP": (
        lambda: _intensity(ProportionalIntensityNHPP, baseline=CrowAMSAA),
        {},
        ("bootstrap", "bca", "parametric_bootstrap"),
        False,
    ),
    "PanelCountRegression": (_panel_count, {}, ("bootstrap",), False),
    "BinomialRegression": (_binomial, {}, ("parametric_bootstrap",), False),
}


@functools.cache
def _fit(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = MODELS[model][0]()
    names = getattr(fit, "parameter_names", ["coef_0", "coef_1"])
    return fit, names[-2], names[-1]


def _refusal(call):
    """The refusal's type and message; no warning comes with it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises((TypeError, ValueError)) as error:
            call()
    return error.type, str(error.value)


@pytest.mark.parametrize("n_boot", [0, -3, 2.5])
@pytest.mark.parametrize(
    "model, method",
    [(m, method) for m, entry in MODELS.items() for method in entry[2]],
)
def test_a_bad_n_boot_is_refused_on_an_aliased_coefficient(
    model, method, n_boot
):
    fit, estimated, aliased = _fit(model)
    kwargs = {**MODELS[model][1], "method": method, "n_boot": n_boot}
    kind, text = _refusal(lambda: fit.param_cb(estimated, **kwargs))
    assert kind is ValueError and "n_boot" in text
    names = [aliased] + ([None] if MODELS[model][3] else [])
    for name in names:
        got = _refusal(lambda name=name: fit.param_cb(name, **kwargs))
        assert got == (kind, text), name


@pytest.mark.parametrize("seed", [-1, "one"])
@pytest.mark.parametrize(
    "model, method",
    [(m, method) for m, entry in MODELS.items() for method in entry[2]],
)
def test_a_bad_seed_is_refused_on_an_aliased_coefficient(model, method, seed):
    fit, estimated, aliased = _fit(model)
    kwargs = {**MODELS[model][1], "method": method, "n_boot": 4}
    kwargs["random_state"] = seed
    want = _refusal(lambda: fit.param_cb(estimated, **kwargs))
    assert _refusal(lambda: fit.param_cb(aliased, **kwargs)) == want


@pytest.mark.parametrize(
    "model, method",
    [(m, method) for m, entry in MODELS.items() for method in entry[2]],
)
def test_a_good_n_boot_is_answered_with_no_refit(model, method):
    """``nan``, with the one warning, and nothing drawn: the global
    generator, which ``random_state=None`` seeds from, is where it was."""
    fit, _, aliased = _fit(model)
    np.random.seed(1)
    before = np.random.get_state()
    with pytest.warns(UserWarning, match="was not estimated") as caught:
        got = fit.param_cb(
            aliased, method=method, n_boot=4, **MODELS[model][1]
        )
    assert len(caught) == 1
    assert np.shape(got) == (2,) and np.isnan(got).all()
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2] == after[2]


def test_options_the_wald_bound_does_not_take_are_refused():
    """``CoxAalen``'s Wald bound refuses ``n_boot`` and ``random_state``."""
    fit, estimated, aliased = _fit("CoxAalen")
    for kwargs in ({"n_boot": 50}, {"random_state": 1}):
        want = _refusal(
            lambda kwargs=kwargs: fit.param_cb(estimated, **kwargs)
        )
        got = _refusal(lambda kwargs=kwargs: fit.param_cb(aliased, **kwargs))
        assert got == want and "method='bootstrap'" in got[1]


def test_cluster_labels_that_do_not_fit_are_refused():
    x, c, z, _ = _survival()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = surv.WeibullPH.fit(x=x, Z=np.c_[z, z], c=c)
    estimated, aliased = fit.parameter_names[-2:]
    kwargs = {"robust": True, "cluster": [1, 2]}
    want = _refusal(lambda: fit.param_cb(estimated, **kwargs))
    assert "`cluster` must have one label per row" in want[1]
    assert _refusal(lambda: fit.param_cb(aliased, **kwargs)) == want


@pytest.mark.parametrize("method", ["lr", "bootstrap", "bca"])
def test_data_a_restored_model_does_not_keep_are_asked_for(method):
    """A bound that needs the data is refused on a restored model."""
    x, c, z, _ = _survival()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = surv.CoxMixedEffects.fit(
            x, np.c_[z, z], c=c, groups=np.arange(80) % 8
        )
        restored = type(fit).from_dict(fit.to_dict())
    estimated, aliased = fit.parameter_names[-2:]
    want = _refusal(lambda: restored.param_cb(estimated, method=method))
    assert "does not keep" in want[1]
    assert _refusal(lambda: restored.param_cb(aliased, method=method)) == want

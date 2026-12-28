"""The ceilings of the Gamma, Beta, Gompertz and InverseGaussian are about one
likelihood: rows without windows (late entry for the Gompertz), every parameter
free or one held, and counts or weights. A fit of anything else must not be
called the maximum by them. Seeds were fixed before the first run."""

import importlib
import warnings

import numpy as np
import pytest

import surpyval as sp

FAMILIES = {
    "Gamma": "gamma_proof",
    "Beta": "beta_proof",
    "Gompertz": "gompertz_proof",
    "InverseGaussian": "inverse_gaussian_proof",
}
C = np.array([0, 0, 1, 1, 1, -1, 1, 0, 1, -1, 1, 1])


def ages(family):
    rng = np.random.default_rng([20261226, 19])
    x = np.round(rng.gamma(2.5, 2, C.size) + 0.3, 2)
    return x / 30 if family == "Beta" else x


def quiet_fit(family, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, family).fit(*args, **kwargs)


@pytest.fixture(params=FAMILIES)
def family(request, monkeypatch):
    """A family whose ceiling, where one is asked for, says "at the maximum"
    of any data that it reads."""
    module = importlib.import_module(
        f"surpyval.univariate.parametric.fitters.{FAMILIES[request.param]}"
    )
    monkeypatch.setattr(module, "above_the_fit", lambda *_, **__: 0.0)
    return request.param


@pytest.mark.parametrize("option", ["offset", "lfp", "zi"])
def test_an_option(family, option):
    x, c = ages(family), C
    if option == "offset" and family == "Beta":
        pytest.skip("a Beta takes no offset")
    if option == "zi":
        x, c = np.append(0, x), np.append(0, c)
    model = quiet_fit(family, x, c, **{option: True})
    assert model.maximum != "verified"
    assert model.maximum_check().status not in ("proven", "peak")


@pytest.mark.parametrize("window", ["tl", "tr"])
def test_a_window(family, window):
    x = ages(family)
    window = (
        dict(tl=0.05 * x.min()) if window == "tl" else dict(tr=1.05 * x.max())
    )
    data = sp.SurpyvalData(x, C, **window)
    model = quiet_fit(family, data)
    late = "tl" in window and family == "Gompertz"
    assert (model.maximum == "verified") == late
    # (a Beta's by a cover of its own: proofs/truncated, Theorem 18)
    late |= "tl" in window and family == "Beta"
    assert (model.maximum_check().status == "proven") == late


def test_a_known_hazard_ratio(family):
    model = quiet_fit(family, ages(family), C, hr=2.0)
    assert model.maximum != "verified"
    assert model.maximum_check().status != "proven"


def test_another_measure(family):
    x = ages(family)
    model = quiet_fit(family, x, how="MSE")
    assert model.maximum != "verified"
    assert model.maximum_check().status != "proven"


@pytest.mark.parametrize("held", [None, 0, 1])
@pytest.mark.parametrize("name", FAMILIES)
def test_weights_are_those_of_the_likelihood(name, held):
    """The weights, scaled to sum to the units, are the counts of the
    likelihood: the fit is the best by them, and not by the counts alone."""
    rng = np.random.default_rng([20261226, 20])
    # (the younger half counts for much more)
    x = ages(name)
    w = np.where(x < np.median(x), 5.0, 0.5) + rng.uniform(0, 0.3, C.size)
    # (with more units running an InverseGaussian has no maximum)
    c = np.array([0, 0, 1, 0, 1, -1, 0, 0, 1, -1, 0, 0])
    dist = getattr(sp, name)
    fixed = {} if held is None else {dist.parameter_names[held]: 1.2}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = dist.fit(sp.SurpyvalData(x, c, w=w), fixed=fixed or None)

    def value(params, weights):
        terms = np.where(c == 0, dist.log_df(x, *params), 0)
        terms = np.where(c == 1, dist.log_sf(x, *params), terms)
        terms = np.where(c == -1, dist.log_ff(x, *params), terms)
        return float(terms @ weights)

    assert model.maximum == "verified"
    best, params = value(model.params, w), np.asarray(model.params)
    better_by_counts = False
    for step in np.geomspace(1e-3, 1, 400):
        way = rng.normal(0, step, 2)
        if held is not None:
            way[held] = 0
        near = params * np.exp(way)
        assert not value(near, w) > best + model.maximum_gap + 1e-9
        ones = np.ones(C.size)
        better_by_counts |= value(near, ones) > value(params, ones) + 1e-3
    assert better_by_counts

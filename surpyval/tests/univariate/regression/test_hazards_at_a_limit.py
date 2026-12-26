"""A proportional hazards fitter of the user's own, on data that want a
coefficient past the limit that it gives (``phi_bounds``): the fit is the best
of the values allowed, and says so (#2352). It said that the coefficient grew
without bound."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi

# Every unit with a covariate of 1 failed, before any other
X = [1, 2, 3, 4, 5, 6, 7, 8]
Z = np.repeat([1.0, 0.0], 4)[:, None]
C = [0] * 4 + [1] * 4


def _ratio(Z, *params):
    return anp.exp(anp.dot(Z, anp.array(params)))


def _excess(Z, *params):
    return 1.0 + anp.dot(Z, anp.array(params))


def _fit(dist, phi, limits):
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        dist,
        phi,
        "mine",
        phi_bounds=lambda Z: (limits,) * Z.shape[1],
        phi_param_map=lambda Z: {f"beta_{i}": i for i in range(Z.shape[1])},
        phi_init=lambda Z: np.full(Z.shape[1], 0.1),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(X, Z=Z, c=C)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("dist", ["Weibull", "Exponential", "LogNormal"])
@pytest.mark.parametrize(
    "phi, limits, said",
    [
        (_ratio, (-2, 2), "beta_0 <= 2"),
        (_ratio, (None, 3), "beta_0 <= 3"),
        (_excess, (0, 5), "beta_0 <= 5"),
        # (this one was refused before the search)
        (LogLinearPhi.phi, (-2, 2), "beta_0 <= 2"),
    ],
)
def test_a_coefficient_at_its_limit_is_the_best_allowed(
    dist, phi, limits, said
):
    model, messages = _fit(getattr(sp, dist), phi, limits)
    (message,) = messages
    assert f"ends on a bound you gave: {said} (phi_bounds" in message
    assert model.maximum == "not proven"
    limit = float(said.split()[-1])
    assert model.params[-1] == pytest.approx(limit, abs=1e-4)

    def best_at(beta):
        def neg_ll(p):
            with np.errstate(all="ignore"):
                own = [
                    np.exp(v) if low == 0 else v
                    for v, (low, _) in zip(p, model.distribution.bounds)
                ]
                return model.model.neg_ll(model.data, *own, beta)

        start = [
            np.log(v) if low == 0 else v
            for v, (low, _) in zip(model.params, model.distribution.bounds)
        ]
        how = {"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000}
        return -minimize(neg_ll, start, method="Nelder-Mead", options=how).fun

    assert -model.neg_ll() == pytest.approx(best_at(limit), abs=1e-4)
    assert best_at(limit - 0.1) < best_at(limit)
    # what it says to use, and what it says there is not
    low, high = model.param_cb("beta_0", method="lr")
    assert low < high == pytest.approx(limit, abs=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.all(np.isnan(model.standard_errors()))


@pytest.mark.parametrize("dist", ["Weibull", "Exponential", "Rayleigh"])
@pytest.mark.parametrize("limit", [0.5, 1.0])
def test_the_best_beyond_a_limit(dist, limit):
    """The proof of a fit steps to the best of all values, which the limits
    leave out: with the package's own link the fit failed there."""
    x = [1, 2, 3, 4, 6, 5, 8, 9, 12, 15]
    Z = np.repeat([1.0, 0.0], 5)[:, None]

    def fit(phi):
        fitter = sp.ProportionalHazardsFitter(
            "limited",
            getattr(sp, dist),
            phi,
            "mine",
            phi_bounds=((-1, limit),),
            phi_param_map={"beta_0": 0},
            phi_init=lambda Z: np.zeros(1),
        )
        with pytest.warns(UserWarning, match="ends on a bound you gave"):
            return fitter.fit(x, Z=Z)

    own, other = fit(LogLinearPhi.phi), fit(_ratio)
    assert own.maximum == other.maximum == "not proven"
    assert own.params[-1] == pytest.approx(limit, abs=1e-4)
    np.testing.assert_allclose(own.params, other.params, rtol=1e-4)


def test_without_a_limit_it_still_has_none():
    model, messages = _fit(sp.Weibull, _ratio, (None, None))
    assert model.maximum == "no finite maximum"
    assert "grow without bound" in messages[0]


def test_a_limit_that_is_not_reached_says_nothing():
    def fit(limits):
        fitter = sp.ProportionalHazardsFitter(
            "limited",
            sp.Weibull,
            _ratio,
            "mine",
            phi_bounds=(limits,),
            phi_param_map={"beta_0": 0},
            phi_init=lambda Z: np.zeros(1),
        )
        return fitter.fit(X, Z=np.tile([0.0, 1.0], 4)[:, None])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside, free = fit((-5, 5)), fit((None, None))
    assert inside.maximum == free.maximum == "not proven"
    np.testing.assert_allclose(inside.params, free.params, rtol=1e-4)
    np.testing.assert_allclose(
        inside.standard_errors(), free.standard_errors(), rtol=1e-3
    )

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
    assert model.params[-1] == limit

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

    assert -model.neg_ll() == pytest.approx(best_at(limit), abs=1e-6)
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
    assert own.params[-1] == other.params[-1] == limit
    np.testing.assert_allclose(own.params, other.params, rtol=1e-4)


LATER = [2, 3, 4, 5, 6, 8, 9, 12], np.array([1.0, 1, 0, 1, 0, 0, 1, 0])


def _between(dist, limits, size, phi=LogLinearPhi.phi):
    """The fit of ``LATER`` with the covariate in units of one over ``size``,
    and what it said."""
    x, Z = LATER
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        dist,
        phi,
        "mine",
        phi_bounds=(tuple(limit / size for limit in limits),),
        phi_param_map={"beta_0": 0},
        phi_init=lambda Z: np.zeros(1),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z=(Z * size)[:, None])
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("phi", [LogLinearPhi.phi, _ratio])
@pytest.mark.parametrize("dist", ["Exponential", "Weibull", "LogNormal"])
def test_the_units_of_the_covariate_change_nothing(dist, phi):
    """Limits that hold the best between them, and that leave it out, with a
    covariate of a thousandth or a hundred thousand: a distance of 1e-4 is
    all there is between limits of 4e-5."""
    dist = getattr(sp, dist)
    x, Z = LATER
    free = sp.PH(dist).fit(x, Z=Z[:, None])
    for size in (1e-3, 1.0, 1e5):
        for limits in ((-1.0, 1.0), (-4.0, 4.0), (-400.0, 400.0)):
            model, messages = _between(dist, limits, size, phi)
            assert not messages and model.maximum in ("verified", "not proven")
            assert model.neg_ll() == pytest.approx(free.neg_ll(), abs=1e-7)
            assert model.params[-1] * size == pytest.approx(
                free.params[-1], rel=1e-3
            )
        at = _between(dist, (-0.1, 0.1), 1.0, phi)[0]
        model, (message,) = _between(dist, (-0.1, 0.1), size, phi)
        assert "ends on a bound you gave: beta_0 <= " in message
        assert model.params[-1] == 0.1 / size
        assert model.neg_ll() == pytest.approx(at.neg_ll(), abs=1e-8)


def test_a_best_just_inside_a_limit_is_not_on_it():
    """Off the limit alone the likelihood falls, and rises with the baseline
    moved too."""
    x, Z = LATER
    best = sp.PH(sp.Weibull).fit(x, Z=Z[:, None])
    for more, on in ((1.003, False), (0.997, True)):
        limit = best.params[-1] * more
        model, messages = _between(sp.Weibull, (-limit, limit), 1.0)
        assert bool(messages) == on
        if not on:
            assert model.neg_ll() == pytest.approx(best.neg_ll(), abs=1e-7)


def test_a_bootstrap_of_a_fit_on_its_limit():
    """Its refits start on the limit, where the log of the distance is minus
    infinity."""
    model, _ = _fit(sp.Weibull, _ratio, (-2, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.param_cb(
            "alpha", method="bootstrap", n_boot=25, random_state=1
        )
        beta = model.param_cb(
            "beta_0", method="bootstrap", n_boot=25, random_state=1
        )
    assert 0 < low < model.params[0] < high < np.inf
    assert -2 <= beta[0] <= beta[1] <= 2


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


def test_a_baseline_a_long_way_off():
    """The first search ends with a scale of 594, and the best allowed has
    one of about 60: too far for steps of a fixed length, and the fit said
    that it had no finite maximum."""
    x = [0.129, 4.718, 1.381, 1.35, 1701.705, 16.697, 95.483, 0.635]
    c = [1, 1, 1, 0, 0, 0, 0, 1]
    z0 = [-3530, -83431, 147499, -9975, -99096, -100089, -126509, 49519]
    z1 = [
        -0.0543,
        -0.0451,
        -0.0317,
        -0.0049,
        -0.1194,
        0.0733,
        -0.0445,
        -0.0051,
    ]
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        sp.Rayleigh,
        LogLinearPhi.phi,
        "mine",
        phi_bounds=((-7.35e-5, 7.35e-5), (None, 0.337)),
        phi_param_map={"beta_0": 0, "beta_1": 1},
        phi_init=lambda Z: np.zeros(2),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z=np.c_[z0, z1], c=c)

    def neg_ll(v):
        return fitter.neg_ll(model.data, np.exp(v[0]), v[1] * 1e-5, v[2])

    best = minimize(
        neg_ll,
        [4.0, 0.0, 0.0],
        method="L-BFGS-B",
        bounds=[(None, None), (-7.35, 7.35), (None, 0.337)],
    )
    assert model.neg_ll() <= best.fun + 1e-6
    assert model.params[2] == 0.337
    assert model.maximum != "no finite maximum"
    assert any("beta_1 <= 0.337" in str(w.message) for w in caught)

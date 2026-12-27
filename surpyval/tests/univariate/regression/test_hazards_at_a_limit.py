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
from surpyval.univariate.regression._user_bounds import (
    best_within,
    near_a_limit,
    off_the_limits,
)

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


@pytest.mark.parametrize("phi", [LogLinearPhi.phi, _ratio])
@pytest.mark.parametrize("dist", ["Exponential", "Weibull", "LogNormal"])
@pytest.mark.parametrize("limit, size", [(1e6, 1e-3), (1e8, 1.0)])
def test_limits_that_are_very_wide(dist, phi, limit, size):
    """By the log of the distance from a limit 1e8 off the search cannot tell
    a peak from a slope: it said "unverified", up to 0.27 below the best."""
    dist = getattr(sp, dist)
    x, Z = LATER
    free = sp.PH(dist).fit(x, Z=Z[:, None])
    model, messages = _between(dist, (-limit, limit), size, phi)
    assert not messages and model.maximum in ("verified", "not proven")
    assert model.neg_ll() == pytest.approx(free.neg_ll(), abs=1e-7)
    assert np.all(np.isfinite(model.standard_errors()))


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


@pytest.mark.parametrize("by", [1e-6, 1e2, 1e3, 1e6])
@pytest.mark.parametrize("phi", [_ratio, LogLinearPhi.phi])
def test_the_unit_of_the_ages_changes_nothing(phi, by):
    """Of a scale in hours the standard error is a large number, and no sign
    that the likelihood is level."""

    def fit(by):
        fitter = sp.ProportionalHazardsFitter(
            "limited",
            sp.Weibull,
            phi,
            "mine",
            phi_bounds=((-1, 0.2),),
            phi_param_map={"beta_0": 0},
            phi_init=lambda Z: np.zeros(1),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = np.array([2, 3, 4, 5, 6, 8, 9, 12]) * by
            z = np.array([[1, 1, 0, 1, 0, 0, 1, 0.0]]).T
            model = fitter.fit(x, Z=z)
        return model, [str(w.message) for w in caught]

    (model, said), (one, _) = fit(by), fit(1.0)
    assert len(said) == 1 and "ends on a bound you gave" in said[0]
    assert model.maximum == one.maximum
    np.testing.assert_allclose(
        model.params, one.params * [by, 1, 1], rtol=1e-5
    )


def test_a_best_just_inside_a_limit_at_minus_400():
    x = [3.368, 21.116, 8.416, 6.538, 10.347, 1.56, 1.843, 3.988, 13.277]
    x += [16.862, 7.008, 9.775, 1.061, 7.502, 9.066, 12.027, 8.918, 8.51]
    x += [10.296, 8.965, 21.195, 13.598, 7.779, 5.104, 22.738, 3.452]
    x += [10.391, 5.318, 4.479, 7.004, 1.888, 16.359, 2.987, 11.181]
    x += [13.884, 18.145, 18.508, 9.198, 22.488, 10.608, 2.895, 11.477]
    c = np.zeros(42, dtype=int)
    c[[3, 6, 9, 10, 15, 16, 17, 18, 21, 22, 23, 27, 30, 31]] = 1
    u = [-0.046914, 0.513954, -0.562489, 0.268654, 0.868074, -0.14608]
    u += [-0.158628, 0.042716, 0.044671, 0.851371, -0.627444, 0.095406]
    u += [0.396036, 0.694096, -0.510214, -0.513498, 0.577393, -0.471642]
    u += [-0.570282, -1.054754, -0.118682, 0.570271, -0.849505, -0.233757]
    u += [0.583604, -0.83782, 0.642124, 0.593494, -0.304072, -0.415428]
    u += [-1.418535, 0.992521, -0.056715, 1.216001, 0.930078, -0.858487]
    u += [-0.264386, -0.202325, 0.726962, -0.4157, 0.518196, -0.22463]
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        sp.Weibull,
        LogLinearPhi.phi,
        "mine",
        phi_bounds=((-400, 400),),
        phi_param_map={"beta_0": 0},
        phi_init=lambda Z: np.zeros(1),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = fitter.fit(x, Z=0.001 * np.array(u)[:, None], c=c)
    assert model.params[2] == pytest.approx(-397.4207, rel=1e-5)
    assert model.neg_ll() == pytest.approx(96.928807, abs=1e-6)
    assert model.maximum in ("verified", "not proven")


def test_only_what_runs_off_is_said_to():
    """The baseline runs off, with the coefficient at its limit."""
    rng = np.random.default_rng([5, 0])
    z = rng.normal(size=(12, 1))
    tl = rng.normal(10, 2, 12)
    x = tl + rng.exponential(2, 12) * np.exp(-z[:, 0])
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        sp.Normal,
        _ratio,
        "mine",
        phi_bounds=((-0.3, 0.3),),
        phi_param_map={"beta_0": 0},
        phi_init=lambda Z: np.zeros(1),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z=z, tl=tl)
    assert model.maximum == "no finite maximum"
    said = " ".join(str(w.message) for w in caught)
    assert "the Normal baseline's mu" in said
    assert "coefficient(s)" not in said


def test_a_search_that_stops_beside_a_limit_is_on_it():
    """By the log of the distance the search calls it a peak 5e-9 from the
    limit, with a covariate in the hundred thousands beside."""
    x = [11.38, 12.41, 3.09, 11.26, 4.99, 5.54, 5.51, 2.18, 19.13, 5.48]
    x += [0.43, 10.51, 14.65, 14.09, 9.63, 25.9, 42.09, 5.48, 7.39, 4.53]
    x += [2.45, 7.01, 19.66, 12.2, 26.08, 3.33, 9.96, 11.28, 4.69, 23.84]
    x += [8.57, 2.62, 28.54, 4.64, 13.4, 3.82, 7.92, 12.14, 21.97, 14.69]
    a = [-1.01, -0.39, 1.23, -0.34, 1.14, 0.47, 1.65, 0.49, -1.12, 0.68]
    a += [1.7, 0.23, -0.51, 0.15, 0.24, -1.37, -1.26, 1.51, -0.11, 1.24]
    a += [-0.26, -0.64, -1.55, -0.46, -2.01, -0.41, 0.74, -0.4, 0.06, -0.66]
    a += [0.19, 1.34, -0.88, 0.33, -0.29, 0.54, 0.81, 0.3, -1.04, 0.26]
    b = [1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1]
    b += [1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
    c = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1]
    c += [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0]
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        sp.Rayleigh,
        _ratio,
        "mine",
        phi_bounds=((-0.57e-5, None), (-0.0556, 0.0556)),
        phi_param_map={"beta_0": 0, "beta_1": 1},
        phi_init=lambda Z: np.zeros(2),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z=np.c_[1e5 * np.array(a), b], c=c)
    assert model.params[2] == 0.0556
    assert "beta_1 <= 0.0556" in str(caught[0].message)


# The steps by themselves


def _within(neg_ll, params, bounds, k=0, Z=None):
    def same(u):
        return u

    return best_within(
        neg_ll,
        np.array(params, dtype=float),
        bounds,
        k,
        (same, same),
        (),
        np.zeros((0, 0)) if Z is None else Z,
    )


def test_a_limit_is_let_go_of():
    """The way from (-1, 0) to the best, at (2, exp(-4)), goes along the limit
    of the second at 1: held there for good it would end at (0.693, 1)."""

    def neg_ll(a, b):
        return (a - 2.0) ** 2 / 4.0 + (b - anp.exp(-(a**2))) ** 2

    found = _within(neg_ll, [-1.0, 0.0], ((None, None), (-1.0, 1.0)))
    assert found.on == {}
    np.testing.assert_allclose(found.params, [2.0, np.exp(-4)], atol=1e-6)


def test_no_answer_where_the_likelihood_only_levels():
    assert _within(lambda a: anp.exp(-a), [0.0], ((None, None),)) is None
    found = _within(lambda a: anp.exp(-a), [0.0], ((None, 3.0),))
    assert found.on == {0: 1} and found.params[0] == 3.0


def test_a_distance_from_a_limit_is_in_the_covariates_unit():
    for size in (1e-4, 1.0, 1e4):
        Z = np.array([[0.0], [size]])
        bounds = ((0, None), (-5 / size, 5 / size))
        near = near_a_limit([1.0, 4.999 / size], bounds, 1, Z)
        assert near == [0]
        assert not near_a_limit([1.0, 4.9 / size], bounds, 1, Z)
        off = off_the_limits([1.0, 5 / size], bounds, 1, Z)
        assert off[1] * size == pytest.approx(4.999)
        off = off_the_limits([1.0, -5 / size], bounds, 1, Z)
        assert off[1] * size == pytest.approx(-4.999)


def test_a_start_on_a_limit():
    def fit(at):
        fitter = sp.ProportionalHazardsFitter(
            "limited",
            sp.Weibull,
            _ratio,
            "mine",
            phi_bounds=((-1, 5),),
            phi_param_map={"beta_0": 0},
            phi_init=lambda Z: np.full(1, at),
        )
        return fitter.fit(X, Z=np.tile([0.0, 1.0], 4)[:, None])

    np.testing.assert_allclose(fit(-1.0).params, fit(0.1).params, rtol=1e-4)


@pytest.mark.parametrize("units", [1e4, 1e7, 1e8, 1e10])
def test_the_tail_of_many_units_is_no_peak(units):
    """An Exponential, and a group in which nobody failed: the likelihood
    rises all the way to the limit. At 1e7 units and more what is left to gain
    is too little beside its size to stop the steps by."""

    def neg_ll(rate, beta):
        exposed = units * (1.0 + anp.exp(beta))
        return -0.5 * units * anp.log(rate) + rate * exposed

    for beta in (0.0, -10.0, -16.0, -25.0):
        found = best_within(
            neg_ll,
            np.array([0.4, beta]),
            ((0, None), (-1e8, 1e8)),
            1,
            (
                lambda p: np.r_[np.log(p[0]), p[1]],
                lambda u: anp.array([anp.exp(u[0]), u[1]]),
            ),
            (),
            np.array([[0.0], [1.0]]),
        )
        assert found is None


def test_data_known_to_have_a_best_answer_do_not_run_off():
    """The covariate in thousands and a start of 0.1: the search begins at a
    log-likelihood of -1e65 or so and seemed to run off. What the data say
    before it is asked with limits too."""
    rng = np.random.default_rng([145, 95])
    rng.integers(0, 4)
    m, size = int(rng.integers(8, 60)), 10.0 ** rng.integers(-3, 4)
    p = int(rng.integers(1, 3))
    if rng.random() < 0.5:
        z = (rng.random((m, p)) < 0.5) * 1.0
    else:
        z = np.round(rng.normal(size=(m, p)), 1)
    x = np.round(10 * rng.weibull(1.5, m) * np.exp(-0.5 * z.sum(1)), 2) + 0.1
    c = (rng.random(m) < 0.25) * 1
    limit = 10.0 ** rng.integers(2, 9) * size / 2
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        sp.Exponential,
        LogLinearPhi.phi,
        "mine",
        phi_bounds=lambda Z: ((-limit, limit),) * Z.shape[1],
        phi_param_map=lambda Z: {f"beta_{i}": i for i in range(Z.shape[1])},
        phi_init=lambda Z: np.full(Z.shape[1], 0.1),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z=z / size, c=c)
    assert model.maximum == "unverified"
    assert not any("No finite maximum" in str(w.message) for w in caught)


@pytest.mark.parametrize(
    "dist, limit",
    [
        *(("Exponential", limit) for limit in (50, 100, 300)),
        *(("Weibull", limit) for limit in (30, 50)),
    ],
)
def test_separated_data_and_a_limit_far_away_are_told(dist, limit):
    """The likelihood is level from a coefficient of 20 or so to the limit:
    the search took where it stopped for a peak, in silence (#2380)."""
    model, messages = _fit(getattr(sp, dist), _ratio, (-limit, limit))
    assert model.maximum in ("no finite maximum", "unverified")
    assert len(messages) == 1
    # ... and one unit without the covariate that failed gives it a best one
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        getattr(sp, dist),
        _ratio,
        "mine",
        phi_bounds=((-limit, limit),),
        phi_param_map={"beta_0": 0},
        phi_init=lambda Z: np.full(1, 0.1),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = fitter.fit(X, Z=Z, c=[0] * 5 + [1] * 3)
    assert model.maximum in ("verified", "not proven")


@pytest.mark.parametrize("dist", ["Exponential", "Weibull"])
@pytest.mark.parametrize("apart", [1e-3, 1e-4])
def test_a_long_thin_peak_far_inside_the_limits_stays_one(dist, apart):
    """Two covariates that nearly agree have coefficients of thousands with
    standard errors to match, and make up for each other: a peak all the same,
    that of the fit without limits, and not a likelihood that is level."""
    rng = np.random.default_rng(2380)
    z = rng.normal(size=60)
    Z = np.c_[z, z + apart * rng.normal(size=60)]
    x = 10 * rng.weibull(1.5, 60) * np.exp(-0.4 * z) + 0.1
    law = getattr(sp, dist)
    free = sp.PH(law).fit(x, Z=Z)
    k = free.k_dist
    limit = 100 * np.max(np.abs(free.params[k:]))
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        law,
        LogLinearPhi.phi,
        "mine",
        phi_bounds=((-limit, limit),) * 2,
        phi_param_map={"beta_0": 0, "beta_1": 1},
        phi_init=lambda Z: np.zeros(2),
    )
    model = fitter.fit(x, Z=Z)
    assert model.neg_ll() == pytest.approx(free.neg_ll(), rel=1e-9)
    assert model.maximum in ("verified", "not proven")


def test_separated_data_of_very_many_units_are_told_too():
    """With ten million units and more in a group the bend is of rounding in
    a direction that the group's own scale is steep in."""
    rng = np.random.default_rng([51, 121])
    count = int(rng.choice([8, 20, 60]))
    rng.integers(3)
    z = np.arange(count) % 2 * 1.0
    x = np.round(10 * rng.weibull(1.5, count), 2) + 0.1
    c = (rng.random(count) < 0.2) * 1
    c[1:4:2] = 0
    n = 10 ** rng.uniform(0, rng.choice([0.1, 4, 8]), count)
    c[z == 0] = 1
    rng.random(), rng.choice(6)
    size = 10.0 ** rng.integers(-2, 3)
    fitter = sp.ProportionalHazardsFitter(
        "limited",
        sp.Weibull,
        _ratio,
        "mine",
        phi_bounds=((-30 / size, 30 / size),),
        phi_param_map={"beta_0": 0},
        phi_init=lambda Z: np.zeros(1),
    )
    with pytest.warns(UserWarning, match="maximum"):
        model = fitter.fit(
            x, Z=z[:, None] * size, c=c, n=np.round(n).astype(np.int64)
        )
    assert model.maximum in ("no finite maximum", "unverified")

"""An additive hazards model along a covariate path that comes to 0 as a
difference (#2256).

``0.5 - 0.5 cos(w t)`` near 0 is good to about 1e-16 however small it is, so
the hazard there is rounding, and no panel of the quadrature was small
enough for it: ``Hf_tvc`` read the path 56 million times for one number (10
s), or stopped at its limit before it had found a jump elsewhere on the
path. The work is counted here, not timed, and the values are checked
against the path's integral in closed form."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression import CovariatePath
from surpyval.univariate.regression.tvc_path import (
    _NODES,
    _ROUNDING_HALVINGS,
    integrate_panels,
)

W = 2 * np.pi / 700.0


def _raised_cosine(t, w=W):
    # The integral of (1 - cos(w u)) / 2, by its series near 0
    u = w * np.asarray(t, dtype=float)
    series = u**3 / 6 * (1 - u**2 / 20 * (1 - u**2 / 42))
    return np.where(u < 1e-2, series, u - np.sin(u)) / (2 * w)


# name: (the path, its integral from 0)
PATHS = {
    "a difference": (lambda t: 0.5 - 0.5 * np.cos(W * t), _raised_cosine),
    "of large numbers": (
        lambda t: ((300 + 20 * np.sin(W * t) ** 2) - 300) / 20,
        lambda t: _raised_cosine(t, 2 * W),
    ),
    "fast": (
        lambda t: 0.5 - 0.5 * np.cos(40 * W * t),
        lambda t: _raised_cosine(t, 40 * W),
    ),
    "with a jump": (
        lambda t: (0.5 - 0.5 * np.cos(W * t)) * (t < 333.3),
        lambda t: _raised_cosine(np.minimum(t, 333.3)),
    ),
}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    Z = rng.uniform(0, 1, (200, 1))
    return 1000 * rng.weibull(2.5, 200), Z


def _counted(name):
    path, count = PATHS[name][0], [0]

    def read(t):
        count[0] += np.size(t)
        return path(t)

    return CovariatePath.from_callable(read), count


@pytest.mark.parametrize("effect", [8e-4, 1.0])
@pytest.mark.parametrize("name", PATHS)
def test_issue_2256_a_path_that_comes_to_0_as_a_difference(name, effect, data):
    model = quietly(sp.WeibullAH.fit, *data).with_params([1000, 2.5, effect])
    path, count = _counted(name)
    x = np.array([1.0, 50.0, 500.0, 2000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        H = model.Hf_tvc(x, path)
        alone = model.Hf_tvc(500.0, path)
    want = (x / 1000) ** 2.5 + effect * PATHS[name][1](x)
    np.testing.assert_allclose(H, want, rtol=1e-10)
    np.testing.assert_allclose(alone, want[2], rtol=1e-10)
    assert count[0] < 100_000  # 56 million


@pytest.mark.parametrize("effect", [8e-4, 1.0])
def test_issue_2256_a_quantile_along_it(effect, data):
    # Its search asks for the cumulative hazard at ages down to 2^-60 of
    # the model's, where all of the covariate is rounding
    model = quietly(sp.WeibullAH.fit, *data).with_params([1000, 2.5, effect])
    path, count = _counted("of large numbers")
    t = float(quietly(model.qf_tvc, 0.3, path))
    H = (t / 1000) ** 2.5 + effect * PATHS["of large numbers"][1](t)
    np.testing.assert_allclose(H, -np.log(0.7), rtol=1e-8)
    assert count[0] < 1_000_000


def test_issue_2256_a_baseline_on_the_whole_line(data):
    model = quietly(sp.NormalAH.fit, *data).with_params([900, 300, 8e-4])
    path, count = _counted("a difference")
    x = np.array([1e-3, 1.0, 500.0])
    H = model.Hf_tvc(x, path)
    want = sp.Normal.Hf(x, 900, 300) + 8e-4 * PATHS["a difference"][1](x)
    np.testing.assert_allclose(H, want, rtol=1e-10)
    assert count[0] < 100_000


def test_issue_2256_other_families_are_read_as_before(data):
    # A proportional hazard does not come to 0 with the covariate
    assert quietly(sp.WeibullPH.fit, *data)._tvc_rounding() == 0
    assert quietly(sp.WeibullAFT.fit, *data)._tvc_rounding() == 0


def _terms(func, asked):
    def terms(a, b):
        asked.append(a.size)
        u = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * _NODES
        g = func(u)
        return np.zeros(a.size), g, np.abs(g), np.zeros(a.size, dtype=bool)

    return terms


def test_issue_2256_only_rounding_is_left_as_it_is():
    edges = np.array([0.0, 0.25, 0.5, 1.0])
    noise = np.random.default_rng(0)

    def rounding(u):
        return 1e-14 * noise.uniform(-1, 1, u.shape)

    # Halved so many times, then taken for what it is
    asked = []
    res = integrate_panels(
        _terms(rounding, asked), edges, 1e-10, rounding=1e-12
    )
    assert sum(asked) <= edges.size * 2 ** (_ROUNDING_HALVINGS + 1)
    assert np.all(res["err"] <= res["noise"])
    # and without the word that it may be rounding, to the limit
    asked = []
    integrate_panels(_terms(rounding, asked), edges, 1e-10, cap=5000)
    assert sum(asked) > 2000

    # A jump of the integrand's own size is found all the same
    def jump(u):
        return np.where(u < 1 / 3, 0.0, 1.0)

    res = integrate_panels(_terms(jump, []), edges, 1e-10, rounding=1e-12)
    np.testing.assert_allclose(np.sum(res["value"]), 2 / 3, rtol=1e-10)

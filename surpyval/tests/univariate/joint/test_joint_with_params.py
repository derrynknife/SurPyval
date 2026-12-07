"""A joint model, and one unit's dynamic prediction, rebuilt at other
parameters (``with_params``), with ``covariance_names`` and
``parameter_bounds`` for drawing them: against the closed forms of a
model whose marker has no effect and of one whose paths do not vary,
the refusals, and the structure kept."""

import math

import numpy as np
import pytest

from surpyval import WeibullJointPH
from surpyval.degradation import QuadraticPath
from surpyval.tests.univariate.joint._fleet import simulate
from surpyval.univariate.joint import JointPH
from surpyval.univariate.parametric import Weibull
from surpyval.utils.surpyval_data import SurpyvalData


@pytest.fixture(scope="module")
def model():
    items, _ = simulate(n=80, seed=4)
    return WeibullJointPH.fit(SurpyvalData.from_items(items))


UNIT = dict(markers={0.0: 3.1, 30.0: 3.3, 60.0: 3.2}, given=60.0)


def _set(model, **values):
    """The model's parameters with ``values`` put in by name."""
    params = np.array(model.params, dtype=float)
    names = list(model.covariance_names)
    for name, value in values.items():
        params[names.index(name)] = value
    return params


def test_the_names_and_ranges_follow_the_parameters(model):
    assert model.covariance_names == list(model.parameter_names)
    assert model.parameter_bounds == [
        (None, None),  # a
        (None, None),  # b
        (0.0, None),  # sd_a
        (0.0, None),  # sd_b
        (-1.0, 1.0),  # corr_a_b
        (0.0, None),  # sd_noise
        (0.0, None),  # alpha
        (0.0, None),  # beta
        (None, None),  # marker_effect
    ]


def test_its_own_parameters_rebuild_the_model(model):
    same = model.with_params(model.params)
    x = np.array([90.0, 200.0, 500.0])
    np.testing.assert_array_equal(same.sf(x, **UNIT), model.sf(x, **UNIT))
    pred = model.predict(**UNIT)
    np.testing.assert_array_equal(
        pred.with_params(pred.params).sf(x), pred.sf(x)
    )


def test_a_marker_with_no_effect_is_the_weibull_from_the_age_now(model):
    # With marker_effect 0 the hazard is the Weibull's whatever the path:
    # S(x | alive at u) = exp(-((x / alpha)^beta - (u / alpha)^beta)).
    rebuilt = model.with_params(
        _set(model, alpha=500.0, beta=1.5, marker_effect=0.0)
    )
    x = np.array([90.0, 200.0, 500.0])
    exact = np.exp(-((x / 500.0) ** 1.5 - (60.0 / 500.0) ** 1.5))
    np.testing.assert_allclose(rebuilt.sf(x, **UNIT), exact, rtol=1e-9)
    pred = model.predict(**UNIT).with_params(rebuilt.params)
    np.testing.assert_allclose(pred.sf(x), exact, rtol=1e-9)


def test_paths_that_hardly_vary_give_the_closed_form_of_the_mean_path(model):
    # With sd_a, sd_b near 0 every unit's path is the mean line a + b t,
    # whatever its readings; with beta 1 the hazard exp(z (a + b s - r))
    # / alpha integrates to H(t) = exp(z (a - r)) (exp(z b t) - 1) /
    # (alpha z b), and S(x | alive at u) = exp(-(H(x) - H(u))).
    a, b, z, alpha = 3.0, 0.004, 0.8, 900.0
    r = float(model.marker_reference)
    rebuilt = model.with_params(
        _set(
            model,
            a=a,
            b=b,
            sd_a=1e-6,
            sd_b=1e-9,
            corr_a_b=0.0,
            alpha=alpha,
            beta=1.0,
            marker_effect=z,
        )
    )

    def H(t):
        return math.exp(z * (a - r)) * math.expm1(z * b * t) / (alpha * z * b)

    x = np.array([90.0, 200.0, 500.0])
    exact = np.exp(-(np.array([H(t) for t in x]) - H(60.0)))
    np.testing.assert_allclose(rebuilt.sf(x, **UNIT), exact, rtol=1e-6)


def test_a_rebuilt_model_has_no_covariance_or_likelihood(model):
    rebuilt = model.with_params(model.params)
    assert rebuilt.maximum == "not applicable"
    with pytest.raises(ValueError):
        rebuilt.covariance()
    with pytest.raises(ValueError):
        rebuilt.cb([90.0], **UNIT)
    assert np.isnan(rebuilt.neg_ll())
    # the fitted model is untouched
    assert np.all(np.isfinite(model.covariance()))


@pytest.mark.parametrize(
    "values, words",
    [
        ({"sd_a": -0.1}, "'sd_a' is -0.1, outside its range"),
        ({"corr_a_b": 1.0}, "'corr_a_b' is 1.0, outside its range"),
        ({"alpha": 0.0}, "'alpha' is 0.0, outside its range"),
        ({"marker_effect": np.inf}, "'marker_effect' is inf"),
    ],
)
def test_a_parameter_out_of_range_is_refused(model, values, words):
    with pytest.raises(ValueError, match=words):
        model.with_params(_set(model, **values))


def test_a_vector_of_the_wrong_length_is_refused(model):
    with pytest.raises(ValueError, match="with_params takes 9 parameters"):
        model.with_params(model.params[:-1])


def test_correlations_that_make_no_correlation_matrix_are_refused():
    # Three varying parameters with correlations 0.9, 0.9 and -0.9: each
    # is in (-1, 1), but the matrix has determinant 1 - 3 (0.81) - 2
    # (0.729) < 0, so it is not positive definite.
    rng = np.random.default_rng(2)
    t = np.arange(0.0, 200.0, 20.0)
    from surpyval import ItemLifetime

    items = []
    for k in range(40):
        c = rng.normal([1.0, 0.01, 1e-5], [0.2, 0.002, 2e-6])
        y = c[0] + c[1] * t + c[2] * t**2 + rng.normal(0, 0.05, t.size)
        end = 100 * rng.weibull(2.0) + 30
        keep = t < min(end, 190.0)
        outcome = "observed" if end < 190 else "right_censored"
        items.append(
            ItemLifetime(
                k,
                **{outcome: min(end, 190.0)},
                markers=dict(zip(t[keep], y[keep])),
            )
        )
    data = SurpyvalData.from_items(items)
    fitted = JointPH(Weibull, QuadraticPath).fit(data)
    names = fitted.covariance_names
    corr = [n for n in names if n.startswith("corr_")]
    assert len(corr) == 3
    params = _set(fitted, **dict(zip(corr, [0.9, 0.9, -0.9])))
    with pytest.raises(ValueError, match="not positive definite"):
        fitted.with_params(params)
    fitted.with_params(_set(fitted, **dict(zip(corr, [0.5, 0.2, 0.1]))))


def _named_ranges(names):
    """The ranges read from the names alone: a spread or noise and a
    Weibull alpha or beta are positive, a correlation in (-1, 1)."""
    out = []
    for name in names:
        base = name.split(": ")[-1]
        positive = base.startswith("sd_") or base.endswith(".sd_noise")
        if positive or base in ("alpha", "beta"):
            out.append((0.0, None))
        elif base.startswith("corr_"):
            out.append((-1.0, 1.0))
        else:
            out.append((None, None))
    return out


def _with_causes():
    from surpyval.tests.univariate.joint._fleet import simulate_causes

    items = simulate_causes(120, seed=3)[0]
    return WeibullJointPH.fit(SurpyvalData.from_items(items), shared=["beta"])


def _with_covariate():
    items, _ = simulate(n=80, seed=5, gamma=0.5, delta=0.3)
    return WeibullJointPH.fit(SurpyvalData.from_items(items))


def _two_markers():
    from surpyval.degradation import LinearPath
    from surpyval.tests.univariate.joint._multi_fleet import (
        simulate as markers,
    )

    x, c, m, _ = markers(n=80, seed=7)
    fitter = JointPH(
        Weibull,
        {"vibration": LinearPath, "temperature": LinearPath},
        varying={"temperature": ["a"]},
        link={"vibration": "value", "temperature": []},
        random_effects="by_marker",
    )
    return fitter.fit(x, c=c, markers=m)


@pytest.mark.parametrize(
    "build", [_with_causes, _with_covariate, _two_markers]
)
def test_the_ranges_line_up_with_the_names_of_every_structure(build):
    fitted = build()
    assert fitted.parameter_bounds == _named_ranges(fitted.covariance_names)
    same = fitted.with_params(fitted.params)
    np.testing.assert_array_equal(
        same.params[np.isfinite(same.params)],
        np.asarray(fitted.params)[np.isfinite(fitted.params)],
    )


def test_a_rebuilt_model_saves_and_loads(model):
    from surpyval.univariate.joint import JointModel

    rebuilt = model.with_params(_set(model, alpha=500.0))
    loaded = JointModel.from_dict(rebuilt.to_dict())
    x = np.array([90.0, 200.0])
    np.testing.assert_array_equal(loaded.sf(x, **UNIT), rebuilt.sf(x, **UNIT))
    with pytest.raises(ValueError):
        loaded.covariance()

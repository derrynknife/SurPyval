"""A fit by spacings or by least squares whose offset falls without bound says
so, whatever its search made of the answer (``fitters._far_offset``), and one
with a best offset near the data does not."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric.fitters import _far_offset
from surpyval.utils.no_maximum import quiet_maximum_warnings

# Half of the units at one late age, and the others thinning out before it: the
# further down the offset, the better
X = [11.16] * 21 + [9.75, 3.65, 2.66, 6.66, 8.13, 3.21, 7.98, 1.94, 6.2]
X += [11.51, 2.0, 4.31, 6.57, 10.5, 0.98, 7.32, 12.05, 10.56, 7.16]
C = [0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
C += [0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1]


def _fit(dist, x, **options):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = dist.fit(x, offset=True, **options)
    said = [w for w in said if issubclass(w.category, UserWarning)]
    return model, [str(w.message) for w in said]


@pytest.mark.parametrize(
    "how, words",
    [
        ("MPS", "No finite maximum: the ExpoWeibull's product of spacings"),
        ("MSE", "No best least-squares fit was found: the ExpoWeibull's sum"),
    ],
)
def test_an_offset_that_falls_without_bound_is_told(how, words):
    model, said = _fit(surv.ExpoWeibull, X, c=C, how=how, fixed={"mu": 1.0})
    assert model.gamma < -1e4
    assert len(said) == 1 and said[0].startswith(words)
    assert "gamma" in said[0]
    # (and further down it is better, or level to the digits that are left)
    further = {"mu": 1.0, "gamma": 10.0 * model.gamma}
    beyond, _ = _fit(surv.ExpoWeibull, X, c=C, how=how, fixed=further)
    assert beyond.res.fun <= model.res.fun + 1e-6


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("how", ["MPS", "MSE"])
def test_in_any_unit(how, unit):
    held = {"mu": 1.0}
    x = unit * np.array(X)
    model, said = _fit(surv.ExpoWeibull, x, c=C, how=how, fixed=held)
    assert model.gamma < -1e3 * unit
    assert len(said) == 1


@pytest.mark.parametrize(
    "distance, further, falls",
    [
        # no more than 10 ranges of the ages: not asked
        (9.0, 0.5, False),
        # beyond, a further one is to be better, and very far as good
        (50.0, 0.5, True),
        (50.0, 1.0, False),
        (500.0, 1.0, True),
        (500.0, 1.1, False),
    ],
)
def test_what_falls(distance, further, falls, monkeypatch):
    class Fit:
        res = type("Res", (), {"fun": further})

    x = [1.0, 2.0, 4.0, 5.0]
    model = surv.Weibull.fit(x, offset=True, how="MPS")
    monkeypatch.setattr(
        type(surv.Weibull), "_fit_from_surpyval_data", lambda *a, **k: Fit
    )
    gamma = 1.0 - 4.0 * distance
    assert _far_offset.offset_falls_on(model, gamma, 1.0) is falls


@pytest.mark.parametrize("how", ["MPS", "MSE"])
@pytest.mark.parametrize(
    "dist",
    [surv.Weibull, surv.LogNormal, surv.LogLogistic, surv.Gamma],
    ids=lambda dist: dist.name,
)
def test_an_ordinary_offset_is_not(dist, how, monkeypatch):
    """Nor is another fit made to know it."""

    def not_made():
        raise AssertionError("a further fit was made")

    monkeypatch.setattr(_far_offset, "quiet_maximum_warnings", not_made)
    x = [12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 38, 47]
    model, said = _fit(dist, x, how=how)
    assert model.gamma > -100 and not said


def test_nobody_is_told_where_nobody_asks():
    with quiet_maximum_warnings():
        model, said = _fit(
            surv.ExpoWeibull, X, c=C, how="MPS", fixed={"mu": 1.0}
        )
        assert not _far_offset.offset_falls_on(model, model.gamma, 1.0)
    assert not said and np.isfinite(model.gamma)

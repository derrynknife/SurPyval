"""The exact slope of the function that a joint model's likelihood-ratio
``cb`` bounds: that it is the slope, and that the bound is the same with it."""

import numpy as np
import pytest

from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted
from surpyval.univariate.joint import _bounds


def _asked(monkeypatch, name, on, mode=None):
    """The model, and the function that its bound asks the region about."""
    asked = []

    def door(region, psi, alpha_ci, bound):
        asked.append((region, psi))
        return np.zeros(2)

    model = fitted(CASE_BY_NAME[name])
    # (Newton's method is asked first, and is to leave it to the region)
    monkeypatch.setattr(_bounds, "_by_newton", lambda *args: None)
    monkeypatch.setattr(_bounds, "profile_bounds", door)
    model.cb([200.0], [0.5], on=on, mode=mode, method="lr")
    monkeypatch.undo()
    return asked[0]


@pytest.mark.parametrize(
    "name, on, mode",
    [
        ("WeibullJointPH", "sf", None),
        ("WeibullJointAFT", "ff", None),
        ("WeibullJointPH[causes]", "cif", "a"),
    ],
)
def test_the_slope_is_that_of_the_function(monkeypatch, name, on, mode):
    region, psi = _asked(monkeypatch, name, on, mode)
    sd = np.sqrt(np.diag(region.hess_inv))
    rng = np.random.default_rng(2521)
    for away in (0.0, 0.2):
        at = region.params + away * sd * rng.normal(size=sd.size)
        slope = psi.gradient(at)
        for k, h in enumerate(1e-3 * sd):
            e = h * np.eye(sd.size)[k]
            by = 8 * (psi(at + e) - psi(at - e))
            by -= psi(at + 2 * e) - psi(at - 2 * e)
            # (in standard errors: the function moves by about one in all)
            assert slope[k] * sd[k] == pytest.approx(
                by / 12 / h * sd[k], abs=1e-8
            )


def test_a_function_has_no_slope_on_an_edge(monkeypatch):
    region, psi = _asked(monkeypatch, "WeibullJointPH", "sf")
    at = region.params.copy()
    at[region.names.index("sd_b")] = 0.0
    assert np.isfinite(psi(at)) and np.isnan(psi.gradient(at)).all()


@pytest.mark.slow
def test_a_bound_is_the_same_with_the_slope_and_without(monkeypatch):
    region, psi = _asked(monkeypatch, "WeibullJointPH", "sf")
    asked = {}

    def bounds(with_slope):
        count = [0]

        def of(theta):
            count[0] += 1
            return psi(theta)

        if with_slope:
            of.gradient = psi.gradient
        for name in [k for k in vars(region) if k.startswith("_lr_")]:
            if name not in ("_lr_edge_scale",):
                del vars(region)[name]
        found = _bounds.profile_bounds(region, of, 0.05, "two-sided")
        asked[with_slope] = count[0]
        return found

    without, exact = bounds(False), bounds(True)
    np.testing.assert_allclose(exact, without, rtol=1e-9)
    assert asked[True] < asked[False] / 3

"""Each term of the bound next to a variance of 0 by itself: the sum is slack,
and a term left out of it does not show in an integral."""

import numpy as np
import pytest

from surpyval.univariate.regression.frailty import (
    _inspected_variance_proof as proof,
)


def one_failure():
    """A group of one failure and one unit still running."""
    low = np.array([1.0, 2.0])
    return proof.Data(
        low,
        np.array([1.0, np.inf]),
        np.ones(2),
        np.zeros((2, 0)),
        np.zeros(2, dtype=int),
        True,
    )


@pytest.mark.parametrize("theta", [0.1, 0.004, 1e-5])
@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_the_remainder_is_the_formula_of_theorem_19a(
    monkeypatch, family, theta
):
    one, two, three, four, least = 0.7, 1.3, 2.9, 11.0, -1.6
    logs = tuple(np.array([v]) for v in (one, two, three, four))
    monkeypatch.setattr(proof, "_logs_near_1", lambda *_: logs)
    got = proof._remainder(
        one_failure(), (None,) * 4, np.array([least]), family, theta
    )[0]
    r = min(0.9, (120 * theta) ** 0.5)
    gamma = family == "gamma"
    mu4 = 3 * theta**2 + (6 * theta**3 if gamma else 0)
    mu8 = 105 * theta**4
    if gamma:
        mu8 += 2380 * theta**5 + 7308 * theta**6 + 5040 * theta**7
    P = 2 * np.exp(-(r**2) / (2 * theta * ((1 + r) if gamma else 1)))
    parts = [
        mu4 / 24 * np.exp(r * one) * k
        for k in (
            one**4,
            6 * one**2 * two,
            3 * two**2,
            4 * one * three,
            four,
        )
    ]
    # (a failure: at most e^-1, over the likelihood at 1)
    parts.append(P * np.exp(-1 - least))
    parts += [
        (mu8 * P) ** 0.5 * k
        for k in (
            1 / r**4,
            one / r**3,
            (one**2 + two) / (2 * r**2),
            (one**3 + 3 * one * two + three) / (6 * r),
        )
    ]
    np.testing.assert_allclose(got, sum(parts), rtol=1e-12)


def test_q():
    y = np.array([-3.0, 2.0, -0.5])
    want = -(np.log(1 - 0.3) + np.log(1 - 0.05)) / 0.1
    np.testing.assert_allclose(proof._q(y, 0.1), want, rtol=1e-14)
    assert proof._q(np.array([-10.0]), 0.1) == np.inf


def test_a_simplex_that_the_best_could_leave_proves_nothing(monkeypatch):
    data = proof.Data(
        np.array([1.0, 2.0, 1.5, 3.0]),
        np.array([1.0, 2.0, np.inf, 3.0]),
        np.ones(4),
        np.zeros((4, 0)),
        np.array([0, 0, 1, 1]),
        True,
    )
    free = np.arange(2)
    phi = data.solve(np.array([0.0, 1.0]), None, "gamma", free)
    _, top, S = data.top(phi, None, "gamma", free)
    assert proof._beside_none(data, "gamma", phi, top, S, np.inf) is not None
    taylor = proof._taylor

    def larger_on_it(data, family, corners, theta):
        # the bound on the simplex far above the one at its middle
        x, y = taylor(data, family, corners, theta)
        return (x + 1e9 if len(corners) > 1 else x), y

    monkeypatch.setattr(proof, "_taylor", larger_on_it)
    assert proof._beside_none(data, "gamma", phi, top, S, np.inf) is None


def test_a_fit_whose_own_integrals_are_off_is_not_proven():
    from surpyval import WeibullFrailty

    x = [[1, 2], [2, 3], [2, 2], [3, 3], [4, 5], [5, 5], [6, 6], [4, 4]]
    c = [2, 2, 0, 0, 2, 0, 1, 0]
    model = WeibullFrailty.fit(x, c=c, groups=[0, 0, 1, 1, 2, 2, 3, 3])
    data = model._fit_data
    rows = data["rows"]
    neg_ll = float(model._neg_ll)

    def asked(value):
        return proof.prove_inspected(
            rows.x,
            rows.c,
            rows.w,
            np.asarray(data["Z"], dtype=float),
            rows.inv,
            True,
            np.asarray(model.dist_params, dtype=float),
            np.zeros(0),
            "gamma",
            float(model.theta),
            value,
        )

    assert asked(neg_ll).gap is not None
    assert asked(neg_ll + 1e-5).gap is None
    assert asked(neg_ll - 1e-5).gap is None


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_the_logs_near_1_are_the_sums_of_the_page(family):
    """One unit inspected in (A, B], wide: tau is an exponential variable
    from A on, and the caps of its cumulants are what the page gives."""
    data = proof.Data(
        np.array([1.0]),
        np.array([9.0]),
        np.ones(1),
        np.zeros((1, 0)),
        np.zeros(1, dtype=int),
        True,
    )
    A, B, r = np.array([0.5]), np.array([200.0]), 0.5
    got = np.array(proof._logs_near_1(data, A, A, B, B, r, family))[:, 0]
    if family == "gamma":
        s = 1 - r
        want = [
            max(abs(1 / (1 + r) - 0.5 - 1 / s), 1 / s - 0.5),
            2 / s**2,
            2 / s**3 + 28 / s**3,
            6 / s**4 + 72 / s**4 + 3 / s**4,
        ]
    else:
        far = np.exp(r) * 0.5 + 1
        want = [
            max(abs(1 - far), abs(1 - np.exp(-r) * 0.5)),
            far + 1,
            far + 3 + 28,
            far + 7 + 6 * 28 + 72 + 3,
        ]
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_highest_of_two_ordinary_peaks_is_kept():
    from surpyval.univariate.regression.frailty import _ordinary_peak as op

    anp = op.anp

    def fun(v):
        s = v[-1]
        curve = anp.exp(-((s + 2.0) ** 2)) + 1.5 * anp.exp(-((s - 1.0) ** 2))
        return (v[0] - s) ** 2 - curve

    found = op.ordinary_peak(
        fun,
        lambda point: point,
        lambda point: ("verified", float(fun(point)), float(point[-1])),
        np.zeros(1),
        np.linspace(-6, 8, 57),
        np.ones(1),
        8.0,
    )
    np.testing.assert_allclose(found[-1], 1.0, atol=0.26)

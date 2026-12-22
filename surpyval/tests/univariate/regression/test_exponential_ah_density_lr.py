"""The likelihood-ratio bounds of an ExponentialAH against their own
profile.

At a covariate row the model's hazard is a constant ``h = rate +
beta'(Z - center)``, so ``sf``, ``ff``, ``Hf``, ``hf`` and ``df`` at a time
are functions of ``h`` alone, and each bound is that function's extreme
over the interval of ``h`` whose profile deviance is within the critical
value. That interval is a convex problem, solved here apart from the
package.

``df = h exp(-h x)`` is low at both ends of it. A centred fit's search
stopped at the wrong one: the 99% lower bound on ``df(8)`` at ``Z = [0,
1.8]`` was 0.031088, above its own 98% bound, where the other end is
0.024104. The centred model is not the uncentred one everywhere: its rate
at ``Z = 0`` may be negative, so each is checked against its own profile.
"""

import functools
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit, quietly

FUNCTIONS = {
    "sf": lambda h, x: np.exp(-h * x),
    "ff": lambda h, x: -np.expm1(-h * x),
    "Hf": lambda h, x: h * x,
    "hf": lambda h, x: h,
    "df": lambda h, x: h * np.exp(-h * x),
}
X = 8.0
#: Rows on each side of the centre, [0.53, 1.03]
ROWS = [(0.0, 1.8), (1.0, 0.7)]


def _data():
    d = fresh_conformance_fit("ExponentialAH").data
    x, c, n = (np.ravel(v).astype(float) for v in (d.x, d.c, d.n))
    return x, np.asarray(d.Z, float), c, n


@functools.lru_cache(maxsize=None)
def _fit(center):
    x, Z, c, n = _data()
    return quietly(sp.ExponentialAH.fit, x, Z, c=c, n=n, center=center)


@functools.lru_cache(maxsize=None)
def _interval(center, row, alpha_ci):
    """The likelihood-ratio interval of ``h`` at ``row``, from the
    likelihood written out; the rate at ``Z = 0`` is positive on the
    uncentred fit, and free on the centred one."""
    x, Z, c, n = _data()
    row = np.asarray(row)
    model = _fit(center)
    mid = np.asarray(model.center) if center else np.zeros(2)
    p = np.asarray(model.params, float)
    rate = p[0] - p[1:] @ mid

    def nll(h, b):
        r = h - row @ b
        hz = r + Z @ b
        if np.any(hz <= 0) or (not center and r <= 0):
            return np.inf
        return float(n @ (hz * x) - np.sum(n[c == 0] * np.log(hz[c == 0])))

    h_hat = rate + row @ p[1:]
    best = nll(h_hat, p[1:])
    crit = chi2.ppf(1 - alpha_ci, 1)

    def excess(h):
        b = p[1:] * h / h_hat
        for _ in range(3):
            res = minimize(
                lambda v: nll(h, v),
                b,
                method="Nelder-Mead",
                options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 4000},
            )
            b = res.x
        return 2 * (res.fun - best) - crit

    return (
        brentq(excess, 0.02 * h_hat, h_hat, xtol=1e-11),
        brentq(excess, h_hat, 6.0 * h_hat, xtol=1e-11),
    )


@pytest.mark.parametrize("on", sorted(FUNCTIONS))
@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("center", [False, True])
def test_each_bound_is_its_profiles(center, row, alpha_ci, on):
    f = FUNCTIONS[on]
    ends = _interval(center, row, alpha_ci)
    values = [f(h, X) for h in ends]
    if on == "df" and ends[0] < 1 / X < ends[1]:
        values.append(f(1 / X, X))  # df's peak
    model = _fit(center)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = np.ravel(
            model.cb(X, [row], on=on, alpha_ci=alpha_ci, method="lr")
        )
    np.testing.assert_allclose(got, [min(values), max(values)], rtol=2e-6)


def test_the_lower_end_of_the_density_moves_out_with_the_level():
    # 0.031088 at 99% was above the 98% bound, 0.027735.
    lower = [
        float(
            np.ravel(
                _fit(True).cb(
                    X, [[0.0, 1.8]], on="df", alpha_ci=a, method="lr"
                )
            )[0]
        )
        for a in (0.2, 0.05, 0.02, 0.01, 0.005)
    ]
    assert np.all(np.diff(lower) < 0)
    assert lower[3] == pytest.approx(0.0241036, rel=1e-5)


def test_a_warning_is_of_the_answer_given(monkeypatch):
    # The first search's lower side is not confirmed and the second's,
    # further out, is; at the second time it is the other way round; at
    # the third the second is no further and not confirmed.
    from surpyval._likelihood_ratio import check
    from surpyval.univariate.regression import _likelihood_ratio as lr

    first = {1.0: (0.5, True), 2.0: (0.5, False), 3.0: (0.5, False)}
    second = {1.0: (0.4, False), 2.0: (0.4, True), 3.0: (0.5, True)}

    def search(self, psi, x, key, kind, crit, ends, value, want, falling):
        found = first if kind == "df" else second
        assert bool(self._further_psi) == (kind != "df")
        assert want == (True, False)
        v, unsure = found[float(x[0])]
        if unsure:
            check.note("witness" if kind == "df" else "search")
        at = np.array([v])
        return at, np.array([np.nan]), [], [0] if unsure else []

    monkeypatch.setattr(lr.RegressionLikelihoodRatio, "_side_by_side", search)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _fit(True).cb(
            [1.0, 2.0, 3.0], [0.0, 1.8], on="df", method="lr", bound="lower"
        )
    np.testing.assert_array_equal(got, [0.4, 0.4, 0.5])
    (said,) = [str(w.message) for w in caught]
    assert "at x = [2.0]" in said
    assert check.FOUND["search"] in said
    assert check.FOUND["witness"] not in said


@pytest.mark.parametrize("stops", ["df", "df-further"])
def test_a_search_that_stops(monkeypatch, stops):
    # Stopped at parameters with no likelihood, the first search leaves
    # the bound not found and the warning says why; the second leaves the
    # first's answer, with nothing to say.
    from surpyval.univariate.regression import _likelihood_ratio as lr

    model = _fit(True)
    band = lr.RegressionLikelihoodRatio._lr_band

    def stopping(self, queries, order, psi_of, key_of, kind, *rest):
        if kind == stops:
            raise ValueError(
                "The function value at x=0.1 is NaN; solver cannot continue."
            )
        return band(self, queries, order, psi_of, key_of, kind, *rest)

    monkeypatch.setattr(lr.RegressionLikelihoodRatio, "_lr_band", stopping)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.cb(X, [0.0, 1.8], on="df", method="lr", alpha_ci=0.01)
    said = [str(w.message) for w in caught]
    if stops == "df":
        assert np.all(np.isnan(got))
        (lost,) = said
        assert "at x = [8.0] (a search stopped at parameters" in lost
    else:
        np.testing.assert_allclose(got, [0.031088, 0.045985], rtol=2e-5)
        assert said == []

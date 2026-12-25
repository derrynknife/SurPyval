"""A row that a copula all but rules out costs what it costs.

Each row's likelihood was kept at 1e-300 or above, so a pair far off the
others' pattern cost at most 690.78 whatever the parameter, and the fit could
follow the other rows to a false peak. The likelihood is now taken in logs
where it is too small for a float (``Copula._log_factor``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Joe,
    StudentT,
)
from surpyval.multivariate.parametric.copula.copula import _LOG_FLOOR
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData

mp = pytest.importorskip("mpmath")

FAMILIES = [Gaussian, Clayton, Gumbel, Joe, Frank, AMH]


class Uniform:
    """A margin that leaves the values as they are."""

    def ff(self, x):
        return np.clip(np.asarray(x, dtype=float), 0, 1)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def cdf(name, u, v, t):
    if name == "Clayton":
        return (u**-t + v**-t - 1) ** (-1 / t)
    if name == "Gumbel":
        return mp.exp(-(((-mp.log(u)) ** t + (-mp.log(v)) ** t) ** (1 / t)))
    if name == "Joe":
        a, b = (1 - u) ** t, (1 - v) ** t
        return 1 - (a + b - a * b) ** (1 / t)
    p, q = mp.expm1(-t * u), mp.expm1(-t * v)
    return -mp.log1p(p * q / mp.expm1(-t)) / t


def given(name, u, v, t):
    """dC/du."""
    if name == "Gaussian":
        a, b = (mp.sqrt(2) * mp.erfinv(2 * p - 1) for p in (u, v))
        return mp.ncdf((b - t * a) / mp.sqrt(1 - t * t))
    if name == "Clayton":
        return u ** (-t - 1) * (u**-t + v**-t - 1) ** (-1 / t - 1)
    if name == "Gumbel":
        x, y = -mp.log(u), -mp.log(v)
        A = (x**t + y**t) ** (1 / t)
        return mp.exp(-A) * (A / x) ** (1 - t) / u
    if name == "Joe":
        a, b = (1 - u) ** t, (1 - v) ** t
        return (a + b - a * b) ** (1 / t - 1) * (1 - b) * (1 - u) ** (t - 1)
    p, q = mp.expm1(-t * u), mp.expm1(-t * v)
    return (p + 1) * q / (mp.expm1(-t) + p * q)


def density(name, u, v, t):
    if name == "Gaussian":
        a, b = (mp.sqrt(2) * mp.erfinv(2 * p - 1) for p in (u, v))
        s = 1 - t * t
        return mp.exp(
            -(t * t * (a * a + b * b) - 2 * t * a * b) / (2 * s)
        ) / mp.sqrt(s)
    if name == "Clayton":
        base = u**-t + v**-t - 1
        return (1 + t) * (u * v) ** (-t - 1) * base ** (-1 / t - 2)
    if name == "Gumbel":
        x, y = -mp.log(u), -mp.log(v)
        A = (x**t + y**t) ** (1 / t)
        out = mp.exp(-A) * (x * y) ** (t - 1) * A ** (1 - 2 * t)
        return out * (A + t - 1) / (u * v)
    if name == "Joe":
        a, b = 1 - u, 1 - v
        A = a**t + b**t - (a * b) ** t
        return (a * b) ** (t - 1) * A ** (1 / t - 2) * (t - 1 + A)
    if name == "Frank":
        e = mp.expm1(-t)
        S = e + mp.expm1(-t * u) * mp.expm1(-t * v)
        return -t * e * mp.exp(-t * (u + v)) / S**2
    a, b = 1 - u, 1 - v
    D = 1 - t * a * b
    return ((1 - 2 * t * b + t) * D - 2 * v * (1 - t * b) * t * a) / D**3


def prepared(family, x, c=None, xl=None, xr=None, margins=None):
    data = MultivariateSurpyvalData(x, c=c, xl=xl, xr=xr)
    margins = margins or [Uniform(), Uniform()]
    return [
        family._prepare_dim(margins[d], *data.dimension(d)) for d in (0, 1)
    ]


def odd_pair():
    r = np.random.default_rng(1)
    a = 100 * r.weibull(2, 300)
    b = a * np.exp(1e-3 * r.normal(size=300))
    return np.column_stack([np.r_[a, 20.0], np.r_[b, 190.0]])


@pytest.mark.parametrize("family", FAMILIES, ids=lambda f: f.name)
def test_one_odd_pair_among_300_nearly_equal_ones(family):
    """The Gaussian gave rho = 0.99992, where the odd pair's own term is
    -44,258 and was counted as -690.78; the best is 0.9775, 43,409 higher.
    Each family's likelihood at its answer is the one of its definition, in
    enough digits, and higher than anywhere on a grid."""
    x = odd_pair()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = family.fit(x, margins=[sp.Weibull] * 2)
    dims = prepared(family, x, margins=model.margins)
    pairs = list(zip(dims[0]["u"], dims[1]["u"]))
    # (every tenth of the ordinary pairs in the grid, for its time)
    some = pairs[:300:10] + pairs[300:]
    counts = [10] * 30 + [1]

    def exact(theta, rows, n):
        with mp.workdps(2500 if family is Frank else 120):
            t = mp.mpf(float(theta))
            return float(
                sum(
                    k * mp.log(density(family.name, mp.mpf(u), mp.mpf(v), t))
                    for (u, v), k in zip(rows, n)
                )
            )

    logf = float(np.sum(dims[0]["logf"] + dims[1]["logf"]))
    best = float(model.params[0])
    assert exact(best, pairs, [1] * 301) + logf == pytest.approx(
        model.log_likelihood, rel=1e-9
    )
    if family is Gaussian:
        assert best == pytest.approx(0.9775, abs=1e-4)
        grid = [0.0, 0.5, 0.9, 0.99, 0.999, 0.99992, 0.99999]
    elif family is AMH:
        grid = [-1.0, 0.0, 0.5, 0.9, 0.99]
    else:
        grid = [1.5, 5, best / 3, 3 * best]
    ours = -family.neg_ll(
        [best],
        [{k: _picked(v) for k, v in d.items()} for d in dims],
        np.array(counts),
    )
    ours -= float(
        np.array(counts) @ _picked(dims[0]["logf"] + dims[1]["logf"])
    )
    assert max(exact(t, some, counts) for t in grid) < ours


def _picked(v):
    return np.r_[v[:300:10], v[300:]] if isinstance(v, np.ndarray) else v


U, V = 0.3, 0.7
MU, MV, MW = mp.mpf(0.3), mp.mpf(0.7), mp.mpf(0.8)
KINDS = {
    "observed": ((0, 0), lambda n, t: density(n, MU, MV, t)),
    "left": ((0, -1), lambda n, t: given(n, MV, MU, t)),
    "right": ((0, 1), lambda n, t: 1 - given(n, MU, MV, t)),
    "interval": (
        (0, 2),
        lambda n, t: given(n, MU, MW, t) - given(n, MU, MV, t),
    ),
    "side": ((-1, 1), lambda n, t: MU - cdf(n, MU, MV, t)),
    "strip": ((-1, 2), lambda n, t: cdf(n, MU, MW, t) - cdf(n, MU, MV, t)),
}


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize(
    "name", ["Gaussian", "Clayton", "Gumbel", "Joe", "Frank"]
)
def test_a_row_far_below_a_float_is_its_own(name, kind):
    """Each kind of row at a dependence that all but rules it out."""
    if name == "Gaussian" and kind in ("side", "strip"):
        pytest.skip("by itself, below")
    family = {f.name: f for f in FAMILIES}[name]
    theta = {"Gaussian": 1 - 2e-4}.get(name, 2500.0)
    codes, exact = KINDS[kind]
    x = (V, U) if kind == "left" else (U, V)
    lo, hi = np.array([x]), np.array([[x[0], 0.8]])
    c = np.array([codes])
    ends = {"xl": lo, "xr": hi} if codes[1] == 2 else {}
    dims = prepared(family, np.array([x]), c, **ends)
    known = np.ones(1, dtype=bool)
    got = float(family._rows_loglik([theta], dims, known)[0])
    with mp.workdps(1500 if name == "Gaussian" else 6000):
        want = float(mp.log(exact(name, mp.mpf(theta))))
    assert known[0] and want < np.log(_LOG_FLOOR)
    assert got == pytest.approx(want, rel=1e-9)


def test_the_gaussian_mass_of_a_quadrant_far_below_a_float():
    rho = 1 - 2e-4
    dims = prepared(Gaussian, np.array([[U, V]]), np.array([[-1, 1]]))
    got = float(Gaussian._rows_loglik([rho], dims)[0])
    with mp.workdps(40):
        a, b = (mp.sqrt(2) * mp.erfinv(2 * mp.mpf(p) - 1) for p in (U, V))
        s = mp.sqrt(1 - mp.mpf(rho) ** 2)

        def f(x):
            return mp.npdf(x) * mp.erfc((b - rho * x) / s / mp.sqrt(2)) / 2

        # (its mass is within a few s^2 of the corner)
        ends = [a - k * s for k in (8, 4, 2, 1, 0.5, 0.2, 0.1, 0.03, 0)]
        want = float(mp.log(mp.quad(f, ends)))
    assert want < np.log(_LOG_FLOOR)
    assert got == pytest.approx(want, rel=1e-9)


def test_rows_with_two_intervals_are_a_difference_of_differences():
    """A box off the diagonal: rounding, about 1e-17, was its likelihood."""
    x = np.array([[0.2, 0.8]])
    lo, hi = np.array([[0.1, 0.7]]), np.array([[0.2, 0.8]])
    dims = prepared(Clayton, x, np.array([[2, 2]]), xl=lo, xr=hi)
    got = float(Clayton._rows_loglik([500.0], dims)[0])
    with mp.workdps(3000):
        a, b, c, d = (mp.mpf(p) for p in (0.1, 0.2, 0.7, 0.8))
        t = mp.mpf(500)
        want = cdf("Clayton", b, d, t) - cdf("Clayton", a, d, t)
        want -= cdf("Clayton", b, c, t) - cdf("Clayton", a, c, t)
        want = float(mp.log(want))
    assert got == pytest.approx(want, rel=1e-9)


def test_a_row_with_no_form_in_logs_is_not_known(monkeypatch):
    """The t copula's quadrants have none: at the floor, or lost in the
    rounding of a difference, a row is said not to be known, and such a fit
    is not verified."""
    x = np.array([[0.2, 0.9], [0.5, 0.5], [0.4, 0.45]])
    c = np.array([[2, 1], [0, 0], [0, 0]])
    lo, hi = x.copy(), x.copy()
    lo[0, 0], hi[0, 0] = 0.1, 0.2
    dims = prepared(StudentT, x, c, xl=lo, xr=hi)
    n = np.ones(3)
    assert StudentT._tail_is_known([0.5, 5.0], dims, n)
    assert not StudentT._tail_is_known([1 - 1e-9, 1e6], dims, n)
    assert StudentT._tail_is_known([1 - 1e-9, 1e6], dims, np.array([0, 1, 1]))
    monkeypatch.setattr(
        type(Clayton), "_tail_is_known", lambda *args: False, raising=False
    )
    with pytest.warns(UserWarning, match="too small for floating point"):
        model = Clayton.fit(
            np.array([[0.2, 0.3], [0.5, 0.4], [0.7, 0.9], [0.6, 0.25]]),
            margins=[Uniform(), Uniform()],
        )
    assert model.maximum == "unverified"


def test_a_margins_density_far_below_a_float():
    margin = sp.Weibull.from_params([10, 5])
    dim = Clayton._prepare_dim(
        margin,
        *(np.array([40.0]), np.zeros(1)),
        *([np.array([40.0])] * 2),
        np.array([-np.inf]),
        np.array([np.inf]),
    )
    # log(5/10 (x/10)^4) - (x/10)^5
    assert dim["logf"][0] == pytest.approx(
        np.log(0.5 * 4.0**4) - 4.0**5, rel=1e-12
    )


def test_a_censored_series_of_three_far_below_a_float():
    """One censored series given two: in logs, as with two series."""
    from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes

    three = for_axes("Gaussian", 3, "unstructured")
    x = np.array([[U, 0.5, V]])
    data = MultivariateSurpyvalData(x, c=np.array([[0, 0, 1]]))
    dims = [
        three._prepare_dim(Uniform(), *data.dimension(d)) for d in range(3)
    ]
    rho = 1 - 2e-4
    known = np.ones(1, dtype=bool)
    got = float(three._rows_loglik([0.0, rho, 0.0], dims, known)[0])
    two = prepared(Gaussian, x[:, [0, 2]], np.array([[0, 1]]))
    assert known[0] and got < np.log(_LOG_FLOOR)
    assert got == pytest.approx(float(Gaussian._rows_loglik([rho], two)[0]))


def test_a_t_fit_keeps_its_logs():
    # (it had them already, for its density and h-functions)
    dims = prepared(StudentT, np.array([[U, V]]))
    got = float(StudentT._rows_loglik([1 - 1e-12, 200.0], dims)[0])
    assert got < np.log(_LOG_FLOOR)


def test_a_t_rectangle_too_far_out_for_its_mass_is_not_known():
    """Three series, a small ``nu``: the limits' squares overflow and the
    mass is worked out in logs. Where two conditions rule each other out
    nothing is left of it, and the floor under it is said to be one."""
    from surpyval.multivariate.parametric.copula.elliptical_nd import (
        _log_mass_of_far,
    )

    corr = np.array([[1.0, -1 + 1e-14], [-1 + 1e-14, 1.0]])
    # both above 1e3, with a correlation of nearly -1; and both free
    signs = [np.array([[1.0, 1.0], [-1.0, -1.0]]), np.ones((2, 2))]
    logs = [
        np.array([[np.log(1e3), np.log(1e3)], [np.inf, np.inf]]),
        np.full((2, 2), np.inf),
    ]
    value, lost = _log_mass_of_far(signs, logs, corr, 200.0)
    assert lost.tolist() == [True, False]
    assert value[1] == pytest.approx(0.0, abs=1e-9)


def test_a_fit_resting_on_an_unknown_far_mass_is_not_verified(monkeypatch):
    from surpyval.multivariate.parametric.copula import elliptical_nd

    three = elliptical_nd.for_axes("StudentT", 3, "unstructured")
    x = np.array([[1e-9, 0.5, 0.6], [0.5, 0.4, 0.3]])
    data = MultivariateSurpyvalData(x, c=np.array([[0, 0, 1], [0, 0, 0]]))
    dims = [
        three._prepare_dim(Uniform(), *data.dimension(d)) for d in range(3)
    ]
    # (nu = 0.05: the quantile at 1e-9 is about -1e170)
    at = [0.3, 0.2, 0.1, 0.05]
    assert three._tail_is_known(at, dims, np.ones(2))
    real = elliptical_nd._log_mass_of_far

    def nothing(*args):
        value, lost = real(*args)
        return value, np.ones_like(lost)

    monkeypatch.setattr(elliptical_nd, "_log_mass_of_far", nothing)
    assert not three._tail_is_known(at, dims, np.ones(2))
    assert three._tail_is_known(at, dims, np.array([0, 1]))


WINDOWS = {
    "closed": ((0.1, 0.2), (0.7, 0.9)),
    "open below": ((0.0, 0.2), (0.7, 0.9)),
    "open above": ((0.1, 0.2), (0.7, 1.0)),
    "a corner": ((0.0, 0.2), (0.7, 1.0)),
    "one series": ((0.1, 0.2), (0.0, 1.0)),
}


@pytest.mark.parametrize("window", list(WINDOWS))
@pytest.mark.parametrize("theta", [3.0, 40.0, 400.0])
@pytest.mark.parametrize("name", ["Clayton", "Gumbel", "Joe", "Frank"])
def test_the_mass_of_a_window(name, theta, window):
    """A window closed on the right was a difference of four values of the
    CDF: a Clayton with theta = 40 gave the first a log mass of -690.8, where
    it is -55.4, and a fit to such data went to a false peak."""
    family = {f.name: f for f in FAMILIES}[name]
    (a, b), (c, d) = WINDOWS[window]
    dims = [
        {"ul": np.array([lo]), "ur": np.array([hi])}
        for lo, hi in ((a, b), (c, d))
    ]
    known = np.ones(1, dtype=bool)
    got = float(family._trunc_logmass([theta], *dims, known)[0])

    def C(u, v):
        if u == 0 or v == 0:
            return mp.mpf(0)
        u, v = mp.mpf(u), mp.mpf(v)
        if u == 1 or v == 1:
            return u if v == 1 else v
        return cdf(name, u, v, mp.mpf(theta))

    with mp.workdps(2000):
        want = float(mp.log(C(b, d) - C(a, d) - C(b, c) + C(a, c)))
    assert known[0]
    assert got == pytest.approx(want, rel=1e-11, abs=1e-11)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("family", [Clayton, Gumbel, Joe])
def test_a_fit_with_closed_windows_is_at_its_peak(family):
    """Pairs of strong dependence, and three units only seen because they
    lie in a window that the dependence all but empties."""
    r = np.random.default_rng(5)
    u = np.sort(r.uniform(0.05, 0.95, 40))
    x = np.column_stack([u, np.clip(u + 0.01 * r.normal(size=40), 0.01, 0.99)])
    x = np.r_[x, [[0.24, 0.61], [0.2, 0.62], [0.23, 0.65]]]
    t = np.empty((43, 2, 2))
    t[:, :, 0], t[:, :, 1] = -np.inf, np.inf
    t[40:] = [[0.1, 0.25], [0.6, 0.85]]
    margins = [Uniform(), Uniform()]
    model = family.fit(x, t=t, margins=margins)
    data = MultivariateSurpyvalData(x, t=t)
    dims = [family._prepare_dim(Uniform(), *data.dimension(d)) for d in (0, 1)]
    here = family.neg_ll(model.params, dims, data.n)
    grid = np.geomspace(0.2, 300, 200) + (family is not Clayton)
    assert min(family.neg_ll([g], dims, data.n) for g in grid) > here - 1e-6


def test_a_gaussian_box_is_one_integral():
    """Beside the plain difference where that has its digits, and at an end
    without a limit."""
    from surpyval.multivariate.parametric.copula._scores import _log_normal_box
    from surpyval.multivariate.parametric.copula.elliptical import _normal_cdf2

    r = np.random.default_rng(1)
    x0, y0 = r.normal(size=(2, 200))
    x1 = x0 + r.uniform(0.01, 2, 200)
    y1 = y0 + r.uniform(0.01, 2, 200)
    for rho in (0.0, 0.3, -0.6, 0.9, -0.99, 0.9999):
        plain = _normal_cdf2(x1, y1, rho) - _normal_cdf2(x0, y1, rho)
        below = _normal_cdf2(x1, y0, rho) - _normal_cdf2(x0, y0, rho)
        for low, mass in ((y0, plain - below), (-np.inf, plain)):
            got = _log_normal_box(x0, x1, low, y1, rho)
            sure = mass > 1e-4
            np.testing.assert_allclose(
                got[sure], np.log(mass[sure]), rtol=0, atol=2e-11
            )
    # (rho = 0.99909, a box 38 standard deviations off: by mpmath)
    far = _log_normal_box(
        *(np.array([v]) for v in (0.318249, 0.788681, -1.438445, -1.298876)),
        0.999087,
    )
    assert np.isfinite(far[0]) and -900 < far[0] < -600


@pytest.mark.parametrize("name", ["Clayton", "Gumbel", "Joe", "Frank"])
def test_random_windows_against_their_exact_mass(name):
    """Windows anywhere in the square, at a dependence from weak to strong."""
    family = {f.name: f for f in FAMILIES}[name]
    r = np.random.default_rng(19)
    for _ in range(40):
        theta = float(1 + 10 ** r.uniform(-1, 2.3))
        a, c = r.uniform(0.02, 0.9, 2)
        b, d = a + (0.98 - a) * r.uniform(), c + (0.98 - c) * r.uniform()
        dims = [
            {"ul": np.array([lo]), "ur": np.array([hi])}
            for lo, hi in ((a, b), (c, d))
        ]
        known = np.ones(1, dtype=bool)
        got = float(family._trunc_logmass([theta], *dims, known)[0])
        with mp.workdps(1200):
            u0, u1, v0, v1, t = (mp.mpf(float(p)) for p in (a, b, c, d, theta))
            mass = cdf(name, u1, v1, t) - cdf(name, u0, v1, t)
            mass -= cdf(name, u1, v0, t) - cdf(name, u0, v0, t)
            want = float(mp.log(mass))
        assert known[0]
        # (the plain difference, above 1e-6, is off by about 1e-16 of 1)
        assert got == pytest.approx(want, rel=1e-9, abs=1e-8)


def test_a_window_whose_mass_is_not_known_is_said_not_to_be():
    """The Student-t has no form of its quadrants in logs."""
    window = {"ul": np.array([0.1]), "ur": np.array([0.2])}
    other = {"ul": np.array([0.7]), "ur": np.array([0.9])}
    for params, sure in (([0.5, 5.0], True), ([1 - 1e-9, 1e6], False)):
        known = np.ones(1, dtype=bool)
        StudentT._trunc_logmass(params, window, other, known)
        assert bool(known[0]) is sure


@pytest.mark.filterwarnings("ignore")
def test_a_gaussian_box_at_a_correlation_that_rounds_to_one():
    from surpyval.multivariate.parametric.copula._scores import _log_normal_box

    ends = [np.array([v]) for v in (-0.3, 0.1, 0.2, 0.7)]
    for rho in (-1.0, 1.0):
        assert np.isnan(_log_normal_box(*ends, rho)).all()
    # Exact pairs on a line and intervals on it too
    u = np.linspace(0.1, 0.9, 10)
    x = np.column_stack([np.r_[u, 0.3, 0.6], np.r_[1 - u, 0.65, 0.35]])
    hi = x.copy()
    hi[10:] += 0.1
    c = np.zeros((12, 2), dtype=int)
    c[10:] = 2
    margins = [Uniform(), Uniform()]
    model = Gaussian.fit(x, c=c, xl=x, xr=hi, margins=margins)
    assert -1 < model.params[0] < -0.99


@pytest.mark.parametrize(
    "params, codes, ends",
    [
        (
            (0.64296375436047, -0.39516336626072124, 0.13646935221556888)
            + (0.027062880006532914,),
            (2, 2, 0),
            [(1e-10, 1.3778331914674293e-08)]
            + [(0.015819442241898365, 0.9546922877409421)]
            + [(0.3830686623888907,) * 2],
        ),
        (
            (-0.6897620312254116, 0.523003999963694, -0.009441021193040688)
            + (0.03388888521195465,),
            (2, 2, 0),
            [(1e-10, 0.00029074922292637276)]
            + [(0.8760824729835489, 0.9998116810502446)]
            + [(1.7489060940856666e-09,) * 2],
        ),
        (
            (0.17351947668519485, -0.40307986589352374, -0.5802634075009634)
            + (0.01657966083012978,),
            (0, 2, 0),
            [(0.26563248843508236,) * 2]
            + [(0.0010879961404757959, 0.0010880042781616127)]
            + [(0.9992886983926498,) * 2],
        ),
    ],
    ids=["a", "b", "c"],
)
def test_t_rows_that_are_only_rounding_are_not_known(params, codes, ends):
    """Few degrees of freedom, and an interval that has lost its digits
    beside a value far out (an independent reader's rows): they counted as
    known, off by 331, 252 and 0.08 in the log."""
    from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes

    dims = [
        {
            "c": np.array([c]),
            "u": np.array([low]),
            "ulo": np.array([low]),
            "uhi": np.array([high]),
            "ul": np.zeros(1),
            "ur": np.ones(1),
            "logf": np.zeros(1),
            "has_trunc": False,
        }
        for c, (low, high) in zip(codes, ends)
    ]
    known = np.ones(1, dtype=bool)
    copula = for_axes("StudentT", 3, "unstructured")
    copula._rows_loglik(np.array(params), dims, known)
    assert not known[0]

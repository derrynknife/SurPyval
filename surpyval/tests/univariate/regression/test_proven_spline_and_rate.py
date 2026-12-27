"""The Royston-Parmar splines and the additive hazards model with a
constant baseline are "verified" where they are proven to be at the maximum
of their likelihood, to within 1e-6, over every parameter value there is
(``concave.spline_coordinates``, ``concave.rate_coordinates``).

The likelihoods here are written apart from the package's, in 40 digits."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as surv
from surpyval.tests.univariate.regression._exact_rise import rise_near
from surpyval.univariate.parametric.royston_parmar import (
    FallingCurveError,
    falling_curve_allowed,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

INF = float("inf")


def quiet(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


# -- the likelihoods ----------------------------------------------------------


def spline(x, knots, gamma, exact=mp):
    """The restricted cubic spline and its slope, in ``y = log x``
    (Durrleman and Simon 1989)."""
    y = exact.log(x)
    first, last = knots[0], knots[-1]
    value, slope = gamma[0] + gamma[1] * y, gamma[1]
    for k, g in zip(knots[1:-1], gamma[2:]):
        share = (last - k) / (last - first)
        for at, w in ((k, 1), (first, -share), (last, share - 1)):
            up = (y - at) * (y > at)
            value = value + g * w * up**3
            slope = slope + 3 * g * w * up**2
    return value, slope


def _tails(scale, eta):
    """``S`` and the density in ``eta``."""
    if scale == "hazard":
        return mp.exp(-mp.exp(eta)), mp.exp(eta - mp.exp(eta))
    if scale == "odds":
        s = 1 / (1 + mp.exp(eta))
        return s, s * (1 - s)
    return mp.ncdf(-eta), mp.npdf(eta)


def spline_likelihood(scale, knots, rows, gamma, beta):
    """``rows`` are ``(low, high, c, z, opens)``."""
    out = mp.mpf(0)
    for low, high, c, z, opens in rows:
        shift = mp.fsum(b * v for b, v in zip(beta, z))

        def sf(x):
            return _tails(scale, spline(x, knots, gamma)[0] + shift)[0]

        if c == 0:
            value, slope = spline(low, knots, gamma)
            if not slope > 0:
                return -mp.inf
            out += mp.log(_tails(scale, value + shift)[1] * slope / low)
        elif c == 1:
            out += mp.log(sf(low))
        elif c == -1:
            out += mp.log(1 - sf(low))
        else:
            out += mp.log(sf(low) - sf(high))
        if opens > 0:
            out -= mp.log(sf(opens))
    return out


def rate_likelihood(rows, rate, beta):
    """``rows`` are ``(low, high, c, z, opens, closes)``."""
    out = mp.mpf(0)
    for low, high, c, z, opens, closes in rows:
        h = rate + mp.fsum(b * v for b, v in zip(beta, z))

        def sf(x):
            return mp.mpf(0) if x == mp.inf else mp.exp(-h * x)

        if c == 0:
            out += mp.log(h) - h * low
        else:
            start = opens if c == -1 else low
            end = closes if c == 1 else high
            out += mp.log(sf(start) - sf(end))
        if opens > 0 or closes < mp.inf:
            out -= mp.log(sf(opens) - sf(closes))
    return out


# -- the samples --------------------------------------------------------------

CODES = {"exact": [0], "right": [0, 0, 1], "any": [0, 0, 1, -1, 2]}


def sample(rng, kind, n, p, windows=()):
    """``(x, Z, c, keywords, rows)`` of ages about 10."""
    Z = np.where(
        rng.random(p) < 0.5,
        rng.normal(size=(n, p)).round(2),
        rng.integers(0, 2, (n, p)),
    )
    x = np.ceil(100 * rng.weibull(1.5, n) * np.exp(-0.3 * Z.sum(axis=1)))
    x = (x + 5.0) / 10.0
    c = rng.choice(CODES[kind], n)
    c[:6] = 0
    high = np.where(c == 2, x + rng.integers(1, 9, n), x)
    opens, closes = np.zeros(n), np.full(n, INF)
    kwargs = {}
    if "entry" in windows:
        opens = np.floor(10 * x * rng.uniform(0, 0.9, n)) / 10
        kwargs["tl"] = opens
    if "end" in windows:
        closes = high + rng.integers(4, 40, n)
        kwargs["tr"] = closes
    rows = [
        (
            *(mp.mpf(float(v)) for v in (x[i], high[i])),
            int(c[i]),
            [mp.mpf(float(v)) for v in Z[i]],
            mp.mpf(float(opens[i])),
            mp.mpf(float(closes[i])),
        )
        for i in range(n)
    ]
    return np.c_[x, high] if np.any(c == 2) else x, Z, c, kwargs, rows


def short_by(model, likelihood):
    """How far the fit is below the maximum next to it, in 40 digits."""
    with mp.workdps(40):
        V = np.asarray(model.covariance(), dtype=float)
        size = np.sqrt(np.diag(V))
        L = size[:, None] * np.linalg.cholesky(V / np.outer(size, size))
        d = len(L)
        start = [mp.mpf(float(v)) for v in model.params]
        root = [[mp.mpf(float(v)) for v in row] for row in L]

        def fun(u):
            return likelihood(
                [
                    a + mp.fsum(r * v for r, v in zip(row, u))
                    for a, row in zip(start, root)
                ]
            )

        return rise_near(fun, d)


# -- splines ------------------------------------------------------------------


def fit_spline(rng, scale, df, p, kind, n, late=False):
    """The fit, and its likelihood as a function of all its parameters."""
    x, Z, c, kwargs, rows = sample(
        rng, kind, n, max(p, 1), ("entry",) if late else ()
    )
    rows = [row[:5] for row in rows]
    if p:
        fitter = surv.RoystonParmarRegression(df, scale)
        m = quiet(fitter.fit, x, Z, c=c, **kwargs)
        knots, sign = m.distribution.knots, 1 if scale == "hazard" else -1
    else:
        m = quiet(surv.RoystonParmar.fit, x, c, df=df, scale=scale, **kwargs)
        rows = [(*row[:3], [], row[4]) for row in rows]
        knots, sign = m.knots, 1
    knots = [mp.mpf(float(k)) for k in knots]
    k = len(knots)

    def likelihood(q):
        return spline_likelihood(
            scale, knots, rows, q[:k], [sign * b for b in q[k:]]
        )

    return m, likelihood


def rises(m):
    """Whether the fitted spline rises everywhere, on a fine grid."""
    knots = m.knots if hasattr(m, "knots") else m.distribution.knots
    y = np.linspace(knots[0] - 1, knots[-1] + 1, 4001)
    slope = spline(np.exp(y), knots, m.params[: len(knots)], np)[1]
    return bool(np.min(slope) > 0)


SPLINES = [
    (scale, df, p, kind)
    for scale in ("hazard", "odds", "normal")
    for df in (1, 2, 3)
    for p in (0, 1, 2)
    for kind in ("right", "any")
    if p == 0 or scale != "normal"
]


@pytest.mark.parametrize("case", SPLINES, ids=lambda c: "-".join(map(str, c)))
def test_the_maximum_of_a_spline_is_no_higher_than_the_fit_says(case):
    rng = np.random.default_rng([20261228, SPLINES.index(case)])
    m, likelihood = fit_spline(rng, *case, 25)
    if not rises(m):
        assert m.maximum == "not proven" and m.maximum_gap is None
        return
    assert m.maximum == "verified"
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN
    assert 0 <= short_by(m, likelihood) <= m.maximum_gap


@pytest.mark.parametrize(
    "scale, df, p, proven",
    [
        ("hazard", 1, 0, True),
        ("hazard", 1, 2, True),
        ("odds", 1, 1, False),
        ("hazard", 2, 0, False),
        ("odds", 3, 1, False),
    ],
)
def test_late_entry_is_proven_of_the_weibull_among_the_splines(
    scale, df, p, proven
):
    rng = np.random.default_rng([20261229, df, p])
    m, likelihood = fit_spline(rng, scale, df, p, "right", 40, late=True)
    assert m.maximum == ("verified" if proven else "not proven")
    assert (m.maximum_gap is not None) == proven
    if proven:
        assert 0 <= short_by(m, likelihood) <= m.maximum_gap


def test_a_spline_that_falls_somewhere_is_not_claimed():
    """It is refused, or, where a caller only starts from it, not proven."""
    x = [1.0, 1.1, 1.2, 1.3, 30.0, 31.0, 32.0, 33.0]
    with pytest.raises(FallingCurveError):
        surv.RoystonParmar.fit(x, df=3)
    with falling_curve_allowed():
        m = quiet(surv.RoystonParmar.fit, x, df=3)
    assert not rises(m)
    assert m.maximum != "verified" and m.maximum_gap is None


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_no_search_goes_above_a_proven_spline(scale):
    rng = np.random.default_rng([20261230, scale == "odds"])
    for _ in range(4):
        x, Z, c, _, _ = sample(rng, "right", 30, 1)
        fitter = surv.RoystonParmarRegression(2, scale)
        m = quiet(fitter.fit, x, Z, c=c)
        assert m.maximum == "verified"
        sign = 1 if scale == "hazard" else -1
        knots = m.distribution.knots

        def negative(q):
            value, slope = spline(x, knots, q[:3], np)
            eta = value + sign * Z[:, 0] * q[3]
            if not np.all(slope[c == 0] > 0):
                return np.inf
            with np.errstate(over="ignore"):
                if scale == "hazard":
                    each = -np.exp(eta) + (c == 0) * eta
                else:
                    each = (c == 0) * eta - (1 + (c == 0)) * np.logaddexp(
                        0, eta
                    )
            failed = c == 0
            return -float(
                np.sum(each) + np.sum(np.log(slope[failed] / x[failed]))
            )

        here = negative(np.asarray(m.params))
        assert here == pytest.approx(m.neg_ll(), abs=1e-8)
        for _ in range(6):
            start = np.r_[rng.normal(-4, 2), rng.uniform(0.3, 4), 0, 0]
            start[3] = rng.normal()
            found = minimize(
                negative,
                start,
                method="Nelder-Mead",
                options={"maxiter": 3000},
            )
            assert here - found.fun <= m.maximum_gap + 1e-9


def test_a_saved_spline_keeps_its_proof():
    x = np.random.default_rng(3).weibull(1.5, 40) + 0.1
    m = surv.RoystonParmar.fit(x, df=2)
    again = surv.from_dict(m.to_dict())
    assert again.maximum == "verified" and again.maximum_gap == m.maximum_gap


@pytest.mark.parametrize(
    "x, c",
    [
        ([1, 2, 3, 4], [1, 1, -1, -1]),
        ([1, 2, 3, 4], [-1, -1, -1, -1]),
        ([[1, 5], [2, 2], [3, 9]], [2, 1, 2]),
    ],
)
@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_data_that_one_age_explains_are_refused(x, c, scale):
    """The straight line through 0 at that age, ever steeper, comes as near
    to the highest value there is, 0, as asked for."""
    knots = np.log([1.0, 3.0, 9.0])
    with pytest.raises(NoFiniteMaximumError, match="single failure"):
        surv.RoystonParmar.fit(np.array(x, float), c, knots=knots, scale=scale)


def test_data_that_no_one_age_explains_are_fitted():
    x, c = [1, 2, 3, 4, 2, 5], [1, 1, -1, -1, -1, 1]
    m = quiet(surv.RoystonParmar.fit, x, c, df=1)
    assert m.maximum == "verified"


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_a_regression_that_age_and_covariates_separate_is_refused(scale):
    x = [1.0, 2, 3, 4, 3, 4, 6, 8]
    Z, c = [0.0] * 4 + [1.0] * 4, [1, 1, -1, -1] * 2
    fitter = surv.RoystonParmarRegression(2, scale)
    x += [2.5, 5.0]
    # An exact failure in each group, which the direction leaves still
    with pytest.raises(NoFiniteMaximumError, match="without end"):
        fitter.family(np.log([1.0, 3.0, 8.0])).fit(
            np.array(x), np.array([*Z, 0.0, 1.0]), c=[*c, 0, 0]
        )


# -- a constant hazard and an additive effect ---------------------------------

RATES = [
    (kind, windows, p)
    for kind in ("right", "any", "exact")
    for windows in ((), ("entry",), ("end",), ("entry", "end"))
    for p in (1, 2)
]


@pytest.mark.parametrize("case", range(len(RATES)))
def test_the_maximum_of_a_rate_is_no_higher_than_the_fit_says(case):
    kind, windows, p = RATES[case]
    rng = np.random.default_rng([20261231, case])
    x, Z, c, kwargs, rows = sample(rng, kind, 40, p, windows)
    m = quiet(surv.ExponentialAH.fit, x, Z, c=c, **kwargs)
    hazards = m.params[0] + Z @ m.params[1:]
    if m.maximum != "verified":
        # on the edge of the model: no rate, or a row with no hazard
        assert m.maximum_gap is None
        assert min(m.params[0], hazards.min()) < 1e-6 * hazards.max()
        return
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN
    short = short_by(m, lambda q: rate_likelihood(rows, q[0], q[1:]))
    assert 0 <= short <= m.maximum_gap


def test_a_group_only_ever_found_failed_is_refused():
    x, Z = [2.0, 5, 9, 7, 8], [0, 0, 0, 1, 1]
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows"):
        surv.ExponentialAH.fit(x, Z, c=[0, 0, 0, -1, -1])
    # (the same one about the covariate means)
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows"):
        surv.ExponentialAH.fit(x, Z, c=[0, 0, 0, -1, -1], center=True)
    # an age at which one of them was still running bounds its hazard
    m = surv.ExponentialAH.fit([*x, 6.0], [*Z, 1], c=[0, 0, 0, -1, -1, 1])
    assert m.maximum == "verified"


def test_a_hazard_that_can_only_rise_with_the_rate_falling_is_fitted():
    """A group found failed at Z = -1, and none seen at Z = 0: its hazard
    can only rise if the rate, at 0, does not fall."""
    x, Z = [2.0, 5, 9, 7, 8], [1, 1, 1, -1, -1]
    with pytest.raises(NoFiniteMaximumError):
        surv.ExponentialAH.fit(x, Z, c=[0, 0, 0, -1, -1])
    # beyond Z = 0 from the failures the rate would have to fall
    x, Z = [2.0, 5, 9, 7, 8], [1, 1, 1, 2, 2]
    m = quiet(surv.ExponentialAH.fit, x, Z, c=[0, 0, 0, -1, -1])
    # (the best rate is 0, which the model comes as near to as asked for)
    assert m.maximum == "verified" and 0 < m.params[0] < 1e-6


def test_a_group_with_no_failure_has_its_maximum_on_the_edge():
    """No hazard at all: in the model, and the best there is."""
    x, Z = np.array([2.0, 5, 9, 7, 8]), np.array([0, 0, 0, 1, 1])
    with pytest.warns(UserWarning, match="maximum is on the boundary"):
        m = surv.ExponentialAH.fit(x, Z, c=[0, 0, 0, 1, 1])
    assert m.maximum == "verified" and m.maximum_gap <= PROVEN_WITHIN
    assert m.held_at == 7
    assert m.params == pytest.approx([3 / 16, -3 / 16], rel=1e-4)


def test_a_best_rate_of_0_is_said_with_what_to_do():
    """Of lives seen only if they ended by some time: the proof for the
    others has the edge of the model in it."""
    x, Z = [1, 0.9, 1.1, 300, 200, 250.0], [2, 2, 2, 1, 1, 1]
    with pytest.warns(UserWarning, match="highest where the rate.*center"):
        m = surv.ExponentialAH.fit(x, Z, tr=1000.0)
    assert m.maximum == "unverified"
    about = surv.ExponentialAH.fit(x, Z, tr=1000.0, center=True)
    assert about.maximum == "verified" and about.neg_ll() < m.neg_ll() - 10


def test_late_entry_leaves_a_spline_a_peak_below_a_better_curve():
    """So no coordinates make its likelihood concave: one inner knot, five
    units that all entered late, and two rising splines."""
    lives, entries = (
        "0.36 0.64 0.79 1.24 1.84",
        "0.278 0.207 0.678 0.386 1.6",
    )
    rows = [
        (mp.mpf(x), mp.mpf(x), c, [], mp.mpf(entry))
        for x, entry, c in zip(lives.split(), entries.split(), [0, 0, 0, 0, 1])
    ]
    knots = [mp.log(mp.mpf(v)) for v in ("0.36", "0.7", "1.24")]

    def value(gamma):
        return float(spline_likelihood("hazard", knots, rows, gamma, []))

    with mp.workdps(30):
        peak = np.array([1.15456564, 2.15864283, 1.0303081])
        rng = np.random.default_rng(0)
        ways = rng.normal(size=(60, 3))
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        here = value(peak)
        assert all(value(peak + 0.05 * way) < here - 1e-4 for way in ways)
        scale = np.exp(-12.0)
        better = [12.0, 0.698551 * scale, -1.933253 * scale]
        assert value(better) > here + 0.05
    for gamma in (peak, better):
        slope = spline(np.exp(np.linspace(-3, 2, 2001)), knots, gamma, np)[1]
        assert min(slope) > 0


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_a_splines_windows_keep_their_digits_far_down_the_tail(scale):
    """A difference of survivals next to 1 has none left."""
    from surpyval.univariate.parametric.royston_parmar import spline_objective

    x = np.array([[1.0, 1.1], [2.0, 2.0], [9.0, 9.5], [1.2, 1.2]])
    c = np.array([2, -1, 2, 0])
    data = surv.SurpyvalData(x, c)
    knots = np.log([1.0, 3.0, 10.0])
    for gamma in ([-45.0, 9.0, 0.3], [-8.0, 2.5, 0.1], [-32.0, 14.0, 0.02]):
        rows = [
            (mp.mpf(float(a)), mp.mpf(float(b)), k, [], mp.mpf(0))
            for (a, b), k in zip(x, c)
        ]
        with mp.workdps(700):
            true = -spline_likelihood(
                scale,
                [mp.mpf(float(k)) for k in knots],
                rows,
                [mp.mpf(g) for g in gamma],
                [],
            )
        got = spline_objective(data, knots, scale)(np.array(gamma))
        assert got == pytest.approx(float(true), rel=1e-10)


def test_a_row_that_says_nothing_still_has_a_hazard():
    """Found failed by the end of its own window: a direction that takes its
    hazard below 0 leaves the model, and the data were refused for one."""
    x = [5, 1.2, 5.1, 5.1, 1.6, 5.9, 6.7]
    Z = [[0, 1], [3, 3], [3, 2], [0, 1], [2, 3], [1, 0], [2, 2]]
    tr = [INF, 1.2, INF, INF, 1.6, INF, INF]
    m = quiet(surv.ExponentialAH.fit, x, Z, c=[0, -1, -1, 0, -1, -1, 0], tr=tr)
    assert np.all(m.params[0] + np.array(Z) @ m.params[1:] > -1e-9)

"""The cover of every baseline for a proportional hazards or odds regression
(``_baseline_cover``): no ceiling is below the likelihood, worked out here by
scipy alone, and the fits that it proves are at the top."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.tests._helpers import but_scipys_own, warnings_are_errors
from surpyval.univariate.regression._baseline_cover import (
    BETWEEN,
    EXACT,
    FAILED,
    RUNNING,
    Problem,
)
from surpyval.univariate.regression._baseline_curves import curve_of
from surpyval.univariate.regression._covered import (
    closes_on_one_age,
    cover_proof,
)
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
from surpyval.univariate.regression.proportional_hazards import (
    proportional_hazards_fitter,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

LAWS = {
    "normal": stats.norm,
    "logistic": stats.logistic,
    "smallest": stats.gumbel_l,
    "largest": stats.gumbel_r,
}
CURVES = [
    ("hazard", "normal"),
    ("hazard", "logistic"),
    ("hazard", "largest"),
    ("odds", "normal"),
    ("odds", "smallest"),
    ("odds", "largest"),
]
#: Each regression: its link, the law of its baseline and whether that is of
#: the log of the age.
MODELS = {
    "LogNormalPH": (surv.LogNormalPH, "hazard", "normal", True),
    "NormalPH": (surv.NormalPH, "hazard", "normal", False),
    "LogisticPH": (surv.LogisticPH, "hazard", "logistic", False),
    "PH(LogLogistic)": (surv.PH(surv.LogLogistic), "hazard", "logistic", True),
    "PH(GumbelLEV)": (surv.PH(surv.GumbelLEV), "hazard", "largest", False),
    "WeibullPO": (surv.WeibullPO, "odds", "smallest", True),
    "GumbelPO": (surv.GumbelPO, "odds", "smallest", False),
    "LogNormalPO": (surv.LogNormalPO, "odds", "normal", True),
    "NormalPO": (surv.NormalPO, "odds", "normal", False),
    "PO(GumbelLEV)": (surv.PO(surv.GumbelLEV), "odds", "largest", False),
    "ExponentialPO": (surv.ExponentialPO, "odds", "smallest", True),
    "PO(Rayleigh)": (surv.PO(surv.Rayleigh), "odds", "smallest", True),
}


def quiet_fit(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def log_likelihood(link, law, t, eta, y, kind, n, since=None):
    """That of the ``y``, by scipy's own functions of the baseline."""
    some = kind == BETWEEN
    if np.any(some):
        # from the nearer tail: a difference of two chances next to 1 is lost
        def each(ends, code):
            one = np.ones(1)
            return np.array(
                [
                    log_likelihood(
                        link, law, t, e[None], v[None], np.array([code]), one
                    )
                    for e, v in zip(eta[some], ends[some])
                ]
            )

        after, by = each(since, RUNNING), each(y, RUNNING)
        before, until = each(since, FAILED), each(y, FAILED)
        inside = np.where(
            until < by,
            until + np.log(-np.expm1(before - until)),
            after + np.log(-np.expm1(by - after)),
        )
        rest = ~some
        return log_likelihood(
            link, law, t, eta[rest], y[rest], kind[rest], n[rest]
        ) + float(inside @ n[some])
    g, v = LAWS[law], t[0] + t[1] * y
    log_S, log_F, log_f = g.logsf(v), g.logcdf(v), g.logpdf(v)
    if link == "hazard":
        H = -np.exp(eta) * log_S
        failed = np.where(H > 0, np.log(-np.expm1(-H)), -np.inf)
        rows = [log_f - log_S + eta - H, -H, failed]
    else:
        both = np.logaddexp(log_S, log_F + eta)
        rows = [log_f + eta - 2 * both, log_S - both, log_F + eta - both]
    exact = kind == EXACT
    out = np.choose(kind, rows) + exact * np.log(t[1])
    return float(out @ n)


def _problem(rng, link, law):
    n, p = int(rng.integers(6, 30)), int(rng.integers(0, 3))
    Z = np.column_stack([rng.normal(size=n).round(1), rng.integers(0, 2, n)])
    y = rng.normal(size=n).round(int(rng.integers(0, 3)))
    y[:2] = 0.0, 1.0
    kind = rng.choice([EXACT, EXACT, RUNNING, FAILED, BETWEEN], n)
    kind[0] = EXACT
    count = rng.integers(1, 4, n).astype(float)
    since = y - rng.choice([0.1, 0.5, 2.0], n)
    Z = Z[:, :p]
    problem = Problem(link, law, y, Z, kind, count, since=since)
    ages = [(one - problem.middle) / problem.spread for one in (y, since)]

    def likelihood(t, gamma):
        return log_likelihood(
            link, law, t, Z @ gamma, ages[0], kind, count, ages[1]
        )

    return problem, likelihood


@pytest.mark.parametrize("link, law", CURVES)
def test_nothing_in_a_cell_is_above_its_ceiling(link, law):
    rng = np.random.default_rng([20261226, 1, CURVES.index((link, law))])
    looked = 0
    with np.errstate(all="ignore"):
        for _ in range(8):
            p, likelihood = _problem(rng, link, law)
            m, q = 15, p.Z.shape[1]
            own = p.value(np.array([0.2, 0.8]), np.full(q, 0.3))
            assert own == pytest.approx(
                likelihood(np.array([0.2, 0.8]), np.full(q, 0.3)), rel=1e-12
            )
            t = np.c_[3 * rng.normal(size=m), np.exp(rng.normal(size=m))]
            size = 10 ** rng.uniform(-3, 0.5, m)
            E = rng.normal(size=(m, 2, 2)) * size[:, None, None]
            top, _, found, _ = p.ceilings(t, E, np.zeros((m, q)))
            for j in np.flatnonzero(np.isfinite(top)):
                for _ in range(6):
                    x = np.clip(rng.uniform(-1.6, 1.6, 2), -1, 1)
                    at = t[j] + x @ E[j]
                    if not at[1] > 0:
                        continue
                    best = p.highest(at[None], found.gamma[j : j + 1])[1]
                    here = likelihood(at, best.gamma[0])
                    looked += 1
                    assert not here > top[j] + 1e-10 * (1 + abs(here))
    assert looked > 400


@pytest.mark.parametrize("link, law", CURVES)
def test_nothing_in_a_wedge_is_above_its_ceiling(link, law):
    rng = np.random.default_rng([20261226, 2, CURVES.index((link, law))])
    beyond = 0
    with np.errstate(all="ignore"):
        for _ in range(8):
            p, likelihood = _problem(rng, link, law)
            m = 24
            first = rng.uniform(0, np.pi, m)
            wide = 10 ** rng.uniform(-3, 0, m)
            last = np.minimum(first + wide, np.pi)
            first[:4], last[4:8] = 0.0, np.pi
            r = np.exp(rng.uniform(-0.5, 2.5, m))
            to = r * rng.choice([1.0, 1.4], m)
            u = 0.5 * (first + last)
            t = r[:, None] * np.c_[np.cos(u), np.sin(u)]
            start = np.zeros((m, p.Z.shape[1]))
            even = rng.random(m) < 0.4
            arcs = p.arcs(first, last)
            n, _, _, found = p.pulls(t, *arcs, start, even)
            top, falls = p.beyond(r, to, first, last, n, found)
            for j in np.flatnonzero(np.isfinite(top)):
                for _ in range(6):
                    u = rng.uniform(first[j], last[j])
                    far = rng.uniform(r[j], to[j])
                    if falls[j] and rng.random() < 0.6:
                        far = to[j] * np.exp(rng.exponential())
                        beyond += 1
                    at = far * np.array([np.cos(u), np.sin(u)])
                    if not at[1] > 0:
                        continue
                    best = p.highest(at[None])[1]
                    here = likelihood(at, best.gamma[0])
                    assert not here > top[j] + 1e-9 * (1 + abs(here))
    assert beyond > 40


def _rise(p, v, s, r):
    """``r dB/dr`` at ``r`` times the ages ``v``, for the slopes ``s``: what
    :meth:`Problem._never_rises` claims is at most 0 from 1 on."""
    v = np.multiply.outer(r, v)
    at = p.curve.at(v)
    each = p.exact * v * at.lam_slope + p.n * s * v * at.slope
    return p.failures + np.sum(np.where(v == 0, 0.0, each), axis=-1)


@pytest.mark.parametrize(
    "link, law, kind, v, s, arc",
    [
        # A rest below 0 is not set against terms that grow without end
        (
            "hazard",
            "largest",
            [RUNNING, EXACT, EXACT],
            [-1.143, 0.544, 3.893],
            [-0.487, 0.834, -11.24],
            -1.0,
        ),
        # A weight halved on the steep side is whole on the other
        (
            "odds",
            "largest",
            [EXACT, RUNNING],
            [3.692, 6.976],
            [0.797, -0.525],
            1,
        ),
    ],
)
def test_what_rises_further_out_is_not_certified(link, law, kind, v, s, arc):
    v, s = np.array(v), np.array(s)
    n = np.ones(len(v))
    p = Problem(link, law, v, np.zeros((len(v), 1)), np.array(kind), n)
    rise = _rise(p, v, s, np.array([1.0, 2.0]))
    assert rise[0] * arc > 0 and rise.max() > 0
    assert not p._never_rises(v[None], v[None], s[None], n)[0]


@pytest.mark.parametrize("link, law", CURVES)
def test_what_is_certified_never_rises(link, law):
    """The certificate by itself, against the slope that it bounds: at the
    arc and further out, on both ends of a wedge and inside."""
    rng = np.random.default_rng([20261226, 9, CURVES.index((link, law))])
    out = np.array([1.0, 1.1, 1.5, 2.0, 3.0, 6.0, 20.0])
    certified = 0
    with np.errstate(all="ignore"):
        for _ in range(1500):
            m = int(rng.integers(2, 6))
            y = np.sort(rng.normal(size=m)) * rng.choice([0.5, 2.0])
            kind = rng.integers(0, 3, m)
            kind[rng.integers(m)] = EXACT
            n = rng.integers(1, 4, m).astype(float)
            p = Problem(link, law, y, np.zeros((m, 1)), kind, n)
            if len(p.y) < m:
                continue
            size = (8, m)
            # (at most 1, or from -1 to 1, at a failure)
            s = np.where(
                p.kind == EXACT,
                (
                    1.0 - rng.exponential(1.0, size)
                    if link == "hazard"
                    else rng.uniform(-1.0, 1.0, size)
                ),
                np.where(p.kind == RUNNING, -1.0, 1.0) * rng.random(size),
            )
            a = rng.normal(size=(8, 1)) * 3.0
            b = rng.exponential(2.0, (8, 1))
            ends = a + b * p.y, a + b * rng.uniform(0.9, 1.1, (8, 1)) * p.y
            low, high = np.minimum(*ends), np.maximum(*ends)
            sure = p._never_rises(low, high, s, p.n)
            for k in np.flatnonzero(sure):
                certified += 1
                for share in (0.0, 0.5, 1.0):
                    v = (1.0 - share) * ends[0][k] + share * ends[1][k]
                    rise = _rise(p, v, s[k], out)
                    assert not np.any(rise > 1e-9 * p.n.sum()), (v, s[k], n)
    assert certified > 200


@pytest.mark.parametrize("link, law", CURVES)
def test_the_curves_bends_are_within_their_bounds(link, law):
    """The table against differences of the slopes, and the slopes against
    differences of the values."""
    curve = curve_of(link, law)
    v = np.linspace(-7.3, 7.3, 4001)
    h = 1e-4
    ahead, behind = curve.at(v + h), curve.at(v - h)
    here = curve.at(v)
    for value, slope in ((0, 1), (2, 3)):
        by = (ahead[value] - behind[value]) / (2 * h)
        scale = 1 + np.abs(here[slope]) + np.abs(here[value])
        assert np.max(np.abs(by - here[slope]) / scale) < 1e-6
    bend = (ahead.slope - behind.slope) / (2 * h)
    lam_bend = (ahead.lam_slope - behind.lam_slope) / (2 * h)
    up, down, lam_up = curve.bends(v - 0.3, v + 0.3)
    off = 1e-6 * (1 + np.abs(bend))
    assert np.all(bend <= up + off) and np.all(-bend <= down + off)
    assert np.all(lam_bend <= lam_up + 1e-6)
    # far out nothing is said
    assert np.isinf(curve.bends(np.array([60.0]), np.array([70.0]))[0][0])


def _sample(rng, k):
    n = 30
    Z = np.c_[rng.integers(0, 2, n), rng.normal(size=n).round(1)]
    Z = Z[:, : 1 + k % 2]
    x = np.ceil(20 * rng.weibull(2.0, n) * np.exp(0.4 * Z[:, 0]))
    c = rng.choice(
        [0, 1, -1], n, p=[0.7, 0.2, 0.1] if k > 1 else [0.8, 0.2, 0]
    )
    return x, Z, c


@pytest.mark.parametrize("name", MODELS)
def test_no_search_goes_above_a_proven_fit(name):
    fitter, link, law, log = MODELS[name]
    rng = np.random.default_rng([20261226, 3, list(MODELS).index(name)])
    one = {"ExponentialPO": 1.0, "PO(Rayleigh)": 2.0}.get(name)
    sign = -1.0 if link == "odds" else 1.0
    proven = 0
    for k in range(6):
        x, Z, c = _sample(rng, k)
        since = np.where(c == 2, x - 0.5 * np.minimum(x, 6.0), x)
        given = np.c_[since, x] if np.any(c == 2) else x
        m = quiet_fit(fitter, given, Z, c=c)
        assert m.maximum == "not proven"
        found = m.maximum_check()
        if found.gap is None:
            assert found.why
            continue
        proven += 1
        assert found.maximum_exists and 0 < found.gap <= PROVEN_WITHIN
        y = np.log(x) if log else x
        kind = np.choose(c + 1, [FAILED, EXACT, RUNNING, BETWEEN])
        first = np.log(since) if log else since
        less = np.sum(np.log(x[c == 0])) if log else 0.0

        def negative(q):
            b = np.exp(q[1]) if one is None else one
            t = q[0] - b * np.mean(y), b
            eta = sign * (Z @ q[2:] if one is None else Z @ q[1:])
            value = log_likelihood(
                link, law, t, eta, y, kind, np.ones(len(x)), first
            )
            return less - value if np.isfinite(value) else 1e300

        size = Z.shape[1] + (2 if one is None else 1)
        with np.errstate(all="ignore"):
            for _ in range(2):
                q = rng.normal(size=size)
                for _ in range(3):
                    q = minimize(
                        negative,
                        q,
                        method="Nelder-Mead",
                        options={"maxiter": 1500, "fatol": 1e-11},
                    ).x
                assert m.neg_ll() - negative(q) <= found.gap + 1e-8
    assert proven >= 5


@pytest.mark.parametrize(
    "name, fixed",
    [
        ("LogNormalPH", {"sigma": 0.6}),
        ("LogNormalPH", {"mu": 2.5}),
        ("LogNormalPH", {"mu": 2.5, "sigma": 0.6}),
        ("LogNormalPH", {"coef_0": 0.2}),
        ("WeibullPO", {"beta": 2.0}),
        ("WeibullPO", {"alpha": 20.0}),
        ("NormalPO", {"mu": 15.0, "coef_0": 0.1}),
    ],
)
def test_with_parameters_held(name, fixed):
    rng = np.random.default_rng([20261226, 4])
    x, Z, c = _sample(rng, 1)
    m = quiet_fit(MODELS[name][0], x, Z, c=c, fixed=fixed)
    found = m.maximum_check()
    assert found.maximum_exists and found.gap <= PROVEN_WITHIN


def test_centred_and_weighted():
    rng = np.random.default_rng([20261226, 5])
    x, Z, c = _sample(rng, 1)
    m = quiet_fit(surv.LogNormalPH, x, Z + 40.0, c=c, center=True)
    assert m.maximum_check().gap <= PROVEN_WITHIN
    m = quiet_fit(surv.LogNormalPH, x, Z, c=c, w=np.full(len(x), 1e4))
    assert 0 < m.maximum_check().gap <= 1e4 * PROVEN_WITHIN


#: Failures of two groups of six, the covariate coded 30 and 31.
FAR = {
    "LogisticPH": [8.7, 20.8, 13.8, 12.5, 2.7, 7.5]
    + [9.5, 5.7, 11.5, 2.5, 7.5, 4.2],
    "PH(LogLogistic)": [8.9, 22.3, 10.2, 6.2, 14.9, 7.6]
    + [12.7, 5.9, 14.3, 14.6, 6.8, 9.5],
}
#: The log-likelihood of the ordinary peak, less the sign.
PEAK = {"LogisticPH": 35.9179, "PH(LogLogistic)": 34.2991}


@pytest.mark.parametrize("name", FAR)
def test_a_peak_is_not_left_for_a_baseline_that_closes_on_one_age(name):
    """It is higher by 1.0, with 98% of the baseline's failures in 0.6% of the
    ages' range or less, and only as the covariate is far from 0: the fit is
    the ordinary peak, says so, and says where the other is."""
    Z = np.repeat([30.0, 31.0], 6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = MODELS[name][0].fit(FAR[name], Z)
    assert m.neg_ll() == pytest.approx(PEAK[name], abs=1e-3)
    assert m.maximum == "local maximum" and m.maximum_exists is True
    caught = but_scipys_own(caught)
    assert len(caught) == 1
    assert "closes on one age" in str(caught[0].message)
    assert "center=True" in str(caught[0].message)
    found = m.maximum_check()
    assert found.status == "beaten"
    gain = m.neg_ll() - m.model.neg_ll(m.data, *found.params)
    assert gain == pytest.approx(found.by)
    assert found.by > 1.0
    assert closes_on_one_age(m.distribution, found.params, FAR[name])
    assert not closes_on_one_age(m.distribution, m.params, FAR[name])
    # At the covariate means there is no such point to warn of
    with warnings_are_errors():
        centred = MODELS[name][0].fit(FAR[name], Z, center=True)
    assert centred.maximum in ("verified", "not proven")
    assert centred.maximum_check().gap <= PROVEN_WITHIN


def test_a_peak_is_not_left_for_a_baseline_that_runs_off():
    """The look over every baseline leads to a shape of 1e17, and a
    log-likelihood that is 7.9 higher with it."""
    rng = np.random.default_rng(5042)
    n = int(rng.integers(6, 16))
    x = np.round(rng.weibull(1.5, n) * 10 + 1, 1)
    c = (rng.random(n) < 0.2).astype(int)
    z = np.round(rng.normal(size=n), 1)
    z[np.argmin(x)], c[np.argmin(x)] = -6.0, 0
    z = z + rng.choice([20.0, 60.0, 300.0])
    with warnings_are_errors():
        m = surv.PH(surv.LogLogistic).fit(x, z, c=c)
    assert m.maximum == "not proven"
    assert m.params[1] == pytest.approx(3.106, abs=1e-3)


def test_a_search_that_settled_nowhere_is_no_local_maximum():
    """It ends with a spread of 1e-17: the likelihood has no upper limit, and
    these are not the usual estimates."""
    x = [4.4, 15.6, 2.1, 10.8, 8.5, 8.7]
    Z = [20.1, 19.6, 14.0, 20.0, 20.6, 20.9]
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        m = surv.LogisticPH.fit(x, Z, c=[0, 0, 0, 1, 0, 0])
    assert m.maximum == "unverified" and m.maximum_exists is False
    assert m.maximum_check().status == "none"
    assert "usual estimates" not in repr(m)


def test_where_a_baseline_closes_on_one_age():
    """From 0.0499 to 0.0501 of the range between the 1% and 99% ages."""
    spread = 2.0 * np.log(99.0)
    for share, closed in ((0.0499, True), (0.0501, False)):
        scale = share * 10.0 / spread
        assert closed == closes_on_one_age(surv.Logistic, [5, scale], [2, 12])
        shape = spread / (share * np.log(6.0))
        assert closed == closes_on_one_age(
            surv.LogLogistic, [5, shape], [2, 7, 12]
        )


@pytest.mark.parametrize("name", FAR)
def test_near_0_no_other_start_is_looked_for(name, monkeypatch):
    from surpyval.univariate.regression import _fit_skeleton

    fit = MODELS[name][0].fit
    Z = np.repeat([0.0, 1.0], 6)
    with monkeypatch.context() as patch:
        patch.setattr(_fit_skeleton, "best_start", lambda *a: None)
        one = fit(FAR[name], Z)
    both = fit(FAR[name], Z)
    np.testing.assert_array_equal(both.params, one.params)
    assert both.maximum == one.maximum


def test_two_best_answers_under_proportional_odds():
    """Ages even about 40 in both groups: the mirror image of any point is
    as good, and the one that is its own image is beaten (Theorem 16)."""
    x = [10, 38, 39, 41, 42, 70] * 2
    Z = np.repeat([30.0, 31.0], 6)[:, None]
    m = quiet_fit(surv.NormalPO, x, Z)
    a, b, g = 4.1, 0.025, 0.354
    # (z is psi less the coefficient times the covariate in the package)
    for sign in (1.0, -1.0):
        params = 40.0 + sign * a / b, 1.0 / b, -sign * g
        here = -m.model.neg_ll(m.data, *params)
        assert -51.256 < here < -51.255
    middle = -m.model.neg_ll(m.data, 40.0, np.sqrt(905 / 3), 0.0)
    np.testing.assert_allclose(middle, -6 * np.log(2 * np.pi * np.e * 905 / 3))
    assert middle < -51.283
    found = m.maximum_check()
    assert found.maximum_exists is True and found.status != "proven"


def test_a_lower_point_is_not_proven():
    rng = np.random.default_rng([20261226, 6])
    x, Z, c = _sample(rng, 0)
    m = quiet_fit(surv.LogNormalPO, x, Z, c=c)
    args = m.kind, m.distribution, m.data
    assert cover_proof(*args, m.params).gap <= PROVEN_WITHIN
    off = cover_proof(*args, m.params * [1.02, 1.0, 1.0])
    assert off.gap is None
    # and one that is higher is shown
    better = -m.model.neg_ll(m.data, *off.higher)
    assert better > -m.model.neg_ll(m.data, *(m.params * [1.02, 1.0, 1.0]))


def test_what_is_not_covered_says_so():
    rng = np.random.default_rng([20261226, 7])
    x, Z, c = _sample(rng, 0)
    m = quiet_fit(surv.LogNormalPH, x, Z, c=c, tl=np.zeros(len(x)) + 0.5)
    found = m.maximum_check()
    assert found.gap is None and "truncated" in found.why
    # a verified fit keeps its own proof
    m = quiet_fit(surv.WeibullPH, x, Z, c=c)
    assert m.maximum_check().gap == m.maximum_gap


#: The first failure has the covariate at 0 and every later one at about 1.
APART = [1.0, 5.0, 6.0, 7.0, 8.0], [0.0, 1.0, 1.1, 1.0, 1.1]


@pytest.mark.parametrize("name, grows", [("LogisticPH", 1), ("NormalPH", 2)])
def test_a_first_failure_set_apart_leaves_no_upper_limit(name, grows):
    """The baseline tightens about it, and the coefficient keeps the later
    units' hazard where it was."""
    x, Z = np.array(APART[0]), np.array(APART[1])
    m = quiet_fit(MODELS[name][0], x, Z)
    assert m.maximum_exists is False
    assert m.maximum_check().status == "none"
    kind, law = np.zeros(5, dtype=int), MODELS[name][2]
    values = [
        log_likelihood(
            "hazard", law, (-b, b), -grows * np.log(b) * Z, x, kind, np.ones(5)
        )
        for b in (1e2, 1e3, 1e4, 1e5)
    ]
    assert np.all(np.diff(values) > 1.0)
    # one later unit with the covariate at 0 holds it down
    m = quiet_fit(MODELS[name][0], np.r_[x, 6.5], np.r_[Z, 0.0])
    assert m.maximum_exists is not False


def test_a_fit_without_an_upper_limit_says_it_is_a_local_maximum():
    """The usual estimates are returned, and what they are is said, also of
    a saved model."""
    x, Z = APART
    m = quiet_fit(surv.LogisticPH, x, np.array(Z)[:, None])
    for one in (m, surv.from_dict(m.to_dict())):
        assert one.maximum == "local maximum"
        assert one.maximum_exists is False
        assert "set the first failures apart" in repr(one)
    plain = quiet_fit(
        surv.LogisticPH, x, np.array([0.1, 0.9, 0, 1, 0.2])[:, None]
    )
    assert plain.maximum == "not proven"


def _exp_of(Z, *params):
    return anp.exp(anp.dot(Z, anp.array(params)))


def _excess(Z, *params):
    return 1.0 + anp.dot(Z, anp.array(params))


@pytest.mark.parametrize(
    "phi, bounds",
    [
        (_exp_of, ((-2.0, 2.0),)),
        (LogLinearPhi.phi, ((-2.0, 2.0),)),
        (LogLinearPhi.phi, lambda Z: ((-1.0, None),) * Z.shape[1]),
        (_excess, ((0.0, None),)),
    ],
)
def test_no_proof_is_taken_to_another_link_or_to_bounds(phi, bounds):
    """With a coefficient that is bounded, or another ``phi``, the later
    units' hazard cannot be held back as the baseline tightens."""
    x, Z = APART
    fitter = proportional_hazards_fitter.ProportionalHazardsFitter(
        "Mine",
        surv.Logistic,
        phi,
        "mine",
        phi_bounds=bounds,
        phi_param_map={"b": 0},
        phi_init=lambda Z: np.array([0.1]),
    )
    m = quiet_fit(fitter, x, np.array(Z)[:, None])
    assert m.maximum != "local maximum"
    assert m.maximum_exists is None
    found = m.maximum_check()
    assert found.status == "not known"
    assert "proofs for this model are not about one with " in found.why


@pytest.mark.parametrize("name", ["LogisticPH", "NormalPO", "NormalAFT"])
def test_no_proof_is_taken_to_a_penalised_fit(name):
    """A penalty can give data a best answer that they lack without it."""
    x, Z = ([4, 9], [0, 1]) if name == "NormalAFT" else APART
    Z = np.array(Z, dtype=float)[:, None]
    if name == "NormalAFT":
        with pytest.raises(NoFiniteMaximumError):
            surv.NormalAFT.fit(x, Z=Z)
        x, Z = [4, 4, 9, 9], np.repeat(Z, 2, axis=0)
    m = quiet_fit(getattr(surv, name), x, Z, penalizer=1.0)
    assert m.maximum != "local maximum"
    assert m.maximum_exists is not False
    assert m.maximum_check().status != "none"


def test_the_first_age_can_move_out_more_slowly():
    """No upper limit by ``v = b^e`` at the first age alone, ``e`` 0.7: with
    ``e`` 0 the later failure's shortfall is too much."""
    Z = np.array([[0.7, 0.7, 1.0, 1.01]]).T
    m = quiet_fit(surv.NormalPH, [1, 1, 2, 2], Z)
    assert m.maximum_check().maximum_exists is False

    def highest(log_b):
        b = np.exp(log_b)
        a = b - b**0.7
        with np.errstate(all="ignore"):
            return -m.model.neg_ll(m.data, a / b, 1 / b, -2.0 * log_b)

    rise = np.diff([highest(k) for k in (8.0, 16.0, 24.0)])
    assert np.all(rise > 3.0)


def test_a_unit_found_failed_late_can_keep_an_upper_limit():
    """Coefficients that set the first failure apart can cost a unit found
    failed after every other age more than the first failure gains."""
    x, c = [1, 5, 6, 7, 8, 9], [0, 0, 0, 0, 0, -1]
    for late, exists in [(1.05, False), (5.0, True)]:
        Z = np.array([[0, 1, 1.1, 1, 1.1, late]]).T
        found = surv.LogisticPH.fit(x, Z=Z, c=c).maximum_check()
        assert found.maximum_exists is exists


@pytest.mark.parametrize("name", MODELS)
def test_what_the_data_say_agrees_with_the_cover(name):
    rng = np.random.default_rng([20261226, 8, list(MODELS).index(name)])
    said = 0
    for _ in range(12):
        n = int(rng.integers(5, 12))
        Z = rng.integers(0, 2, n).astype(float)
        x, c = rng.integers(1, 9, n).astype(float), rng.integers(0, 2, n)
        try:
            m = quiet_fit(MODELS[name][0], x, Z, c=c)
        except ValueError:
            continue
        check = m.maximum_check()
        if m.maximum_exists is False:
            assert check.status == "none"
        elif m.maximum_exists:
            said += 1
            assert check.status in ("proven", "exists", "beaten")
    assert said >= 2


def test_groups_explained_by_one_age_each():
    """Ages of one sign, or the age 0 in one group."""
    from surpyval.univariate.regression._grouped_ages import grouped_ages_say

    def said(x, Z, c):
        data = surv.SurpyvalData(
            np.array(x, float), np.array(c), group_and_sort=False
        )
        return grouped_ages_say(data, np.array(Z, float)[:, None])

    assert said([4, 4, 9], [0, 0, 1], [0, 0, 0]) is False
    assert said([-4, -4, -9], [0, 0, 1], [0, 0, 0]) is False
    assert said([-4, 9], [0, 1], [0, 0]) is True
    assert said([0, 9, 7], [0, 1, 1], [0, 0, 0]) is False
    assert said([4, 5, 9], [0, 0, 1], [0, 1, 0]) is True
    assert said([4, 3, 9], [0, 0, 1], [0, 1, 0]) is False
    assert said([4, 3, 9], [0, 0, 1], [0, -1, 0]) is True
    assert said([4, 5, 9], [0, 1, 1], [0, 1, 1]) is None

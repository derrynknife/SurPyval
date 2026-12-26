"""The panel models at intensities far from the fit, up and down (#1954).

Where the data do not bound an intensity from above, the likelihood-ratio
search goes out to any rate. scipy's ``expm`` is off there by about the
rounding error times the norm, and the likelihood read better than it is:
bounds of 1e14 to 1e17 (1e-15 on a mean stay), with no warning, where the
region is open or crosses at an ordinary value. And where an intensity is
estimated at 0, the search started from a log intensity near -20, where
the likelihood is flat in it, and stopped short of its region.

The reference is this file's own: the likelihood of a three-state model
from the closed form of its transition probabilities, right at any rate,
and its profile by its own fits (Nelder-Mead and BFGS, several starts).
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import norm

from surpyval.multistate import PanelMultiState, _generator
from surpyval.multistate import panel as pm
from surpyval.tests._helpers import PAST_TESTED, fresh_conformance_fit

STATES = ("healthy", "ill", "dead")
MOVES = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]
FR, TO = np.array([0, 0, 1, 1]), np.array([1, 2, 0, 2])
RECOVERY = np.array([[-0.6, 0.5, 0.1], [0.3, -0.7, 0.4], [0, 0, 0.0]])
PROGRESSIVE = np.array([[-0.5, 0.5, 0.0], [0.0, -0.6, 0.6], [0, 0, 0.0]])


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------
def _closed_form(q, t):
    """``P(t)`` of the model of ``MOVES`` at the rates ``q``: the two
    living states' block from its two roots, the slow one from the
    determinant, so that nothing is lost beside a large rate."""
    a, b, c, d = q
    out1, out2 = a + b, c + d
    root = np.sqrt((out1 - out2) ** 2 + 4 * a * c)
    fast = 0.5 * (out1 + out2 + root)
    slow = (a * d + b * c + b * d) / fast
    e = np.exp(-fast * t)
    f = (np.exp(-slow * t) - e) / root if root * t > 1e-8 else t * e
    P = np.zeros((3, 3))
    P[0, 0], P[0, 1] = e + (fast - out1) * f, a * f
    P[1, 0], P[1, 1] = c * f, e + (fast - out2) * f
    P[:2, 2] = np.maximum(1.0 - P[:2, :2].sum(axis=1), 0.0)
    P[2, 2] = 1.0
    return P


class _Reference:
    """The likelihood of a fit's visits, and its profile deviance."""

    def __init__(self, model):
        d = model._data
        self.visits = {}
        for k in range(1, len(d.x)):
            if d.unit[k] != d.unit[k - 1] or d.labels[k - 1] == "dead":
                continue
            to = "entry" if d.kind[k] == 2 else d.labels[k]
            key = (d.labels[k - 1], to, round(float(d.x[k] - d.x[k - 1]), 10))
            self.visits[key] = self.visits.get(key, 0) + 1
        # (from a rate of 0, a search would not move back up)
        self.at = np.log(np.maximum(model.params, 1e-9))
        self.least = self.nll(self.at)

    def nll(self, logq):
        q = np.exp(np.clip(logq, -60.0, 300.0))
        total = 0.0
        with np.errstate(all="ignore"):
            for (a, b, t), n in self.visits.items():
                row = _closed_form(q, t)[STATES.index(a)]
                if b == "entry":
                    p = row[0] * q[1] + row[1] * q[3]
                elif b == "alive":
                    p = row[0] + row[1]
                else:
                    p = row[STATES.index(b)]
                total -= n * np.log(p)
        return total if np.isfinite(total) else 1e10

    def _least(self, full, starts):
        best = np.inf
        for z in starts:
            for how in ("Nelder-Mead", "BFGS"):
                found = minimize(lambda z: self.nll(full(z)), z, method=how)
                z = found.x
                best = min(best, float(found.fun))
        return 2.0 * (best - self.least)

    def _starts(self, k, value):
        """The estimate's own rates, with the way back taken out as far,
        and with a rate estimated at 0 back at an ordinary value."""
        back = self.at.copy()
        back[2 - k if k in (0, 2) else k] += value - self.at[k]
        starts = [self.at, back]
        for v in (-3.0, -1.0, 0.0):
            for h in range(4):
                if self.at[h] < -15:
                    up = self.at.copy()
                    up[h] = v
                    starts.append(up)
        return starts

    def intensity(self, k, value):
        """The profile deviance of intensity ``k`` at ``value``."""
        v = np.log(value)
        starts = [np.delete(s, k) for s in self._starts(k, v)]
        return self._least(lambda z: np.insert(z, k, v), starts)

    def stay(self, state, value):
        """The profile deviance of the mean stay in ``state``: the total
        rate held, with the share of each way out free."""
        i, j, rest = (0, 1, [2, 3]) if state == "healthy" else (2, 3, [0, 1])

        def full(z):
            out = np.empty(4)
            out[i] = -np.log(value) - np.logaddexp(0.0, z[0])
            out[j] = -np.log(value) - np.logaddexp(0.0, -z[0])
            out[rest] = z[1:]
            return out

        starts = [
            np.r_[s[j] - s[i], s[rest]]
            for s in self._starts(i, -np.log(value))
        ]
        return self._least(full, starts)


def _critical(alpha_ci, bound):
    tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
    return norm.ppf(1 - tail) ** 2


def _draw(seed, n, visits, Q):
    r = np.random.default_rng(seed)
    x, s, i = [], [], []
    for unit in range(n):
        state = 0
        x.append(0.0), s.append(STATES[0]), i.append(unit)
        for _ in range(visits):
            gap = float(r.choice([0.7, 1.0, 1.4]))
            state = int(r.choice(3, p=expm(Q * gap)[state]))
            x.append(x[-1] + gap), s.append(STATES[state]), i.append(unit)
            if state == 2:
                break
    return x, s, i


def _fit(*drawn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PanelMultiState.fit(*_draw(*drawn), transitions=MOVES)


def _silent(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return np.ravel(call())


#: What every searched likelihood-ratio bound on a function of a panel fit
#: warns of (#2016).
MAY_STOP = "may stop short of its region"


def _warned(call):
    """The call's value, where it gives that warning once and no other but
    the one on a level past 99%."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.ravel(call())
    said = [str(w.message) for w in caught]
    (message,) = [m for m in said if PAST_TESTED not in m]
    assert MAY_STOP in message
    return out


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------
def _exact(q):
    """``exp(Q)`` and its derivatives by each log rate, by mpmath."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60 + 2 * int(max(np.log10(max(q)), 0))):
        n, H = 3, len(q)
        A = mp.zeros(n)
        for a, b, v in zip(FR, TO, q):
            A[int(a), int(b)] += mp.mpf(float(v))
            A[int(a), int(a)] -= mp.mpf(float(v))
        dP = np.empty((H, n, n))
        for h in range(H):
            B = mp.zeros(2 * n)
            for i in range(n):
                for j in range(n):
                    B[i, j] = B[i + n, j + n] = A[i, j]
            a, b, v = int(FR[h]), int(TO[h]), mp.mpf(float(q[h]))
            B[a, b + n], B[a, a + n] = v, -v
            E = mp.expm(B)
            for i in range(n):
                for j in range(n):
                    dP[h, i, j] = float(E[i, j + n])
        P = [[float(E[i, j]) for j in range(n)] for i in range(n)]
    return np.array(P), dP


@pytest.mark.parametrize(
    "q",
    [
        (0.4, 0.1, 0.9, 0.2),
        (3e6, 0.1, 1e6, 0.35),
        (2e12, 0.1, 5e12, 0.35),
        (1e15, 1e-3, 3e14, 0.35),
        (1e30, 1e4, 2e30, 0.2),
        (0.3, 0.1, 1e15, 0.2),
        (1e-300, 0.1, 0.5, 1e13),
    ],
)
def test_the_transition_matrix_is_exact_at_any_rate(q):
    P, dP = _generator.transition_matrix(np.array([q]), FR, TO, 3, True)
    exact, dexact = _exact(q)
    np.testing.assert_allclose(P[0], exact, rtol=0, atol=2e-15)
    np.testing.assert_allclose(dP[0], dexact, rtol=0, atol=3e-15)
    np.testing.assert_allclose(P[0].sum(axis=1), 1.0, rtol=0, atol=5e-16)


def test_a_small_chance_keeps_its_digits_beside_a_large_rate():
    # dead at a rate of 1e-12 of an ordinary one, beside a fast exchange
    q = (4e13, 1e-13, 1e13, 3e-13)
    P, _ = _generator.transition_matrix(np.array([q]), FR, TO, 3)
    # (at the balance: 1/5 of the time healthy, 4/5 ill)
    rate = 0.2 * q[1] + 0.8 * q[3]
    np.testing.assert_allclose(P[0, :2, 2], -np.expm1(-rate), rtol=1e-12)


def _engine():
    from surpyval.multistate.transitions import TransitionMatrix

    tm = TransitionMatrix(MOVES)
    return pm._Engine(tm, pm._Layout(4, (), 0, 1), ())


def test_the_two_ways_agree_where_one_gives_over_to_the_other():
    engine = _engine()
    share = np.array([0.5, 1e-5, 0.4, 2e-5])
    q = pm._EXPM_MAX_NORM * np.outer([0.9, 1.1], share)
    D = engine.layout.design(np.zeros((2, 0)), np.zeros(2))
    P, dP = engine._panel(q, np.ones(2), D, True)
    for n in range(2):
        far, dfar = _generator.transition_matrix(q[n : n + 1], FR, TO, 3, True)
        np.testing.assert_allclose(P[n], far[0], rtol=0, atol=1e-11)
        np.testing.assert_allclose(dP[n], dfar[0], rtol=0, atol=1e-11)
    # and the values without the derivatives are the same matrices
    np.testing.assert_allclose(
        engine._panel(q, np.ones(2), D, False)[0], P, rtol=0, atol=1e-11
    )


def test_rates_beyond_a_double_are_drawn_in():
    logq = np.array([[1e5, -2.0, 1e5 - 1.0, 0.5], [3.0, -2.0, 1.0, 0.5]])
    out, J = _generator.within_reach(logq)
    np.testing.assert_array_equal(out[1], logq[1])
    np.testing.assert_array_equal(J[1], np.eye(4))
    # the ratio of the two fast rates and the slow ones as they are
    np.testing.assert_allclose(out[0, 0] - out[0, 2], 1.0, rtol=1e-10)
    np.testing.assert_array_equal(out[0, [1, 3]], logq[0, [1, 3]])
    assert out[0].max() < 700
    # the probabilities are those of any other rates as large
    same = np.array([[60.0, -2.0, 59.0, 0.5]])
    P = _generator.transition_matrix(np.exp(out[:1]), FR, TO, 3)[0]
    Q = _generator.transition_matrix(np.exp(same), FR, TO, 3)[0]
    np.testing.assert_allclose(P, Q, rtol=0, atol=1e-14)
    # and the derivatives those of the map
    for h in range(4):
        step = np.zeros(4)
        step[h] = 0.25
        up, _ = _generator.within_reach(logq + step)
        np.testing.assert_allclose(up[0] - out[0], 0.25 * J[0, :, h])
    near, none = _generator.within_reach(logq[1:])
    assert none is None and near is not None


def test_the_likelihood_settles_as_a_fast_exchange_gets_faster():
    # The issue's table: the two rates between 'healthy' and 'ill' moved
    # out together, where the deviance settles. It read -27 at 4e15.
    model = fresh_conformance_fit("PanelMultiState")
    reference = _Reference(model)
    lik = model._likelihood()
    theta = model._theta.copy()
    values = []
    for far in (12.0, 28.0, 34.0, 36.0, 60.0, 300.0, 2000.0, 1e5):
        theta[[0, 2]] = far, far - 0.3
        value, grad = lik(theta)
        assert value == pytest.approx(lik.fun(theta), abs=1e-9)
        assert np.all(np.isfinite(grad))
        # moving both alike changes nothing out there
        if far >= 28.0:
            assert abs(grad[0] + grad[2]) < 1e-8
        values.append(value)
    at = theta - np.log(model._scale)
    at[[0, 2]] = 28.0, 27.7
    np.testing.assert_allclose(values[1:], reference.nll(at), atol=1e-8)
    np.testing.assert_allclose(values[0], values[1], atol=1e-3)


# ---------------------------------------------------------------------------
# Bounds that met a far rate
# ---------------------------------------------------------------------------
def _model(which):
    if which == "fixture":
        return fresh_conformance_fit("PanelMultiState")
    return _fit(*which, 4, RECOVERY)


@pytest.mark.parametrize(
    "which, name, alpha_ci, bound",
    [
        ((1002, 14), "healthy -> ill", 0.05, "two-sided"),
        ((1002, 14), "ill -> healthy", 0.05, "two-sided"),
        ((3002, 20), "healthy -> ill", 0.05, "two-sided"),
        ((3002, 20), "ill -> healthy", 0.05, "two-sided"),
        ("fixture", "ill -> healthy", 0.01, "upper"),
        ("fixture", "healthy -> ill", 0.2, "two-sided"),
    ],
)
def test_an_intensity_no_rate_is_too_large_for(which, name, alpha_ci, bound):
    model = _model(which)
    assert model.maximum == "not proven"
    reference = _Reference(model)
    k = [f"{a} -> {b}" for a, b in MOVES].index(name)
    crit = _critical(alpha_ci, bound)
    for rate in (1e2, 1e5, 1e9, 1e13):
        assert reference.intensity(k, rate) < crit - 0.01
    out = _silent(
        lambda: model.param_cb(
            f"{name}: intensity", alpha_ci=alpha_ci, bound=bound, method="lr"
        )
    )
    assert out[-1] == np.inf
    if bound == "two-sided":
        assert reference.intensity(k, out[0]) == pytest.approx(crit, abs=1e-5)
        # as the one-sided bound at half the level, at the same critical
        # value
        one = _silent(
            lambda: model.param_cb(
                f"{name}: intensity",
                alpha_ci=alpha_ci / 2,
                bound="lower",
                method="lr",
            )
        )
        assert out[0] == one[0]


@pytest.mark.parametrize(
    "which, state, alpha_ci",
    [
        ((1002, 14), "healthy", 0.05),
        ("fixture", "ill", 0.05),
        ("fixture", "healthy", 0.01),
    ],
)
def test_a_stay_no_mean_is_too_short_for(which, state, alpha_ci):
    model = _model(which)
    reference = _Reference(model)
    crit = _critical(alpha_ci, "lower")
    for mean in (1e-2, 1e-5, 1e-9, 1e-13):
        assert reference.stay(state, mean) < crit - 0.01
    out = _silent(
        lambda: model.sojourn_cb(
            state, alpha_ci=alpha_ci, bound="lower", method="lr"
        )
    )
    assert out[0] == 0.0


@pytest.mark.parametrize(
    "which, what, alpha_ci, bound, value",
    [
        ("fixture", "ill", 0.2, "lower", 0.112294712),
        ("fixture", "healthy", 0.2, "lower", 0.113434793),
        ("fixture", 0, 0.2, "upper", 8.81563736),
        ("fixture", 2, 0.2, "upper", 8.53411316),
        ((3002, 20), 0, 0.05, "upper", 2.29997229),
        ((3002, 20), 2, 0.05, "upper", 5.62071442),
        ((3002, 20), "ill", 0.05, "lower", 0.163052649),
    ],
)
def test_a_bound_whose_profile_crosses_is_there(
    which, what, alpha_ci, bound, value
):
    # Each value is this reference's own crossing, found by a scan and a
    # root of its profile.
    model = _model(which)
    reference = _Reference(model)
    crit = _critical(alpha_ci, bound)
    kwargs = dict(alpha_ci=alpha_ci, bound=bound, method="lr")
    if isinstance(what, str):
        assert reference.stay(what, value) == pytest.approx(crit, abs=1e-6)
        out = _warned(lambda: model.sojourn_cb(what, **kwargs))
    else:
        assert reference.intensity(what, value) == pytest.approx(
            crit, abs=1e-6
        )
        name = model.parameter_names[what]
        out = _silent(lambda: model.param_cb(name, **kwargs))
    assert out[0] == pytest.approx(value, rel=2e-7)


# ---------------------------------------------------------------------------
# An intensity estimated at 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "seed, dev",
    [
        (116, ("ill -> dead", 0, 0.1627)),
        (117, ("healthy -> ill", 1, 0.9637)),
        (122, ("ill -> dead", 0, 0.02996)),
    ],
)
def test_bounds_beside_an_intensity_at_0_reach_their_region(seed, dev):
    model = _fit(seed, 9, 3, PROGRESSIVE)
    assert model.maximum == "not proven"
    at_zero = model.params == 0.0
    assert at_zero.any() and not at_zero.all()
    reference = _Reference(model)
    crit = _critical(0.05, "two-sided")
    for k, name in enumerate(model.parameter_names):
        out = _silent(lambda: model.param_cb(name, method="lr"))
        for side, value in enumerate(out):
            if value == 0:
                assert side == 0
                assert reference.intensity(k, 1e-12) < crit
            else:
                assert reference.intensity(k, value) == pytest.approx(
                    crit, abs=1e-5
                ), (name, side)
        if name == f"{dev[0]}: intensity":
            # where it stopped, short of the region
            _, side, short = dev
            assert (-1) ** side * (short - out[side]) > 1e-3
            assert reference.intensity(k, short) < crit - 0.01


def test_stays_beside_an_intensity_at_0_reach_their_region():
    model = _fit(117, 9, 3, PROGRESSIVE)
    reference = _Reference(model)
    crit = _critical(0.05, "two-sided")
    for state in ("healthy", "ill"):
        out = _warned(lambda: model.sojourn_cb(state, method="lr"))
        for value in out:
            assert reference.stay(state, value) == pytest.approx(
                crit, abs=1e-5
            )


def test_the_gradient_at_a_rate_of_0_is_exact():
    from surpyval.multistate._panel_bounds import _Closed

    model = _fit(117, 9, 3, PROGRESSIVE)
    closed = _Closed(model)
    assert closed.zeros.size == 2
    phi = closed.start
    value, grad = closed.both(phi)
    assert value == pytest.approx(model.neg_ll(), abs=1e-6)
    # (rates of 0 at a maximum on the edge: the likelihood falls off it)
    assert np.all(grad[closed.zeros] >= 0)
    for h in closed.zeros:
        h1, h2 = 1e-4, 2e-4
        up1, up2 = phi.copy(), phi.copy()
        up1[h], up2[h] = h1, h2
        slope = (
            4 * closed.fun(up1) - closed.fun(up2) - 3 * closed.fun(phi)
        ) / (2 * h1)
        assert grad[h] == pytest.approx(slope, rel=1e-4, abs=1e-5)
    # any other fit is searched as it was
    other = _Closed(fresh_conformance_fit("PanelMultiState"))
    assert other.zeros.size == 0
    theta = np.array([1.0, -30.0, 2.0, 0.5])
    np.testing.assert_array_equal(other.theta(theta), theta)
    assert other.bounds() == [(None, None)] * 4


def test_an_intensity_the_data_say_nothing_about_is_unbounded():
    # No one is seen ill, and becoming ill is estimated at 0, so nothing
    # bounds the rate of dying from it: it had an upper bound of 8.5e37.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PanelMultiState.fit(
            x=[0, 1, 0, 1, 2, 0, 1],
            s=["healthy", "dead", "healthy", "healthy", "dead"]
            + ["healthy", "healthy"],
            i=[1, 1, 2, 2, 2, 3, 3],
            transitions=[MOVES[0], MOVES[3], MOVES[1]],
        )
    # (the likelihood does not change with it: there is no one maximum)
    assert model.maximum == "unverified"
    found = {
        name: _silent(lambda: model.param_cb(name, method="lr"))
        for name in model.parameter_names
    }
    np.testing.assert_array_equal(
        found["ill -> dead: intensity"], [0.0, np.inf]
    )
    # Leaving 'healthy' is a constant rate over four gaps of 1, two of
    # them to a death: the likelihood of leaving at the rate q is
    # exp(-2 q) (1 - exp(-q)) ** 2, highest at log(2), whether by dying or
    # by falling ill and dying at once. So either rate alone reaches that
    # crossing, and each can be 0 with the other in its place (dying from
    # 'healthy' had a lower bound of 0.1134).
    crit = _critical(0.05, "two-sided")
    for name in ("healthy -> dead: intensity", "healthy -> ill: intensity"):
        lower, q = found[name]
        assert lower == 0.0
        deviance = 4 * q - 4 * np.log(-np.expm1(-q)) - 8 * np.log(2)
        assert deviance == pytest.approx(crit, rel=1e-6), name


# ---------------------------------------------------------------------------
# With covariates
# ---------------------------------------------------------------------------
def _covariate_deviance(model, at):
    """The deviance of a regression on ``MOVES`` at its reported
    parameters ``at`` (the intensities by their logs), one covariate."""
    d = model._data

    def nll(phi):
        total = 0.0
        for k in range(1, len(d.x)):
            if d.unit[k] != d.unit[k - 1] or d.labels[k - 1] == "dead":
                continue
            q = np.exp(phi[:4] + d.Z[k - 1, 0] * phi[4:])
            row = _closed_form(np.maximum(q, 1e-40), d.x[k] - d.x[k - 1])[
                STATES.index(d.labels[k - 1])
            ]
            if d.kind[k] == 2:
                p = row[0] * q[1] + row[1] * q[3]
            elif d.labels[k] == "alive":
                p = row[0] + row[1]
            else:
                p = row[STATES.index(d.labels[k])]
            total -= np.log(p)
        return total

    fit = np.r_[np.log(model.params[:4]), model.params[4:]]
    assert nll(fit) == pytest.approx(model.neg_ll(), abs=1e-8)
    return 2.0 * (nll(at) - nll(fit))


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("name", ["healthy -> ill", "healthy -> dead"])
def test_a_coefficient_no_value_is_too_far_for(name, sign):
    # The bounds were numbers such as -37.3 and 41.0 (silent), or
    # -1989475. Points of the region out to a coefficient hundreds from
    # the estimate, each checked by this file's own likelihood.
    from surpyval.multistate._panel_bounds import _Side

    model = fresh_conformance_fit("PanelMultiStateRegression")
    crit = _critical(0.2, "two-sided")
    k = model.parameter_names.index(f"{name}: z0")
    A, b = model._reported_map()
    side = _Side(model, A[k], sign, crit)
    assert side.open
    t, v = side.path[-1]
    base = side.hat - side.N @ side.path[0][1]
    at = A @ (base + t * side.ahead + side.N @ v) + b
    assert sign * (at[k] - model.params[k]) > 30
    with np.errstate(under="ignore"):
        assert _covariate_deviance(model, at) < crit
    out = _silent(
        lambda: model.param_cb(f"{name}: z0", alpha_ci=0.2, method="lr")
    )
    assert out[int(sign > 0)] == sign * np.inf


@pytest.mark.parametrize(
    "name, bound, value",
    [
        ("ill -> dead: intensity", 1, 0.9404707),  # 0.7772, silent
        ("ill -> dead: z0", 1, 1.660226),
        ("healthy -> ill: intensity", 0, 0.1032659),
    ],
)
def test_a_regression_bound_whose_profile_crosses_is_there(name, bound, value):
    # Each value checked against a profile by separate fits, eight
    # parameters free, to 1e-4 of deviance (#1954's pull request).
    model = fresh_conformance_fit("PanelMultiStateRegression")
    out = _silent(lambda: model.param_cb(name, alpha_ci=0.2, method="lr"))
    assert out[bound] == pytest.approx(value, rel=1e-6)


# ---------------------------------------------------------------------------
# A probability whose extreme has an intensity near 0 (#2016)
# ---------------------------------------------------------------------------
def _furthest_occupancy(model, state, t, sign, crit):
    """The furthest probability of ``state`` at ``t`` towards ``sign``
    that this file's own search finds in the region: SLSQP with its own
    differences, from each intensity in turn held near 0 and at two
    ordinary values, the other three refitted."""
    reference = _Reference(model)
    d = model._data
    first = [d.labels[k] for k in d.first_rows()]
    start = np.array([first.count(v) for v in STATES]) / len(first)

    def occupancy(z):
        q = np.exp(np.clip(z, -60.0, 60.0))
        return (start @ _closed_form(q, t))[STATES.index(state)]

    def room(z):
        return crit - 2.0 * (reference.nll(z) - reference.least)

    best = np.nan
    for k in range(4):
        for value in (-20.0, -4.0, -1.0):
            held = minimize(
                lambda z: reference.nll(np.insert(z, k, value)),
                np.delete(reference.at, k),
                method="BFGS",
            )
            z = np.insert(held.x, k, value)
            if room(z) < 0:
                continue
            for _ in range(2):
                z = minimize(
                    lambda z: -sign * occupancy(z),
                    z,
                    method="SLSQP",
                    bounds=[(-40.0, 20.0)] * 4,
                    constraints=[{"type": "ineq", "fun": room}],
                    options={"ftol": 1e-12, "maxiter": 200},
                ).x
            if room(z) > -1e-6:
                best = sign * np.fmax(sign * best, sign * occupancy(z))
    return best


@pytest.mark.parametrize(
    "state, side, alpha_ci, dev",
    [
        ("ill", 1, 0.2, 0.3338780),
        ("ill", 1, 0.05, 0.3967163),
        ("healthy", 0, 0.2, 0.1543772),
    ],
)
def test_a_probability_reaches_where_an_intensity_is_near_0(
    state, side, alpha_ci, dev
):
    # These stopped short of the region by 0.3% to 0.8%, with no warning:
    # the rest of it has 'healthy -> dead' going to 0.
    model = fresh_conformance_fit("PanelMultiState")
    sign = 1.0 if side else -1.0
    crit = _critical(alpha_ci, "two-sided")
    furthest = _furthest_occupancy(model, state, 4.0, sign, crit)
    assert sign * (furthest - dev) > 0.003 * dev
    out = _warned(lambda: model.cb(4.0, state, method="lr", alpha_ci=alpha_ci))
    # (at least as far as the reference's own search, and a bound the
    # region holds)
    assert sign * (out[side] - furthest) > -1e-5
    assert out[side] == pytest.approx(furthest, rel=1e-3)
    one = _warned(
        lambda: model.cb(
            4.0,
            state,
            method="lr",
            alpha_ci=alpha_ci / 2,
            bound=("lower", "upper")[side],
        )
    )
    assert one[0] == pytest.approx(out[side], rel=1e-6)


def _regression_of_25():
    """25 units with one covariate, visited up to four times, deaths timed
    exactly: a verified maximum."""
    from surpyval.multistate import PanelMultiStateRegression

    g = np.random.default_rng(8)
    x, z, s, i = [], [], [], []
    for unit in range(25):
        value = float(g.choice([0.0, 0.5, 1.0], size=1)[0])
        Q = RECOVERY * np.exp(0.5 * value)
        state, t = int(g.random() < 0.4), 0.0
        x.append(t), z.append([value]), s.append(STATES[state])
        i.append(unit)
        for _ in range(4):
            gap = float(g.choice([0.5, 1.0, 1.5]))
            p = np.clip(expm(Q * gap)[state], 0, 1)
            state = int(g.choice(3, p=p / p.sum()))
            if state == 2:
                gap *= float(np.round(g.uniform(0.2, 0.95), 2))
            t += gap
            x.append(t), z.append([value]), s.append(STATES[state])
            i.append(unit)
            if state == 2:
                break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PanelMultiStateRegression.fit(
            x, np.array(z), s, i, transitions=MOVES, exact_entry="dead"
        )


@pytest.mark.parametrize(
    "state, t, side, dev, inside",
    [
        (
            "ill",
            4.0,
            1,
            0.4444814,
            [-1.31492, -2.05117, -1.63061, 0.04164]
            + [1.45657, -2.3004, 0.49082, -1.75964],
        ),
        (
            "dead",
            1.0,
            0,
            0.0906391,
            [-0.96906, -2.97655, -1.95221, 0.09683]
            + [0.87549, -2.90739, 1.5191, -1.8076],
        ),
    ],
)
def test_a_probability_past_a_nearer_extreme(state, t, side, dev, inside):
    # The search from the parameters' profiles stopped at a nearer
    # extreme, short by 1.2% and 0.19%. ``inside`` is a
    # point (log intensities, coefficients) this file's own likelihood
    # puts in the region, and its own probability there is further out.
    model = _regression_of_25()
    assert model.maximum == "not proven"
    crit = _critical(0.01, "two-sided")
    inside = np.array(inside)
    assert _covariate_deviance(model, inside) < crit
    d = model._data
    first = [d.labels[k] for k in d.first_rows()]
    start = np.array([first.count(v) for v in STATES]) / len(first)
    P = _closed_form(np.exp(inside[:4] + inside[4:]), t)
    there = (start @ P)[STATES.index(state)]
    sign = 1.0 if side else -1.0
    assert sign * (there - dev) > 1e-3 * dev
    ask = dict(state=state, method="lr")
    out = _warned(lambda: model.cb(t, Z=[1.0], alpha_ci=0.01, **ask))
    assert sign * (out[side] - there) > 0
    assert out[side] == pytest.approx(there, rel=1e-3)
    bound = ("lower", "upper")[side]
    one = _warned(
        lambda: model.cb(t, Z=[1.0], alpha_ci=0.005, bound=bound, **ask)
    )
    assert one[0] == pytest.approx(out[side], rel=1e-6)


# ---------------------------------------------------------------------------
# The search is not known to find every extreme (#2016)
# ---------------------------------------------------------------------------
def _said(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [
        (str(w.message), w.category, w.filename)
        for w in caught
        if MAY_STOP in str(w.message)
    ]


def _one_warning(call, what, alternative):
    ((message, category, filename),) = _said(call)
    assert category is RuntimeWarning
    assert filename == __file__
    assert f"bound on {what} of a panel fit may stop" in message
    assert message.endswith(f"{alternative} with method='bootstrap'.")


@pytest.mark.parametrize(
    "case",
    [
        "PanelMultiStateRegression",
        "PanelMultiStateRegression[misclassification]",
    ],
)
def test_a_regressions_lr_cb_warns_once_a_call(case, monkeypatch):
    from surpyval.multistate import _panel_bounds

    model = fresh_conformance_fit(case)
    # (what is said does not depend on the search, which is minutes long
    # with misclassification)
    monkeypatch.setattr(
        _panel_bounds, "logit_bounds", lambda a, b, est, *c: est
    )
    monkeypatch.setattr(_panel_bounds, "_further", lambda a, b, out, *c: out)
    ask = dict(state="ill", method="lr")
    Z = [[0.0], [1.0], [1.0]]
    probability = "a state occupation probability"
    for kwargs in ({}, {"alpha_ci": 0.2, "bound": "upper"}):
        _one_warning(
            lambda: model.cb([1.0, 2.0, 4.0], Z=Z, **ask, **kwargs),
            probability,
            "Compare it",
        )
    restored = type(model).from_dict(model.to_dict())
    _one_warning(
        lambda: restored.cb(1.0, Z=[1.0], **ask), probability, "Compare it"
    )
    # nothing is searched at a one-sided 0.5
    for bound in ("lower", "upper"):
        assert not _said(
            lambda: model.cb(2.0, Z=[1.0], alpha_ci=0.5, bound=bound, **ask)
        )
    ask["method"] = "wald"
    assert not _said(lambda: model.cb(2.0, Z=[1.0], **ask))
    ask.update(method="bootstrap", n_boot=3, random_state=1)
    if "[" not in case:
        assert not _said(lambda: model.cb(2.0, Z=[1.0], **ask))


def test_a_regressions_lr_stay_warns_once_a_call(monkeypatch):
    # On a simulated regression the 95% upper bound was 0.991 where the
    # region reaches 1.046 (#2016).
    from surpyval.multistate import _panel_bounds

    model = fresh_conformance_fit("PanelMultiStateRegression")
    ask = dict(method="lr", bound="upper")
    _one_warning(
        lambda: model.sojourn_cb("ill", [1.0], **ask),
        "the mean time in a state",
        "Compare it",
    )
    assert not _said(
        lambda: model.sojourn_cb("ill", [1.0], alpha_ci=0.5, **ask)
    )
    assert not _said(lambda: model.sojourn_cb("ill", [1.0], method="wald"))
    # a side at its limit is not searched
    monkeypatch.setattr(
        _panel_bounds, "_searched", lambda *a, **k: np.array([-np.inf])
    )
    ask["bound"] = "lower"
    assert not _said(lambda: model.sojourn_cb("ill", [1.0], **ask))


def test_the_parametric_twin_warns_as_well(monkeypatch):
    # The same model on the same data, with the same region, and its bounds
    # stopped short of it on the same fits (#2016's survey).
    from surpyval import ExponentialPH
    from surpyval.multistate import (
        ParametricPanelMultiStateRegression,
        _bounds,
    )

    model = _regression_of_25()
    d = model._data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twin = ParametricPanelMultiStateRegression.fit(
            d.x,
            Z=d.Z,
            s=list(d.labels),
            i=list(d.unit),
            transitions=MOVES,
            exact_entry="dead",
            model=ExponentialPH,
        )
    assert twin.neg_ll() == pytest.approx(model.neg_ll(), abs=1e-5)
    # (only what is said is checked: the search takes a minute here)
    monkeypatch.setattr(_bounds, "logit_bounds", lambda a, b, est, *c: est)
    ask = dict(state="dead", alpha_ci=0.01, method="lr")
    _one_warning(
        lambda: twin.cb([1.0, 2.0], Z=[1.0], **ask),
        "a state occupation probability",
        "Compare it",
    )
    restored = type(twin).from_dict(twin.to_dict())
    _one_warning(
        lambda: restored.length_of_stay_cb(2.0, Z=[1.0], **ask),
        "an expected length of stay",
        "Refit the model and compare it",
    )
    ask.update(alpha_ci=0.5, bound="upper")
    assert not _said(lambda: twin.cb(2.0, Z=[1.0], **ask))
    assert not _said(
        lambda: twin.cb(2.0, Z=[1.0], state="dead", method="wald")
    )


def _exchange_of_16():
    """16 units moving fast between two states: a verified maximum."""
    g = np.random.default_rng(79)
    Q = np.array([[-2.1, 2.0, 0.1], [1.5, -1.7, 0.2], [0, 0, 0.0]])
    x, s, i = [], [], []
    for unit in range(16):
        g.choice([0.0, 0.5, 1.0], size=1)
        state, t = 0, 0.0
        x.append(t), s.append(STATES[state]), i.append(unit)
        for _ in range(4):
            gap = float(g.choice([0.5, 1.0, 1.5]))
            p = np.clip(expm(Q * gap)[state], 0, 1)
            state = int(g.choice(3, p=p / p.sum()))
            t += gap
            x.append(t), s.append(STATES[state]), i.append(unit)
            if state == 2:
                break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PanelMultiState.fit(x, s, i, transitions=MOVES)


def test_a_plain_fits_lr_bounds_warn_once_a_call():
    # On this fit the 99% upper bound on 'ill' at 4 was 0.311 where the
    # region has 0.3147, with no warning.
    probability = "a state occupation probability"
    model = _exchange_of_16()
    assert model.maximum == "not proven"
    ask = dict(method="lr", alpha_ci=0.01)
    _one_warning(
        lambda: model.cb([2.0, 4.0], "ill", **ask), probability, "Compare it"
    )
    at = np.array([1.905, -0.766, 1.512, -10.802]) - np.log(model._scale)
    reference = _Reference(model)
    deviance = 2.0 * (reference.nll(at) - reference.least)
    assert deviance < _critical(0.01, "two-sided")
    assert _closed_form(np.exp(at), 4.0)[0, 1] > 0.3147

    fixture = fresh_conformance_fit("PanelMultiState")
    _one_warning(
        lambda: fixture.sojourn_cb("ill", method="lr"),
        "the mean time in a state",
        "Compare it",
    )
    for method in ("lr", "wald"):
        quiet = dict(method=method, bound="upper", alpha_ci=0.5)
        assert not _said(lambda: fixture.cb(2.0, "ill", **quiet))
        assert not _said(lambda: fixture.sojourn_cb("ill", **quiet))
    assert not _said(lambda: fixture.cb(2.0, "ill"))
    # a stay's lower bound of 0, and a probability of 0 at the start
    assert not _said(
        lambda: fixture.sojourn_cb("ill", bound="lower", method="lr")
    )
    assert not _said(
        lambda: fixture.cb(
            0.0, "ill", s=0.0, from_state="healthy", method="lr"
        )
    )


def test_the_mean_stay_where_no_one_leaves_warns():
    # Every rate out of 'ill' is estimated at 0: its own search.
    model = _fit(116, 9, 3, PROGRESSIVE)
    stay = [("healthy", "ill"), ("ill", "dead")]
    d = model._data
    keep = np.array([v != "dead" for v in d.labels])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PanelMultiState.fit(
            d.x[keep],
            [v for v in d.labels if v != "dead"],
            list(d.unit[keep]),
            transitions=stay,
        )
    assert model._theta[1] < pm._RUNAWAY_LOG_Q
    out = _warned(lambda: model.sojourn_cb("ill", method="lr"))
    assert 0 < out[0] < np.inf and out[1] == np.inf
    # (at its limit, not searched)
    upper = _silent(
        lambda: model.sojourn_cb("ill", bound="upper", method="lr")
    )
    assert upper[0] == np.inf


def test_the_plain_parametric_model_warns_as_well(monkeypatch):
    # On the registry's data its 80% upper bound on 'ill' at 4 is 0.3339
    # where the region reaches 0.3365.
    from surpyval.multistate import _bounds

    model = fresh_conformance_fit("ParametricPanelMultiState")
    monkeypatch.setattr(_bounds, "logit_bounds", lambda a, b, est, *c: est)
    for name, what in (
        ("cb", "a state occupation probability"),
        ("length_of_stay_cb", "an expected length of stay"),
    ):
        ask = dict(state="ill", method="lr")
        _one_warning(
            lambda: getattr(model, name)([2.0, 4.0], **ask), what, "Compare it"
        )
        restored = type(model).from_dict(model.to_dict())
        _one_warning(
            lambda: getattr(restored, name)(2.0, **ask),
            what,
            "Refit the model and compare it",
        )
        ask.update(alpha_ci=0.5, bound="lower")
        assert not _said(lambda: getattr(model, name)(2.0, **ask))


def test_a_model_of_known_moves_does_not_warn(monkeypatch):
    # (its likelihood is a product over the transitions)
    from surpyval.multistate import _bounds

    model = fresh_conformance_fit("ParametricMultiState")
    monkeypatch.setattr(_bounds, "logit_bounds", lambda a, b, est, *c: est)
    state = model.states[1]
    assert not _said(lambda: model.cb(2.0, state, method="lr"))

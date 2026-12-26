"""The change point that ``ChangePoint(base).fit`` estimates is the best one.

A failure at ``tau`` counts before the change, so the likelihood jumps at each
failure: the best time can be a failure's own, or the last instant before
one. The fit used to compare the first kind only, and searched the few best
stretches between failures: with a constant rate it was short of the best in
100 of 194 random histories, by up to 1.4 in log-likelihood, and said
"verified".

The likelihoods here are written out, with nothing of the package's: ``sum(log
g(u_i)) + n_2 log(ratio) + n log(n / G(u(T))) - n``, ``g`` and ``G`` the
curve's rate and expected failures at amplitude 1, whose best amplitude is ``n
/ G(u(T))``. The seeds were fixed before the results were seen.
"""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

import surpyval as sp
from surpyval.recurrent import (
    HPP,
    ChangePoint,
    CoxLewis,
    CrowAMSAA,
    Duane,
    EffortClock,
    GoelOkumoto,
    InflectionS,
    MusaOkumoto,
    RayleighDefects,
    YamadaDelayedS,
    change_point_cb,
    change_point_test,
)
from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.recurrent.parametric import _change_point_search
from surpyval.recurrent.parametric._change_point_search import ChangeTimes
from surpyval.recurrent.parametric.clocks import _jump_cut_off
from surpyval.recurrent.parametric.nhpp_fitter import NHPPFitter
from surpyval.utils.model_data import event_data
from surpyval.utils.no_maximum import NoFiniteMaximumError

T = 100.0
SEED = 20261225


def _history(key, s):
    """Failures at two constant rates, one change between 20 and 80."""
    rng = np.random.default_rng([SEED, key, s])
    tau = rng.uniform(20, 80)
    before, after = rng.uniform(0.05, 0.4, 2)
    return np.sort(
        np.concatenate(
            [
                rng.uniform(0, tau, rng.poisson(before * tau)),
                rng.uniform(tau, T, rng.poisson(after * (T - tau))),
            ]
        )
    )


def _fit(base, x, **ask):
    c = [0] * len(x) + [1]
    return ChangePoint(base).fit(np.append(x, T), c=c, **ask)


def _log_likelihood(model):
    return -float(model._neg_ll(np.asarray(model.params, dtype=float)))


# -- a constant rate: exact ---------------------------------------------------
def _steps(x, tau, before):
    """``before`` failures up to ``tau``, the rest after."""
    n = x.size
    return (
        before * np.log(before / tau)
        + (n - before) * np.log((n - before) / (T - tau))
        - n
    )


def _best_step(x):
    """The best change of a constant rate that leaves 3 failures on each
    side: just after the kth failure, or just before the next."""
    ends = [
        (_steps(x, tau, k), tau, k)
        for k in range(3, x.size - 2)
        for tau in (x[k - 1], x[k])
    ]
    return max(ends)


HISTORIES = [
    s for s in range(40) if _history(510, s).size >= 7
]  # (7 failures are the fewest)


@pytest.mark.parametrize("s", HISTORIES)
def test_a_constant_rate_changes_at_the_best_time(s):
    x = _history(510, s)
    best, tau, before = _best_step(x)
    model = _fit(HPP, x)
    assert _log_likelihood(model) == pytest.approx(best, abs=1e-9)
    assert model.change_point["tau"] == pytest.approx(tau, rel=1e-14)
    assert np.sum(x <= model.change_point["tau"]) == before
    assert model.maximum == "verified"
    assert model.maximum_gap == 0.0


def test_the_best_time_can_be_just_before_a_failure():
    # Four failures in 80, then six in 20: the rate rises just before the
    # fifth failure, which counts after the change.
    x = np.array([10.0, 30.0, 50.0, 70.0, 81.0, 84.0, 88.0, 91.0, 95.0, 98.0])
    model = _fit(HPP, x)
    tau = model.change_point["tau"]
    assert tau == np.nextafter(81.0, 0.0)
    np.testing.assert_allclose(
        model.params, [4 / 81, (6 / 19) / (4 / 81)], rtol=1e-13
    )
    # the same model from its dictionary, and from tau given
    again = sp.from_dict(model.to_dict())
    assert again.dist.tau == tau
    assert (again.maximum, again.maximum_gap) == ("verified", 0.0)
    given = ChangePoint(HPP, tau=tau).fit(np.append(x, T), c=[0] * 10 + [1])
    np.testing.assert_array_equal(given.params, model.params)
    # a change just after the failure before it is worse
    assert _log_likelihood(model) > _steps(x, 70.0, 4) + 0.5


def test_every_failure_is_looked_at_however_many():
    rng = np.random.default_rng([SEED, 520])
    x = np.sort(np.r_[rng.uniform(0, 37, 200), rng.uniform(37, T, 500)])
    best, tau, _ = _best_step(x)
    model = _fit(HPP, x)
    assert _log_likelihood(model) == pytest.approx(best, abs=1e-9)
    assert model.change_point["tau"] == pytest.approx(tau, rel=1e-14)
    assert model.change_point["candidates"].size == 2 * (700 - 2 * 3 + 1)


def test_a_late_start_and_failures_at_one_time():
    # Watched from 20: the time before the change is counted from there.
    x = np.array([25.0, 40.0, 60.0, 60.0, 71.0, 74.0, 75.0, 80.0, 85.0, 90.0])
    c = [0] * 10 + [1]
    model = ChangePoint(HPP).fit(np.append(x, T), c=c, tl=[20.0] * 11)
    ends = []
    times = np.unique(x)
    for k in range(3, times.size - 2):
        for tau in (times[k - 1], times[k]):
            early = np.sum(x <= times[k - 1])
            late = x.size - early
            value = early * np.log(early / (tau - 20.0)) - x.size
            ends.append((value + late * np.log(late / (T - tau)), tau))
    best, tau = max(ends)
    assert _log_likelihood(model) == pytest.approx(best, abs=1e-10)
    assert model.change_point["tau"] == pytest.approx(tau, rel=1e-14)


# -- the other curves ---------------------------------------------------------
def _slowed(u, p):
    """``1 + psi exp(-b u)``, ``psi`` near -1 included."""
    psi, decay = np.expm1(p[1]), -np.exp(p[0]) * u
    return np.where(
        psi < 0, np.exp(p[1]) + psi * np.expm1(decay), 1 + psi * np.exp(decay)
    )


# By name: the fitter; log g(u) and G(u) at the shape p; and a grid of shapes.
_WIDE = np.log(np.geomspace(0.02, 40.0, 17))
CURVES = {
    "GoelOkumoto": (
        GoelOkumoto,
        lambda u, p: (p[0] - np.exp(p[0]) * u, -np.expm1(-np.exp(p[0]) * u)),
        [(b - np.log(T),) for b in _WIDE],
    ),
    "MusaOkumoto": (
        MusaOkumoto,
        lambda u, p: (
            p[0] - np.log1p(np.exp(p[0]) * u),
            np.log1p(np.exp(p[0]) * u),
        ),
        [(b - np.log(T),) for b in _WIDE],
    ),
    "CrowAMSAA": (
        CrowAMSAA,
        lambda u, p: (
            p[0] + np.expm1(p[0]) * np.log(u),
            u ** np.exp(p[0]),
        ),
        [(b,) for b in np.log(np.geomspace(0.1, 10.0, 17))],
    ),
    "Duane": (
        Duane,
        lambda u, p: (
            p[0] + np.expm1(p[0]) * np.log(u),
            u ** np.exp(p[0]),
        ),
        [(b,) for b in np.log(np.geomspace(0.1, 10.0, 17))],
    ),
    "CoxLewis": (
        CoxLewis,
        lambda u, p: (p[0] * u, np.expm1(p[0] * u) / p[0]),
        [(b / T,) for b in (*-np.exp(_WIDE), *np.exp(_WIDE))],
    ),
    "YamadaDelayedS": (
        YamadaDelayedS,
        lambda u, p: (
            2 * p[0] + np.log(u) - np.exp(p[0]) * u,
            -np.expm1(-np.exp(p[0]) * u)
            - np.exp(p[0]) * u * np.exp(-np.exp(p[0]) * u),
        ),
        [(b - np.log(T),) for b in _WIDE],
    ),
    "RayleighDefects": (
        RayleighDefects,
        lambda u, p: (
            np.log(u) - 2 * p[0] - 0.5 * (u * np.exp(-p[0])) ** 2,
            -np.expm1(-0.5 * (u * np.exp(-p[0])) ** 2),
        ),
        [(b + np.log(T),) for b in _WIDE],
    ),
    "InflectionS": (
        InflectionS,
        lambda u, p: (
            p[0] - np.exp(p[0]) * u + p[1] - 2 * np.log(_slowed(u, p)),
            -np.expm1(-np.exp(p[0]) * u) / _slowed(u, p),
        ),
        [(b - np.log(T), q) for b in _WIDE[::2] for q in (0.0, 1.5, 3.0, 6.0)],
    ),
}
_PROVEN = ("CoxLewis", "GoelOkumoto", "YamadaDelayedS", "RayleighDefects")
_NO_HIGHEST = ("MusaOkumoto", "CrowAMSAA", "Duane")


def _curve(name, x, z, tau, before):
    """The log-likelihood at ``tau`` with ``before`` failures up to it, at
    the shape ``z[:-1]`` and the log ratio ``z[-1]``."""
    if name in _NO_HIGHEST and z[-1] > np.log(1000):
        return -np.inf
    late = np.arange(x.size) >= before
    u = np.where(late, tau + np.exp(z[-1]) * (x - tau), x)
    end = tau + np.exp(z[-1]) * (T - tau)
    with np.errstate(all="ignore"):
        rate = np.sum(CURVES[name][1](u, z)[0] * np.ones(x.size))
        expected = CURVES[name][1](end, z)[1]
        value = rate + np.sum(late) * z[-1]
        value += x.size * np.log(x.size / expected) - x.size
    return value if np.isfinite(value) else -np.inf


def _best_curve(name, x):
    """The best change found by a grid over the shape, the ratio and the
    time (both ends and the middle of each stretch), climbed from its best
    place in each of the best eight stretches."""
    parts = (0.0, 0.5, 1.0)
    grid = [
        (*shape, ratio)
        for shape in CURVES[name][2]
        for ratio in np.linspace(-4, 4, 17)
    ]
    places = []
    for k in range(3, x.size - 2):
        low, high = x[k - 1], x[k]
        places.append(
            max(
                (_curve(name, x, z, low + p * (high - low), k), z, p, k)
                for p in parts
                for z in grid
            )
        )
    best = -np.inf
    for _, z, p, k in sorted(places, reverse=True)[:8]:
        low, high = x[k - 1], x[k]
        for part in {0.0, 1.0, p}:

            def loss(v, part=part, low=low, high=high, k=k):
                if part == 0.5:
                    where = np.sin(v[-1]) ** 2
                    v = v[:-1]
                else:
                    where = part
                tau = low + where * (high - low)
                return min(-_curve(name, x, v, tau, k), 1e300)

            start = np.array([*z, np.pi / 4] if part == 0.5 else z)
            for _ in range(2):
                found = minimize(
                    loss,
                    start,
                    method="Nelder-Mead",
                    options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000},
                )
                start = found.x
            ratio = start[len(z) - 1]
            if name in _NO_HIGHEST and ratio > np.log(1000) - 0.05:
                continue
            best = max(best, -found.fun)
    return best


def _best_limit(x, power):
    """The best change of the curve ``u**power``, which a growth curve that
    never levels off tends to."""
    n, best = x.size, -np.inf
    for k in range(3, n - 2):
        for tau in (x[k - 1], x[k]):

            def loss(v, k=k, tau=tau):
                ratio = np.exp(v[0])
                u = np.where(np.arange(n) >= k, tau + ratio * (x - tau), x)
                value = (power - 1) * np.sum(np.log(u)) + (n - k) * v[0]
                end = tau + ratio * (T - tau)
                return -(value + n * np.log(n * power / end**power) - n)

            for start in (-1.0, 1.0):
                best = max(
                    best, -minimize(loss, [start], method="Nelder-Mead").fun
                )
    return best


@pytest.mark.parametrize("s", range(3))
@pytest.mark.parametrize("name", CURVES)
def test_no_other_change_is_better(name, s):
    rng = np.random.default_rng([SEED, 521, s])
    # (a rate that changes and then falls, for growth curves to have a fit)
    first = np.sort(rng.uniform(0, 45, rng.integers(5, 9)))
    then = 45 + np.sort(rng.exponential(18.0, rng.integers(8, 14)))
    x = np.concatenate([first, then[then < T]])
    try:
        model = _fit(CURVES[name][0], x)
    except NoFiniteMaximumError:
        # (refused where no curve beats the one it tends to)
        power = 2 if name in ("YamadaDelayedS", "RayleighDefects") else 1
        assert _best_limit(x, power) >= _best_curve(name, x) - 1e-5
        return
    fitted = _log_likelihood(model)
    assert fitted >= _best_curve(name, x) - 1e-7
    # what the fit says of itself
    if model.maximum == "no finite maximum":
        # (it is no better than the curve it tends to, and warned of it: that
        # no change is as good is proven for some curves only)
        power = 2 if name in ("YamadaDelayedS", "RayleighDefects") else 1
        assert fitted <= _best_limit(x, power) + 1e-5
        return
    if name in _PROVEN:
        check = model.maximum_check()
        assert check.status == "proven" and check.gap <= 1e-6
    says = "local maximum" if name in _NO_HIGHEST else "not proven"
    psi = model.params[2] if name == "InflectionS" else 1.0
    if -0.99 < psi < 1e6:
        assert model.maximum == says
    else:
        # (the best curve is one that InflectionS only tends to, and so level
        # there that the check at it can go either way)
        assert model.maximum in (says, "unverified")
    assert model.maximum_gap is None


@pytest.mark.parametrize("name", ["HPP", *CURVES])
def test_the_best_of_a_stretch_is_at_an_end(name):
    # (what the search takes for granted, by the argument in its docstring)
    base = HPP if name == "HPP" else CURVES[name][0]
    x = _history(522, 0)
    search = ChangeTimes(base, event_data(_fit(HPP, x)))
    for low, high in search.stretches[::4]:
        inner = low + np.linspace(0.02, 0.98, 25) * (high - low)
        ends = search.at(np.array([low, high]))[0]
        assert np.max(search.at(inner)[0]) <= np.max(ends) + 1e-9


@pytest.mark.parametrize(
    "name, steep",
    [
        ("CoxLewis", (10 / 3, -4.4715)),
        # (which tends to that curve as psi goes to infinity)
        ("InflectionS", (np.log(10 / 3), 168.0, -4.4715)),
    ],
)
def test_a_steep_curve_is_reached(name, steep):
    """Three failures close together at 37 and then 16 spread out: the best
    curve is far steeper than any with a rate that rises over the history,
    at the end of a long ridge."""
    x = np.array([36.95, 37.75, 37.8, 46.04, 65.72, 67.31, 68.78, 73.28])
    x = np.append(x, [91.55, 92.18, 92.54, 92.9, 93.07, 94.71, 95.51])
    x = np.append(x, [97.0, 98.24, 98.36, 99.47])
    model = _fit(CURVES[name][0], x)
    assert model.change_point["tau"] == 37.8
    assert _log_likelihood(model) >= _curve(name, x, steep, 37.8, 3) - 1e-9


class _Bump(NHPPFitter):
    """A curve of the user's own, that can have its best change between two
    failures: a rate that peaks at 50, where nothing scales its clock."""

    name = "Bump"
    parameter_names = ["a"]
    bounds = ((0, None),)
    support = (0.0, np.inf)

    def cif(self, x, *params):
        return params[0] * (ndtr((x - 50.0) / 8.0) - ndtr(-50.0 / 8.0))

    def iif(self, x, *params):
        return np.exp(self.log_iif(x, *params))

    def log_iif(self, x, *params):
        z = (x - 50.0) / 8.0
        return np.log(params[0]) - 0.5 * z**2 - np.log(8 * np.sqrt(2 * np.pi))

    def inv_cif(self, N, *params):
        return 50.0 + 8.0 * ndtri(N / params[0] + ndtr(-50.0 / 8.0))

    def _default_start(self, data, x_unique, mcf_hat):
        return np.array([mcf_hat[-1]])


def test_a_curve_of_the_users_own_can_change_between_failures():
    x = np.array([2.0, 8, 11, 45, 48, 63, 65, 70, 75, 84])
    model = _fit(_Bump(), x)
    tau = model.change_point["tau"]
    assert 12.0 < tau < 44.0
    ends = model.change_point["log_likelihood"]
    fitted = _log_likelihood(model)
    assert fitted > np.max(ends) + 1e-2
    # no time in that stretch and ratio around the fit's is better (each at
    # its best amplitude, for which as many failures are expected as there
    # are)
    best = -np.inf
    for when in np.linspace(11.0, 44.99, 137):
        for ratio in model.params[-1] * np.linspace(0.5, 2.0, 61):
            u = np.where(x > when, when + ratio * (x - when), x)
            end = when + ratio * (T - when)
            shape = ndtr((end - 50) / 8) - ndtr(-50 / 8)
            rate = np.sum(-0.5 * ((u - 50) / 8) ** 2)
            rate -= x.size * np.log(8 * np.sqrt(2 * np.pi))
            value = rate + np.sum(x > when) * np.log(ratio) - x.size
            best = max(best, value + x.size * np.log(x.size / shape))
    assert fitted >= best - 1e-6


def _many(s):
    """230 to 700 failures at a rate that rises or falls, with a change at
    40 where ``s`` is odd."""
    rng = np.random.default_rng([SEED, 560, s])
    n = int(rng.integers(230, 500))
    shape = np.exp(rng.uniform(-0.5, 0.5))
    x = T * rng.uniform(0, 1, n) ** (1 / shape)
    if s % 2:
        more = rng.uniform(0, 1, int(0.6 * n * rng.uniform(0.7, 1.4)))
        x = np.append(np.sort(x)[np.sort(x) < 40], 40 + 60 * more)
    return np.sort(x)


@pytest.mark.parametrize(
    "name, s, thin",
    [
        ("GoelOkumoto", 1, 200),
        ("CrowAMSAA", 4, 200),
        # Two peaks at one time, and the best change near the start, where
        # the best curve is another at each stretch: from curves of the
        # stretches beside it alone the search was 5.7 and 5.4 short
        ("RayleighDefects", 59, 50),
        ("YamadaDelayedS", 40, 50),
        ("InflectionS", 4, 200),
    ],
)
def test_the_best_of_many_stretches_is_found(monkeypatch, name, s, thin):
    x = _many(s)
    data = event_data(_fit(HPP, x))
    base = CURVES[name][0]
    monkeypatch.setattr(_change_point_search, "MAX_STRETCHES", thin)
    _, _, best, taus, values = ChangeTimes(base, data).best()
    # every stretch is read, none above what its own search finds
    assert taus.size == 2 * (x.size - 5)
    assert np.all(np.diff(taus) > 0)
    monkeypatch.setattr(_change_point_search, "MAX_STRETCHES", 10**6)
    if name == "InflectionS":  # (the rest of it takes a minute)
        some = slice(None, None, 25)
        whole = ChangeTimes(base, data).at(taus[some])[0]
        assert np.max(whole) <= best + 1e-7
        values = values[some]
    else:
        _, _, top, _, whole = ChangeTimes(base, data).best()
        assert best == pytest.approx(top, abs=1e-7)
    assert np.all(values <= whole + 1e-7)
    assert np.max(whole - values) < _change_point_search._WITHIN / 2


def test_a_model_of_the_users_own_is_searched_too():
    # (no closed form for its amplitude, and no grid of its shapes)
    class Mine(type(GoelOkumoto)):
        pass

    x = np.array([8, 20, 31, 41, 43, 44, 46, 48, 51, 55, 60, 67, 78.0])
    known, own = _fit(GoelOkumoto, x), _fit(Mine(), x)
    assert own.change_point["tau"] == known.change_point["tau"]
    np.testing.assert_allclose(own.params, known.params, rtol=1e-4)


# -- the unit of time ---------------------------------------------------------
BURSTS = np.array([34, 39, 40, 51, 72, 84, 85, 85, 86, 87, 88, 88, 89, 99.0])


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e4, 1e12])
@pytest.mark.parametrize(
    "name, best, says",
    [
        ("Duane", -32.26526969, "local maximum"),
        ("CrowAMSAA", -32.26526969, "local maximum"),
        ("CoxLewis", -29.54702989, "not proven"),
        ("InflectionS", -29.47884446, "not proven"),
    ],
)
def test_the_unit_of_time_changes_nothing(name, best, says, unit):
    """A Duane curve's ``b`` is about ``n / T**alpha`` (8e-27 here with a unit
    of 1), and was lifted to 1e-12: the fit was 12.6 short of its own search.
    A Cox-Lewis's ``beta`` was checked in steps of 1 a unit of time."""
    x = np.append(BURSTS, T) * unit
    c = [0] * 14 + [1]
    model = ChangePoint(CURVES[name][0]).fit(x, c=c)
    value = _log_likelihood(model) + 14 * np.log(unit)
    assert value == pytest.approx(best, abs=1e-6)
    assert model.maximum == says
    tau = {"CoxLewis": 84.0, "InflectionS": 84.0}.get(name, 40.0)
    assert model.change_point["tau"] / unit == pytest.approx(tau, rel=1e-12)


@pytest.mark.parametrize("unit", [1.0, 1e6])
def test_a_cox_lewis_with_tau_given_is_found_in_any_unit(unit):
    x = np.append(BURSTS, T) * unit
    c = [0] * 14 + [1]
    model = ChangePoint(CoxLewis, tau=60.0 * unit).fit(x, c=c)
    # (it stopped at no change, -36.5931, with a unit of 1e6)
    value = _log_likelihood(model) + 14 * np.log(unit)
    assert value == pytest.approx(-36.53256476, abs=1e-6)
    assert model.params[2] == pytest.approx(0.76503, rel=1e-4)
    assert model.maximum == "verified"


def test_the_units_of_a_clock_are_its_efforts():
    # The same fit on an effort of 1e6 a unit of time, whose beta is 1e-6 of
    # the plain one's
    x, c = np.append(BURSTS, T), [0] * 14 + [1]
    plain = CoxLewis.fit(x, c=c)
    clock = EffortClock(CoxLewis, ([T], [T * 1e6])).fit(x, c=c)
    # (each is proven, on its own clock)
    assert plain.maximum == clock.maximum == "verified"
    np.testing.assert_allclose(
        clock.params,
        [plain.params[0] - np.log(1e6), plain.params[1] / 1e6],
        rtol=1e-4,
    )


def test_a_scale_too_small_for_a_number_is_refused():
    ages = [0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.993, 0.997, 0.999, 1.0]
    x, c = 1e6 * np.array(ages), [0] * 9 + [1]
    with pytest.raises(ValueError, match="too small a number") as err:
        ChangePoint(Duane).fit(x, c=c)
    assert "divide them by 1e+06" in str(err.value)
    # what it says to do
    same = ChangePoint(CrowAMSAA).fit(x, c=c)
    other = ChangePoint(Duane).fit(x / 1e6, c=c)
    assert _log_likelihood(other) == pytest.approx(
        _log_likelihood(same) + 9 * np.log(1e6), abs=1e-7
    )
    assert other.params[0] == pytest.approx(same.params[1], rel=1e-5)


def test_a_parameter_near_its_bound_is_searched_from_where_it_is():
    natural, search = unconstraining_maps([(0, None), (0, 1), (None, 2)])
    near = np.array([8.4e-27, 1e-15, 2 - 1e-15])
    np.testing.assert_allclose(natural(search(near)), near, rtol=1e-12)
    # and one on it, or past it, just inside
    on = natural(search(np.array([0.0, 1.0, 3.0])))
    np.testing.assert_allclose(on, [1e-12, 1 - 1e-12, 2 - 1e-12], rtol=1e-12)


# -- curves whose likelihood has no highest point -----------------------------
@pytest.mark.parametrize("name", _NO_HIGHEST)
def test_a_likelihood_with_no_highest_point_says_so(name):
    x = np.array([8, 20, 33, 47, 52, 55, 59, 64, 70, 77, 86, 97.0])
    model = _fit(CURVES[name][0], x)
    assert model.maximum == "local maximum"
    assert model.params[-1] < 1000.0
    assert "no highest point" in " ".join(repr(model).split())
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "local maximum"
    assert repr(again) == repr(model)


@pytest.mark.parametrize(
    "name, shape", [("MusaOkumoto", np.log(0.05)), ("CrowAMSAA", np.log(0.05))]
)
def test_the_likelihood_does_rise_without_limit(name, shape):
    """A change just before the fifth failure (which is at ``tau`` on the
    curve that starts afresh there), at ratios up to 1e200."""
    x = np.array([8, 20, 33, 47, 52, 55, 59, 64, 70, 77, 86, 97.0])
    grows = []
    for log_ratio in (50.0, 150.0, 450.0):
        u = np.where(np.arange(12) >= 4, 52 + np.exp(log_ratio) * (x - 52), x)
        end = 52 + np.exp(log_ratio) * (T - 52)
        rate, _ = CURVES[name][1](u, (shape,))
        _, expected = CURVES[name][1](end, (shape,))
        grows.append(np.sum(rate) + 8 * log_ratio + 12 * np.log(12 / expected))
    assert np.all(np.diff(grows) > 50.0), grows


def _inverse_square(x, tau, before, log_ratio):
    """The log-likelihood of the limit of an ``InflectionS``, a rate of ``1 /
    (kappa + u)**2``, at ``kappa = 0``-ish and its best amplitude."""
    kappa, late = 1.0, np.arange(x.size) >= before
    u = np.where(late, tau + np.exp(log_ratio) * (x - tau), x)
    total = 1 / kappa - 1 / (kappa + tau + np.exp(log_ratio) * (65.0 - tau))
    value = -2 * np.sum(np.log(kappa + u)) + np.sum(late) * log_ratio
    return value + x.size * np.log(x.size / total) - x.size


def test_an_inflection_s_with_a_burst_of_ties_has_no_highest_point():
    """Three failures at one time and two after it, which each take away what
    one of the three adds as the ratio goes to infinity."""
    x = np.array([5.0, 11, 18, 26, 40, 40, 40, 52, 60])
    rise = [_inverse_square(x, 40.0, 4, r) for r in (20.0, 40.0, 80.0)]
    assert np.diff(rise) == pytest.approx([20.0, 40.0], rel=1e-6)
    model = _inflection_s_to_65(x)
    assert model.maximum == "local maximum"
    assert model.params[-1] < 1000.0
    assert "no highest point" in " ".join(repr(model).split())
    # as many after it as at it: they cancel, and there is one
    for more in ([40.0, 40.0], [40.0, 40.0, 40.0, 63.0]):
        x = np.array([5.0, 11, 18, 26, *more, 52, 60])
        model = _inflection_s_to_65(x)
        assert model.maximum in ("not proven", "unverified")


def _inflection_s_to_65(x):
    c = [0] * len(x) + [1]
    return ChangePoint(InflectionS).fit(np.append(x, 65.0), c=c)


# -- the interval and the test ------------------------------------------------
@pytest.mark.parametrize(
    "s", [s for s in range(8) if _history(524, s).size >= 7]
)
def test_the_interval_ends_where_the_likelihood_does(s):
    """Each end of ``change_point_cb`` is where the log-likelihood, written
    out, leaves the level: at a failure, across which it jumps, or on it."""
    x = _history(524, s)
    model = _fit(HPP, x)
    level = _best_step(x)[0] - 0.5 * 7.352277
    low, high = change_point_cb(model)

    def value(tau):
        return _steps(x, tau, np.sum(x <= tau))

    inside, outside = (low, high), (low - 1e-6, high + 1e-6)
    allowed = (x[2], np.nextafter(x[-3], 0.0))
    for end, past, edge in zip(inside, outside, allowed):
        assert value(end) >= level - 1e-4
        assert end == edge or value(past) < level + 1e-4
    # and no time further out is inside
    wide = np.linspace(*allowed, 4001)
    held = [tau for tau in wide if value(tau) >= level]
    assert low - 1e-6 <= min(held) and max(held) <= high + 1e-6


@pytest.mark.parametrize(
    "alpha, by_hand", [(0.05, 7.352277), (0.1, 5.939478), (0.01, 10.591616)]
)
def test_the_cut_off_is_that_of_two_walks(alpha, by_hand):
    """Each side of the true change passes ``m`` with a chance of exp(-m) at
    most, so both stay below half the cut-off with a chance of 1 - alpha."""
    cut = _jump_cut_off(alpha)
    assert cut == pytest.approx(by_hand, abs=1e-6)
    assert (1 - np.exp(-cut / 2)) ** 2 == pytest.approx(1 - alpha, rel=1e-13)


def test_an_interval_worked_out_by_hand():
    """Five failures in 50 and then five in 10. ``k`` failures up to ``tau``:
    ``k log(k / tau) + (10 - k) log((10 - k) / (60 - tau)) - 10``."""
    x = np.array([10.0, 20, 30, 40, 50, 52, 54, 56, 58, 59])
    model = ChangePoint(HPP).fit(np.append(x, 60.0), c=[0] * 10 + [1])

    def value(k, tau):
        late = (10 - k) * np.log((10 - k) / (60 - tau))
        return k * np.log(k / tau) + late - 10

    # best with four failures before, up to the fifth at 50
    ends = {(k, t): value(k, t) for k in range(3, 8) for t in x[k - 1 : k + 1]}
    (k, tau), best = max(ends.items(), key=lambda item: item[1])
    assert (k, tau) == (4, 50.0)
    assert model.change_point["tau"] == pytest.approx(tau, rel=1e-14)
    level = best - 7.352277 / 2
    low, high = change_point_cb(model)
    # the earliest time allowed, 30, is below the level, and it is crossed on
    # the way to 40 with three failures before; the latest allowed is inside
    assert value(3, 30.0) < level < value(3, 40.0)
    assert 30.0 < low < 40.0
    assert value(3, low) == pytest.approx(level, abs=1e-5)
    assert value(7, 56.0) > level
    assert high == pytest.approx(56.0, rel=1e-14)


def test_the_interval_of_many_failures_is_as_every_stretch_gives(monkeypatch):
    x = _many(4)
    model = _fit(CoxLewis, x)
    ends = change_point_cb(model)
    monkeypatch.setattr(_change_point_search, "MAX_STRETCHES", 10**6)
    whole = _fit(CoxLewis, x)
    np.testing.assert_allclose(change_point_cb(whole), ends, rtol=1e-6)


def test_the_test_of_no_change_uses_the_best_changes():
    x = _history(525, 1)
    model = _fit(HPP, x)
    out = change_point_test(model, n_boot=19, random_state=5)
    n = x.size
    gain = _best_step(x)[0] - (n * np.log(n / T) - n)
    assert out["statistic"] == pytest.approx(2 * gain, abs=1e-8)

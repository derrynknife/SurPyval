"""A growth model as the baseline of a proportional intensity model: whether
there is a best fit, or the likelihood rises to the model's limit (#2355)."""

import warnings
from fractions import Fraction
from typing import Any

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import jacobian
from scipy.optimize import minimize

import surpyval.recurrent as rc
from surpyval.recurrent import ProportionalIntensityNHPP
from surpyval.recurrent.parametric._no_best_fit import run_offs_kept
from surpyval.recurrent.regression._growth_limit import (
    _earlier_than_the_limit,
    _no_less_late,
    rises_from_the_limit,
    settled,
)
from surpyval.recurrent.regression._separation import (
    _rises_from_reciprocal,
    no_maximum,
    watched_of,
)
from surpyval.tests.recurrent.test_covariates_no_maximum import growth_slope
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

DECIDED = ["GoelOkumoto", "YamadaDelayedS", "RayleighDefects"]

# Two systems whose failures come faster and faster
WORSE = dict(
    x=[5, 8, 10, 11.5, 12.5, 13.2, 13.8, 14.3, 14.7, 15]
    + [6, 9, 11, 12.4, 13.4, 14.2, 14.8, 15],
    Z=[0] * 10 + [1] * 8,
    i=[1] * 10 + [2] * 8,
    c=[0] * 9 + [1] + [0] * 7 + [1],
)


def drawn(rng, late=False):
    """A few systems with a rate of ``t**(k - 1)`` for a ``k`` near those of
    the limits, watched for different times, with two covariates."""
    power = rng.uniform(0.6, 2.6)
    x, i, c, tl, Z = [], [], [], [], []
    for unit in range(int(rng.integers(3, 7))):
        z = [float(unit % 2), rng.normal()]
        start = rng.uniform(0, 4) if late else 0.0
        end = start + rng.uniform(5, 12)
        n = rng.poisson(3 * np.exp(0.4 * z[0]))
        t = rng.uniform((start / end) ** power, 1, n) ** (1 / power) * end
        x += [*np.sort(t), end]
        i += [unit] * (n + 1)
        c += [0] * n + [1]
        tl += [start] * (n + 1)
        Z += [z] * (n + 1)
    return dict(x=x, Z=Z, i=i, c=c, tl=tl)


def best_shape(name, rows):
    """The best ``s`` over all real numbers, by a search of its own over the
    concave log-likelihood of the module's docstring."""
    x, c, i = (np.asarray(rows[k]) for k in "xci")
    Z = np.asarray(rows["Z"], dtype=float)
    ends = c == 1
    h, z = {
        "GoelOkumoto": (0, lambda t: -t),
        "YamadaDelayedS": (1, lambda t: -t),
        "RayleighDefects": (1, lambda t: -(t**2) / 2),
    }[name]
    nodes, weights = np.polynomial.legendre.leggauss(40)
    lo = np.asarray(rows["tl"])[ends][:, None]
    hi = x[ends][:, None]
    t = 0.5 * (hi + lo) + 0.5 * (hi - lo) * nodes
    w = 0.5 * (hi - lo) * weights * t**h
    scale = np.abs(z(x)).max()

    def negative(p):
        with np.errstate(over="ignore"):
            rate = np.exp(
                p[0] + p[1] * z(t) / scale + (Z[ends] @ p[2:])[:, None]
            )
        at = p[0] + p[1] * z(x[~ends]) / scale + Z[~ends] @ p[2:]
        d = w * rate
        gradient = np.r_[
            (~ends).sum() - d.sum(),
            z(x[~ends]).sum() / scale - (d * z(t)).sum() / scale,
            Z[~ends].sum(axis=0) - d.sum(axis=1) @ Z[ends],
        ]
        return -(at.sum() - d.sum()), -gradient

    start = np.r_[np.log((~ends).sum() / w.sum()), np.zeros(1 + Z.shape[1])]
    res = minimize(negative, start, jac=True, method="BFGS", tol=1e-9)
    return res.x[1]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("name", DECIDED)
def test_there_is_a_best_fit_where_the_best_shape_is_above_0(name, late):
    rng = np.random.default_rng([20270207, DECIDED.index(name), late])
    seen = {True: 0, False: 0}
    for _ in range(120):
        rows = drawn(rng, late)
        data = handle_xicn(**rows, as_recurrent_data=True)
        watched = watched_of(data)
        if not watched.events.size or no_maximum(
            None, watched, np.arange(2), ["a", "b"]
        ):
            continue  # nothing failed, or a covariate separates
        s = best_shape(name, rows)
        if abs(s) < 1e-3:
            continue
        rises = rises_from_the_limit(getattr(rc, name), watched)
        assert rises == (s > 0)
        seen[rises] += 1
    assert min(seen.values()) >= 10


@pytest.mark.parametrize("name", DECIDED)
def test_worsening_data_are_refused(name):
    baseline = getattr(rc, name)
    with pytest.raises(NoFiniteMaximumError, match="keeps rising as"):
        ProportionalIntensityNHPP.fit(**WORSE, baseline=baseline)
    # a bootstrap's refits are made, and counted
    with run_offs_kept():
        model = ProportionalIntensityNHPP.fit(**WORSE, baseline=baseline)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("name", DECIDED)
def test_the_mean_time_decides_without_an_effect(name):
    # With a covariate that says nothing the condition is that of the model
    # without covariates
    baseline = getattr(rc, name)
    for x in ([1, 2, 5, 10], [4, 6, 9, 10], [3, 7, 8, 10], [1, 4, 6, 10]):
        c = [0, 0, 0, 1]
        try:
            alone = baseline.fit(x, c=c)
        except NoFiniteMaximumError:
            alone = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = dict(x=x * 2, Z=[0] * 4 + [1] * 4, i=[1] * 4 + [2] * 4)
            if alone is None:
                with pytest.raises(NoFiniteMaximumError):
                    ProportionalIntensityNHPP.fit(
                        **rows, c=c * 2, baseline=baseline
                    )
                continue
            both = ProportionalIntensityNHPP.fit(
                **rows, c=c * 2, baseline=baseline
            )
        np.testing.assert_allclose(both.params, alone.params, rtol=1e-4)
        np.testing.assert_allclose(both.coeffs, 0, atol=1e-4)


def test_a_search_that_stops_at_a_limit_says_so():
    # (no curve of the model fits the failures alone either)
    late = [10, 12, 13, 13.7, 14.2, 14.5, 14.7, 14.85, 14.95]
    with pytest.raises(NoFiniteMaximumError):
        rc.InflectionS.fit([*late, 15], c=[0] * 9 + [1])
    rows = dict(x=[*late, 15, *late[2:], 15], Z=[0] * 10 + [1] * 8)
    rows |= dict(i=[1] * 10 + [2] * 8, c=[0] * 9 + [1] + [0] * 7 + [1])
    with pytest.warns(UserWarning, match="likelier than a limit"):
        model = ProportionalIntensityNHPP.fit(**rows, baseline=rc.InflectionS)
    assert model.maximum == "no finite maximum"
    # the ends of the second item's watch differ: no proof for this model
    rows["x"][-1] = 15.1
    with pytest.warns(UserWarning, match="likelier than a limit"):
        model = ProportionalIntensityNHPP.fit(**rows, baseline=rc.MusaOkumoto)
    assert model.maximum == "no finite maximum"


def test_failures_no_less_late_than_a_constant_rate_puts_them():
    # The condition of Theorem 3 against its definition, and what it proves
    # against every shape
    rng = np.random.default_rng(20270208)
    seen = {True: 0, False: 0}
    for _ in range(300):
        a = rng.choice([0.0, 2.0])
        x = a + 10 * rng.uniform(size=rng.integers(1, 9)) ** rng.uniform(
            0.3, 1
        )
        y = np.linspace(a, a + 10, 4001)[1:]
        excess = np.maximum(y - x[:, None], 0).mean(axis=0) - (y - a) ** 2 / 20
        proven = _no_less_late(x, a, a + 10)
        if 0 < excess.max() < 1e-4:
            continue
        assert proven == (excess.max() <= 0)
        seen[proven] += 1
        if proven:
            s = np.geomspace(1e-4, 1e4, 400)[:, None]
            mean = np.log1p(s[:, 0] * 10 / (1 + s[:, 0] * a)) / (10 * s[:, 0])
            P = -np.log1p(s * x).sum(axis=1) - x.size * np.log(mean)
            assert P.max() < 0
    assert min(seen.values()) >= 50


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto"])
def test_items_watched_alike_are_decided_as_without_covariates(name):
    baseline = getattr(rc, name)
    with pytest.raises(NoFiniteMaximumError, match="keeps rising as"):
        ProportionalIntensityNHPP.fit(**WORSE, baseline=baseline)
    if name == "MusaOkumoto":
        return
    # counts over intervals too
    rows = dict(
        x=[[0, 5], [5, 10], [10, 15]] * 2,
        Z=[0, 0, 0, 1, 1, 1],
        i=[1, 1, 1, 2, 2, 2],
        c=[2] * 6,
    )
    with pytest.raises(NoFiniteMaximumError, match="keeps rising as"):
        ProportionalIntensityNHPP.fit(
            **rows, n=[1, 3, 9, 2, 5, 14], baseline=baseline
        )
    model = ProportionalIntensityNHPP.fit(
        **rows, n=[9, 3, 1, 14, 5, 2], baseline=baseline
    )
    assert model.maximum != "no finite maximum"


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto"])
def test_a_frailty_or_counts_are_compared_with_the_limit(name):
    baseline = getattr(rc, name)
    with pytest.warns(UserWarning, match="likelier than a limit"):
        model = ProportionalIntensityNHPP.fit(
            **WORSE, baseline=baseline, frailty="gamma"
        )
    assert model.maximum == "no finite maximum"
    x = [[0, 5], [5, 10], [10, 15], [0, 5], [5, 10], [10, 16]]
    with pytest.warns(UserWarning, match="likelier than a limit"):
        model = ProportionalIntensityNHPP.fit(
            x,
            [0, 0, 0, 1, 1, 1],
            [1, 1, 1, 2, 2, 2],
            [2] * 6,
            [1, 3, 9, 2, 5, 14],
            baseline=baseline,
        )
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto"])
def test_growth_is_fitted_in_silence(name):
    x = [1, 2, 3.5, 5, 9, 15, 0.5, 1.5, 2.5, 4, 7, 11, 15]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ProportionalIntensityNHPP.fit(
            x,
            [0] * 6 + [1] * 7,
            [1] * 6 + [2] * 7,
            [0] * 5 + [1] + [0] * 6 + [1],
            baseline=getattr(rc, name),
        )
    assert model.maximum in ("verified", "not proven")


def test_a_rate_falling_faster_than_the_model_can():
    # Nothing was watched from 0, and the failures thin out faster than 1 / t
    x = [2.0, 2.1, 2.2, 2.4, 2.7, 20, 2.05, 2.15, 2.3, 2.5, 20]
    with pytest.warns(UserWarning, match="falling as 1 / t"):
        ProportionalIntensityNHPP.fit(
            x,
            [0] * 6 + [1] * 5,
            [1] * 6 + [2] * 5,
            [0] * 5 + [1] + [0] * 4 + [1],
            tl=1.9,
            baseline=rc.MusaOkumoto,
        )


def test_effort_in_the_place_of_time():
    # The same failures on a clock that runs ever faster: by effort they slow
    effort = rc.WeibullEffort(100.0, 1e-7, 6.0)
    clock = rc.EffortClock(rc.GoelOkumoto, effort)
    watched = watched_of(handle_xicn(**WORSE, as_recurrent_data=True))
    for data in (watched, watched._replace(same=None)):
        assert settled(rc.GoelOkumoto, data) == "limit"
        assert settled(clock, data) == "best"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ProportionalIntensityNHPP.fit(**WORSE, baseline=clock)
    assert model.maximum != "no finite maximum"


def test_covariates_that_change():
    rows = dict(
        i=[1, 1, 2, 2, 2],
        xl=[0, 6, 0, 7, 9],
        xr=[6, 10, 7, 9, 10],
        c=[0, 0, 0, 0, 1],
        Z=[0.0, 1.0, 0.0, 1.0, 1.0],
    )
    with pytest.raises(NoFiniteMaximumError, match="keeps rising as"):
        ProportionalIntensityNHPP.fit_tvc(**rows, baseline=rc.GoelOkumoto)


def test_a_tie_is_not_decided_and_is_compared_with_the_limit():
    # The failures' mean time is half of 2.9, to the rounding of tenths
    rows = dict(
        x=[0.1, 2.8, 2.9, 1.45, 2.9],
        Z=[0, 0, 0, 1, 1],
        i=[1, 1, 1, 2, 2],
        c=[0, 0, 1, 0, 1],
    )
    alike = watched_of(handle_xicn(**rows, as_recurrent_data=True))
    for data in (alike, alike._replace(same=None)):
        assert settled(rc.GoelOkumoto, data) is None
    with pytest.warns(UserWarning, match="likelier than a limit"):
        model = ProportionalIntensityNHPP.fit(**rows, baseline=rc.GoelOkumoto)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto"])
@pytest.mark.parametrize("filled", [False, True])
def test_items_watched_one_after_another_are_not_watched_alike(name, filled):
    # The time watched adds up to 0 to 10, and the pooled failures come late,
    # but those of the second item slow down as it is watched
    first = [0.5, 1, 5]
    second = [5.1, 5.2, 5.3, 5.5, 5.4, 5.6, 5.8, 6, 6.2, 6.5, 7, 7.5, 10]
    x, i, tl = [*first, *second], [1] * 3 + [2] * 13, [0] * 3 + [5] * 13
    c = [0, 0, 1] + [0] * 12 + [1]
    if filled:
        # (a third that was watched all the time)
        x, i, tl = [*x, 1, 2, 3, 10], [*i, 3, 3, 3, 3], [*tl, 0, 0, 0, 0]
        c = [*c, 0, 0, 0, 1]
    rows = dict(x=x, Z=np.equal(i, 2).astype(float), i=i, c=c, tl=tl)
    data = handle_xicn(**rows, as_recurrent_data=True)
    assert watched_of(data).same is None
    baseline = getattr(rc, name)
    assert settled(baseline, watched_of(data)) != "limit"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model = ProportionalIntensityNHPP.fit(**rows, baseline=baseline)
    assert model.maximum != "no finite maximum"


def test_the_reviewed_sample_is_fitted_as_before():
    second = [5.1, 5.2, 5.3, 5.5, 5.4, 5.6, 5.8, 6, 6.2, 6.5, 7, 7.5, 10]
    model = ProportionalIntensityNHPP.fit(
        [0.5, 1, 5, *second],
        [0] * 3 + [1] * 13,
        [1] * 3 + [2] * 13,
        [0, 0, 1] + [0] * 12 + [1],
        tl=[0] * 3 + [5] * 13,
        baseline=rc.GoelOkumoto,
    )
    np.testing.assert_allclose(model.params, [2.01, 1.08], rtol=5e-3)
    np.testing.assert_allclose(model.coeffs, 7.21, rtol=1e-3)


def test_no_tie_in_tenths_is_called_decided():
    rng = np.random.default_rng(20270209)
    ties = 0
    for _ in range(1500):
        end = int(rng.integers(5, 40))
        first, second = (np.sort(rng.integers(1, end, 2)) for _ in range(2))
        rows = dict(x=np.array([*first, end, *second, end]) / 10)
        rows |= dict(Z=[0] * 3 + [1] * 3, i=[1] * 3 + [2] * 3)
        data = watched_of(
            handle_xicn(**rows, c=[0, 0, 1] * 2, as_recurrent_data=True)
        )
        # (in tenths, whole numbers: the mean of four against end / 2)
        late = int(first.sum() + second.sum()) - 2 * end
        ties += late == 0
        want = None if late == 0 else "best" if late < 0 else "limit"
        for given in (data, data._replace(same=None)):
            assert settled(rc.GoelOkumoto, given) == want
    assert ties >= 30


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto", "InflectionS"])
def test_counts_all_in_the_first_interval_are_refused(name):
    with pytest.raises(NoFiniteMaximumError, match="first interval"):
        ProportionalIntensityNHPP.fit(
            [[0, 5], [5, 10], [10, 15]] * 2,
            [0, 0, 0, 1, 1, 1],
            [1, 1, 1, 2, 2, 2],
            [2] * 6,
            [5, 0, 0, 7, 0, 0],
            baseline=getattr(rc, name),
        )


def late_systems(rng, base):
    """Systems with random windows 3 to 8 long that begin about ``base``, in
    exact fractions, and as the columns of a fit."""
    systems, rows = [], []
    for i in range(int(rng.integers(2, 5))):
        a = base + float(rng.uniform(0, 2))
        b = a + float(rng.uniform(3, 8))
        times = np.sort(rng.uniform(a, b, int(rng.integers(1, 4)))).tolist()
        exact = [Fraction(t) for t in times]
        systems.append((Fraction(a), Fraction(b), exact, i % 2))
        rows += [(t, i, 0, a, i % 2) for t in times] + [(b, i, 1, a, i % 2)]
    x, i, c, tl, z = (np.array(v, dtype=float) for v in zip(*rows))
    return systems, dict(x=x, i=i, c=c.astype(int), tl=tl, Z=z[:, None])


@pytest.mark.parametrize("base", [0.0, 1e3, 1e6, 1e8, 2.4e8, 1e12])
@pytest.mark.parametrize(
    "name, p, m",
    [
        ("GoelOkumoto", 1, 1),
        ("YamadaDelayedS", 2, 1),
        ("RayleighDefects", 2, 2),
    ],
)
def test_the_sign_is_right_however_late_the_windows(name, p, m, base):
    # The digits of a window of 8 at 2.4e8 were lost in the difference of two
    # powers of the times: good fits were refused
    rng = np.random.default_rng([2355, 7])
    told = 0
    for _ in range(60):
        systems, columns = late_systems(rng, base)
        data = handle_xicn(**columns, as_recurrent_data=True)
        rises = rises_from_the_limit(getattr(rc, name), watched_of(data))
        if rises is not None:
            told += 1
            assert rises == (growth_slope(systems, p, m) > 0)
        # and with the covariates left out, of the mean times
        alone = growth_slope([(*q[:3], 0) for q in systems], p, m)
        earlier = _earlier_than_the_limit(
            data.split_for_nhpp_likelihood(), p, m
        )
        assert earlier is None or earlier == (alone > 0)
    assert told > 55


def test_a_tie_of_late_windows_is_not_told():
    # One failure half a unit in the last place from the middle
    a, b = 2.4e8, 2.4e8 + 8.0
    x = [a + 4.0 + 2.0**-25, b, a + 4.0, b]
    data = handle_xicn(
        x,
        [1, 1, 2, 2],
        [0, 1, 0, 1],
        tl=[a] * 4,
        Z=[[0.0], [0.0], [1.0], [1.0]],
        as_recurrent_data=True,
    )
    assert rises_from_the_limit(rc.GoelOkumoto, watched_of(data)) is None


def test_a_rate_that_falls_as_1_over_t_in_late_windows():
    # A power law on two groups watched late: the same as 1 to 9, moved
    base = 2.4e8
    good = dict(
        x=[base + v for v in (1.0, 2.0, 7.0, 9.0, 1.5, 6.0, 8.0, 9.0)],
        i=[1] * 4 + [2] * 4,
        c=[0, 0, 0, 1] * 2,
        tl=[base] * 8,
        Z=[[0.0]] * 4 + [[1.0]] * 4,
    )
    watched = watched_of(handle_xicn(**good, as_recurrent_data=True))
    logs = [np.log1p((v - base) / base) for v in good["x"]]
    del logs[3], logs[-1]
    middle = 0.5 * np.log1p(9.0 / base)
    # The mean of the logs is before the middle: it does not rise
    assert (np.mean(logs) > middle) == _rises_from_reciprocal(watched)


# (for the type checker, which takes no computed class as a base)
GoelOkumoto_: Any = type(rc.GoelOkumoto)


class Own(GoelOkumoto_):
    """``a (exp(b t) - 1)``: the failures come faster and faster."""

    def cif(self, x, a, b):
        return a * anp.expm1(b * x)

    def iif(self, x, a, b):
        return a * b * anp.exp(b * x)

    def log_iif(self, x, a, b):
        return anp.log(a) + anp.log(b) + b * x


def test_a_law_of_the_users_own_is_not_the_familys():
    # The theorems are about Goel and Okumoto's rate, which has no best fit
    # on these data; this one has, far above the constant rate's
    for baseline in (Own(), rc.EffortClock(Own(), ([20.0], [20.0]))):
        model = ProportionalIntensityNHPP.fit(**WORSE, baseline=baseline)
        level = rc.ProportionalIntensityHPP.fit(**WORSE)
        assert model.log_likelihood > level.log_likelihood + 1
        data = handle_xicn(**WORSE, as_recurrent_data=True)
        assert settled(baseline, watched_of(data)) is None


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto", "InflectionS"])
def test_the_limits_beside_a_rate_of_almost_nothing(name):
    # With covariates far from 0: at a covariate of 0 the baseline expects
    # 1e-300 events, whose rate had no limit to compare with, and
    # MusaOkumoto divided by 0
    baseline = getattr(rc, name)
    empty = np.full(len(baseline.parameter_names), 1e-292)
    with np.errstate(all="ignore"):
        assert isinstance(baseline._near_limits(empty, 0.0, 30.0), list)
        assert isinstance(baseline._near_limits(empty, 1.0, 30.0), list)


@pytest.mark.parametrize("name", [*DECIDED, "MusaOkumoto", "InflectionS"])
def test_a_covariate_far_from_0_does_not_stop_the_fit(name):
    x = [0.2, 5.25, 19.07, 21.32, 22.34, 23.58, 25.07, 30.0]
    x += [0.2, 4.74, 10.7, 13.22, 25.11, 27.06, 30.0]
    x += [9.6, 15.58, 22.6, 23.73, 26.49, 30.0]
    i = [0] * 8 + [1] * 7 + [2] * 6
    c = [0] * 7 + [1] + [0] * 6 + [1] + [0] * 5 + [1]
    Z = [[300.0]] * 8 + [[301.0]] * 7 + [[300.0]] * 6
    kwargs = dict(i=i, c=c, baseline=getattr(rc, name))
    if name == "GoelOkumoto":
        # (the same data with the covariate at 0 and 1 are refused too)
        with pytest.raises(NoFiniteMaximumError):
            ProportionalIntensityNHPP.fit(x, np.array(Z) - 300, **kwargs)
        with pytest.raises(NoFiniteMaximumError):
            ProportionalIntensityNHPP.fit(x, Z, **kwargs)
        return
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = ProportionalIntensityNHPP.fit(x, Z, **kwargs)
    # No answer is passed off as a best fit without a word
    assert model.maximum == "not proven" or said
    if name == "MusaOkumoto":
        # (it stopped at a rate of 1e-292, whose curve was 0 by rounding, and
        # reported a log-likelihood of 657)
        assert model.maximum == "no finite maximum"
        near = ProportionalIntensityNHPP.fit(x, np.array(Z) - 300, **kwargs)
        assert model.log_likelihood == pytest.approx(
            near.log_likelihood, abs=1e-6
        )


def test_a_musa_okumoto_curve_too_flat_to_bend_is_a_straight_line():
    # lambda0 * theta * t is lost below 1e-308, and with it the curve
    x = np.array([0.0, 1.0, 5.0, 30.0])
    cif = rc.MusaOkumoto.cif
    for theta in (1e-32, 1e-10, 1e-4):
        flat = cif(x, 1e-292, theta)
        np.testing.assert_allclose(flat, 1e-292 * x, rtol=1e-15)
    np.testing.assert_allclose(cif(x, 2.0, 1e-320), 2 * x, rtol=1e-15)
    slope = jacobian(lambda p: cif(np.array([1.0, 5.0]), *p))
    np.testing.assert_allclose(
        slope(np.array([1e-292, 1e-32])), [[1, 0], [5, 0]], atol=1e-12
    )
    # and one that bends is the formula, whatever stands beside it
    np.testing.assert_array_equal(
        cif(x, 2.0, 0.05), np.log1p(2.0 * 0.05 * x) / 0.05
    )

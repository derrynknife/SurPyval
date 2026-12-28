"""Whether a GeneralizedGamma has a maximum, and whether a fit is it, on rows
of every kind (``_generalized_gamma_censored``): against a likelihood written
here, searched from many starts, and against the proof for failures alone.
Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import gammainc, gammaincc, gammaln, ndtr

import surpyval as sp
from surpyval.univariate.parametric import _generalized_gamma_censored as C
from surpyval.univariate.parametric import _shape_profile as P
from surpyval.univariate.parametric._generalized_gamma_maximum import decide
from surpyval.univariate.parametric._maximum_exists import (
    chance_rises,
    failure_ranges,
    meeting_time,
)
from surpyval.univariate.parametric._maximum_on_request import shown
from surpyval.univariate.parametric.distributions._cut_off_laws import (
    best_cut_off_law,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

GG = sp.GeneralizedGamma
KINDS = ["failed", "running", "intervals", "mixed"]


def sample(kind, size, seed):
    """Lives from a Weibull, LogNormal or Gamma, seen as ``kind`` says."""
    rng = np.random.default_rng([20261226, KINDS.index(kind), size, seed])
    x = (
        rng.weibull(1.5, size) * 10,
        np.exp(rng.normal(2, 0.8, size)),
        rng.gamma(3, 2, size),
    )[seed % 3]
    if kind == "failed":
        return sp.SurpyvalData(x)
    if kind == "running":
        end = rng.uniform(2, 25, size)
        return sp.SurpyvalData(np.minimum(x, end), c=(x > end).astype(int))
    if kind == "intervals":
        low = np.maximum(np.floor(x / 2) * 2, 0.01)
        return sp.SurpyvalData(xl=low, xr=np.floor(x / 2) * 2 + 2)
    seen = rng.integers(0, 4, size)
    end = rng.uniform(2, 20, size)
    low = np.select([seen == 0, seen == 3], [x, 0.8 * x], end)
    high = np.where(seen == 3, 1.2 * x, low)
    c = np.select([seen == 0, seen == 3], [0, 2], np.where(x > end, 1, -1))
    return sp.SurpyvalData(np.stack([low, high], 1), c=c)


def log_likelihood(data, mu, sigma, Q):
    """From the definition, with scipy's incomplete gamma functions."""
    rows = failure_ranges(GG, data)
    with np.errstate(all="ignore"):
        a, b = (
            (np.log(v) - mu) / sigma for v in (rows.start.clip(0), rows.end)
        )
        if abs(Q) < 1e-6:
            below, above = ndtr, lambda w: ndtr(-w)
            density = -0.5 * np.log(2 * np.pi) - 0.5 * a**2
        else:
            k = 1 / Q**2
            tails = (gammainc, gammaincc)[:: 1 if Q > 0 else -1]
            below, above = (
                lambda w, tail=tail: tail(k, k * np.exp(Q * w))
                for tail in tails
            )
            density = np.log(abs(Q)) + k * np.log(k) - gammaln(k)
            density = density + k * (Q * a - np.exp(Q * a))
        chance = np.where(
            above(a) < below(b), above(a) - above(b), below(b) - below(a)
        )
        exact = rows.start == rows.end
        terms = np.where(
            exact, density - np.log(sigma * rows.start), np.log(chance)
        )
    return float(np.sum(rows.weight * terms))


def searched(data, seed, starts=8):
    """The best that a direct search finds, ``|Q|`` up to 8."""
    rng = np.random.default_rng([20261227, seed])
    ages = np.log(np.asarray(data.x, dtype=float).ravel())
    ages = ages[np.isfinite(ages)]
    best = -np.inf

    def neg(v):
        if abs(v[2]) > 8:
            return 1e10
        value = log_likelihood(data, v[0], np.exp(v[1]), v[2])
        return -value if np.isfinite(value) else 1e10

    for _ in range(starts):
        start = [
            rng.choice(ages),
            np.log(ages.std()) + rng.normal(),
            2 * rng.normal(),
        ]
        found = minimize(
            neg,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-10, "maxfev": 900},
        )
        best = max(best, -found.fun)
    return best


def fitted(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GG._fit_from_surpyval_data(data, how="MLE")


@pytest.mark.parametrize("kind", ["running", "intervals", "mixed"])
@pytest.mark.parametrize("size", [25, 80])
def test_a_fit_is_proven_with_any_censoring(kind, size):
    """Where there is a maximum, the fit is within ``PROVEN_WITHIN`` of it by
    the ceiling over every parameter value, and nothing a direct search
    finds is above the fit by more than that."""
    proven = 0
    for seed in range(3):
        data = sample(kind, size, seed)
        try:
            model = fitted(data)
        except NoFiniteMaximumError:
            continue
        seen = C.of_data(GG, data)
        shown = C.gap(seen, model.params, PROVEN_WITHIN)
        if not C.exists(seen).exists:
            assert shown is None
            continue
        assert shown is not None and 0 <= shown <= PROVEN_WITHIN
        proven += 1
        fit = log_likelihood(data, *model.params)
        assert fit == pytest.approx(model.log_likelihood, abs=1e-8)
        assert searched(data, seed) <= fit + shown + 1e-8
    assert proven


@pytest.mark.parametrize("Q", [0.0, 0.02, -0.05])
def test_a_fit_next_to_the_normal_is_proven(Q):
    """Where ``k = 1 / Q^2`` has no use as a coordinate."""
    rng = np.random.default_rng([20261228, int(abs(Q) * 100)])
    x = GG.qf(rng.uniform(size=400), 1.0, 0.5, Q)
    end = rng.uniform(1, 8, 400)
    data = sp.SurpyvalData(np.minimum(x, end), c=(x > end).astype(int))
    model = fitted(data)
    assert abs(model.params[2]) < 0.35
    shown = C.gap(C.of_data(GG, data), model.params, PROVEN_WITHIN)
    assert shown is not None and shown <= PROVEN_WITHIN


def test_a_member_off_the_top_is_not_proven():
    data = sample("running", 80, 1)
    model = fitted(data)
    seen = C.of_data(GG, data)
    mu, sigma, Q = model.params
    for off in [(mu + 0.02, sigma, Q), (mu, sigma, Q + 0.05)]:
        assert C.gap(seen, off, PROVEN_WITHIN) is None


@pytest.mark.parametrize("kind", KINDS)
def test_whether_there_is_a_maximum(kind):
    """On small samples: ``True`` comes with a member above both limit laws,
    and under ``False`` a direct search finds nothing above them."""
    counts = {True: 0, False: 0, None: 0}
    for seed in range(14):
        data = sample(kind, 6 + seed, seed)
        rows = failure_ranges(GG, data)
        if meeting_time(rows) is not None:
            continue
        if rows.one_sided and not chance_rises("log", rows):
            continue
        said = C.exists(P.scaled(*rows[:3]))
        counts[said.exists] += 1
        limit = best_cut_off_law(data, logs=True).log_likelihood
        if said.exists:
            assert log_likelihood(data, *said.member) > limit
        elif said.exists is False:
            assert searched(data, seed, 4) <= limit + 1e-8
    assert counts[True] >= 4
    # (a power law cut off between two ages, or at an interval's end, is
    # where it can't tell: most intervals without a maximum)
    assert counts[False] >= (0 if kind == "intervals" else 2)
    assert counts[None] <= {"intervals": 7, "mixed": 3}.get(kind, 1)


def test_failures_alone_agree_with_their_own_proof():
    """``decide`` has the same answer from another argument, in ``beta``."""
    seen = set()
    for seed in range(40):
        data = sample("failed", 5 + seed % 20, seed)
        other = decide(data.x, data.n)
        said = C.exists(C.of_data(GG, data))
        assert None in (other.exists, said.exists) or (
            other.exists == said.exists
        )
        seen.add((other.exists, said.exists))
    assert {(True, True), (False, False)} <= seen


def test_censored_data_without_a_maximum_are_refused():
    """Eight failures and four running units: the likelihood rises to the
    Pareto law from the first failure, checked here by hand."""
    x = [2.2, 2.4, 2.5, 3.0, 3.1, 4.5, 7.0, 16.0, 2.1, 5.0, 9.0, 12.0]
    c = [0] * 8 + [1] * 4
    with pytest.raises(NoFiniteMaximumError) as refused:
        GG.fit(x, c=c)
    said = str(refused.value)
    assert "a Pareto law that starts at the first failure" in said
    assert "with 12 units three parameters" in said
    data = sp.SurpyvalData(x, c=c)
    x, c = np.array(x), np.array(c)
    lived = np.sum(np.maximum(np.log(x / 2.2), 0))
    pareto = 8 * np.log(8 / lived) - 8 - np.sum(np.log(x[c == 0]))
    assert best_cut_off_law(data, True).log_likelihood == pytest.approx(pareto)
    assert searched(data, 0) < pareto


def test_a_joint_concavity():
    """The log-likelihood of a row less ``k log k - k - log Gamma(k + 1)`` is
    concave in ``(k, rho, a)`` together: at the middle of a chord it is not
    below the mean of the ends, in 30 digits."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(20261229)

    def row(p, s, e):
        k, rho, a = (mp.mpf(float(v)) for v in p)

        def G(y):
            return k * mp.exp((rho * mp.mpf(float(y)) - a) / k)

        c = k * mp.log(k) - k - mp.loggamma(k + 1)
        if s == e:
            u = rho * mp.mpf(float(s)) - a
            return mp.log(rho) + u - k * (mp.exp(u / k) - 1)
        low = 0 if s == -np.inf else G(s)
        high = mp.inf if e == np.inf else G(e)
        return mp.log(mp.gammainc(k, low, high, regularized=True)) - c

    with mp.workdps(30):
        for i in range(120):
            s = rng.normal()
            s, e = [
                (s, s),
                (-np.inf, s),
                (s, np.inf),
                (s, s + rng.exponential()),
            ][i % 4]
            ends = [
                np.array([*rng.lognormal(0, [1.5, 1.0]), rng.normal()])
                for _ in range(2)
            ]
            middle = row(sum(ends) / 2, s, e)
            assert middle >= (row(ends[0], s, e) + row(ends[1], s, e)) / 2 - (
                1e-20
            )


@pytest.mark.parametrize("Q", [0.03, 0.12, 0.25])
def test_the_fourth_moments_next_to_the_normal(Q):
    """:func:`_fourths` against the mean itself, by quadrature, for ranges on
    either side of 0 and about it."""
    k = 1 / Q**2
    w = np.linspace(-9, 9, 360001)
    lam = -np.expm1(Q * w) / Q
    f = np.exp(k * (Q * w - np.expm1(Q * w)))
    grows = lam**4 * np.maximum(1, np.exp(-2 * Q * w))
    edges = [-9, -2.5, -1.2, -0.4, 0.3, 1.1, 2.4, 9]
    for i, a in enumerate(edges):
        for b in edges[i + 1 :]:
            on = (w >= a) & (w <= b)
            chance = np.trapezoid(f[on], w[on])
            mean = np.trapezoid((f * grows)[on], w[on]) / chance
            m_1 = -f[on][0] / chance
            m_2 = f[on][-1] / chance
            nothing = np.zeros((1, 0))
            held = [nothing] * 5
            if b == 9:
                held[1], which = np.array([[m_1]]), 1
            elif a == -9:
                held[2], which = np.array([[m_2]]), 2
            else:
                held[3], held[4] = np.array([[m_1]]), np.array([[m_2]])
                which = 3
            most = C._fourths(tuple(held), np.array([Q]))[which][0, 0]
            assert mean <= most * (1 + 1e-6)


def test_the_tails_keep_their_digits():
    """Where the gamma variable is a number next to the least held, scipy's
    incomplete gamma function has lost its digits: a chance of 0.0012 was
    read as 0 there, and a log-likelihood was 0.0018 too high."""
    mp = pytest.importorskip("mpmath")
    Q = 19.900176432884212
    for w in (-133.0, -37.14, -36.5, -20.0, 0.0):
        log_s, log_f = C._tails(np.array([w]), np.array([Q]))
        with mp.workdps(40):
            k = 1 / mp.mpf(Q) ** 2
            below = mp.gammainc(
                k, 0, k * mp.exp(mp.mpf(Q) * w), regularized=True
            )
            assert abs(float(log_f[0] / mp.log(below)) - 1) < 1e-12
            assert abs(float(log_s[0] / mp.log(1 - below)) - 1) < 1e-12


def test_weighted_failures_are_proven_at_the_fit():
    """With weights as with counts: the fit says "verified", and the gap is
    in the weights as given."""
    rng = np.random.default_rng(20261230)
    x = rng.weibull(1.5, 40) * 10
    w = rng.uniform(0.5, 3, 40)
    for by in (1.0, 100.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GG.fit(x, w=by * w)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN * by * w.mean()


@pytest.mark.parametrize("dist", [GG, sp.GeneralizedF, sp.ExpoWeibull])
def test_no_rise_is_refused(dist):
    """Units inspected once, those found failed at the lower ages: no law
    whose density is log-concave on the log age beats the same chance of
    failure at every age."""
    x = [1, 2, 3, 4, 5, 6]
    with pytest.raises(NoFiniteMaximumError, match="mean log age"):
        dist.fit(x, c=[-1, -1, 1, -1, 1, 1])


def test_a_fit_ends_at_the_higher_of_two_peaks():
    """It ended at the one near ``Q = -0.54``, 0.9 lower."""
    x = [1.251, 0.178, 0.196, 0.118, 6.853, 0.885, 2.369, 0.492, 1.956]
    x += [1.627, 0.28]
    n = [5, 8, 7, 1, 1, 8, 6, 4, 3, 2, 4]
    model = GG.fit(x, n=n)
    assert model.params[2] == pytest.approx(-2.743, abs=1e-3)
    assert model.maximum == "verified"
    data = sp.SurpyvalData(x, n=n)
    lower = minimize(
        lambda v: -log_likelihood(data, v[0], np.exp(v[1]), -0.54),
        [np.mean(np.log(x)), 0.0],
        method="Nelder-Mead",
    )
    assert model.log_likelihood + lower.fun == pytest.approx(0.9, abs=0.1)


@pytest.mark.parametrize("dist", [GG, sp.GeneralizedF, sp.ExpoWeibull])
def test_one_age_has_a_level_best(dist):
    """Units only seen to have failed by an age, or to have lasted past it:
    a whole curve of laws has the best chance of failure by then."""
    data = sp.SurpyvalData([5, 5, 5], c=[-1, 1, -1])
    said = shown(dist, data, [1, 1, 1, 1])
    assert said.exists is True and "no one answer" in said.reason
    data = sp.SurpyvalData([5, 5, 5], c=[1, 1, 1])
    assert shown(dist, data, [1, 1, 1, 1]).exists is False


def test_the_gamma_is_a_slice_of_the_lemma():
    """A Gamma of shape ``k`` and rate ``L`` is ``rho = k``, ``a = -k log(L /
    k)``, term by term; and with as many failures as other rows the known part
    is concave."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(20261239)
    with mp.workdps(40):
        for _ in range(50):
            k, L = (mp.mpf(float(v)) for v in rng.lognormal(0, 1.5, 2))
            x = mp.mpf(float(rng.lognormal()))
            u = k * mp.log(x) + k * mp.log(L / k)
            assert abs(k * mp.exp(u / k) / (L * x) - 1) < 1e-30
            c = k * mp.log(k) - k - mp.loggamma(k + 1)
            gamma = k * mp.log(L) + k * mp.log(x) - L * x - mp.loggamma(k)
            assert abs(
                mp.log(k) + c + u - k * (mp.exp(u / k) - 1) - gamma
            ) < 1e-30 * (1 + abs(gamma))
            curve = 2 / k - mp.psi(1, k) - mp.psi(1, k + 1)
            assert curve < 0

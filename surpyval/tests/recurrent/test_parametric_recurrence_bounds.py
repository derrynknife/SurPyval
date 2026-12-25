"""The likelihood-ratio and bootstrap bounds of a parametric recurrence
model (#1634, part 2).

- The likelihood ratio against closed forms: an HPP's rate (``n log r -
  r T``), a CrowAMSAA's shape (its scale profiled out in closed form, one
  system to a fixed time), and, for a function (the intensity, the faults
  left), the profile likelihood of the function itself, maximised over
  the one other parameter by a search of the test's own.
- The bootstrap against the closed-form CrowAMSAA refits of the same
  resamples of the systems, drawn here as the engine draws them; one
  system refuses it (D2).
"""

import pickle

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

from surpyval.recurrent import HPP, CrowAMSAA, GoelOkumoto

CRIT = chi2.ppf(0.95, 1)

#: One system to 2000 hours (CrowAMSAA's docstring data).
GROWTH = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
GROWTH_C = [0] * 10 + [1]

#: Three systems to 60, each ending with a censoring row.
FLEET_X = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 5, 18, 30, 50, 60.0]
FLEET_I = [1] * 6 + [2] * 5 + [3] * 5
FLEET_C = [0] * 5 + [1] + [0] * 4 + [1] + [0] * 4 + [1]


def _roots(deviance, estimate, low, high):
    """Where ``deviance`` crosses the 95% quantile below and above the
    ``estimate``."""
    return (
        brentq(lambda v: deviance(v) - CRIT, low, estimate, xtol=1e-14),
        brentq(lambda v: deviance(v) - CRIT, estimate, high, xtol=1e-14),
    )


def test_hpp_rate_is_the_closed_form():
    # n events in exposure T: l(r) = n log r - r T, so the rate's bounds
    # are the roots of 2[n log(r_hat / r) - (r_hat - r) T] = crit; the
    # cumulative intensity at x is x r, its bounds x times the rate's.
    model = HPP.fit(FLEET_X, FLEET_I, FLEET_C)
    n, T = 13, 180.0
    r_hat = n / T

    def deviance(r):
        return 2 * (n * np.log(r_hat / r) - (r_hat - r) * T)

    want = _roots(deviance, r_hat, 1e-6, 1.0)
    got = model.param_cb("lambda", method="lr")
    np.testing.assert_allclose(got, want, rtol=1e-8)
    np.testing.assert_allclose(
        model.cif_cb([10.0, 60.0], method="lr"),
        np.outer([10.0, 60.0], want),
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        model.iif_cb([10.0, 60.0], method="lr"), [want, want], rtol=1e-8
    )


def _crow_profile(beta):
    """A CrowAMSAA's log-likelihood on one system to T = 2000 with its
    scale at its maximum given ``beta``: the expected count to T is the
    count seen, ``(T / alpha) ** beta = n``."""
    t = np.array(GROWTH[:-1], dtype=float)
    n, T = t.size, 2000.0
    alpha = T * n ** (-1 / beta)
    return (
        n * np.log(beta / alpha)
        + (beta - 1) * (np.log(t).sum() - n * np.log(alpha))
        - n
    )


def test_crow_shape_is_the_closed_form_profile():
    model = CrowAMSAA.fit(GROWTH, c=GROWTH_C)
    beta = model.params[1]
    best = _crow_profile(beta)
    assert -model._neg_ll(model._mle) == pytest.approx(best, rel=1e-12)
    want = _roots(lambda b: 2 * (best - _crow_profile(b)), beta, 0.05, 10)
    np.testing.assert_allclose(
        model.param_cb("beta", method="lr"), want, rtol=1e-7
    )
    # One side at alpha is the end of the two-sided bound at 2 alpha;
    # above one half, the other side's at 1 - alpha.
    two = model.param_cb("beta", 0.1, method="lr")
    np.testing.assert_allclose(
        model.param_cb("beta", 0.05, "lower", "lr"), two[:1], rtol=1e-9
    )
    np.testing.assert_allclose(
        model.param_cb("beta", 0.95, "upper", "lr"), two[:1], rtol=1e-9
    )


def _held(neg_ll, value_of, psi, start, bounds):
    """The greatest log-likelihood with ``psi`` held: over the other
    parameter ``b`` in ``bounds``, the full vector ``value_of(psi, b)``,
    a bounded scalar search of the test's own from several brackets."""
    best = np.inf
    lo, hi = bounds
    for a, z in ((lo, start), (start, hi), (lo, hi)):
        res = minimize_scalar(
            lambda b: (lambda v: v if np.isfinite(v) else 1e300)(
                float(neg_ll(value_of(psi, b)))
            ),
            bounds=(a, z),
            method="bounded",
            options={"xatol": 1e-12},
        )
        best = min(best, res.fun)
    return -best


def test_crow_intensity_is_the_profile_of_the_intensity():
    # The bound on a function is its own profile-likelihood interval:
    # with log iif(T) = psi held, alpha follows from beta, and the
    # likelihood is maximised over beta.
    model = CrowAMSAA.fit(GROWTH, c=GROWTH_C)
    T = 2000.0

    def theta(psi, beta):
        # iif(T) = (beta / alpha) (T / alpha) ** (beta - 1) = e^psi
        alpha = (beta * T ** (beta - 1) / np.exp(psi)) ** (1 / beta)
        return np.array([alpha, beta])

    best = -model._neg_ll(model._mle)
    psi_hat = float(np.log(model.iif(T)))

    def deviance(psi):
        return 2 * (
            best - _held(model._neg_ll, theta, psi, model.params[1], (0.05, 5))
        )

    want = np.exp(_roots(deviance, psi_hat, psi_hat - 3, psi_hat + 3))
    got = model.iif_cb(T, method="lr")
    np.testing.assert_allclose(got, want, rtol=1e-6)
    # The MTBF's are their reciprocals.
    np.testing.assert_allclose(
        model.mtbf_cb(T, method="lr"), 1 / want[::-1], rtol=1e-6
    )


def test_faults_left_is_the_profile_of_the_faults_left():
    # GoelOkumoto: cif = a (1 - e^{-b x}), faults left at x a e^{-b x}.
    # With log(a e^{-b x}) = psi held, a follows from b.
    weeks = np.arange(8.0)
    x = np.column_stack([weeks, weeks + 1])
    counts = [12, 9, 8, 5, 4, 4, 2, 1]
    model = GoelOkumoto.fit(x, c=[2] * 8, n=counts)
    at = 8.0

    def theta(psi, b):
        return np.array([np.exp(psi + b * at), b])

    best = -model._neg_ll(model._mle)
    psi_hat = float(np.log(model.remaining_faults(at)))

    def deviance(psi):
        return 2 * (
            best - _held(model._neg_ll, theta, psi, model.params[1], (1e-4, 2))
        )

    want = np.exp(_roots(deviance, psi_hat, psi_hat - 4, psi_hat + 6))
    got = model.remaining_faults_cb(at, method="lr")
    np.testing.assert_allclose(got, want, rtol=1e-6)
    # The Wald upper bound (18.74) is below the likelihood ratio's: the
    # likelihood falls slowly as the faults left grow.
    assert got[1] > model.remaining_faults_cb(at)[1]


def _crow_fleet_refit(x, i, c):
    """The closed-form CrowAMSAA estimate of systems each observed from 0
    to 60: beta = N / sum(log(60 / t)), and (60 / alpha) ** beta = N / k
    for k systems."""
    x, i, c = map(np.asarray, (x, i, c))
    t = x[c == 0]
    k = np.unique(i).size
    beta = t.size / np.sum(np.log(60.0 / t))
    alpha = 60.0 * (t.size / k) ** (-1 / beta)
    return np.array([alpha, beta])


def test_bootstrap_refits_are_the_resampled_systems():
    # The engine's refits are the closed-form estimates of the systems
    # drawn with replacement (each copy a system of its own), drawn here
    # as the engine draws them; the interval is their percentile interval.
    from surpyval._bootstrap import percentile_interval
    from surpyval.utils.rng import as_generator

    model = CrowAMSAA.fit(FLEET_X, FLEET_I, FLEET_C)
    np.testing.assert_allclose(
        model.params, _crow_fleet_refit(FLEET_X, FLEET_I, FLEET_C), rtol=1e-6
    )
    x, i, c = map(np.asarray, (FLEET_X, FLEET_I, FLEET_C))
    rng = as_generator(7)
    refits = []
    for _ in range(40):
        drawn = rng.integers(0, 3, size=3)
        rows = [np.flatnonzero(i == k + 1) for k in drawn]
        refits.append(
            _crow_fleet_refit(
                np.concatenate([x[r] for r in rows]),
                np.concatenate(
                    [np.full(r.size, j) for j, r in enumerate(rows)]
                ),
                np.concatenate([c[r] for r in rows]),
            )
        )
    refits = np.array(refits)
    for k, name in enumerate(model.parameter_names):
        got = model.param_cb(
            name, method="bootstrap", n_boot=40, random_state=7
        )
        want = percentile_interval(refits[:, k], 0.05)
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_bca_uses_the_jackknife_over_the_systems():
    from surpyval._bootstrap import bca_interval, jackknife_acceleration
    from surpyval.utils.rng import as_generator

    model = CrowAMSAA.fit(FLEET_X, FLEET_I, FLEET_C)
    x, i, c = map(np.asarray, (FLEET_X, FLEET_I, FLEET_C))
    leave = []
    for k in (1, 2, 3):
        keep = i != k
        leave.append(_crow_fleet_refit(x[keep], i[keep], c[keep])[1])
    a = jackknife_acceleration(np.array(leave)[:, None], np.ones(3))
    rng = as_generator(3)
    draws = []
    for _ in range(30):
        drawn = rng.integers(0, 3, size=3)
        rows = [np.flatnonzero(i == k + 1) for k in drawn]
        draws.append(
            _crow_fleet_refit(
                np.concatenate([x[r] for r in rows]),
                np.concatenate(
                    [np.full(r.size, j) for j, r in enumerate(rows)]
                ),
                np.concatenate([c[r] for r in rows]),
            )[1]
        )
    want = bca_interval(np.array(draws)[:, None], [model.params[1]], a, 0.05)
    got = model.param_cb("beta", method="bca", n_boot=30, random_state=3)
    np.testing.assert_allclose(got, want[0], rtol=1e-6)


@pytest.mark.parametrize("how", ["bootstrap", "bca"])
def test_one_system_refuses_the_bootstrap(how):
    # D2: one system is one series of failures, with no independent units
    # to resample.
    model = CrowAMSAA.fit(GROWTH, c=GROWTH_C)
    for call in (
        lambda: model.param_cb("beta", method=how),
        lambda: model.cif_cb(1000.0, method=how),
        lambda: model.iif_cb(1000.0, method=how),
        lambda: model.mtbf_cb(1000.0, method=how),
    ):
        with pytest.raises(ValueError, match="one system") as e:
            call()
        assert "method='lr'" in str(e.value)
    go = GoelOkumoto.fit(np.arange(1.0, 13.0) ** 1.3)
    with pytest.raises(ValueError, match="one system"):
        go.remaining_faults_cb(30.0, method=how)


def test_bootstrap_bounds_of_functions_and_their_shapes():
    model = CrowAMSAA.fit(FLEET_X, FLEET_I, FLEET_C)
    kw = {"n_boot": 30, "random_state": 2}
    two = model.cif_cb([10.0, 60.0], method="bootstrap", **kw)
    assert two.shape == (2, 2)
    assert np.all(two[:, 0] <= model.cif([10.0, 60.0]))
    assert np.all(model.cif([10.0, 60.0]) <= two[:, 1])
    # (the same seed draws the same refits: one side at 0.025 is the
    # two-sided bound's end at 0.05)
    lower = model.cif_cb([10.0, 60.0], 0.025, "lower", "bootstrap", **kw)
    assert lower.shape == (2,)
    np.testing.assert_allclose(lower, two[:, 0], rtol=1e-12)
    iif = model.iif_cb(60.0, method="bootstrap", **kw)
    np.testing.assert_allclose(
        model.mtbf_cb(60.0, method="bootstrap", **kw), 1 / iif[::-1]
    )


def test_a_model_pickles_after_its_likelihood_ratio_bounds():
    model = CrowAMSAA.fit(FLEET_X, FLEET_I, FLEET_C)
    want = model.param_cb("beta", method="lr")
    back = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(back.param_cb("beta", method="lr"), want)


def test_hpp_bootstrap_against_its_exact_distribution():
    # Four HPP systems, each to T = 60, with 1, 3, 4 and 8 events. A
    # resample is four systems drawn with replacement, all 4**4 draws
    # equally likely, and its refit the closed-form rate N* / (4 T).
    # The exact bootstrap distribution is enumerated in fractions.
    # (1) Each of the engine's refits is the exact rate of its draw (the
    # draws replicated as the engine makes them). (2) Their empirical
    # distribution is within the 99% DKW bound of the exact one. (3) Each
    # percentile bound lies between the exact distribution's quantiles at
    # p - eps and p + eps.
    from collections import Counter
    from fractions import Fraction
    from itertools import product

    from surpyval._bootstrap import percentile_interval
    from surpyval.utils.rng import as_generator

    events, T, k, n_boot, seed = (1, 3, 4, 8), 60, 4, 2000, 11
    x, i, c = [], [], []
    for system, e in enumerate(events):
        x += [T * (j + 1) / (e + 1) for j in range(e)] + [T]
        i += [system] * (e + 1)
        c += [0] * e + [1]
    model = HPP.fit(x, i, c)
    assert model.params[0] == pytest.approx(16 / 240, rel=1e-12)

    exact = Counter(
        Fraction(sum(events[j] for j in d), k * T)
        for d in product(range(k), repeat=k)
    )
    support = sorted(exact)
    cdf = np.cumsum([Fraction(exact[v], k**k) for v in support])

    def quantile(p):
        return float(support[int(np.searchsorted(cdf, Fraction(p)))])

    rng = as_generator(seed)
    draws = [
        Fraction(sum(events[j] for j in rng.integers(0, k, size=k)), k * T)
        for _ in range(n_boot)
    ]
    floats = np.array([float(d) for d in draws])
    for alpha in (0.05, 0.2):
        got = model.param_cb(
            "lambda",
            alpha,
            method="bootstrap",
            n_boot=n_boot,
            random_state=seed,
        )
        np.testing.assert_allclose(
            got, percentile_interval(floats, alpha), rtol=1e-12
        )
        eps = np.sqrt(np.log(2 / 0.01) / (2 * n_boot))
        for p, end in zip((alpha / 2, 1 - alpha / 2), got):
            # (to a rounding: the fit's rate is a float)
            low, high = quantile(max(p - eps, 0)), quantile(min(p + eps, 1))
            assert low * (1 - 1e-12) <= end <= high * (1 + 1e-12)
    counts = Counter(draws)
    empirical = np.cumsum([Fraction(counts[v], n_boot) for v in support])
    eps = np.sqrt(np.log(2 / 0.01) / (2 * n_boot))
    assert max(abs(float(e - f)) for e, f in zip(empirical, cdf)) < eps


def test_change_point_bounds_hold_an_estimated_tau():
    # With tau estimated (from one system), every bound holds it at its
    # estimate: the likelihood-ratio bounds equal those of the same data
    # fitted with tau given at that value. One system has no bootstrap.
    from surpyval.recurrent import ChangePoint

    truth = ChangePoint(GoelOkumoto, tau=30.0).from_params([80, 0.01, 4.0])
    d = truth.time_terminated_simulation_data(100.0, random_state=1)
    estimated = ChangePoint(GoelOkumoto).fit(d.x, c=d.c)
    tau = estimated.change_point["tau"]
    given = ChangePoint(GoelOkumoto, tau=tau).fit(d.x, c=d.c)
    # (Two searches: the estimate's ends within 1e-6 of the maximum, here a
    # simplex search's taken as far as the likelihood has digits; the given
    # one's stops a little short of it.)
    peak = minimize(
        lambda z: float(given._neg_ll(np.exp(z))),
        np.log(given.params),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 5000},
    )
    np.testing.assert_allclose(estimated.params, np.exp(peak.x), rtol=1e-6)
    fitted = estimated._neg_ll(estimated.params)
    assert fitted <= given._neg_ll(given.params) < fitted + 1e-8
    for name in estimated.parameter_names:
        np.testing.assert_allclose(
            estimated.param_cb(name, method="lr"),
            given.param_cb(name, method="lr"),
            rtol=1e-5,
        )
    np.testing.assert_allclose(
        estimated.cif_cb([30.0, 60.0], method="lr"),
        given.cif_cb([30.0, 60.0], method="lr"),
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="one system"):
        estimated.param_cb("ratio", method="bootstrap")


#: Three systems observed in windows (gaps between): 1 and 3 twice.
GAPPED_X = [3, 9, 20, 35, 56.0, 4, 11, 25, 44, 5, 18, 30, 50]
GAPPED_I = [1] * 5 + [2] * 4 + [3] * 4
GAPPED_W = {1: [(0, 25), (30, 60)], 2: [(0, 60)], 3: [(0, 20), (25, 60)]}


def test_bootstrap_resamples_systems_not_windows():
    # A system seen in several windows is one unit: drawn with all its
    # windows. The refits equal the fits of the drawn systems (each copy
    # a system of its own, with its windows), drawn as the engine draws.
    from surpyval._bootstrap import percentile_interval
    from surpyval.utils.rng import as_generator

    model = CrowAMSAA.fit(GAPPED_X, i=GAPPED_I, windows=GAPPED_W)
    x, i = np.asarray(GAPPED_X), np.asarray(GAPPED_I)
    rng = as_generator(6)
    betas = []
    for _ in range(15):
        drawn = rng.integers(0, 3, size=3) + 1
        xs, ids, windows = [], [], {}
        for j, k in enumerate(drawn):
            xs += list(x[i == k])
            ids += [j + 1] * int(np.sum(i == k))
            windows[j + 1] = GAPPED_W[int(k)]
        betas.append(CrowAMSAA.fit(xs, i=ids, windows=windows).params[1])
    got = model.param_cb("beta", method="bootstrap", n_boot=15, random_state=6)
    np.testing.assert_allclose(
        got, percentile_interval(betas, 0.05), rtol=1e-6
    )
    # One system in two windows is one system: refused (D2).
    one = CrowAMSAA.fit([3, 9, 20, 35, 56.0], windows={1: [(0, 25), (30, 60)]})
    with pytest.raises(ValueError, match="one system"):
        one.param_cb("beta", method="bootstrap")


def test_a_restored_model_says_to_refit():
    # A model restored from a dict keeps its covariance (Wald) but not its
    # likelihood or data: the likelihood ratio and the bootstrap say so.
    model = CrowAMSAA.fit(FLEET_X, FLEET_I, FLEET_C)
    restored = type(model).from_dict(model.to_dict())
    np.testing.assert_allclose(
        restored.param_cb("beta"), model.param_cb("beta")
    )
    for how in ("lr", "bootstrap", "bca"):
        for call in (
            lambda: restored.param_cb("beta", method=how),
            lambda: restored.cif_cb(10.0, method=how),
        ):
            with pytest.raises(ValueError, match="from_dict"):
                call()


def test_functions_at_zero():
    # The cumulative intensity is 0 at 0 for every parameter: its bound is
    # 0. A power law's intensity at 0 is 0 or infinite by its shape, and
    # its log has no value at the estimate: nan with a warning, as Wald.
    model = CrowAMSAA.fit(FLEET_X, FLEET_I, FLEET_C)
    np.testing.assert_array_equal(
        model.cif_cb([0.0], method="lr"), [[0.0, 0.0]]
    )
    with pytest.warns(RuntimeWarning, match="1 of the 2 times"):
        out = model.iif_cb([0.0, 10.0], method="lr")
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()

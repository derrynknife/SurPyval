"""The maturity projection models: AMPM, AMPM-Stein and the discrete
AMPM-Stein, each in its many-modes form.

Checked against the maximum of each model's own likelihood found by a
general optimiser (or, for the discrete model, the exact finite-modes
beta-binomial likelihood with very many modes), and against simulations of
the models' assumptions (many modes with gamma rates or beta chances).
"""

import functools

import numpy as np
import pytest
from scipy import optimize, special

from surpyval.recurrent import (
    AMPMProjection,
    DiscreteSteinProjection,
    SteinProjection,
    adpm_stein_projection,
    ampm_projection,
    ampm_stein_projection,
)

X = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
MODES: list = ["b1", "a1", "b2", "b1", "b3", "a2", "b2", "b4", "b1", "a1"]
MODES = MODES + ["b5", None]
C = [0] * 11 + [1]
FEF = {"b1": 0.8, "b2": 0.7, "b3": 0.75, "b4": 0.6, "b5": 0.7}
T = 400.0


# -- AMPM ---------------------------------------------------------------------


def test_ampm_is_the_maximum_of_the_first_occurrence_likelihood():
    result = ampm_projection(X, MODES, FEF, c=C)
    assert isinstance(result, AMPMProjection)
    first = np.array([15, 60, 130, 260, 390.0])
    m = first.size

    def nll(v):
        lam, b = np.exp(v)
        return -(
            m * np.log(lam)
            - np.sum(np.log1p(b * first))
            - lam / b * np.log1p(b * T)
        )

    res = optimize.minimize(
        nll,
        [np.log(0.02), np.log(0.01)],
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
    )
    lam_b, beta = np.exp(res.x)
    assert result.lambda_B == pytest.approx(lam_b, rel=1e-6)
    assert result.beta == pytest.approx(beta, rel=1e-6)
    assert result.lambda_A == pytest.approx(3 / T)
    assert result.mean_fef == pytest.approx(0.71)
    assert result.failures == {"A": 3, "B": 8}
    # The expected modes at T equal the modes seen (the likelihood's
    # first equation).
    assert result.expected_modes(T) == pytest.approx(5, rel=1e-10)
    rho = 3 / T + 0.29 * lam_b + 0.71 * lam_b / (1 + beta * T)
    assert result.projected_intensity == pytest.approx(rho, rel=1e-6)
    assert result.projected_mtbf == pytest.approx(50.12, abs=0.005)
    assert result.growth_potential_mtbf == pytest.approx(66.58, abs=0.005)
    assert result.maturity(T) == pytest.approx(
        beta * T / (1 + beta * T), rel=1e-6
    )
    assert result.mtbf(T) == pytest.approx(result.projected_mtbf)
    assert "AMPM" in repr(result)
    np.testing.assert_array_equal(result.modes.index, list(FEF))


def test_ampm_refusals():
    with pytest.raises(ValueError, match="do not thin out"):
        ampm_projection(
            [10, 300, 350, 390, 400],
            ["b1", "b2", "b3", "b4", None],
            {"b1": 0.7, "b2": 0.7, "b3": 0.7, "b4": 0.7},
            c=[0, 0, 0, 0, 1],
        )
    with pytest.raises(ValueError, match="two B modes"):
        ampm_projection(X, MODES, {"b1": 0.8}, c=C)
    with pytest.raises(ValueError, match="one test clock"):
        ampm_projection(
            [10, 20, 50, 15, 50],
            ["b1", "b2", None, "b1", None],
            {"b1": 0.7, "b2": 0.7},
            c=[0, 0, 1, 0, 1],
            i=[1, 1, 1, 2, 2],
        )
    with pytest.raises(ValueError, match="no failures in the data"):
        ampm_projection(X, MODES, {**FEF, "b9": 0.5}, c=C)
    with pytest.raises(ValueError, match="fraction in"):
        ampm_projection(X, MODES, {**FEF, "b1": 1.5}, c=C)
    with pytest.raises(ValueError, match="Give c"):
        ampm_projection(X, MODES, FEF)
    with pytest.raises(ValueError, match="mode label"):
        ampm_projection(X, [None] * 12, FEF, c=C)


# -- AMPM-Stein ---------------------------------------------------------------


def test_stein_theta_is_the_log_series_maximum():
    result = ampm_stein_projection(X, MODES, FEF, c=C)
    assert isinstance(result, SteinProjection)
    counts = {"b1": 3, "a1": 2, "b2": 2, "b3": 1, "a2": 1, "b4": 1, "b5": 1}

    # In the many-modes limit a seen mode's count is a logarithmic-series
    # variate with p = beta T / (1 + beta T) = theta.
    def nll(p):
        return -sum(
            n * np.log(p) - np.log(-np.log1p(-p)) for n in counts.values()
        )

    p = optimize.minimize_scalar(
        nll,
        bounds=(1e-6, 1 - 1e-9),
        method="bounded",
        options={"xatol": 1e-12},
    ).x
    assert result.theta == pytest.approx(p, rel=1e-7)
    theta = result.theta
    rho = (
        sum((1 - FEF.get(k, 0.0)) * theta * n / T for k, n in counts.items())
        + (1 - theta) * 11 / T
    )
    assert result.projected_intensity == pytest.approx(rho, rel=1e-12)
    assert result.unseen_intensity == pytest.approx((1 - theta) * 11 / T)
    assert result.initial_mtbf == pytest.approx(T / 11)
    assert result.beta * T == pytest.approx(theta / (1 - theta))
    assert round(result.theta, 4) == 0.5704
    assert round(result.projected_mtbf, 2) == 52.2
    assert "AMPM-Stein" in repr(result)


def test_stein_with_a_modes_shrinks_the_b_modes_only():
    result = ampm_stein_projection(X, MODES, FEF, c=C, a_modes=["a1", "a2"])
    # B modes: counts 3, 2, 1, 1, 1 (8 failures, 5 modes).
    y = optimize.brentq(lambda y: 8 * np.log1p(y) - 5 * y, 1e-9, 100)
    theta = y / (1 + y)
    assert result.theta == pytest.approx(theta, rel=1e-12)
    b = {"b1": 3, "b2": 2, "b3": 1, "b4": 1, "b5": 1}
    rho = (
        3 / T
        + sum((1 - FEF[k]) * theta * n / T for k, n in b.items())
        + (1 - theta) * 8 / T
    )
    assert result.projected_intensity == pytest.approx(rho, rel=1e-12)
    assert result.lambda_A == pytest.approx(3 / T)
    assert list(result.modes["kind"]) == ["B", "A", "B", "B", "A", "B", "B"]


def test_stein_pools_systems():
    # Two systems to 200 each: the same counts over 400 of test.
    x = [15, 42, 60, 98, 130, 171, 200, 5, 10, 105, 190, 200]
    m = ["b1", "a1", "b2", "b1", "b3", "a2", None, "b2", "b4", "b1", "a1"]
    m = m + [None]
    c = [0] * 6 + [1] + [0] * 4 + [1]
    i = [1] * 7 + [2] * 5
    fef = {k: v for k, v in FEF.items() if k != "b5"}
    pooled = ampm_stein_projection(x, m, fef, c=c, i=i)
    assert pooled.T == 400 and pooled.systems == 2
    single = ampm_stein_projection(
        X[:-2] + [400], MODES[:-2] + [None], fef, c=[0] * 10 + [1]
    )
    assert pooled.theta == pytest.approx(single.theta, rel=1e-14)
    assert pooled.projected_intensity == pytest.approx(
        single.projected_intensity, rel=1e-14
    )


def test_stein_refusals():
    once = [10, 20, 30, 40]
    with pytest.raises(ValueError, match="more than once"):
        ampm_stein_projection(
            once, ["a", "b", "c", None], {"a": 0.5}, c=[0, 0, 0, 1]
        )
    with pytest.raises(ValueError, match="no fix-effectiveness"):
        ampm_stein_projection(X, MODES, FEF, c=C, a_modes=["b1"])
    with pytest.raises(ValueError, match="single string"):
        ampm_stein_projection(X, MODES, FEF, c=C, a_modes="a1")
    with pytest.raises(ValueError, match="same end"):
        ampm_stein_projection(
            [10, 20, 50, 15, 60],
            ["b1", "b1", None, "b1", None],
            {"b1": 0.7},
            c=[0, 0, 1, 0, 1],
            i=[1, 1, 1, 2, 2],
        )
    with pytest.raises(ValueError, match="one c=1 row"):
        ampm_stein_projection([10, 20], ["b1", "b1"], {}, c=[0, 0])


def test_ampm_and_stein_against_a_simulation_of_many_modes():
    # 20,000 modes with gamma rates (total 0.5, beta 0.01), tested to 300:
    # the expected intensity of the modes not seen is 0.5 / (1 + 3) = 0.125
    # and the share of the initial intensity seen 0.75. With every seen
    # mode fixed perfectly, the projection is that unseen intensity.
    rng = np.random.default_rng(1126)
    k, lam, beta, end = 20000, 0.5, 0.01, 300.0
    ampm, stein, truth, seen_share = [], [], [], []
    for _ in range(60):
        rates = rng.gamma(lam / (k * beta), beta, k)
        counts = rng.poisson(rates * end)
        seen = np.flatnonzero(counts)
        x, modes = [], []
        for j in seen:
            x += list(rng.uniform(0, end, counts[j]))
            modes += [j] * counts[j]
        x.append(end)
        modes.append(None)
        c = [0] * (len(x) - 1) + [1]
        fef = {j: 1.0 for j in seen}
        a = ampm_projection(x, modes, fef, c=c)
        ampm.append(a.projected_intensity)
        seen_share.append(float(a.maturity(end)))
        stein.append(
            ampm_stein_projection(x, modes, fef, c=c).projected_intensity
        )
        truth.append(rates[counts == 0].sum())
    assert np.mean(truth) == pytest.approx(0.125, rel=0.03)
    assert np.mean(ampm) == pytest.approx(np.mean(truth), rel=0.06)
    assert np.mean(stein) == pytest.approx(np.mean(truth), rel=0.06)
    assert np.mean(seen_share) == pytest.approx(0.75, rel=0.06)


# -- the discrete AMPM-Stein --------------------------------------------------


COUNTS = {"seal": 4, "igniter": 2, "fin": 1, "fuze": 1}
DFEF = {"seal": 0.8, "igniter": 0.7, "fin": 0.6}


def test_adpm_is_the_many_modes_beta_binomial_maximum():
    result = adpm_stein_projection(COUNTS, trials=40, fef=DFEF)
    assert isinstance(result, DiscreteSteinProjection)
    counts = np.array([4, 2, 1, 1.0])
    trials = 40

    # The exact likelihood of 200,000 modes with Beta(a, n - a) chances,
    # a = c / k, c at its maximum for each n: its maximum in n.
    def exact(n, k=200000):
        harmonic = np.sum(1 / (n + np.arange(trials)))
        a = 4 / harmonic / k

        def logp(j):
            return (
                special.betaln(j + a, trials - j + n - a)
                - special.betaln(a, n - a)
                - special.betaln(j + 1, trials - j + 1)
                - np.log(trials + 1)
            )

        return (k - 4) * logp(0) + sum(logp(j) for j in counts)

    n = optimize.minimize_scalar(
        lambda u: -exact(np.exp(u)),
        bounds=(np.log(5), np.log(50)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert result.pseudo_trials == pytest.approx(np.exp(n.x), rel=1e-3)
    theta = trials / (result.pseudo_trials + trials)
    assert result.theta == pytest.approx(theta)
    d = np.array([0.8, 0.7, 0.6, 0.0])
    expected = np.prod(1 - (1 - d) * theta * counts / trials) * np.exp(
        -(1 - theta) * 8 / trials
    )
    assert result.projected_reliability == pytest.approx(expected, rel=1e-12)
    assert round(result.theta, 3) == 0.721
    assert round(result.projected_reliability, 3) == 0.899
    assert round(result.initial_reliability, 3) == 0.820
    assert "discrete AMPM-Stein" in repr(result)


def test_adpm_against_a_simulation_of_many_modes():
    # 20,000 modes with Beta chances (pseudo trials 30, total chance 0.5),
    # 40 trials, every seen mode fixed perfectly: the projection is the
    # chance of no failure from the modes not seen.
    rng = np.random.default_rng(1126)
    k, n, total, trials = 20000, 30.0, 15.0, 40
    a = total / k
    est, truth = [], []
    for _ in range(100):
        p = rng.beta(a, n - a, k)
        failed = rng.binomial(trials, p)
        seen = np.flatnonzero(failed)
        try:
            result = adpm_stein_projection(
                {j: int(failed[j]) for j in seen},
                trials,
                fef={j: 1.0 for j in seen},
            )
        except ValueError:
            continue
        est.append(result.projected_reliability)
        truth.append(np.prod(1 - p[failed == 0]))
    assert len(est) >= 95
    assert np.mean(est) == pytest.approx(np.mean(truth), abs=0.01)


def test_adpm_refusals():
    with pytest.raises(ValueError, match="more than once"):
        adpm_stein_projection({"a": 1, "b": 1}, 10)
    with pytest.raises(ValueError, match="trials must be"):
        adpm_stein_projection(COUNTS, 0)
    with pytest.raises(ValueError, match="trials must be"):
        adpm_stein_projection(COUNTS, 40.5)
    with pytest.raises(ValueError, match="whole number"):
        adpm_stein_projection({"a": 2.5, "b": 1}, 10)
    with pytest.raises(ValueError, match="more trials"):
        adpm_stein_projection({"a": 12, "b": 1}, 10)
    with pytest.raises(ValueError, match="dict"):
        adpm_stein_projection([4, 2], 40)
    with pytest.raises(ValueError, match="no failures"):
        adpm_stein_projection(COUNTS, 40, fef={"wing": 0.5})


# -- the bootstrap bounds -----------------------------------------------------


def _fits():
    return (
        ampm_projection(X, MODES, FEF, c=C),
        ampm_stein_projection(X, MODES, FEF, c=C),
        adpm_stein_projection(COUNTS, trials=40, fef=DFEF),
    )


def _cb(fit, **kw):
    if isinstance(fit, DiscreteSteinProjection):
        return fit.projected_reliability_cb(**kw)
    return fit.projected_intensity_cb(**kw)


def _point(fit):
    if isinstance(fit, DiscreteSteinProjection):
        return fit.projected_reliability
    return fit.projected_intensity


@pytest.mark.parametrize("target", ["realised", "expected"])
@pytest.mark.parametrize("which", [0, 1, 2])
def test_bootstrap_bounds_are_seeded_and_consistent(which, target):
    fit = _fits()[which]
    kw = dict(target=target, n_boot=300, random_state=7)
    two = _cb(fit, alpha_ci=0.1, **kw)
    assert two.shape == (2,) and two[0] < _point(fit) < two[1]
    np.testing.assert_array_equal(two, _cb(fit, alpha_ci=0.1, **kw))
    # A one-sided bound at alpha is the two-sided one at 2 alpha.
    lower = _cb(fit, alpha_ci=0.05, bound="lower", **kw)
    upper = _cb(fit, alpha_ci=0.05, bound="upper", **kw)
    assert np.ndim(lower) == 0
    assert lower == pytest.approx(two[0], rel=1e-14)
    assert upper == pytest.approx(two[1], rel=1e-14)
    if not isinstance(fit, DiscreteSteinProjection):
        mtbf = fit.projected_mtbf_cb(alpha_ci=0.1, **kw)
        np.testing.assert_allclose(mtbf, 1 / two[::-1], rtol=1e-15)
        low = fit.projected_mtbf_cb(alpha_ci=0.05, bound="lower", **kw)
        assert low == pytest.approx(1 / two[1], rel=1e-14)


@pytest.mark.parametrize("k", [None, 20])
def test_stein_expected_target_is_the_fitted_models_mean(k):
    # The expected target's bounds are the bootstrap of the error against
    # the fitted model's expected projected intensity: the mean of the
    # replicate systems' realised intensities. 20,000 replicates (their
    # spread about 0.4 of the mean, so a standard error near 0.3%), checked
    # to 1.5%, fixed before the run.
    from surpyval.recurrent.maturity_projection import (
        _stein_draws,
        _stein_expected,
    )

    fit = ampm_stein_projection(X, MODES, FEF, c=C, k=k)
    _, real = _stein_draws(fit, 20000, np.random.default_rng(869), True)
    assert real.mean() == pytest.approx(_stein_expected(fit), rel=0.015)
    # and the bounds are its errors' percentiles on the log scale
    upper = fit.projected_intensity_cb(
        0.1, "upper", target="expected", n_boot=300, random_state=3
    )
    est, _ = _stein_draws(fit, 300, np.random.default_rng(3), False)
    with np.errstate(divide="ignore"):  # a replicate with no failure
        error = np.log(est[:, 0]) - np.log(_stein_expected(fit))
    assert upper == pytest.approx(
        fit.projected_intensity * np.exp(-np.quantile(error, 0.1)),
        rel=1e-12,
    )


def test_ampm_bounds_over_time():
    fit = _fits()[0]
    t = np.array([200.0, 400.0, 800.0, np.inf])
    for target in ("realised", "expected"):
        b = fit.intensity_cb(t, target=target, n_boot=300, random_state=3)
        assert b.shape == (4, 2)
        point = fit.intensity(t)
        assert np.all(b[:, 0] < point) and np.all(point < b[:, 1])
    assert fit.intensity(np.inf) == pytest.approx(
        fit.growth_potential_intensity
    )
    b = fit.intensity_cb(400.0, n_boot=300, random_state=3)
    np.testing.assert_array_equal(
        b, fit.projected_intensity_cb(n_boot=300, random_state=3)
    )
    one = fit.mtbf_cb(t, bound="lower", n_boot=300, random_state=3)
    assert one.shape == (4,)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_bootstrap_bounds_refusals(which):
    fit = _fits()[which]
    with pytest.raises(ValueError, match="only bootstrap bounds"):
        _cb(fit, method="wald")
    with pytest.raises(ValueError, match="'bound' must be"):
        _cb(fit, bound="both")
    with pytest.raises(ValueError, match="'target' must be"):
        _cb(fit, target="true")
    with pytest.raises(ValueError, match="n_boot must be"):
        _cb(fit, n_boot=1)
    with pytest.raises(ValueError, match="alpha_ci"):
        _cb(fit, alpha_ci=1.5)
    if which == 0:
        with pytest.raises(ValueError, match="times from 0"):
            fit.intensity_cb(-1.0)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_bootstrap_is_the_deprecated_name_of_the_parametric_bootstrap(which):
    # (#1730, the maintainer, 12 Dec 2026) these bounds simulate from the
    # fit: 'parametric_bootstrap', the default; 'bootstrap', their old
    # name, gives the same bounds with a FutureWarning until v0.34, and is
    # then refused, naming the new one.
    import surpyval
    from surpyval.utils.deprecation import REMOVED_IN_NEXT

    def release(version):
        return tuple(int(p) for p in version.split(".")[:2])

    fit = _fits()[which]
    kw = dict(n_boot=100, random_state=4)
    new = _cb(fit, **kw)
    np.testing.assert_array_equal(
        new, _cb(fit, method="parametric_bootstrap", **kw)
    )
    if release(surpyval.__version__) >= release(REMOVED_IN_NEXT):
        with pytest.raises(ValueError, match="parametric_bootstrap"):
            _cb(fit, method="bootstrap", **kw)
        return
    with pytest.warns(FutureWarning, match="parametric_bootstrap") as caught:
        old = _cb(fit, method="bootstrap", **kw)
    assert type(fit).__name__ in str(caught[0].message)
    np.testing.assert_array_equal(old, new)


def test_discrete_bootstrap_population_matches_the_fit():
    # The simulated population's expected modes seen is the number seen,
    # m, and its expected failures a trial the fitted total chance c.
    fit = _fits()[2]
    T, n = fit.trials, fit.pseudo_trials
    j = np.arange(1, T + 1, dtype=float)
    c = 4 / (n * np.sum(1 / (n + np.arange(T))))
    mean_j = c * n * special.comb(T, j) * np.exp(special.betaln(j, n + T - j))
    assert mean_j.sum() == pytest.approx(4, rel=1e-12)
    assert np.sum(j * mean_j) / T == pytest.approx(c, rel=1e-12)


def test_the_unseen_modes_draws_have_their_exact_moments():
    from surpyval.recurrent.maturity_projection import (
        _beta_unseen,
        _gamma_realised,
    )

    rng = np.random.default_rng(1)
    # Beta population: -sum ln(1 - p) over the unseen modes has mean
    # c n psi'(n + T) and variance -c n psi''(n + T).
    c, n, T = 0.5, 30.0, 40
    draws = np.array([_beta_unseen(rng, c * n, n + T) for _ in range(40000)])
    mean = c * n * special.polygamma(1, n + T)
    var = -c * n * special.polygamma(2, n + T)
    assert draws.mean() == pytest.approx(mean, rel=0.01)
    assert draws.var() == pytest.approx(var, rel=0.03)
    # Gamma population (shape a, scale s): the unseen modes' intensity
    # once those surfacing in u more are fixed has mean
    # a s_u + (1 - mu) (a s - a s_u), s_u = s / (1 + s u).
    a, s, pool = 8.0, 0.004, np.array([0.5, 0.9])
    for u in (0.0, 300.0, np.inf):
        draws = np.array(
            [_gamma_realised(rng, a, s, pool, u) for _ in range(40000)]
        )
        s_u = 0.0 if np.isinf(u) else s / (1 + s * u)
        mean = a * s_u + 0.3 * (a * s - a * s_u)
        assert draws.mean() == pytest.approx(mean, rel=0.01), u


def _coverage(reps, n_boot, seed):
    """Two-sided 90% bounds of each model and target on ``reps``
    simulated tests: the share covering each target's truth."""
    from surpyval.tests.recurrent import _maturity_sims as sims

    rng = np.random.default_rng(seed)
    alpha = 0.1
    hits: dict = {}

    def record(name, target, bounds, truth):
        hits.setdefault((name, target), []).append(
            bounds[0] <= truth <= bounds[1]
        )

    expected = sims.continuous_truth()
    for rep in range(reps):
        x, modes, c, fef, a_modes, real = sims.continuous_test(rng)
        for name in ("ampm", "stein"):
            for target, truth in (("realised", real), ("expected", expected)):
                try:
                    if name == "ampm":
                        fit = ampm_projection(x, modes, fef, c=c)
                    else:
                        fit = ampm_stein_projection(
                            x, modes, fef, c=c, a_modes=a_modes
                        )
                    b = fit.projected_intensity_cb(
                        alpha, target=target, n_boot=n_boot, random_state=rep
                    )
                except ValueError:  # the fit refused: a miss
                    b = np.array([np.nan, np.nan])
                record(name, target, b, truth)
    expected = sims.discrete_truth()
    for rep in range(reps):
        failures, fef, real = sims.discrete_test(rng)
        for target, truth in (("realised", real), ("expected", expected)):
            try:
                b = adpm_stein_projection(
                    failures, 40, fef=fef
                ).projected_reliability_cb(
                    alpha, target=target, n_boot=n_boot, random_state=rep
                )
            except ValueError:
                b = np.array([np.nan, np.nan])
            record("discrete", target, b, truth)
    return {k: float(np.mean(v)) for k, v in hits.items()}


def test_bootstrap_coverage_reduced():
    # A reduced, seeded version of the calibration study (sizes fixed in
    # advance): 100 simulated tests of 20,000 modes each, 200 replicates,
    # two-sided 90% bounds, each target against its own truth.
    cover = _coverage(reps=100, n_boot=200, seed=1126)
    print(cover)
    for key, value in cover.items():
        assert abs(value - 0.9) <= 0.09, (key, value)


def test_stein_bounds_narrow_as_the_test_lengthens():
    # The realised projection is learnt ever better from the repeats; the
    # AMPM, which reads only first occurrences, does not narrow (see its
    # notes), so it is not checked here.
    from surpyval.tests.recurrent import _maturity_sims as sims

    widths: dict = {"stein": [], "discrete": []}
    for end in (300.0, 3000.0, 30000.0):
        rng = np.random.default_rng(1127)
        x, modes, c, fef, a_modes, _ = sims.continuous_test(rng, end=end)
        s = ampm_stein_projection(
            x, modes, fef, c=c, a_modes=a_modes
        ).projected_intensity_cb(n_boot=400, random_state=1)
        widths["stein"].append((s[1] - s[0]) / s.mean())
    for trials in (40, 400, 4000):
        rng = np.random.default_rng(1127)
        failures, fef, _ = sims.discrete_test(rng, trials=trials)
        d = adpm_stein_projection(
            failures, trials, fef=fef
        ).projected_reliability_cb(n_boot=400, random_state=1)
        widths["discrete"].append(d[1] - d[0])
    print(widths)
    for name, w in widths.items():
        assert w[0] > w[1] > w[2], (name, w)
    assert widths["stein"][2] < 0.1 and widths["discrete"][2] < 0.05


# -- the handbook's worked example --------------------------------------------


def test_ampm_handbook_crow_extended_example():
    # MIL-HDBK-189C TABLE XV (56 failures in 400 hours; 10 A, 12 BC and 16
    # BD modes), analysed by the AMPM with every BC and BD mode a B mode
    # at the BD modes' average FEF, 0.72 (MIL-HDBK-00189A section 7.6.8,
    # TABLE XIX): growth potential MTBF 15.24, projected MTBF 10.75.
    rows = (
        "0.7 BC1, 3.7 BC1, 13.2 BC1, 15 BD1, 17.6 BC2, 25.3 BD2, 47.5 BD3, "
        "54.0 BD4, 54.5 BC3, 56.4 BD5, 63.6 A, 72.2 BD5, 99.2 BC4, "
        "99.6 BD6, 100.3 BD7, 102.5 A, 112.0 BD8, 112.2 BC5, 120.9 BD2, "
        "121.9 BC6, 125.5 BD9, 133.4 BD10, 151.0 BC7, 163.0 BC8, 164.7 BD9, "
        "174.5 BC9, 177.4 BD10, 191.6 BC10, 192.7 BD11, 213.0 A, 244.8 A, "
        "249.0 BD12, 250.8 A, 260.1 BD1, 263.5 BD8, 273.1 A, 274.7 BD6, "
        "282.8 BC11, 285.0 BD13, 304.0 BD9, 315.4 BD4, 317.1 A, 320.6 A, "
        "324.5 BD12, 324.9 BD10, 342.0 BD5, 350.2 BD3, 355.2 BC12, "
        "364.6 BD10, 364.9 A, 366.3 BD2, 373.0 BD8, 379.4 BD14, 389.0 BD15, "
        "394.9 A, 395.2 BD16"
    )
    x, modes = [], []
    for k, row in enumerate(rows.split(", ")):
        t, mode = row.split()
        x.append(float(t))
        modes.append(f"A{k}" if mode == "A" else mode)
    assert len(x) == 56
    fef = {m: 0.72 for m in set(modes) if m.startswith("B")}
    result = ampm_projection(x + [400], modes + [None], fef, c=[0] * 56 + [1])
    assert result.failures == {"A": 10, "B": 46} and len(result.modes) == 28
    assert round(result.growth_potential_mtbf, 2) == 15.24
    # The handbook's projected MTBF, 10.75, came from a program option for
    # fixes made during the test whose formula is not given; the model's
    # own formula gives 10.68 (0.7% lower), with the same lambda_A,
    # lambda_B and mean FEF (the growth potential agrees).
    assert result.projected_mtbf == pytest.approx(10.75, rel=0.01)
    assert round(result.projected_mtbf, 2) == 10.68


# -- the finite-k forms and the moments estimates -----------------------------

STEIN_COUNTS = np.array([3, 2, 2, 1, 1, 1, 1.0])  # X and MODES, every mode
FIRST = np.array([15, 60, 130, 260, 390.0])  # the B modes' first failures


def test_ampm_finite_is_the_maximum_of_the_lomax_likelihood():
    k = 8
    result = ampm_projection(X, MODES, FEF, c=C, k=k)
    assert result.k == k
    m = FIRST.size

    # k modes, rates gamma(s, beta): each first failure Lomax, the k - m
    # not seen censored at T
    def nll(v):
        s, b = np.exp(v)
        return -(
            m * np.log(s * b)
            - (s + 1) * np.sum(np.log1p(b * FIRST))
            - (k - m) * s * np.log1p(b * T)
        )

    fits = [
        optimize.minimize(
            nll,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
        )
        for start in ([0.0, np.log(1e-3)], [np.log(0.1), np.log(1e-2)])
    ]
    s, beta = np.exp(min(fits, key=lambda r: r.fun).x)
    assert result.shape == pytest.approx(s, rel=1e-6)
    assert result.beta == pytest.approx(beta, rel=1e-6)
    lam_b = k * s * beta
    assert result.lambda_B == pytest.approx(lam_b, rel=1e-6)
    h = lam_b * (1 + beta * T) ** -(s + 1)
    assert result.new_mode_intensity(T) == pytest.approx(h, rel=1e-6)
    rho = 3 / T + 0.29 * lam_b + 0.71 * h
    assert result.projected_intensity == pytest.approx(rho, rel=1e-6)
    assert result.expected_modes(T) == pytest.approx(
        k * (1 - (1 + beta * T) ** -s), rel=1e-6
    )
    assert result.maturity(T) == pytest.approx(1 - h / lam_b, rel=1e-6)
    assert round(result.projected_mtbf, 2) == 54.31
    assert "k = 8 B modes" in repr(result)


def test_stein_finite_is_the_negative_binomial_maximum():
    k = 20
    result = ampm_stein_projection(X, MODES, FEF, c=C, k=k)
    N = STEIN_COUNTS.sum()

    # k negative binomial counts (k - 7 of them 0), shape a, beta T = y
    def nll(v):
        a, y = np.exp(v)
        return -(
            np.sum(special.gammaln(a + STEIN_COUNTS) - special.gammaln(a))
            - k * a * np.log1p(y)
            + N * (np.log(y) - np.log1p(y))
        )

    res = optimize.minimize(
        nll,
        [0.0, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
    )
    a, y = np.exp(res.x)
    assert a * y == pytest.approx(N / k, rel=1e-7)  # the mean is N / k
    assert result.theta == pytest.approx(y / (1 + y), rel=1e-7)
    assert result.beta * T == pytest.approx(y, rel=1e-7)
    theta, mean = result.theta, N / (k * T)
    d = {k_: FEF.get(k_, 0.0) for k_ in ["b1", "a1", "b2", "b3", "a2"]}
    d.update({"b4": 0.6, "b5": 0.7})
    counts = {"b1": 3, "a1": 2, "b2": 2, "b3": 1, "a2": 1, "b4": 1, "b5": 1}
    rho = (
        sum(
            (1 - d[m]) * (theta * n / T + (1 - theta) * mean)
            for m, n in counts.items()
        )
        + (k - 7) * (1 - theta) * mean
    )
    assert result.projected_intensity == pytest.approx(rho, rel=1e-12)
    assert result.unseen_intensity == pytest.approx(
        (k - 7) * (1 - theta) * mean, rel=1e-12
    )
    assert "k = 20 modes" in repr(result)


def test_adpm_finite_is_the_beta_binomial_maximum():
    k = 10
    result = adpm_stein_projection(COUNTS, trials=40, fef=DFEF, k=k)
    counts = np.array([4, 2, 1, 1.0])

    def nll(v):
        a, b = np.exp(v)
        return -(
            np.sum(special.betaln(a + counts, b + 40 - counts))
            - k * special.betaln(a, b)
            + (k - 4) * special.betaln(a, b + 40)
        )

    res = optimize.minimize(
        nll,
        [0.0, np.log(20.0)],
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
    )
    a, b = np.exp(res.x)
    assert result.pseudo_trials == pytest.approx(a + b, rel=1e-6)
    assert result.shape == pytest.approx(a, rel=1e-6)
    theta = 1 / ((a + b) / 40 * (1 - 1 / k) + 1)  # MIL-HDBK-189C 6.3.6.7.2
    assert result.theta == pytest.approx(theta, rel=1e-6)
    mean = 8 / (k * 40)
    d = np.array([0.8, 0.7, 0.6, 0.0])
    shrunk = theta * counts / 40 + (1 - theta) * mean
    r = np.prod(1 - (1 - d) * shrunk) * (1 - (1 - theta) * mean) ** (k - 4)
    assert result.projected_reliability == pytest.approx(r, rel=1e-6)
    assert result.initial_reliability == pytest.approx(
        (1 - a / (a + b)) ** k, rel=1e-6
    )
    assert "k = 10 modes" in repr(result)


def test_moments_estimates():
    from fractions import Fraction as F

    # AMPM-Stein: beta T = [sum N_i (N_i - 1) - N^2 / k] / N, exactly
    N, spread = F(11), F(10)
    for k, y in ((None, spread / N), (20, (spread - N**2 / 20) / N)):
        result = ampm_stein_projection(
            X, MODES, FEF, c=C, k=k, estimator="moments"
        )
        assert result.estimator == "moments"
        assert result.theta == pytest.approx(float(y / (1 + y)), rel=1e-14)
    # the discrete form: n from the counts' mean and variance (divisor
    # k), so the fitted beta-binomial has them
    counts = [F(4), F(2), F(1), F(1)]
    for k in (10, 50):
        full = counts + [F(0)] * (k - 4)
        mean = sum(full) / k
        var = sum(c * c for c in full) / k - mean**2
        result = adpm_stein_projection(
            COUNTS, trials=40, fef=DFEF, k=k, estimator="moments"
        )
        n, mu = result.pseudo_trials, float(mean) / 40
        assert result.shape == pytest.approx(n * mu, rel=1e-13)
        assert 40 * mu * (1 - mu) * (n + 40) / (n + 1) == pytest.approx(
            float(var), rel=1e-13
        )
    many = adpm_stein_projection(
        COUNTS, trials=40, fef=DFEF, estimator="moments"
    )
    assert many.pseudo_trials == pytest.approx(
        float(F(40 * 8 - 22, 22 - 8)), rel=1e-14
    )
    assert many.initial_reliability == pytest.approx(np.exp(-8 / 40))


def test_finite_forms_solve_the_handbook_equations():
    # Each estimate against the handbook's own equations, as printed.
    # AMPM, MIL-HDBK-189C section 6.3.4.7: K from beta_K, and the two
    # maximum likelihood equations for alpha_K (the record's shape is
    # alpha_K + 1).
    K = 8
    fit = ampm_projection(X, MODES, FEF, c=C, k=K)
    b, t, m = fit.beta, np.array([15, 60, 130, 260, 390.0]), 5
    s1 = np.sum(1 / (1 + b * t))
    q = m * b / (1 + b * T)
    num = np.sum(np.log((1 + b * T) / (1 + b * t))) * s1 - q * np.sum(
        (T - t) / (1 + b * t)
    )
    assert num / (np.log1p(b * T) * s1 - q * T) == pytest.approx(K, rel=1e-9)
    inv = K * np.log1p(b * T) - np.sum(np.log((1 + b * T) / (1 + b * t)))
    assert 1 / fit.shape == pytest.approx(inv / m, rel=1e-12)
    ratio = (m / b - np.sum(t / (1 + b * t))) / (
        (K - m) * T / (1 + b * T) + np.sum(t / (1 + b * t))
    )
    assert fit.shape == pytest.approx(ratio, rel=1e-9)
    assert fit.lambda_B == pytest.approx(K * b * fit.shape, rel=1e-14)
    # AMPM-Stein by maximum likelihood, MIL-HDBK-00189A eq. 7.7-62:
    # (N / y) ln(1 + y) - sum_j sum_{i < N_j} 1 / (1 + i y k / N) = m
    k = 20
    stein = ampm_stein_projection(X, MODES, FEF, c=C, k=k)
    y, n_i = stein.beta * stein.T, [3, 2, 2, 1, 1, 1, 1]
    N = sum(n_i)
    lhs = N / y * np.log1p(y) - sum(
        1 / (1 + i * y * k / N) for nj in n_i for i in range(1, nj)
    )
    assert lhs == pytest.approx(len(n_i), rel=1e-12)
    # the discrete form by moments, MIL-HDBK-189C section 6.3.6.7.2 (and
    # MIL-HDBK-00189A eqs. 7.8-11 to 7.8-22): n_k, theta_k and r_k
    counts, T_ = np.array([4, 2, 1, 1.0]), 40
    d = np.array([0.8, 0.7, 0.6, 0.0])
    for k in (10, 50, None):
        disc = adpm_stein_projection(
            COUNTS, trials=T_, fef=DFEF, k=k, estimator="moments"
        )
        p = counts / T_
        if k is None:
            n = (p.sum() - np.sum(p**2)) / (np.sum(p**2) - p.sum() / T_)
            theta = T_ / (n + T_)
            r = np.prod(1 - (1 - d) * theta * p) * np.exp(
                -(1 - theta) * counts.sum() / T_
            )
        else:
            pu, m2 = p.sum() / k, np.sum(p**2) / k
            n = (pu - m2) / (m2 - pu / T_ - (1 - 1 / T_) * pu**2)
            theta = 1 / ((n / T_) * (1 - 1 / k) + 1)
            mean = counts.sum() / (k * T_)
            shrunk = theta * p + (1 - theta) * mean
            r = np.prod(1 - (1 - d) * shrunk) * (1 - (1 - theta) * mean) ** (
                k - 4
            )
        assert disc.pseudo_trials == pytest.approx(n, rel=1e-12)
        assert disc.theta == pytest.approx(theta, rel=1e-12)
        assert disc.projected_reliability == pytest.approx(r, rel=1e-12)
    # the discrete form by maximum likelihood, many modes: n solves
    # sum_i sum_{j < T - N_i} 1 / (n + j)
    #   = m sum_{j < T} [1 / (n + j) - 1 / ((n + j)^2 H)],
    # H = sum_{j < T} 1 / (n + j) (MIL-HDBK-189C section 6.3.6.7.3)
    n = adpm_stein_projection(COUNTS, trials=T_, fef=DFEF).pseudo_trials
    j = np.arange(T_)
    H = np.sum(1 / (n + j))
    lhs = sum(np.sum(1 / (n + np.arange(T_ - c))) for c in counts)
    rhs = 4 * np.sum(1 / (n + j) - 1 / ((n + j) ** 2 * H))
    assert lhs == pytest.approx(rhs, rel=1e-8)


def _finite_fits(k, estimator="mle"):
    out = [
        ampm_stein_projection(X, MODES, FEF, c=C, k=k, estimator=estimator),
        adpm_stein_projection(
            COUNTS, trials=40, fef=DFEF, k=k, estimator=estimator
        ),
    ]
    if estimator == "mle":
        out.insert(0, ampm_projection(X, MODES, FEF, c=C, k=k))
    return out


@pytest.mark.parametrize("estimator", ["mle", "moments"])
def test_finite_k_tends_to_the_many_modes_form(estimator):
    for finite, many in zip(
        _finite_fits(10**6, estimator), _finite_fits(None, estimator)
    ):
        if isinstance(many, AMPMProjection):
            pairs = [
                (finite.beta, many.beta),
                (finite.lambda_B, many.lambda_B),
                (finite.projected_intensity, many.projected_intensity),
                (finite.expected_modes(800.0), many.expected_modes(800.0)),
            ]
        elif isinstance(many, SteinProjection):
            pairs = [
                (finite.theta, many.theta),
                (finite.projected_intensity, many.projected_intensity),
                (finite.unseen_intensity, many.unseen_intensity),
            ]
        else:
            pairs = [
                (finite.theta, many.theta),
                (finite.projected_reliability, many.projected_reliability),
                (finite.initial_reliability, many.initial_reliability),
            ]
        for got, limit in pairs:
            assert got == pytest.approx(limit, rel=1e-4)
    # and the many-modes records say so
    assert all(fit.k is None for fit in _finite_fits(None, estimator))


def test_finite_k_refusals():
    # AMPM: the condition, and the least k meeting it (here 7.24 -> 8)
    with pytest.raises(
        ValueError, match=r"k > 7\.24073\. Give k of at least 8"
    ):
        ampm_projection(X, MODES, FEF, c=C, k=7)
    ampm_projection(X, MODES, FEF, c=C, k=8)
    with pytest.raises(ValueError, match="no k meets"):
        ampm_projection(
            [10, 300, 350, 390, 400],
            ["b1", "b2", "b3", "b4", None],
            {"b1": 0.7, "b2": 0.7, "b3": 0.7, "b4": 0.7},
            c=[0, 0, 0, 0, 1],
            k=50,
        )
    with pytest.raises(ValueError, match="cannot be fewer than the 5 seen"):
        ampm_projection(X, MODES, FEF, c=C, k=4)
    for bad in (8.5, "8", np.inf, True):
        with pytest.raises(ValueError, match="whole number, or None"):
            ampm_projection(X, MODES, FEF, c=C, k=bad)
    # AMPM-Stein: k > N^2 / sum N_i (N_i - 1) = 121 / 10
    for estimator in ("mle", "moments"):
        with pytest.raises(ValueError, match=r"= 12\.1 .* at least 13"):
            ampm_stein_projection(
                X, MODES, FEF, c=C, k=12, estimator=estimator
            )
        ampm_stein_projection(X, MODES, FEF, c=C, k=13, estimator=estimator)
    with pytest.raises(ValueError, match="'estimator' must be one of"):
        ampm_stein_projection(X, MODES, FEF, c=C, estimator="em")
    with pytest.raises(ValueError, match="number of B modes"):
        ampm_stein_projection(X, MODES, FEF, c=C, a_modes=["a1", "a2"], k=3)
    # the discrete form: k > (1 - 1/T) N^2 / sum N_i (N_i - 1) = 4.457
    for estimator in ("mle", "moments"):
        with pytest.raises(ValueError, match=r"4\.45714 .* at least 5"):
            adpm_stein_projection(
                COUNTS, 40, fef=DFEF, k=4, estimator=estimator
            )
        adpm_stein_projection(COUNTS, 40, fef=DFEF, k=5, estimator=estimator)
    with pytest.raises(ValueError, match="'estimator' must be one of"):
        adpm_stein_projection(COUNTS, 40, estimator="mom")
    # a mode failing every trial: more spread than any beta population
    for k in (None, 20):
        with pytest.raises(ValueError, match="estimator='mle'"):
            adpm_stein_projection({"a": 10}, 10, k=k, estimator="moments")


def _finite_and_moments_fits():
    return [
        ampm_projection(X, MODES, FEF, c=C, k=8),
        ampm_stein_projection(X, MODES, FEF, c=C, k=20),
        ampm_stein_projection(X, MODES, FEF, c=C, estimator="moments"),
        ampm_stein_projection(
            X, MODES, FEF, c=C, a_modes=["a1", "a2"], k=20, estimator="moments"
        ),
        adpm_stein_projection(COUNTS, trials=40, fef=DFEF, k=10),
        adpm_stein_projection(
            COUNTS, trials=40, fef=DFEF, estimator="moments"
        ),
        adpm_stein_projection(
            COUNTS, trials=40, fef=DFEF, k=10, estimator="moments"
        ),
    ]


@pytest.mark.parametrize("target", ["realised", "expected"])
@pytest.mark.parametrize("which", range(7))
def test_finite_and_moments_bootstrap_bounds(which, target):
    fit = _finite_and_moments_fits()[which]
    kw = dict(target=target, n_boot=200, random_state=7)
    two = _cb(fit, alpha_ci=0.1, **kw)
    assert two.shape == (2,) and two[0] < _point(fit) < two[1]
    np.testing.assert_array_equal(two, _cb(fit, alpha_ci=0.1, **kw))
    lower = _cb(fit, alpha_ci=0.05, bound="lower", **kw)
    assert lower == pytest.approx(two[0], rel=1e-14)


def test_ampm_finite_bounds_over_time():
    fit = ampm_projection(X, MODES, FEF, c=C, k=50)
    t = np.array([200.0, 400.0, 800.0, np.inf])
    assert fit.intensity(np.inf) == pytest.approx(
        fit.growth_potential_intensity
    )
    for target in ("realised", "expected"):
        b = fit.intensity_cb(t, target=target, n_boot=200, random_state=3)
        assert b.shape == (4, 2)
        point = fit.intensity(t)
        assert np.all(b[:, 0] < point) and np.all(point < b[:, 1])


def test_finite_population_draws_have_their_exact_moments():
    from surpyval.recurrent.maturity_projection import (
        _finite_realised,
        _lomax_first,
    )

    rng = np.random.default_rng(2)
    shape, scale, end = 0.4, 0.01, 300.0
    first, rates = _lomax_first(rng, 40000, shape, scale, end)
    # a mode seen by `end` has rate mean shape scale (1 + scale end)
    # [1 - (1 + scale end)^-(shape + 1)] / [1 - (1 + scale end)^-shape]
    # and first failure on [0, end]
    y = scale * end
    seen = 1 - (1 + y) ** -shape
    mean_rate = shape * scale * (1 - (1 + y) ** -(shape + 1)) / seen
    assert rates.mean() == pytest.approx(mean_rate, rel=0.01)
    assert first.max() <= end
    # its count: E[N | N > 0] = shape y / (1 - (1 + y)^-shape)
    counts = 1 + rng.poisson(rates * (end - first))
    assert counts.mean() == pytest.approx(shape * y / seen, rel=0.01)
    # the modes not seen: their intensity once those surfacing in the
    # next u are fixed with factors from the pool (mean 0.7)
    pool, left, s = np.array([0.5, 0.9]), 30, scale / (1 + y)
    for u in (0.0, 300.0, np.inf):
        draws = np.array(
            [
                _finite_realised(rng, left, shape, s, pool, u)
                for _ in range(20000)
            ]
        )
        kept = 0.0 if np.isinf(u) else (1 + s * u) ** -(shape + 1)
        total = left * shape * s
        mean = total * kept + 0.3 * total * (1 - kept)
        assert draws.mean() == pytest.approx(mean, rel=0.01), u


@functools.lru_cache(maxsize=1)
def _finite_simulation():
    """Projections of simulated tests of finite populations, with each
    test's realised value: 40 B modes with gamma rates (shape 0.25, scale
    0.02; total 0.2) and A failures at 0.02, tested to 300; 30 modes with
    Beta(0.5, 29.5) chances in 40 trials. 200 tests each, seed 1130; a
    refused fit is left out (and counted)."""
    from surpyval.tests.recurrent import _maturity_sims as sims

    rng = np.random.default_rng(1130)
    got: dict = {"ampm": [], "stein": [], "stein_mom": []}
    truth: dict = {key: [] for key in got}
    for _ in range(200):
        x, modes, c, fef, a_modes, real = sims.finite_continuous_test(rng)
        for key in ("ampm", "stein", "stein_mom"):
            try:
                if key == "ampm":
                    fit = ampm_projection(x, modes, fef, c=c, k=40)
                else:
                    fit = ampm_stein_projection(
                        x,
                        modes,
                        fef,
                        c=c,
                        a_modes=a_modes,
                        k=40,
                        estimator="mle" if key == "stein" else "moments",
                    )
            except ValueError:
                continue
            got[key].append(fit.projected_intensity)
            truth[key].append(real)
    got.update(discrete_mle=[], discrete_mom=[])
    truth.update(discrete_mle=[], discrete_mom=[])
    stein: dict = {"discrete_mle": [], "discrete_mom": []}
    for _ in range(200):
        failures, fef, real, oracle = sims.finite_discrete_test(
            rng, stein=True
        )
        for key, estimator in (
            ("discrete_mle", "mle"),
            ("discrete_mom", "moments"),
        ):
            try:
                fit = adpm_stein_projection(
                    failures, 40, fef=fef, k=30, estimator=estimator
                )
            except ValueError:
                continue
            got[key].append(fit.projected_reliability)
            truth[key].append(real)
            stein[key].append(oracle)
    truth["stein_oracle"] = stein
    return got, truth


@pytest.mark.parametrize(
    "key",
    [
        "stein",
        "stein_mom",
        "discrete_mle",
    ],
)
def test_finite_k_against_a_simulation_of_its_population(key):
    # Each projection, averaged over the tests it does not refuse, within
    # 10% of the average realised intensity, or 0.01 of the average
    # realised reliability; at most a quarter of the tests refused.
    got, truth = _finite_simulation()
    values = got[key]
    print(key, len(values), np.mean(values), np.mean(truth[key]))
    assert len(values) >= 150
    if key.startswith("discrete"):
        assert np.mean(values) == pytest.approx(np.mean(truth[key]), abs=0.01)
    else:
        assert np.mean(values) == pytest.approx(np.mean(truth[key]), rel=0.1)


def test_discrete_moments_against_the_stein_projection_it_estimates():
    # The moments projection against the realised reliability (the check
    # above) missed: 0.7699 against 0.7817 over 195 tests (0.0118 low;
    # 1,000 more tests, seed 99: 0.0121 low, standard error 0.0018), and
    # 0.7711 (0.0106 low) once the shrinkage took the handbook's (1 - 1/k).
    # The handbook's own simulation finds the same: the finite-k moments
    # projection below the truth (MIL-HDBK-00189A TABLE XX: 0.9738 against
    # 0.9763), as is the Stein projection it estimates, worked out from the
    # chances themselves (0.9740). That projection (the handbook's
    # "theoretical assessment", eq. 7.8-7) is what the estimate is for:
    # its average over the same tests, within 0.01.
    got, truth = _finite_simulation()
    values = got["discrete_mom"]
    assert len(values) >= 150
    assert np.mean(values) == pytest.approx(
        np.mean(truth["stein_oracle"]["discrete_mom"]), abs=0.01
    )


def test_ampm_finite_k_projection_at_the_true_population_is_exact():
    # The finite-k projection's formula, given the population's own
    # parameters (40 modes, gamma shape 0.25, scale 0.02), is the expected
    # intensity of that population once the modes seen by 300 are fixed.
    from dataclasses import replace

    from surpyval.tests.recurrent import _maturity_sims as sims

    fit = ampm_projection(X, MODES, FEF, c=C, k=8)
    true = replace(
        fit,
        T=300.0,
        beta=0.02,
        shape=0.25,
        k=40,
        lambda_B=40 * 0.25 * 0.02,
        lambda_A=0.02,
        mean_fef=sims.MU,
    )
    assert true.projected_intensity == pytest.approx(
        sims.finite_continuous_truth(), rel=1e-14
    )


@functools.lru_cache(maxsize=None)
def _ampm_finite_large():
    """The design of :func:`_finite_simulation` with ten times the modes
    (400 gamma-rate B modes, shape 0.25, scale 0.02; A failures at 0.02;
    to 300), some 150 first occurrences a test: 200 tests, seed 1201."""
    from surpyval.tests.recurrent import _maturity_sims as sims

    rng = np.random.default_rng(1201)
    got, truth = [], []
    for _ in range(200):
        x, modes, c, fef, _, real = sims.finite_continuous_test(rng, k=400)
        try:
            fit = ampm_projection(x, modes, fef, c=c, k=400)
        except ValueError:
            continue
        got.append(fit.projected_intensity)
        truth.append(real)
    return got, truth


def test_ampm_finite_k_bias_falls_with_the_first_occurrences():
    # With some 15 first occurrences a test the AMPM's projection averaged
    # 21% high (0.1088 against a realised 0.0902 over 196 tests, seed
    # 1130; 300 more tests, seed 99: finite form 0.1050, many-modes form
    # 0.1131, realised 0.0926, the finite form's median 0.0914): the
    # small-sample bias of a maximum likelihood fit, which the handbook's
    # own equations give (test_finite_forms_solve_the_handbook_equations).
    # A bias of that kind falls as the first occurrences grow: with ten
    # times the modes, the average within 10% of the realised average.
    got, truth = _ampm_finite_large()
    assert len(got) >= 150
    assert np.mean(got) == pytest.approx(np.mean(truth), rel=0.1)


def _finite_coverage(reps, n_boot, seed, discrete_mle_reps, discrete_mle_boot):
    """As :func:`_coverage` for the finite-k forms on finite populations
    (``tests/recurrent/_maturity_sims.py``'s ``finite_*``): the AMPM and
    AMPM-Stein with ``k=40``, the discrete form with ``k=30`` by the
    method of moments, and (on fewer tests and replicates, its fit being
    the slowest) by maximum likelihood."""
    from surpyval.tests.recurrent import _maturity_sims as sims

    rng = np.random.default_rng(seed)
    alpha, hits = 0.1, {}

    def record(name, target, cb, truth):
        try:
            b = cb(target)
        except ValueError:  # the fit refused: a miss
            b = np.array([np.nan, np.nan])
        hits.setdefault((name, target), []).append(b[0] <= truth <= b[1])

    expected = sims.finite_continuous_truth()
    for rep in range(reps):
        x, modes, c, fef, a_modes, real = sims.finite_continuous_test(rng)
        for name in ("ampm", "stein"):
            for target, truth in (("realised", real), ("expected", expected)):

                def cb(target, name=name, rep=rep):
                    if name == "ampm":
                        fit = ampm_projection(x, modes, fef, c=c, k=40)
                    else:
                        fit = ampm_stein_projection(
                            x, modes, fef, c=c, a_modes=a_modes, k=40
                        )
                    return fit.projected_intensity_cb(
                        alpha, target=target, n_boot=n_boot, random_state=rep
                    )

                record(name, target, cb, truth)
    expected = sims.finite_discrete_truth()
    for rep in range(max(reps, discrete_mle_reps)):
        failures, fef, real = sims.finite_discrete_test(rng)
        for estimator, n_reps, boot in (
            ("moments", reps, n_boot),
            ("mle", discrete_mle_reps, discrete_mle_boot),
        ):
            if rep >= n_reps:
                continue
            for target, truth in (("realised", real), ("expected", expected)):

                def discrete_cb(
                    target, estimator=estimator, boot=boot, rep=rep
                ):
                    return adpm_stein_projection(
                        failures, 40, fef=fef, k=30, estimator=estimator
                    ).projected_reliability_cb(
                        alpha, target=target, n_boot=boot, random_state=rep
                    )

                record(f"discrete_{estimator}", target, discrete_cb, truth)
    return {k: (float(np.mean(v)), len(v)) for k, v in hits.items()}


def test_finite_k_bootstrap_coverage_reduced():
    # Sizes fixed in advance: 100 simulated tests of 200 replicates (the
    # discrete maximum likelihood fit 50 tests of 100), seed 1130,
    # two-sided 90% bounds, each target against its own truth.
    cover = _finite_coverage(100, 200, 1130, 50, 100)
    print(cover)
    for key, (value, _) in cover.items():
        assert abs(value - 0.9) <= 0.09, (key, value)

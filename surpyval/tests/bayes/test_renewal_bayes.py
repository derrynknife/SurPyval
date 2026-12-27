"""Bayesian fits of the renewal and imperfect-repair processes
(``surpyval.recurrent.renewal.bayes``).

Checked against:

- the fitters' own likelihoods (the all-rows likelihood the grid uses,
  at random parameter rows, to 1e-9);
- an independent brute-force integration: a midpoint rule on a
  400 x 160 x 160 box in ``(rho, log alpha, log beta)`` with proper
  priors, for the evidence, the repair parameter's distribution function
  and the mass near each end of its range;
- the maximum-likelihood fit: with priors flat on the natural scale of
  the repair parameter and on the life's log scales, the posterior's
  peak is the maximum-likelihood estimate;
- an identity of the models: Kijima I is ARA with memory 1 and ``rho =
  1 - q``, so the two posteriors on the same data and priors agree;
- the stability of the mass near an end of the range when the grid is
  refined;
- ``RenewalModel.next_failure_sf`` at single posterior points (the
  vectorised states);
- simulation-based calibration is in
  ``tests/calibration/test_sbc_renewal_bayes.py``;
- a frozen PyMC reference (``references/renewal_ara_pymc.json``, NUTS
  on the likelihood written from the model's definition), by the kit's
  rule.
"""

import json
import pickle
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
)
from surpyval.recurrent.renewal import _posterior_counts
from surpyval.recurrent.renewal._settling import NotResolved
from surpyval.recurrent.renewal.bayes import (
    BayesianRenewal,
    RenewalTarget,
    SimulatedCount,
)

PERFECT = "perfect repair (as good as new)"
MINIMAL = "minimal repair (as bad as old)"


def _data(fitter, params, r, T, items, seed, **kw):
    d = fitter.from_params(params, r, **kw).time_terminated_simulation_data(
        T, items=items, random_state=seed
    )
    return d.x, d.i, d.c


#: Three systems to 30, repaired as good as new (ARA memory 1, rho = 1):
#: ten failures, the maximum-likelihood rho on its end, 1.
AT_END = _data(ARA, [10.0, 2.0], 1.0, 30.0, 3, 4, m=1)
#: Five systems to 60 with ARA memory 2, rho = 0.7.
INSIDE = _data(ARA, [10.0, 2.5], 0.7, 60.0, 5, 1, m=2)
PROPER = {
    "rho": sp.prior.uniform(0, 1),
    "alpha": sp.LogNormal.from_params([np.log(10.0), 0.5]),
    "beta": sp.LogNormal.from_params([np.log(2.0), 0.3]),
}


@pytest.fixture(scope="module")
def at_end():
    return ARA.fit_bayes(*AT_END[:2], c=AT_END[2], m=1, priors=PROPER)


# -- the likelihood --------------------


@pytest.mark.parametrize(
    "fitter, params, r, kw",
    [
        (GeneralizedRenewal, [10.0, 2.5], 0.3, {}),
        (GeneralizedRenewal, [10.0, 2.5], 0.5, {"kijima": "ii"}),
        (ARA, [10.0, 2.5], 0.7, {"m": 2}),
        (ARA, [10.0, 2.5], 0.6, {"m": np.inf}),
        (ARI, [5.0, 1.8], 0.4, {"m": 2}),
        (GeneralizedOneRenewal, [10.0, 2.5], 0.1, {}),
        (GeneralizedOneRenewal, [10.0, 2.5], -0.1, {}),
    ],
)
def test_rows_likelihood_is_the_fitters(fitter, params, r, kw):
    x, i, c = _data(fitter, params, r, 40.0, 3, 2, **kw)
    target = RenewalTarget(fitter.fit(x, i, c=c, **kw))
    assert target._vector
    rng = np.random.default_rng(3)
    theta = target.estimates() * np.exp(0.2 * rng.standard_normal((50, 3)))
    low, high = target.bounds[0]
    theta[:, 0] = np.clip(theta[:, 0], low + 1e-3, 0.999 if high else None)
    fast = target.log_lik(theta)
    slow = np.array([-target.neg_ll(t) for t in theta])
    ok = np.isfinite(slow)
    assert ok.sum() > 40
    np.testing.assert_allclose(fast[ok], slow[ok], rtol=1e-9, atol=1e-9)


# -- against a brute-force integration --------------------


def test_brute_force_evidence_and_repair_distribution(at_end):
    target = at_end.target
    nr, na = 400, 160
    rho = (np.arange(nr) + 0.5) / nr
    la = np.log(10.0) + 0.5 * np.linspace(-6, 6, na)
    lb = np.log(2.0) + 0.3 * np.linspace(-6, 6, na)
    R, A, B = np.meshgrid(rho, la, lb, indexing="ij")
    theta = np.column_stack([R.ravel(), np.exp(A.ravel()), np.exp(B.ravel())])
    ll = np.concatenate(
        [
            target.log_lik(theta[k : k + 200_000])
            for k in range(0, len(theta), 200_000)
        ]
    )
    lp = (
        ll
        + stats.norm.logpdf(A.ravel(), np.log(10.0), 0.5)
        + stats.norm.logpdf(B.ravel(), np.log(2.0), 0.3)
    )
    log_z = (
        logsumexp(lp)
        - np.log(nr)
        + np.log(la[1] - la[0])
        + np.log(lb[1] - lb[0])
    )
    assert at_end.log_evidence == pytest.approx(log_z, abs=1e-3)
    w = np.exp(lp - logsumexp(lp)).reshape(nr, -1).sum(axis=1)
    # the distribution function of rho at the cells' edges
    edges = np.array([0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    brute = np.array([w[rho < e].sum() for e in edges])
    grid = np.array([at_end._cdf(e) for e in edges])
    np.testing.assert_allclose(grid, brute, atol=2e-3)
    mass = at_end.repair_mass(0.05)
    assert mass[PERFECT] == pytest.approx(w[rho >= 0.95].sum(), abs=1e-3)
    assert mass[MINIMAL] == pytest.approx(w[rho <= 0.05].sum(), abs=5e-4)
    # mass piles against perfect repair: much more than the prior's 5%
    assert mass[PERFECT] > 0.2


def test_flat_prior_peak_is_the_maximum_likelihood_fit():
    from surpyval.bayes.engines.grid import find_mode
    from surpyval.bayes.result import bind, log_posterior

    x, i, c = INSIDE
    model = ARA.fit_bayes(x, i, c=c, m=2)
    bound, _ = bind(model.target, None)
    t0 = bound.transforms[0]
    log_post = log_posterior(model.target, bound)

    # the density on rho's own scale (uniform: flat) and the life's log
    # scales (flat): the likelihood
    def natural(phi):
        phi = np.atleast_2d(phi)
        return log_post(phi) - t0.log_jacobian(phi[:, 0])

    start = bound.to_phi(model.target.start()[None, :])[0]
    peak, _, _ = find_mode(natural, [start])
    np.testing.assert_allclose(
        bound.full_theta(peak[None, :])[0], model.mle.params, rtol=2e-4
    )


def test_kijima_one_is_ara_memory_one():
    x, i, c = AT_END
    life = {k: PROPER[k] for k in ("alpha", "beta")}
    ara = ARA.fit_bayes(x, i, c=c, m=1, priors=PROPER)
    grp = GeneralizedRenewal.fit_bayes(
        x, i, c=c, priors={"q": sp.prior.uniform(0, 1), **life}
    )
    levels = [0.025, 0.1, 0.5, 0.9, 0.975]
    rho = ara.posterior.quantile("rho", levels)
    q = grp.posterior.quantile("q", levels[::-1])
    np.testing.assert_allclose(1 - q, rho, atol=5e-3)
    for name in ("alpha", "beta"):
        np.testing.assert_allclose(
            grp.param_cri(name), ara.param_cri(name), rtol=5e-3
        )
    assert grp.repair_mass(0.05)[PERFECT] == pytest.approx(
        ara.repair_mass(0.05)[PERFECT], abs=3e-3
    )
    assert grp.log_evidence == pytest.approx(ara.log_evidence, abs=1e-3)


@pytest.mark.parametrize("within", [0.01, 0.05])
def test_mass_near_the_end_is_stable_when_the_grid_is_refined(within):
    x, i, c = AT_END
    coarse = ARA.fit_bayes(x, i, c=c, m=1, priors=PROPER)
    fine = ARA.fit_bayes(x, i, c=c, m=1, priors=PROPER, points=121)
    assert fine.diagnostics["points_per_dim"][0] >= 121
    a, b = coarse.repair_mass(within), fine.repair_mass(within)
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=2e-3)


def test_the_grid_reaches_into_the_tail_at_the_end(at_end):
    # the walk along logit(rho) goes on to where the density is 1e-8 of
    # the peak's, far past the curvature's few standard deviations
    assert at_end.diagnostics["reach_sd"][1] > 10
    top = at_end.posterior.points[:, 0].max()
    assert 1 - top < 1e-4


# -- results --------------------


@pytest.mark.parametrize(
    "fitter, params, r, kw",
    [
        (GeneralizedRenewal, [10.0, 2.5], 0.3, {}),
        (GeneralizedRenewal, [10.0, 2.5], 0.5, {"kijima": "ii"}),
        (ARA, [10.0, 2.5], 0.7, {"m": 2}),
        (ARI, [5.0, 1.8], 0.4, {"m": 2}),
        (GeneralizedOneRenewal, [10.0, 2.5], 0.1, {}),
    ],
)
def test_next_failure_is_the_models_at_each_point(fitter, params, r, kw):
    x, i, c = _data(fitter, params, r, 40.0, 3, 2, **kw)
    model = fitter.fit_bayes(x, i, c=c, **kw)
    t = np.array([0.0, 1.0, 4.0])
    rows = model._sf_rows(t, None)
    new = model._sf_rows(t, [0.0, 3.0])
    states = model.mle._states()
    for k in np.argsort(model.posterior.weights)[-4:]:
        at = model.target.with_params(model.posterior.points[k])
        own = at._state_of(None, states.failures, states.now)
        np.testing.assert_allclose(
            rows[k], at.next_failure_sf(t, states=own), atol=1e-12
        )
        np.testing.assert_allclose(
            new[k], at.next_failure_sf(t, age=[0.0, 3.0]), atol=1e-12
        )
    sf = model.next_failure_sf(t)
    assert sf.shape == (3, 3)
    np.testing.assert_allclose(
        sf, np.einsum("p,pux->ux", model.posterior.weights, rows), rtol=1e-12
    )
    median = model.next_failure_qf(0.5)
    for u in range(3):
        assert model.next_failure_sf(median[u])[u] == pytest.approx(
            0.5, abs=1e-8
        )
    lo, hi = np.moveaxis(model.next_failure_cri(4.0), -1, 0)
    assert np.all((lo < sf[:, 2]) & (sf[:, 2] < hi))


def test_a_unit_that_may_never_fail_again():
    # (a falling baseline: a repair can take off all that is left of it)
    x, i, c = _data(ARI, [1.0, 0.6], 0.5, 40.0, 12, 2)
    model = ARI.fit_bayes(x, i, c=c)
    points, weights = model.posterior.points, model.posterior.weights
    states = model.mle._states()
    never = model.next_failure_sf([1e12, 1e200, np.inf])
    np.testing.assert_allclose(never[:, 1], never[:, 2], rtol=1e-12)
    rows = model._sf_rows(np.array([np.inf]), None)[:, :, 0]
    for k in np.argsort(weights)[-4:]:
        at = model.target.with_params(points[k])
        own = at._state_of(None, states.failures, states.now)
        np.testing.assert_allclose(
            rows[k], at.next_failure_sf(np.inf, states=own), atol=1e-12
        )
    ever = 1.0 - never[:, 2]
    assert np.all((ever > 0.0) & (ever < 1.0))
    # (a quantile is infinite for the units less likely than it to fail)
    level = 0.9 * float(ever.max())
    late = model.next_failure_qf([level, 0.5 + 0.5 * float(ever.max())])
    np.testing.assert_array_equal(np.isinf(late[:, 0]), ever < level)
    assert np.all(np.isinf(late[:, 1]))
    unit = int(np.argmax(ever))
    assert 1.0 - model.next_failure_sf(late[unit, 0])[unit] == (
        pytest.approx(level, rel=1e-6)
    )


def test_count_is_reproducible_and_sums_the_units(at_end):
    a = at_end.count(10.0, draws=40, items=5)
    b = at_end.count(10.0, draws=40, items=5)
    assert a.mean == b.mean and a.replicates == 200 and a.units == 3
    assert a.mean == pytest.approx(a.unit_means.sum())
    lo, hi = a.interval(0.1)
    assert lo <= a.mean <= hi
    assert float(a.cdf(hi)) >= 0.95
    new = at_end.count(10.0, age=[0.0], draws=40, items=5)
    assert new.units == 1


def test_defaults_summary_and_refusals():
    x, i, c = AT_END
    model = GeneralizedRenewal.fit_bayes(x, i, c=c)
    assert model.default_priors == {"q": "Uniform(0, 2)"}
    assert isinstance(model, BayesianRenewal) and model.method == "grid"
    text = model.summary()
    assert "Repair (q), posterior probability within 0.05:" in text
    assert "that q < 1" in text
    with pytest.raises(ValueError, match="param_cri"):
        model.param_cb("q")
    with pytest.raises(ValueError, match="flat prior"):
        GeneralizedRenewal.fit_bayes(x, i, c=c, priors={"q": sp.prior.flat()})
    with pytest.raises(ValueError, match="from_data"):
        GeneralizedRenewal.fit_bayes(
            x, i, c=c, priors=sp.prior.from_data([5.0, 9.0, 12.0])
        )
    with pytest.raises(ValueError, match="duration"):
        model.count(-1.0)


def test_an_end_is_not_a_prior_conflict(recwarn):
    # rho's estimate is 1, outside the uniform prior's central interval,
    # but the prior gives that end as much weight as its middle
    x, i, c = AT_END
    model = ARA.fit_bayes(x, i, c=c, m=1, priors=PROPER)
    assert model.diagnostics["prior_conflict"] == []
    assert not [w for w in recwarn if "disagree" in str(w.message)]


def test_life_prior_from_a_non_repairable_fit():
    x, i, c = AT_END
    life = sp.Weibull.fit([8.0, 12, 9, 15, 11, 7, 10, 13, 9.5, 14])
    flat = GeneralizedRenewal.fit_bayes(x, i, c=c)
    informed = GeneralizedRenewal.fit_bayes(
        x, i, c=c, priors=sp.prior.from_model(life, weight=0.5)
    )
    assert "from an earlier Weibull fit" in informed.summary()
    width = np.diff(informed.param_cri("beta"))[0]
    assert width < np.diff(flat.param_cri("beta"))[0]


def test_laplace_on_request():
    x, i, c = INSIDE
    model = ARA.fit_bayes(x, i, c=c, m=2, method="laplace")
    assert model.method == "laplace"


def test_saved_and_pickled(at_end):
    back = sp.from_dict(json.loads(json.dumps(at_end.to_dict())))
    assert isinstance(back, BayesianRenewal)
    np.testing.assert_allclose(back.params, at_end.params, rtol=1e-12)
    assert back.repair_mass() == at_end.repair_mass()
    again = pickle.loads(pickle.dumps(at_end))
    np.testing.assert_allclose(
        again.next_failure_sf(2.0), at_end.next_failure_sf(2.0), rtol=1e-12
    )


def test_criteria_take_a_system_as_the_unit(at_end):
    with warnings.catch_warnings():
        # (three units: WAIC may say it is unreliable)
        warnings.simplefilter("ignore")
        waic = at_end.waic()
    assert "3 units" in repr(waic)
    assert "3 units" in repr(at_end.loo())


def test_against_pymc():
    """The frozen PyMC reference (``references/renewal_ara_pymc.json``,
    made by ``scripts/reference/make_renewal_ara.py`` with the likelihood
    written from the model's definition), by the kit's rule."""
    from surpyval.tests.bayes import kit

    reference = kit.load_reference("renewal_ara_pymc")
    x, i, c = AT_END
    data = reference["data"]
    np.testing.assert_allclose(data["x"], x, rtol=1e-12)
    np.testing.assert_array_equal(data["c"], c)
    model = ARA.fit_bayes(x, i, c=c, m=1, priors=PROPER)
    kit.check_reference(model, reference)
    # the mass near perfect repair, within four of the sampler's
    # standard errors of a proportion (its draws are correlated: the
    # effective size is taken as a quarter of the 40,000)
    p = reference["perfect_within_0.05"]
    se = np.sqrt(p * (1 - p) / 10_000)
    assert model.repair_mass(0.05)[PERFECT] == pytest.approx(p, abs=4 * se)


# -- fixes after review --------------------


def test_count_error_is_the_spread_between_draws(at_end):
    # The futures under one draw share its parameters: the mean's error
    # is the draws' means' spread over the square root of the draws.
    # Over 12 seeds the mean's own spread is within chance of it (a
    # spread from 11 degrees of freedom: 0.71 to 1.29 of the truth 95% of
    # the time).
    counts = [
        at_end.count(10.0, draws=100, items=10, random_state=s)
        for s in range(12)
    ]
    spread = np.std([c.mean for c in counts], ddof=1)
    stated = np.mean([c.mean_se for c in counts])
    assert 0.6 < spread / stated < 1.6
    assert "Monte Carlo error" in repr(counts[0])
    assert counts[0].draws == 100


def _exponential_like():
    rng = np.random.default_rng(5)
    x, i, c = [], [], []
    for k in range(3):
        t = np.cumsum(rng.exponential(10.0, size=8))
        t = t[t < 60.0]
        x += [*t, 60.0]
        i += [k] * (len(t) + 1)
        c += [0] * len(t) + [1]
    return x, i, c


def test_a_repair_the_data_say_little_about_warns():
    # The rule (fixed before it was run on any data): the repair
    # parameter's posterior 95% interval is at least 75% as wide as its
    # prior's.
    x, i, c = _exponential_like()
    with pytest.warns(UserWarning, match="say little about the repair"):
        ARA.fit_bayes(x, i, c=c, m=2)
    pumps = (
        [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60, 5, 18, 30, 50, 60.0],
        [1] * 6 + [2] * 5 + [3] * 5,
        [0] * 5 + [1] + [0] * 4 + [1] + [0] * 4 + [1],
    )
    life = sp.Weibull.fit([12.0, 9.5, 15.2, 7.8, 11.4, 18.9, 10.3, 13.7])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ARA.fit_bayes(
            pumps[0],
            pumps[1],
            c=pumps[2],
            m=2,
            priors=sp.prior.from_model(life),
        )


def test_ari_with_a_falling_baseline_against_a_brute_force():
    # A power-law baseline with beta below 1: the intensity after a
    # failure, lambda_0(t) - rho lambda_0(T), turns negative for large
    # rho and small beta, so the likelihood's support in rho depends on
    # beta. Only the prior's support may end the grid.
    d = ARI.from_params([2.0, 0.8], 0.3, m=1).time_terminated_simulation_data(
        100.0, items=5, random_state=2
    )
    priors = {
        "rho": sp.prior.uniform(0, 1),
        "alpha": sp.LogNormal.from_params([np.log(2.0), 0.5]),
        "beta": sp.LogNormal.from_params([np.log(0.8), 0.2]),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARI.fit_bayes(d.x, d.i, c=d.c, m=1, priors=priors)
    target = model.target
    nr, na = 300, 120
    rho = (np.arange(nr) + 0.5) / nr
    la = np.log(2.0) + 0.5 * np.linspace(-6, 6, na)
    lb = np.log(0.8) + 0.2 * np.linspace(-6, 6, na)
    R, A, B = np.meshgrid(rho, la, lb, indexing="ij")
    theta = np.column_stack([R.ravel(), np.exp(A.ravel()), np.exp(B.ravel())])
    ll = np.concatenate(
        [
            target.log_lik(theta[k : k + 200_000])
            for k in range(0, len(theta), 200_000)
        ]
    )
    # (the support in rho does depend on beta)
    finite = np.isfinite(ll).reshape(nr, -1).mean(axis=1)
    assert finite[0] == 1.0 and finite[-1] < 0.6
    lp = (
        ll
        + stats.norm.logpdf(A.ravel(), np.log(2.0), 0.5)
        + stats.norm.logpdf(B.ravel(), np.log(0.8), 0.2)
    )
    log_z = (
        logsumexp(lp)
        - np.log(nr)
        + np.log(la[1] - la[0])
        + np.log(lb[1] - lb[0])
    )
    assert model.log_evidence == pytest.approx(log_z, abs=1e-3)
    w = np.exp(lp - logsumexp(lp)).reshape(nr, -1).sum(axis=1)
    for e in (0.1, 0.3, 0.5, 0.7):
        assert model._cdf(e) == pytest.approx(w[rho < e].sum(), abs=2e-3)


def test_a_coarse_grid_is_raised_and_states_its_error(at_end):
    coarse = ARA.fit_bayes(
        *AT_END[:2], c=AT_END[2], m=1, priors=PROPER, points=5
    )
    assert coarse.diagnostics["points_per_dim"][0] >= 21
    fine = ARA.fit_bayes(
        *AT_END[:2], c=AT_END[2], m=1, priors=PROPER, points=241
    )
    error = coarse.diagnostics["integration_error"]
    for key, value in coarse.repair_mass(0.05).items():
        assert abs(value - fine.repair_mass(0.05)[key]) <= error
    width = np.diff(fine.param_cri("rho"))[0]
    assert np.all(
        np.abs(coarse.param_cri("rho") - fine.param_cri("rho"))
        <= error * width
    )


def test_a_refinement_past_the_points_budget_goes_to_the_worse_axis():
    """Where both axes would grow past ``POINTS_MAX``, the axis whose
    own shift moved the summaries most takes the points first. Before,
    the slices doubled first (their shift moved the summaries by 0.51%
    of the 95% width, just past half the allowance) and left the points
    across the slices (2.5 times as far off) no room to grow, so a fit
    was refused that a lattice of 121 slices of 47 x 47 points holds to
    its tolerance (a Kijima I fit of 16 failures with ``q`` near 0)."""
    from surpyval.recurrent.renewal.bayes import POINTS_MAX, _Lattices

    lattice = _Lattices.__new__(_Lattices)
    lattice.ns, lattice.mz, lattice.k = 121, 37, 2
    lattice.ns_max, lattice.mz_max = 481, 61
    ns, mz = lattice.refined(0.0051, 0.0125, 0.005)
    assert (ns, mz) == (121, 47)
    assert ns * mz**2 <= POINTS_MAX
    # the slices the worse: they grow first, as before
    assert lattice.refined(0.0125, 0.0051, 0.005)[0] == 241


# -- the expected count, averaged over the posterior --------------------


class _Cloud:
    """20,000 points of a posterior, their weights uneven: the life's
    parameters on a long bent ridge, along which its cumulative hazard at 20
    stays about 3."""

    def __init__(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=(20_000, 3))
        r = stats.norm.cdf(z[:, 0])
        beta = np.exp(0.4 * z[:, 1])
        alpha = 20.0 / (3.0 * np.exp(0.3 * z[:, 2])) ** (1.0 / beta)
        self.points = np.column_stack([r, alpha, beta])
        w = rng.gamma(1.0, size=len(z))
        self.weights = w / w.sum()


def test_the_average_is_that_over_every_point(at_end):
    # A count that is quick to find at every point, for the check
    cloud, times = _Cloud(), np.array([2.0, 10.0, 30.0])

    def solve(theta):
        r, alpha, beta = theta
        return (times / alpha) ** beta * (0.3 + r**beta)

    truth = cloud.weights @ np.array([solve(t) for t in cloud.points])
    points = _posterior_counts.Points(at_end.target, cloud, 30.0)
    asked = []

    def counted(theta):
        asked.append(theta)
        return solve(theta)

    for seed in (0, 1):
        asked.clear()
        found, error = _posterior_counts.average(points, counted, 3, seed)
        assert error <= _posterior_counts.TOL
        np.testing.assert_allclose(found, truth, rtol=4 * error)
        assert len(asked) <= _posterior_counts.MOST + _posterior_counts.MORE


@pytest.mark.parametrize("name", ["ARA 1", "ARA 2", "Kijima I", "ARI 1", "G1"])
def test_mcf_is_the_average_of_simulated_systems(name):
    fit = {
        "ARA 1": lambda: ARA.fit_bayes(*AT_END[:2], c=AT_END[2]),
        "ARA 2": lambda: ARA.fit_bayes(*INSIDE[:2], c=INSIDE[2], m=2),
        "Kijima I": lambda: GeneralizedRenewal.fit_bayes(
            *INSIDE[:2], c=INSIDE[2]
        ),
        "ARI 1": lambda: ARI.fit_bayes(*INSIDE[:2], c=INSIDE[2]),
        # (its gaps cannot shrink: the mean would be infinite)
        "G1": lambda: GeneralizedOneRenewal.fit_bayes(
            *INSIDE[:2], c=INSIDE[2], priors={"q": sp.prior.uniform(0, 1)}
        ),
    }[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit()
    x = np.array([5.0, 20.0, 60.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = model.mcf(x)
    drawn = model.count(x, age=[0.0], draws=4000, random_state=2, items=1)
    assert drawn.draws == 4000
    assert np.all(np.abs(found - drawn.mean) < 4 * drawn.mean_se)


def test_mcf_options_and_shapes(at_end):
    x = np.array([[20.0, -1.0, np.nan], [0.0, np.inf, 5.0]])
    found = at_end.mcf(x)
    assert found.shape == (2, 3) and np.isnan(found[0, 2])
    assert found[0, 1] == found[1, 0] == 0 and found[1, 1] == np.inf
    assert 0 < found[1, 2] < found[0, 0]
    assert at_end.mcf([]).shape == (0,)
    # Given a size or a seed it simulates
    drawn = at_end.mcf([5.0, 20.0], draws=500, items=2)
    assert np.array_equal(
        drawn, at_end.mcf([5.0, 20.0], draws=500, items=2, random_state=0)
    )
    assert not np.array_equal(drawn, found[[1, 0], [2, 0]])
    assert at_end._simulated_sizes(None, None) == (10_000, 1)
    assert at_end._simulated_sizes(400, None) == (400, 25)
    assert at_end._simulated_sizes(None, 20) == (500, 20)
    assert at_end._simulated_sizes(3, 7) == (3, 7)
    with pytest.raises(ValueError, match="takes no draws"):
        at_end.mcf(5.0, method="exact", draws=10)
    with pytest.raises(ValueError, match="'method' must be one of"):
        at_end.mcf(5.0, method="corrected")
    with pytest.raises(ValueError, match="items must be a whole number"):
        at_end.mcf(5.0, items=0)


def test_an_average_that_is_not_found_is_simulated(at_end, monkeypatch):
    def unsettled(*args):
        raise NotResolved

    monkeypatch.setattr(_posterior_counts, "count_at", unsettled)
    with pytest.warns(UserWarning, match="simulated instead, with 10000"):
        found = at_end.mcf([5.0, 20.0])
    assert np.array_equal(found, at_end.mcf([5.0, 20.0], random_state=0))
    with pytest.raises(ValueError, match="method='simulation'"):
        at_end.mcf([5.0, 20.0], method="exact")


# -- infinitely many failures --------------------


def test_a_posterior_that_lets_failures_pile_up():
    # Gaps that shrink under a wear-out life: Kijima II with q above 1
    x = np.array([8.0, 13.0, 16.0, 18.0, 19.0, 7.0, 13.0, 17.0, 19.0])
    i, c = np.repeat([1, 2], [5, 4]), np.array([0, 0, 0, 0, 1, 0, 0, 0, 1])
    life = {
        "alpha": sp.LogNormal.from_params([np.log(10.0), 0.2]),
        "beta": sp.LogNormal.from_params([np.log(3.0), 0.1]),
    }
    model = GeneralizedRenewal.fit_bayes(x, i, c=c, kijima="ii", priors=life)
    assert model.posterior.weights[model.posterior.points[:, 0] > 1].sum() > 0
    with pytest.warns(UserWarning, match="some of the posterior") as caught:
        found = model.mcf([0.0, 5.0, 25.0])
    assert found[0] == 0 and np.all(found[1:] == np.inf)
    said = str(caught[0].message)
    assert "is above 1" in said and "infinite at 2 of the times" in said
    new = model.count([5.0, 25.0], age=[0.0])
    assert f"{new.finite_mean[1]:.4g}" in said
    assert np.all(new.mean == np.inf) and np.all(new.unit_means == np.inf)
    assert np.all(np.isfinite(new.finite_mean)) and 0 < new.infinite[1] < 1
    chance = new.pmf(np.arange(1000)).sum(axis=1)
    np.testing.assert_allclose(chance, 1 - new.infinite, atol=1e-12)
    assert new.quantile(1 - 0.5 * new.infinite[1])[1] == np.inf
    assert "if finite" in repr(new) and "P(infinitely many)" in repr(new)
    # A prior that rules it out makes the expected number finite
    model = GeneralizedRenewal.fit_bayes(
        x, i, c=c, kijima="ii", priors={**life, "q": sp.prior.uniform(0, 1)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(model.mcf(25.0))
    after = model.count(5.0, draws=100)
    assert np.isfinite(after.mean) and after.mean == after.finite_mean
    assert after.infinite == 0 and "finite" not in repr(after)


def test_the_count_of_futures_that_ran_away():
    totals = np.array([[1.0, 2.0], [np.inf, 3.0], [np.inf, np.inf]])
    count = SimulatedCount(totals, np.array([np.inf]), 5.0)
    assert count.mean == np.inf == count.sd and count.finite_mean == 2.0
    assert count.infinite == 0.5 and count.cdf(3) == 0.5
    assert count.cdf(100) == 0.5 and count.cdf(np.inf) == 1.0
    assert count.quantile([0.5, 0.6]).tolist() == [3.0, np.inf]
    every = SimulatedCount(np.full((3, 2), np.inf), np.array([np.inf]), 5.0)
    assert every.infinite == 1 and np.isnan(every.finite_mean)
    assert every.quantile(0.01) == np.inf and every.pmf(0) == 0
    assert "mean inf, 90%" in repr(every)


@pytest.mark.parametrize("tails", [[], [(-1.0, 1.0)]])
def test_slices_that_their_check_does_not_see_are_not_passed(tails):
    # A ridge narrower than a cell: the first lattice has a line of points on
    # it, and the second, half a cell away, none. Their summaries, a number
    # and none, were taken for equal, an error of 0
    from surpyval.bayes.engines.grid import GridError, lattice_quantile
    from surpyval.recurrent.renewal.bayes import sliced_grid

    def work(u):
        u = np.atleast_2d(u)
        on_it = np.abs(u[:, 1]) < 1e-3
        return np.where(on_it, -0.5 * np.sum(u**2, axis=1), -np.inf)

    def summary(u, w, shape):
        return lattice_quantile(u, w, [0.025, 0.5, 0.975], shape).T

    with pytest.raises(GridError, match="one has no point in the posterior"):
        sliced_grid(work, [np.zeros(2)], summary, tails=tails)

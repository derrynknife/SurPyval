"""``CoxPH.fit_bayes``: the Cox model with a piecewise-constant baseline
and gamma priors on its heights (:mod:`surpyval.bayes.cox`).

The rules were fixed before the first run, with the seeds (470001 on)
and sizes.

The partial-likelihood limit (ties; delayed entry; strata), with the
default grid, no prior on the heights and ``tie_method="breslow"``
(Efron's, the default since issue 1644, are in
``test_cox_bayes_efron.py``):

- the marginal log-likelihood of the coefficients less ``CoxPH``'s
  partial log-likelihood with Breslow's ties is the same number at five
  coefficient vectors, to 1e-9 (an identity);
- with ``Normal(0, 1000)`` priors on the coefficients the posterior's
  peak is ``CoxPH.fit(..., tie_method="breslow")``'s estimate to 1e-5,
  and the Laplace normal's covariance is that fit's ``covariance()`` to
  a relative 1e-4 (the curvature is taken by finite differences);
- the baseline's posterior mean given the coefficients, at the Cox
  estimate, is Breslow's cumulative hazard at every time of the Cox
  fit's baseline, to a relative 1e-10 (an identity).

The exact posterior on tiny data (one coefficient, three intervals, a
proper gamma process on the heights), by brute force: the joint posterior
of the coefficient and the three heights on a 161 x 61 x 61 x 61 lattice
(Simpson's rule, the heights on their logs), from a likelihood written
row by row:

- the marginal likelihood of the coefficient against the lattice's (the
  heights summed out), as a difference of logs constant to 1e-4;
- the coefficient's posterior mean, median and 95% interval within 0.01
  of its posterior standard deviation (the grid engine is exact to its
  integration error);
- the mean of the second height and of ``sf`` at a time and a covariate
  within 0.08 of their posterior standard deviations, and the ends of
  their 95% intervals within 0.25 of them. These come from 4,096 joint
  draws: a mean's Monte Carlo standard error is 1 / 64 of a standard
  deviation and a 2.5% point's about 0.04 of one, so the tolerances are
  five and six of them.

Units: the times multiplied by 1,000, or a constant added to a
covariate, moves no coefficient, prediction or interval by more than a
relative 1e-6.

Scales (added after a review of a sibling fit; the rule fixed before its
first run): with the times multiplied by 1e-3 or 1e3, or a covariate by
1 / 731 or 731, on the grid engine (two coefficients) and on the Laplace
engine (four), the coefficients (times the covariate's factor), ``sf``,
its credible interval and a quantile's (over the time's factor) are
those of the fit as given to a relative 1e-6, the Laplace normal's
covariance scales by the factors to a relative 1e-4 and its Pareto k
moves by less than 0.05; and each refusal (a flat prior where the
partial likelihood has no maximum, a column the data do not determine,
cuts past the data with no prior) refuses at every scale, while the
default prior fits the separated data at every scale. Every draw is in
the model's support: finite coefficients, and cumulative hazards that
start at 0 and never fall.

After the review of the pull request (rules fixed before their first
run): ``sf`` and ``baseline()["H0"]`` are closed forms given the
coefficients, averaged over the grid's own points, so on the tiny data
they are within 0.01 of a posterior standard deviation of the lattice's
(not 0.08); and a stratum's results do not depend on the other strata's
labels or order, intervals included. That rule was first written as a
relative 1e-9 and failed at 2.4e-9: the strata's order changes the
order of a sum in the likelihood, which moves the grid's posterior of
the coefficients by 1e-10 and its draws by 8e-9. It is now the 1e-6 of
this file's other invariances (the fault it guards against, a stream
of draws keyed by a stratum's position, moved the numbers by 3%), with
the streams' keys compared exactly.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import surpyval as sp
from surpyval.bayes import BayesianCox, BayesianResult
from surpyval.bayes.engines.grid import weighted_quantile
from surpyval.tests._helpers import KS_BAND_20000

WIDE = sp.Normal.from_params([0.0, 1000.0])


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def tied_data(n=80, seed=470001):
    """Times rounded up to whole numbers (heavy ties), 30% censored at
    random times."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    life = rng.exponential(8.0 * np.exp(-0.6 * Z[:, 0] + 0.3 * Z[:, 1]))
    cens = rng.exponential(20.0, n)
    x = np.ceil(np.minimum(life, cens))
    return dict(x=x, Z=Z, c=(cens < life).astype(int))


def entry_data(n=90, seed=470002):
    """Continuous times, 40% of the units entering late, censoring."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    life = rng.weibull(1.4, n) * 10.0 * np.exp(-0.5 * Z[:, 0])
    tl = np.where(rng.random(n) < 0.4, rng.uniform(0.0, 6.0, n), 0.0)
    seen = life > tl
    cens = tl + rng.exponential(15.0, n)
    x = np.minimum(life, cens)
    return dict(
        x=x[seen],
        Z=Z[seen],
        c=(cens < life).astype(int)[seen],
        tl=tl[seen],
    )


def strata_data(n=100, seed=470003):
    """Three strata with different baselines, tied times and counts."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    strata = rng.choice(["a", "b", "c"], n)
    scale = np.select([strata == "a", strata == "b"], [5.0, 12.0], 25.0)
    life = rng.exponential(scale * np.exp(-0.4 * Z[:, 0] - 0.4 * Z[:, 1]))
    x = np.ceil(2 * np.minimum(life, 30.0)) / 2
    return dict(
        x=x,
        Z=Z,
        c=(life > 30.0).astype(int),
        n=rng.integers(1, 3, n).astype(float),
        strata=strata,
    )


LIMIT = {"ties": tied_data, "delayed entry": entry_data, "strata": strata_data}


def _cox(d):
    return sp.CoxPH.fit(
        d["x"],
        d["Z"],
        d.get("c"),
        d.get("n"),
        tl=d.get("tl"),
        strata=d.get("strata"),
        tie_method="breslow",
    )


def _bayes(d, **kw):
    return quietly(
        sp.CoxPH.fit_bayes,
        d["x"],
        d["Z"],
        d.get("c"),
        d.get("n"),
        d.get("tl"),
        strata=d.get("strata"),
        **kw,
    )


# ---------------------------------------------------------------------------
# 1. The partial-likelihood limit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(LIMIT))
def test_marginal_likelihood_is_breslows_partial_likelihood(name):
    d = LIMIT[name]()
    cox = _cox(d)
    target = _bayes(d, tie_method="breslow").target
    rng = np.random.default_rng(470010)
    at = np.vstack([cox.params, rng.normal(0.0, 0.7, size=(4, 2))])
    partial = np.array([-float(cox.neg_ll_of(b)) for b in at])
    gap = target.log_lik(at) - partial
    assert np.ptp(gap) < 1e-9, gap


@pytest.mark.parametrize("name", sorted(LIMIT))
def test_posterior_peak_and_curvature_are_the_cox_fits(name):
    d = LIMIT[name]()
    cox = _cox(d)
    wide = {"coef_0": WIDE, "coef_1": WIDE}
    model = _bayes(d, priors=wide, method="laplace", tie_method="breslow")
    assert model.method == "laplace"
    mode = np.asarray(model.diagnostics["mode"])
    assert np.max(np.abs(mode - cox.params)) < 1e-5, (mode, cox.params)
    cov = np.asarray(model.posterior.normal["cov"])
    assert np.allclose(cov, cox.covariance(), rtol=1e-4, atol=0), (
        cov,
        cox.covariance(),
    )
    # (and the grid's exact posterior has its median there too, to the
    # skewness of the partial likelihood: within a tenth of a standard
    # error)
    exact = _bayes(d, priors=wide, tie_method="breslow")
    assert exact.method == "grid"
    se = np.sqrt(np.diag(cox.covariance()))
    assert np.all(np.abs(exact.params - cox.params) < 0.1 * se)


@pytest.mark.parametrize("name", sorted(LIMIT))
def test_baseline_given_the_coefficients_is_breslows(name):
    d = LIMIT[name]()
    cox = _cox(d)
    point = _bayes(d, tie_method="breslow").target.with_params(cox.params)
    zero = np.zeros((1, 2))
    if cox.is_stratified:
        for label in cox.strata_labels:
            base = cox.strata_baselines[label]
            ours = point.Hf(base["x"], zero, stratum=label)
            assert np.allclose(ours, base["H0"], rtol=1e-10, atol=0)
    else:
        ours = point.Hf(cox.x, zero)
        assert np.allclose(ours, cox.H0, rtol=1e-10, atol=0)


def test_default_grid_is_every_distinct_time():
    d = entry_data()
    model = _bayes(d)
    cuts = model.target.strata[0].cuts
    times = np.unique(np.concatenate([[0.0], d["x"], d["tl"]]))
    assert np.array_equal(cuts, times)
    # an interval with no failure has height 0 at every draw
    s = model.target.strata[0]
    steps = np.diff(model._joint()["cum"][0], axis=1)
    assert np.all(steps[:, s.d == 0] == 0)
    assert np.all(steps[:, s.d > 0] > 0)


# ---------------------------------------------------------------------------
# 2. The exact posterior on tiny data, by brute force
# ---------------------------------------------------------------------------
TINY = dict(
    x=np.array([0.7, 1.4, 1.9, 2.6, 3.1, 3.8, 4.4, 5.0]),
    c=np.array([0, 0, 1, 0, 0, 1, 0, 1]),
    z=np.array([0.5, -1.0, 0.2, 1.3, -0.4, 0.9, -1.5, 0.1]),
    tl=np.array([0.0, 0.0, 0.5, 0.0, 1.2, 0.0, 2.2, 0.0]),
    cuts=np.array([0.0, 1.5, 3.0, 5.0]),
)
TINY_STRENGTH = 2.0
TINY_PRIOR = (0.3, 0.8)  # the coefficient's Normal(mean, sd)


def _tiny_guess(t):
    """The guess of the baseline's cumulative hazard: a Weibull's."""
    return (np.asarray(t, dtype=float) / 4.0) ** 1.3


def _brute_force():
    """The joint posterior of the coefficient and the three heights on a
    lattice, from the rows' own likelihood: ``(beta, heights, weights)``
    with the weights of shape ``(161, 61, 61, 61)``."""
    d = TINY
    cuts = d["cuts"]
    widths = np.diff(cuts)
    a = TINY_STRENGTH * np.diff(_tiny_guess(cuts))
    b = TINY_STRENGTH * widths
    beta = np.linspace(-3.2, 3.8, 161)
    # each height on its log, over the bulk of its prior and far beyond
    # the data's reach
    logs = [np.linspace(-9.0, 2.5, 61) for _ in range(3)]
    lam = [np.exp(u) for u in logs]
    B = beta[:, None, None, None]
    L = [
        lam[0][None, :, None, None],
        lam[1][None, None, :, None],
        lam[2][None, None, None, :],
    ]
    logp = stats.norm.logpdf(B, *TINY_PRIOR) + np.zeros((161, 61, 61, 61))
    for j in range(3):
        # the height's gamma prior, on its log (the Jacobian is lam)
        logp = logp + stats.gamma.logpdf(L[j], a[j], scale=1 / b[j])
        logp = logp + np.log(L[j])
    for i in range(len(d["x"])):
        risk = np.exp(B * d["z"][i])
        for j in range(3):
            lo = max(cuts[j], d["tl"][i])
            hi = min(cuts[j + 1], d["x"][i])
            if hi > lo:
                logp = logp - risk * L[j] * (hi - lo)
            if d["c"][i] == 0 and cuts[j] < d["x"][i] <= cuts[j + 1]:
                logp = logp + np.log(L[j]) + B * d["z"][i]
    w = np.exp(logp - logp.max())
    for axis, grid in enumerate([beta] + logs):
        simpson = integrate.simpson(np.eye(grid.size), x=grid, axis=1)
        shape = [1, 1, 1, 1]
        shape[axis] = grid.size
        w = w * simpson.reshape(shape)
    return beta, lam, w, logp


def _summary(values, weights):
    """Mean, standard deviation, 2.5%, 50% and 97.5% points."""
    v, w = np.ravel(values), np.ravel(weights)
    w = w / w.sum()
    mean = float(w @ v)
    sd = float(np.sqrt(w @ (v - mean) ** 2))
    order = np.argsort(v)
    # (each lattice point holds its cell's mass: half of it is below
    # the point)
    cdf = np.cumsum(w[order]) - 0.5 * w[order]
    q = np.interp([0.025, 0.5, 0.975], cdf, v[order])
    return mean, sd, q


@pytest.fixture(scope="module")
def tiny():
    d = TINY
    model = quietly(
        sp.CoxPH.fit_bayes,
        d["x"],
        d["z"][:, None],
        d["c"],
        tl=d["tl"],
        priors={"coef_0": sp.Normal.from_params(list(TINY_PRIOR))},
        breakpoints=d["cuts"][1:],
        baseline_prior=_tiny_guess,
        baseline_strength=TINY_STRENGTH,
    )
    return model, _brute_force()


def test_tiny_marginal_likelihood_against_brute_force(tiny):
    model, (beta, lam, w, logp) = tiny
    # the lattice's marginal of the coefficient: the heights summed out
    marginal = np.log(w.sum(axis=(1, 2, 3))) + logp.max()
    prior = stats.norm.logpdf(beta, *TINY_PRIOR)
    simpson = integrate.simpson(np.eye(beta.size), x=beta, axis=1)
    ours = model.target.log_lik(beta[:, None]) + prior + np.log(simpson)
    keep = np.abs(beta - 0.3) < 2.0
    gap = (ours - marginal)[keep]
    assert np.ptp(gap) < 1e-4, np.ptp(gap)
    assert model.method == "grid"
    # every prior is proper here: the evidence is the lattice's total
    total = np.log(w.sum()) + logp.max()
    assert abs(model.log_evidence - total) < 1e-3, (model.log_evidence, total)


def test_tiny_coefficient_against_brute_force(tiny):
    model, (beta, lam, w, _) = tiny
    wb = w.sum(axis=(1, 2, 3))
    mean, sd, q = _summary(beta, wb)
    lo, hi = model.param_cri("coef_0")
    assert abs(model.posterior.mean("coef_0") - mean) < 0.01 * sd
    assert abs(model.params[0] - q[1]) < 0.01 * sd
    assert abs(lo - q[0]) < 0.01 * sd and abs(hi - q[2]) < 0.01 * sd


def test_tiny_height_and_survival_against_brute_force(tiny):
    model, (beta, lam, w, _) = tiny
    # the second height, for a unit at covariates of 0
    mean, sd, q = _summary(lam[1], w.sum(axis=(0, 1, 3)))
    values, weights = model.function_draws(lambda m: m.hf(2.0, [[0.0]]))
    assert abs(float(weights @ values) - mean) < 0.08 * sd
    lo, hi = model.function_cri(lambda m: m.hf(2.0, [[0.0]]))
    assert abs(lo - q[0]) < 0.25 * sd and abs(hi - q[2]) < 0.25 * sd
    # sf at t = 4 for a unit at z = 0.8: in the third interval
    t, z = 4.0, 0.8
    B = beta[:, None, None, None]
    H = (
        1.5 * lam[0][None, :, None, None]
        + 1.5 * lam[1][None, None, :, None]
        + 1.0 * lam[2][None, None, None, :]
    )
    sf = np.exp(-np.exp(B * z) * H)
    mean, sd, q = _summary(sf, w)
    assert abs(model.sf(t, [[z]]) - mean) < 0.01 * sd
    lo, hi = model.cri(t, [[z]])
    assert abs(lo - q[0]) < 0.25 * sd and abs(hi - q[2]) < 0.25 * sd
    # and the baseline's cumulative hazard at the last cut
    # (the intervals are 1.5, 1.5 and 2 long)
    last = (H + 1.0 * lam[2][None, None, None, :])[0]
    mean, sd, q = _summary(last, w.sum(axis=0))
    base = model.baseline()
    assert abs(base["H0"][-1] - mean) < 0.01 * sd
    assert abs(base["lower"][-1] - q[0]) < 0.25 * sd
    assert abs(base["upper"][-1] - q[2]) < 0.25 * sd


# ---------------------------------------------------------------------------
# 5. Units, counts, order
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def entry_fit():
    d = entry_data()
    return d, _bayes(d)


def _read(model, t, Z, **kw):
    return np.concatenate(
        [
            model.params,
            np.ravel(model.sf(t, Z, **kw)),
            np.ravel(model.cri(t, Z, **kw)),
            np.ravel(model.cri(t, Z, on="Hf", **kw)),
        ]
    )


def test_time_unit_does_not_matter(entry_fit):
    d, model = entry_fit
    t = np.array([1.0, 3.0, 8.0])
    Z = [[0.4, -0.2]]
    scaled = dict(d, x=d["x"] * 1000.0, tl=d["tl"] * 1000.0)
    other = _bayes(scaled)
    assert np.allclose(
        _read(other, t * 1000.0, Z), _read(model, t, Z), rtol=1e-6, atol=0
    )
    q, q_other = model.qf(0.3, Z), other.qf(0.3, Z)
    assert np.isclose(q_other, 1000.0 * q, rtol=1e-6)
    assert np.allclose(
        other.quantile_cri(0.3, Z),
        1000.0 * model.quantile_cri(0.3, Z),
        rtol=1e-6,
    )
    assert np.allclose(
        other.baseline()["H0"], model.baseline()["H0"], rtol=1e-6
    )


def test_time_unit_does_not_matter_with_a_baseline_prior():
    d = entry_data()
    guess = sp.Weibull.from_params([12.0, 1.3])
    kw = dict(breakpoints=[2.0, 4.0, 6.0, 9.0, 14.0], baseline_strength=3.0)
    model = _bayes(d, baseline_prior=guess, **kw)
    scaled = dict(d, x=d["x"] * 1000.0, tl=d["tl"] * 1000.0)
    other = _bayes(
        scaled,
        baseline_prior=sp.Weibull.from_params([12000.0, 1.3]),
        breakpoints=[2e3, 4e3, 6e3, 9e3, 14e3],
        baseline_strength=3.0,
    )
    t, Z = np.array([1.0, 3.0, 8.0]), [[0.4, -0.2]]
    assert np.allclose(
        _read(other, t * 1000.0, Z), _read(model, t, Z), rtol=1e-6, atol=0
    )


def test_covariate_origin_does_not_matter(entry_fit):
    d, model = entry_fit
    shift = np.array([250.0, -40.0])
    other = _bayes(dict(d, Z=d["Z"] + shift))
    t = np.array([1.0, 3.0, 8.0])
    Z = np.array([[0.4, -0.2]])
    assert np.allclose(
        _read(other, t, Z + shift), _read(model, t, Z), rtol=1e-6, atol=0
    )


SCALES = [
    ("time", 1e-3),
    ("time", 1e3),
    ("covariate", 1 / 731),
    ("covariate", 731.0),
]


def _wide_data(seed=470050, n=150):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 4))
    life = rng.exponential(10.0 * np.exp(-Z @ [0.5, -0.3, 0.0, 0.2]))
    tl = np.where(np.arange(n) % 5 == 0, 0.3 * life, 0.0)
    return dict(
        x=np.minimum(life, 20.0), Z=Z, c=(life > 20.0).astype(int), tl=tl
    )


def _scaled(d, what, factor):
    out = dict(d)
    if what == "time":
        out["x"] = d["x"] * factor
        if "tl" in d:
            out["tl"] = d["tl"] * factor
    else:
        out["Z"] = d["Z"].copy()
        out["Z"][:, 0] *= factor
    return out


@pytest.mark.parametrize("what, factor", SCALES)
@pytest.mark.parametrize("engine", ["grid", "laplace"])
def test_scale_of_time_and_of_a_covariate_does_not_matter(
    engine, what, factor
):
    d = entry_data() if engine == "grid" else _wide_data()
    p = d["Z"].shape[1]
    model, other = _bayes(d), _bayes(_scaled(d, what, factor))
    assert model.method == other.method == engine
    time = factor if what == "time" else 1.0
    by = np.ones(p)
    if what == "covariate":
        by[0] = factor
    assert np.allclose(other.params * by, model.params, rtol=1e-6, atol=0)
    Z = np.full((1, p), 0.3)
    t = np.array([1.0, 3.0, 8.0])
    for f in ("sf", "cri"):
        assert np.allclose(
            getattr(other, f)(t * time, Z * by),
            getattr(model, f)(t, Z),
            rtol=1e-6,
            atol=0,
        )
    assert np.allclose(
        other.quantile_cri(0.3, Z * by) / time,
        model.quantile_cri(0.3, Z),
        rtol=1e-6,
    )
    for name in model.parameter_names:
        k = model.parameter_names.index(name)
        assert np.allclose(
            other.param_cri(name) * by[k],
            model.param_cri(name),
            rtol=1e-6,
            atol=0,
        )
    if engine == "laplace":
        a = np.asarray(model.posterior.normal["cov"])
        b = np.asarray(other.posterior.normal["cov"]) * np.outer(by, by)
        assert np.allclose(b, a, rtol=1e-4, atol=0)
        k0, k1 = (m.diagnostics["pareto_k"] for m in (model, other))
        assert abs(k0 - k1) < 0.05, (k0, k1)
    # every draw is in the model's support
    joint = other._joint()
    assert np.all(np.isfinite(joint["beta"]))
    for cum in joint["cum"]:
        assert np.all(cum[:, 0] == 0) and np.all(np.isfinite(cum))
        assert np.all(np.diff(cum, axis=1) >= 0)
    lives, _ = other.random(200, Z * by, random_state=1)
    assert np.all(lives > 0) and not np.isnan(lives).any()


@pytest.mark.parametrize("what, factor", [("as given", 1.0)] + SCALES)
def test_refusals_at_every_scale(what, factor):
    # a covariate that separates the failures: no maximum
    x = np.arange(1.0, 13.0)
    z = (x <= 6).astype(float)[:, None]
    sep = _scaled(dict(x=x, Z=z), what, factor)
    with pytest.raises(ValueError, match="flat prior"):
        _bayes(sep, priors={"coef_0": sp.prior.flat()})
    model = _bayes(sep)
    assert (
        np.isfinite(model.params[0])
        and model.params[0] * factor ** (what == "covariate") > 0
    )
    assert np.all(np.isfinite(model.param_cri("coef_0")))
    # a column the data do not determine
    d = _scaled(tied_data(), what, factor)
    twice = dict(d, Z=np.c_[d["Z"], 2.0 * d["Z"][:, 0]])
    with pytest.raises(ValueError, match="do not determine"):
        _bayes(twice)
    # cuts past the data with no prior on the baseline
    last = float(d["x"].max())
    with pytest.raises(ValueError, match="baseline_prior"):
        _bayes(d, breakpoints=[0.5 * last, 2.0 * last])
    with pytest.raises(ValueError, match="positive times"):
        _bayes(dict(d, x=d["x"] - d["x"].max()))


def test_counts_are_repetition_and_order_does_not_matter():
    d = strata_data()
    model = _bayes(d)
    rep = d["n"].astype(int)
    rows = np.repeat(np.arange(len(rep)), rep)
    order = np.random.default_rng(470020).permutation(len(rows))
    rows = rows[order]
    other = _bayes(
        dict(
            x=d["x"][rows],
            Z=d["Z"][rows],
            c=d["c"][rows],
            strata=d["strata"][rows],
        )
    )
    t, Z = np.array([1.0, 4.0]), [[0.2, 0.1]]
    for label in "abc":
        assert np.allclose(
            _read(other, t, Z, stratum=label),
            _read(model, t, Z, stratum=label),
            rtol=1e-6,
            atol=0,
        )


# ---------------------------------------------------------------------------
# Outside the grid, shapes, quantiles
# ---------------------------------------------------------------------------
def test_before_the_start_and_after_the_last_cut(entry_fit):
    d, model = entry_fit
    last = float(np.max(d["x"]))
    Z = [[0.0, 0.0]]
    assert model.sf(0.0, Z) == 1.0 and model.sf(-5.0, Z) == 1.0
    assert model.ff(0.0, Z) == 0.0 and model.Hf(0.0, Z) == 0.0
    assert np.all(model.cri(0.0, Z) == 1.0)
    assert np.isfinite(model.sf(last, Z))
    assert np.all(np.isfinite(model.cri(last, Z)))
    # after the last cut every function holds its value there (the
    # maintainer's decision, 8 Dec 2026, as CoxPH.fit); a missing time
    # is nan
    beyond = np.nextafter(last, np.inf)
    for t in (beyond, 10 * last, np.inf):
        for f in (model.sf, model.ff, model.Hf):
            assert f(t, Z) == f(last, Z)
        for on in ("sf", "ff", "Hf"):
            assert np.array_equal(
                model.cri(t, Z, on=on), model.cri(last, Z, on=on)
            )
    for f in (model.sf, model.ff, model.Hf):
        assert np.isnan(f(np.nan, Z))
    assert np.all(np.isnan(model.cri(np.nan, Z)))
    point = model.at_params()
    assert point.sf(beyond, Z) == point.sf(last, Z) and point.sf(0.0, Z) == 1.0
    # a quantile the grid does not reach
    assert np.isnan(model.qf(1.0 - 1e-12, [[-6.0, 0.0]]))
    lives, _ = model.random(400, [[-6.0, 0.0]], random_state=1)
    assert np.isinf(lives).any() and np.all(lives[np.isfinite(lives)] <= last)


def _after(last):
    """The last time, then four times after it."""
    return np.r_[
        last, np.nextafter(last, np.inf), 1.5 * last, 10 * last, 1e6 * last
    ]


def _held(values):
    """Each column after the first is the first, exactly (one call's
    values: a scalar call sums the coefficient points in another order,
    which moves the last bit)."""
    values = np.asarray(values)
    assert np.all(np.isfinite(values[..., 0]))
    return bool(np.all(values == values[..., :1]))


def _held_cri(model, times, Z, on, **kw):
    ends = model.cri(times, Z, on=on, **kw)
    assert np.all(np.isfinite(ends[0])) and ends[0, 0] < ends[0, 1]
    return bool(np.all(ends == ends[:1]))


def test_held_after_the_last_time_as_coxph(entry_fit):
    """After the last observed time every prediction, every draw and
    both ends of every credible interval hold their value at that time,
    exactly, as CoxPH.fit's do (the maintainer's decision, 8 Dec 2026).
    """
    d, model = entry_fit
    last = float(np.max(d["x"]))
    times = _after(last)
    cox = _cox(d)
    for Z in ([[0.0, 0.0]], [[0.7, -1.2]], [[-2.0, 1.5]]):
        for f in ("sf", "ff", "Hf"):
            assert _held(getattr(model, f)(times, Z)), f
            # CoxPH.fit holds from the same time
            assert _held(np.ravel(getattr(cox, f)(times, Z))), f
            assert _held_cri(model, times, Z, f), f
            for bound in ("lower", "upper"):
                assert _held(model.cri(times, Z, on=f, bound=bound))
        # and the held value is the value at the last time
        assert np.isclose(
            model.sf(times, Z)[-1], model.sf(last, Z), rtol=1e-14, atol=0
        )
    # on the grid of rows by times
    rows = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert _held(model.sf(times, rows, grid=True))
    # every draw, and the plain model at a point, holds too
    for point in [model.at_params()] + model.draw_models(5, random_state=4):
        for f in ("sf", "ff", "Hf"):
            assert _held(getattr(point, f)(times, [[0.3, 0.1]])), f
        # the hazard of the held Hf is 0 after the last time (the
        # maintainer's decision, 9 Dec 2026)
        hazard = point.hf(times, [[0.3, 0.1]])
        assert hazard[0] > 0 and np.all(hazard[1:] == 0.0)
    values, _ = model.function_draws(lambda m: m.sf(times, [[0.0, 0.0]]))
    assert _held(values)
    ends = model.function_cri(lambda m: m.sf(times, [[0.0, 0.0]]))
    assert ends.shape == (times.size, 2) and _held(ends.T)
    # a quantile reached by the last time is unchanged; one not reached
    # stays nan (the curve is flat after it), and its life is inf
    p = float(model.ff(last, [[-6.0, 0.0]]))
    assert 0 < p < 1
    assert np.isnan(model.qf(min(1.0, p + 1e-3), [[-6.0, 0.0]]))
    assert model.qf(p / 2, [[-6.0, 0.0]]) <= last
    lives, _ = model.random(400, [[-6.0, 0.0]], random_state=1)
    assert np.all(np.isinf(lives) | (lives <= last))


def test_held_after_each_strata_last_time():
    """A stratified fit holds each stratum from its own last time, as
    CoxPH.fit's stratum does, and so do the interval's ends and the
    draws."""
    d = strata_data()
    model = _bayes(d)
    cox = _cox(d)
    Z = [[0.4, -0.2]]
    lasts = {}
    for label in ("a", "b", "c"):
        last = float(d["x"][d["strata"] == label].max())
        lasts[label] = last
        assert model.target.strata[model._stratum(label)].cuts[-1] == last
        times = _after(last)
        for f in ("sf", "ff", "Hf"):
            assert _held(getattr(model, f)(times, Z, stratum=label)), f
            assert _held(np.ravel(getattr(cox, f)(times, Z, stratum=label)))
            assert _held_cri(model, times, Z, f, stratum=label), f
        for point in model.draw_models(3, random_state=7):
            assert _held(point.sf(times, Z, stratum=label))
    # the strata end at different times: held in one stratum where
    # another is still moving
    early, late = min(lasts, key=lasts.get), max(lasts, key=lasts.get)
    assert lasts[early] < lasts[late]
    t = np.r_[lasts[early], 0.5 * (lasts[early] + lasts[late])]
    assert _held(model.sf(t, Z, stratum=early))
    assert not _held(model.sf(t, Z, stratum=late))


def test_held_after_the_last_cut_on_a_coarse_grid_and_with_a_prior():
    """``breakpoints`` (a number of intervals) and a ``baseline_prior``
    with cuts past the data hold after the grid's last cut too."""
    d = tied_data()
    last = float(d["x"].max())
    Z = [[0.2, -0.4]]
    coarse = _bayes(d, breakpoints=4)
    assert coarse.target.strata[0].cuts[-1] == last
    guessed = _bayes(
        d,
        breakpoints=[5.0, last + 50.0],
        baseline_prior=sp.Exponential.from_params([0.1]),
    )
    for model, end in ((coarse, last), (guessed, last + 50.0)):
        times = _after(end)
        for f in ("sf", "ff", "Hf"):
            assert _held(getattr(model, f)(times, Z)), f
            assert _held_cri(model, times, Z, f), f
        lo, hi = model.quantile_cri(0.2, Z)
        assert np.isfinite(lo) and lo < hi


def _hf_against_Hf(point, last, Z, **kw):
    """hf is 0 past the last cut and agrees with a numerical derivative
    of Hf on both sides of it: inside the last interval the interval's
    height, past it 0."""
    cuts, heights = point._baseline(kw.get("stratum"))
    assert cuts[-1] == last
    width = cuts[-1] - cuts[-2]
    step = 1e-4 * width
    inside = last - 0.5 * width
    for t, expected in ((inside, None), (last + 0.5 * width, 0.0)):
        slope = (
            float(point.Hf(t + step, Z, **kw))
            - float(point.Hf(t - step, Z, **kw))
        ) / (2 * step)
        rate = float(point.hf(t, Z, **kw))
        assert np.isclose(rate, slope, rtol=1e-6, atol=1e-12), (t, rate, slope)
        if expected is not None:
            assert rate == expected
    # inside the last interval, its height times the unit's risk
    height = heights[-1] * float(np.exp(point._risk(Z))[0])
    assert np.isclose(float(point.hf(inside, Z, **kw)), height, rtol=1e-12)
    # at the last cut, the interval it ends; past it, 0 at every time
    assert point.hf(last, Z, **kw) == point.hf(inside, Z, **kw)
    assert np.all(point.hf(_after(last)[1:], Z, **kw) == 0.0)
    assert np.isnan(point.hf(np.nan, Z, **kw))
    return heights[-1] > 0


def test_hf_is_zero_after_the_last_cut():
    """The maintainer's decision of 9 Dec 2026: Hf is held after the
    last cut, so hf, its rate, is 0 there; checked against a numerical
    derivative of Hf on both sides of the last cut, for each stratum, a
    coarse grid and breakpoints=int."""
    d = strata_data()
    model = _bayes(d)
    Z = [[0.4, -0.2]]
    positive = []
    for label in ("a", "b", "c"):
        last = float(d["x"][d["strata"] == label].max())
        for point in [model.at_params()] + model.draw_models(
            2, random_state=9
        ):
            positive.append(_hf_against_Hf(point, last, Z, stratum=label))
    t = tied_data()
    last = float(t["x"].max())
    for kw in ({"breakpoints": [3.0, 7.0, 12.0]}, {"breakpoints": 4}):
        coarse = _bayes(t, **kw)
        for point in [coarse.at_params()] + coarse.draw_models(
            2, random_state=9
        ):
            positive.append(_hf_against_Hf(point, last, [[0.2, -0.4]]))
    # not only zero heights: the coarse grids' last interval holds
    # failures
    assert sum(positive) >= 6, positive


def test_cuts_past_the_data_need_a_baseline_prior():
    d = tied_data()
    last = float(d["x"].max())
    with pytest.raises(ValueError, match="baseline_prior"):
        _bayes(d, breakpoints=[5.0, last + 50.0])
    model = _bayes(
        d,
        breakpoints=[5.0, last + 50.0],
        baseline_prior=sp.Exponential.from_params([0.1]),
    )
    Z = [[0.0, 0.0]]
    lo, hi = model.cri(last + 50.0, Z)
    assert lo < model.sf(last + 50.0, Z) < hi
    # held after the last of the cuts given, where the prior ends
    assert model.sf(last + 51.0, Z) == model.sf(last + 50.0, Z)
    assert np.array_equal(model.cri(last + 51.0, Z), [lo, hi])


def test_shapes_and_agreement_of_the_functions(entry_fit):
    d, model = entry_fit
    Z = np.array([[0.0, 0.0], [0.5, -0.5], [1.0, 1.0]])
    t = np.array([1.0, 2.0, 5.0])
    assert np.ndim(model.sf(2.0, Z[:1])) == 0
    assert model.sf(t, Z).shape == (3,)
    assert model.sf(t, Z[:1]).shape == (3,)
    assert model.sf(2.0, Z).shape == (3,)
    assert model.sf(t[:2], Z, grid=True).shape == (3, 2)
    assert model.sf([[1.0, 2.0]], Z[:1]).shape == (1, 2)
    assert model.cri(t, Z).shape == (3, 2)
    assert model.cri(t, Z, bound="lower").shape == (3,)
    assert model.quantile_cri([0.1, 0.2], Z[:1]).shape == (2, 2)
    with pytest.raises(ValueError, match="covariate rows"):
        model.sf(t[:2], Z)
    grid = model.sf(t, Z, grid=True)
    assert np.allclose(np.diag(grid), model.sf(t, Z), rtol=1e-12)
    assert np.allclose(model.ff(t, Z), 1 - model.sf(t, Z), atol=1e-14)
    assert np.allclose(model.Hf(t, Z), -np.log(model.sf(t, Z)), atol=1e-14)
    both = model.cri(t, Z)
    assert np.all(both[:, 0] < model.sf(t, Z))
    assert np.all(model.sf(t, Z) < both[:, 1])
    assert np.allclose(model.cri(t, Z, on="ff"), 1 - both[:, ::-1])
    assert np.allclose(model.cri(t, Z, on="R"), both)
    assert np.allclose(
        model.cri(t, Z, bound="lower", alpha_ci=0.025), both[:, 0]
    )
    # a missing covariate or time gives nan in its place
    out = model.sf([1.0, np.nan], [[0.0, 0.0], [0.0, 0.0]])
    assert np.isfinite(out[0]) and np.isnan(out[1])
    assert np.isnan(model.sf(1.0, [[np.nan, 0.0]]))
    with pytest.raises(ValueError, match="on must be one of"):
        model.cri(1.0, Z[:1], on="hf")


def test_one_time_for_several_rows_and_no_negative_zero(entry_fit):
    """cri takes one time for several covariate rows, as sf does (found
    in review); Hf where nothing has happened is 0.0, not -0.0."""
    _, model = entry_fit
    Z = [[0.0, 0.0], [1.0, 1.0], [-1.0, 0.5]]
    both = model.cri(5.0, Z)
    assert both.shape == (3, 2)
    for k, row in enumerate(Z):
        assert np.array_equal(both[k], model.cri(5.0, [row]))
        assert both[k, 0] < model.sf(5.0, [row]) < both[k, 1]
    assert model.cri(5.0, Z, on="Hf", bound="lower").shape == (3,)
    for value in (model.Hf(0.0, Z[:1]), model.cri(0.0, Z[:1], on="Hf")):
        assert np.all(value == 0.0) and not np.any(np.signbit(value))


def test_quantiles_invert_the_predictive(entry_fit):
    d, model = entry_fit
    Z = [[0.3, 0.3]]
    p = np.array([0.05, 0.25, 0.5])
    q = model.qf(p, Z)
    assert np.all(np.diff(q) > 0)
    assert np.allclose(model.ff(q, Z), p, atol=1e-8)
    assert model.qf(0.0, Z) == 0.0
    both = model.quantile_cri(p, Z)
    assert np.all(both[:, 0] < q) and np.all(q < both[:, 1])
    with pytest.warns(UserWarning):
        assert np.isnan(model.qf(1.5, Z))
    point = model.at_params()
    assert np.allclose(point.ff(point.qf(p, Z), Z), p, atol=1e-12)
    # the draws of random follow sf within the grid (the conformance
    # suite's band for 20,000 draws, at every draw and just before it)
    lives, rows = model.random(20_000, Z, random_state=470030)
    assert rows.shape == (20_000, 2)
    seen = np.sort(lives[np.isfinite(lives)])
    assert seen.size < lives.size and seen[-1] <= d["x"].max()
    ecdf = np.arange(1, seen.size + 1) / lives.size
    gaps = np.r_[
        np.abs(ecdf - model.ff(seen, Z)),
        np.abs(ecdf - 1 / lives.size - model.ff(np.nextafter(seen, 0), Z)),
    ]
    assert gaps.max() <= KS_BAND_20000, gaps.max()


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
def test_one_seed_rule(entry_fit):
    d, model = entry_fit
    Z = [[0.0, 0.0], [1.0, 0.0]]
    a = model.random(20, Z, random_state=3)[0]
    assert np.array_equal(a, model.random(20, Z, random_state=3)[0])
    assert not np.array_equal(a, model.random(20, Z, random_state=4)[0])
    np.random.seed(11)
    g = model.random(20, Z)[0]
    np.random.seed(11)
    assert np.array_equal(g, model.random(20, Z)[0])
    m1 = model.draw_models(4, random_state=5)
    m2 = model.draw_models(4, random_state=5)
    assert all(
        np.array_equal(u.sf(3.0, Z[:1]), v.sf(3.0, Z[:1]))
        for u, v in zip(m1, m2)
    )
    np.random.seed(12)
    g1 = [m.sf(3.0, Z[:1]) for m in model.draw_models(3)]
    np.random.seed(12)
    g2 = [m.sf(3.0, Z[:1]) for m in model.draw_models(3)]
    assert g1 == g2
    # the fit's own results do not draw: the same on every call, and on
    # a second fit
    again = _bayes(d)
    assert np.array_equal(model.cri(3.0, Z[:1]), again.cri(3.0, Z[:1]))
    assert model.sf(3.0, Z[:1]) == again.sf(3.0, Z[:1])


# ---------------------------------------------------------------------------
# Entry points and round trips
# ---------------------------------------------------------------------------
def _frame(d):
    df = pd.DataFrame(d["Z"], columns=["load", "temp"])
    for k in ("x", "c", "n", "tl", "strata"):
        if k in d:
            df[k] = d[k]
    return df


@pytest.mark.parametrize("name", sorted(LIMIT))
def test_entry_points_agree(name):
    d = LIMIT[name]()
    model = _bayes(d)
    df = _frame(d)
    cols = dict(
        x_col="x",
        c_col="c",
        n_col="n" if "n" in d else None,
        tl_col="tl" if "tl" in d else None,
        strata_col="strata" if "strata" in d else None,
    )
    by_cols = quietly(
        sp.CoxPH.fit_bayes_from_df, df, Z_cols=["load", "temp"], **cols
    )
    by_formula = quietly(
        sp.CoxPH.fit_bayes_from_df, df, formula="load + temp", **cols
    )
    kw = {"stratum": "b"} if "strata" in d else {}
    row = pd.DataFrame({"load": [0.3], "temp": [-0.1]})
    for other in (by_cols, by_formula):
        assert isinstance(other, BayesianCox)
        assert other.parameter_names == ["load", "temp"]
        assert np.allclose(other.params, model.params, rtol=1e-9)
        assert np.allclose(
            other.cri(4.0, row, **kw),
            model.cri(4.0, [[0.3, -0.1]], **kw),
            rtol=1e-9,
        )
    # a prior by the column's name
    named = quietly(
        sp.CoxPH.fit_bayes_from_df,
        df,
        Z_cols=["load", "temp"],
        priors={"load": sp.Normal.from_params([0.0, 0.05])},
        **cols,
    )
    assert abs(named.params[0]) < abs(model.params[0])
    assert "load" not in named.default_priors
    assert "temp" in named.default_priors


def test_surpyval_data_and_named_covariates():
    d = tied_data()
    Z = pd.DataFrame(d["Z"], columns=["load", "temp"])
    model = quietly(sp.CoxPH.fit_bayes, d["x"], Z, d["c"])
    assert model.parameter_names == ["load", "temp"]
    plain = _bayes(d)
    assert np.allclose(model.params, plain.params, rtol=1e-9)
    row = pd.DataFrame({"temp": [0.1], "load": [0.3]})
    assert np.isclose(model.sf(3.0, row), plain.sf(3.0, [[0.3, 0.1]]))
    with pytest.raises(ValueError):
        model.sf(3.0, [[0.3, 0.1, 0.2]])


@pytest.mark.parametrize("name", sorted(LIMIT))
def test_round_trips(name):
    d = LIMIT[name]()
    model = _bayes(
        d,
        baseline_prior=(
            sp.Weibull.from_params([10.0, 1.2]) if name == "ties" else None
        ),
    )
    kw = {"stratum": "b"} if "strata" in d else {}
    t, Z = np.array([1.0, 4.0]), [[0.3, -0.1]]
    text = json.dumps(model.to_dict(), allow_nan=False)
    for again in (
        sp.from_dict(json.loads(text)),
        BayesianCox.from_dict(json.loads(text)),
        pickle.loads(pickle.dumps(model)),
    ):
        assert isinstance(again, BayesianCox)
        assert np.array_equal(again.params, model.params)
        assert np.array_equal(again.sf(t, Z, **kw), model.sf(t, Z, **kw))
        assert np.array_equal(again.cri(t, Z, **kw), model.cri(t, Z, **kw))
        assert np.array_equal(
            again.quantile_cri(0.2, Z, **kw), model.quantile_cri(0.2, Z, **kw)
        )
        assert again.summary() == model.summary()
        assert again.is_stratified == model.is_stratified
    with pytest.raises(ValueError):
        sp.bayes.BayesianRegression.from_dict(model.to_dict())


def test_the_result_is_a_bayesian_result(entry_fit):
    d, model = entry_fit
    assert isinstance(model, BayesianResult)
    assert model.kind == "Proportional Hazard"
    assert set(model.default_priors) == {"coef_0", "coef_1"}
    assert model.diagnostics["baseline_draws"] == 4096
    assert np.isnan(model.log_evidence)
    text = model.summary()
    assert "Cox proportional hazards: Bayesian fit" in text
    assert "a cut at every distinct time in the data" in text
    assert "flat on the log of each height" in text
    assert "coef_0" in repr(model)
    table = model.compare().table
    assert set(table) == {"coef_0", "coef_1"}
    assert np.isclose(table["coef_0"]["mle"], model.mle.params[0])
    report = model.diagnose()
    assert report.ok and len(report.checks) == 2
    hr = model.hazard_ratios()
    lo, hi = model.param_cri("coef_0")
    assert np.allclose(hr["coef_0"], np.exp([model.params[0], lo, hi]))
    assert model.probability(lambda m: m.params[0] > 0) > 0.9
    draws = model.posterior.draws(50, random_state=1)
    assert draws.shape == (50, 2)


def test_priors_on_the_coefficients(entry_fit):
    d, model = entry_fit
    tight = _bayes(d, priors={"coef_0": sp.Normal.from_params([2.0, 0.05])})
    assert abs(tight.params[0] - 2.0) < 0.15
    held = _bayes(d, priors={"coef_1": sp.prior.fixed(0.0)})
    assert held.params[1] == 0.0 and held.posterior.free_names == ["coef_0"]
    one = sp.CoxPH.fit(
        d["x"], d["Z"][:, :1], d["c"], tl=d["tl"], tie_method="breslow"
    )
    assert abs(held.diagnostics["mode"][0] - one.params[0]) < 0.05
    flat = _bayes(d, priors={"coef_0": sp.prior.flat()})
    assert "coef_0" not in flat.default_priors
    with pytest.raises(ValueError, match="No parameter 'beta'"):
        _bayes(d, priors={"beta": sp.Normal.from_params([0.0, 1.0])})
    later = _bayes(d, priors={"coef_0": model.as_prior(param="coef_0")})
    a, b = model.param_cri("coef_0"), later.param_cri("coef_0")
    assert b[1] - b[0] < a[1] - a[0]
    both = _bayes(d, priors=model.as_prior())
    assert np.all(
        np.diff([both.param_cri(k) for k in ("coef_0", "coef_1")], axis=1)
        < np.diff([model.param_cri(k) for k in ("coef_0", "coef_1")], axis=1)
    )


def test_four_coefficients_take_the_laplace_engine():
    rng = np.random.default_rng(470040)
    n = 150
    Z = rng.normal(size=(n, 4))
    life = rng.exponential(10.0 * np.exp(-Z @ [0.5, -0.3, 0.0, 0.2]))
    c = (life > 20.0).astype(int)
    x = np.minimum(life, 20.0)
    model = quietly(sp.CoxPH.fit_bayes, x, Z, c)
    assert model.method == "laplace"
    assert model.diagnostics["pareto_k"] < 0.7
    cox = sp.CoxPH.fit(x, Z, c, tie_method="breslow")
    se = np.sqrt(np.diag(cox.covariance()))
    assert np.all(np.abs(model.params - cox.params) < 0.2 * se)
    with pytest.raises(ValueError, match="grid takes 1 to 3"):
        quietly(sp.CoxPH.fit_bayes, x, Z, c, method="grid")
    weighted = quietly(sp.CoxPH.fit_bayes, x, Z, c, importance=True)
    assert np.all(np.abs(weighted.params - model.params) < 0.2 * se)
    with pytest.raises(ValueError, match="importance=True"):
        quietly(sp.CoxPH.fit_bayes, x, Z[:, :2], c, importance=True)


# ---------------------------------------------------------------------------
# Grids and baseline priors
# ---------------------------------------------------------------------------
def test_breakpoints():
    d = tied_data()
    last = float(d["x"].max())
    model = _bayes(d, breakpoints=[3.0, 6.0, 12.0])
    assert np.array_equal(
        model.target.strata[0].cuts, [0.0, 3.0, 6.0, 12.0, last]
    )
    assert "the breakpoints given" in model.summary()
    five = _bayes(d, breakpoints=5)
    cuts = five.target.strata[0].cuts
    assert cuts.size == 6 and cuts[0] == 0.0 and cuts[-1] == last
    events = np.sort(d["x"][d["c"] == 0])
    assert np.all(np.isin(cuts[1:-1], events))
    # a coarse grid is not Cox's model, but close to it
    cox = _cox(d)
    se = np.sqrt(np.diag(cox.covariance()))
    assert np.all(np.abs(five.params - cox.params) < se)
    for bad in ([6.0, 3.0], [0.0, 3.0], [-1.0], [np.nan], 0, "five", []):
        with pytest.raises(ValueError, match="breakpoints"):
            _bayes(d, breakpoints=bad)


def test_exposure_is_exact_on_a_coarse_grid():
    """The time at risk in each interval against a loop over the rows."""
    d = entry_data()
    cuts = np.array([0.0, 2.0, 5.0, 9.0, float(d["x"].max())])
    model = _bayes(d, breakpoints=cuts[1:-1])
    s = model.target.strata[0]
    beta = np.array([[0.4, -0.7], [0.0, 0.0]])
    ours = np.exp(s.log_exposure(beta))
    centre = model.target.center
    for k, b in enumerate(beta):
        w = np.exp((d["Z"] - centre) @ b)
        for j in range(4):
            lo = np.maximum(cuts[j], d["tl"])
            hi = np.minimum(cuts[j + 1], d["x"])
            want = float(np.sum(w * np.clip(hi - lo, 0.0, None)))
            assert np.isclose(ours[k, j], want, rtol=1e-12)
    events = [
        int(
            np.sum(
                (d["c"] == 0) & (d["x"] > cuts[j]) & (d["x"] <= cuts[j + 1])
            )
        )
        for j in range(4)
    ]
    assert np.array_equal(s.d, events)


def test_baseline_prior_forms():
    d = strata_data()
    dist = sp.Weibull.from_params([10.0, 1.2])
    by_model = _bayes(d, baseline_prior=dist, baseline_strength=4.0)
    by_function = _bayes(
        d, baseline_prior=lambda t: dist.Hf(t), baseline_strength=4.0
    )
    by_stratum = _bayes(
        d,
        baseline_prior={k: dist for k in "abc"},
        baseline_strength=4.0,
    )
    assert np.array_equal(by_model.params, by_function.params)
    assert np.array_equal(by_model.params, by_stratum.params)
    assert "a gamma process centred on Weibull(10, 1.2), strength 4" in (
        by_model.summary()
    )
    assert np.isfinite(by_model.log_evidence)
    s = by_model.target.strata[0]
    assert np.allclose(s.a, 4.0 * np.diff(dist.Hf(s.cuts)))
    assert np.allclose(s.b, 4.0 * np.diff(s.cuts))
    # a strong prior pulls the baseline to the guess
    strong = _bayes(d, baseline_prior=dist, baseline_strength=1e6)
    base = strong.baseline(stratum="a")
    assert np.allclose(base["H0"], dist.Hf(base["x"]), rtol=0.02)
    for bad, match in (
        (3.0, "baseline_prior must be"),
        ({"a": dist}, "by its label"),
        (lambda t: -np.asarray(t), "does not fall"),
        (lambda t: 1.0, "one cumulative hazard for each"),
    ):
        with pytest.raises(ValueError, match=match):
            _bayes(d, baseline_prior=bad)
    for bad in (0.0, -1.0, np.inf, "strong"):
        with pytest.raises(ValueError, match="baseline_strength"):
            _bayes(d, baseline_prior=dist, baseline_strength=bad)


def test_strata_predict_by_stratum():
    d = strata_data()
    model = _bayes(d)
    assert model.is_stratified and model.strata_labels == ["a", "b", "c"]
    Z = [[0.0, 0.0]]
    assert model.sf(3.0, Z, stratum="a") < model.sf(3.0, Z, stratum="c")
    assert model.cri(3.0, Z, stratum="a").shape == (2,)
    assert set(model.baseline(stratum="b")) == {"x", "H0", "lower", "upper"}
    with pytest.raises(ValueError, match="pass stratum="):
        model.sf(3.0, Z)
    with pytest.raises(ValueError, match="unknown stratum"):
        model.sf(3.0, Z, stratum="z")
    assert np.isnan(model.sf(3.0, Z, stratum=np.nan))
    assert np.all(np.isnan(model.cri(3.0, Z, stratum=np.nan)))
    assert "3 strata" in model.summary()
    plain = _bayes(tied_data())
    with pytest.raises(ValueError, match="not stratified"):
        plain.sf(3.0, Z, stratum="a")


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "option, match",
    [
        (dict(w=np.ones(80)), r"does not take w: weights.*fit\(\.\.\., w=\)"),
        (dict(penalizer=0.1), "does not take penalizer: a penalty"),
        (dict(l1_ratio=0.5), "does not take l1_ratio: a penalty"),
        (dict(tr=np.full(80, 99.0)), "does not take tr: right truncation"),
        (dict(t=np.zeros((80, 2))), "does not take t: a truncation pair"),
        (dict(e=np.ones(80)), "does not take e: causes"),
        (dict(time_interaction={0: "log"}), "does not take time_interaction"),
        (dict(center=True), "does not take center"),
        (dict(fixed={"coef_0": 0.0}), r"does not take fixed.*prior\.fixed"),
        (dict(init=[0.0, 0.0]), "does not take init"),
        (dict(colour="red"), "does not take colour. It takes the data"),
    ],
)
def test_options_refused_with_what_to_use(option, match):
    d = tied_data()
    with pytest.raises(ValueError, match=match):
        sp.CoxPH.fit_bayes(d["x"], d["Z"], d["c"], **option)


def test_data_refused_with_what_to_use():
    d = tied_data()
    x, Z, c = d["x"], d["Z"], d["c"]
    for codes in (np.where(c == 1, -1, 0), np.where(c == 1, 2, 0)):
        with pytest.raises(ValueError, match=r"IntervalCoxPH\.fit") as e:
            sp.CoxPH.fit_bayes(x, Z, codes)
        assert "WeibullPH.fit_bayes" in str(e.value)
    with pytest.raises(ValueError, match=r"IntervalCoxPH\.fit"):
        sp.CoxPH.fit_bayes(np.c_[x, x + 1.0], Z, np.full(len(x), 2))
    with pytest.raises(ValueError, match="fit_tvc"):
        sp.CoxPH.fit_bayes(x, {"a": 1}, c)
    with pytest.raises(ValueError, match="positive times"):
        sp.CoxPH.fit_bayes(x - 5.0, Z, c)
    with pytest.raises(ValueError, match="refuses these data"):
        sp.CoxPH.fit_bayes(x, Z, np.ones(len(x), dtype=int))
    with pytest.raises(ValueError, match="do not determine coef_1"):
        quietly(sp.CoxPH.fit_bayes, x, np.c_[Z[:, 0], np.ones(len(x))], c)
    df = _frame(d)
    df["w"] = 1.0
    with pytest.raises(ValueError, match="does not take w"):
        sp.CoxPH.fit_bayes_from_df(
            df, x_col="x", Z_cols=["load"], c_col="c", w_col="w"
        )
    df["later"] = df["x"] + 1.0
    ends = dict(xl_col="x", xr_col="later", Z_cols=["load"])
    with pytest.raises(ValueError, match=r"IntervalCoxPH\.fit"):
        sp.CoxPH.fit_bayes_from_df(df, **ends)
    with pytest.raises(ValueError, match="does not take colour_col"):
        sp.CoxPH.fit_bayes_from_df(
            df, x_col="x", Z_cols=["load"], colour_col="c"
        )


def test_a_flat_prior_needs_a_maximum():
    """A coefficient whose partial likelihood runs off (the covariate
    separates the failures) has a posterior with the default prior, and
    none with a flat one."""
    x = np.arange(1.0, 13.0)
    z = (x <= 6).astype(float)[:, None]
    model = quietly(sp.CoxPH.fit_bayes, x, z)
    assert np.isfinite(model.params[0]) and model.params[0] > 0
    with pytest.raises(ValueError, match="flat prior"):
        quietly(sp.CoxPH.fit_bayes, x, z, priors={"coef_0": sp.prior.flat()})


def test_frequentist_bounds_and_criteria_refuse(entry_fit):
    d, model = entry_fit
    for call, instead in (
        (model.cb, r"cri\(x, Z, on="),
        (model.quantile_cb, r"quantile_cri\(p, Z\)"),
        (model.param_cb, r"param_cri\(name\)"),
    ):
        with pytest.raises(ValueError, match=instead):
            call(1.0, [[0.0, 0.0]])
    for call in (model.waic, model.loo):
        with pytest.raises(ValueError, match=r"WeibullPH\.fit_bayes"):
            call()
    with pytest.raises(ValueError, match="alpha_ci"):
        model.cri(1.0, [[0.0, 0.0]], alpha_ci=1.5)
    with pytest.raises(ValueError, match="bound must be"):
        model.cri(1.0, [[0.0, 0.0]], bound="both")


def test_quantile_helper():
    """The draws' quantile is nan where its point falls among draws past
    the last cut."""
    from surpyval.bayes.cox import _draw_quantile

    draws = np.c_[
        np.arange(100.0), np.r_[np.arange(60.0), np.full(40, np.inf)]
    ]
    assert np.isclose(_draw_quantile(draws, 0.5)[0], 49.5)
    assert np.isfinite(_draw_quantile(draws, 0.5)[1])
    assert np.isnan(_draw_quantile(draws, 0.9)[1])
    w = np.full(100, 0.01)
    assert _draw_quantile(draws, 0.25)[0] == weighted_quantile(
        draws[:, 0], w, 0.25
    )


# ---------------------------------------------------------------------------
# After the review of the pull request
# ---------------------------------------------------------------------------
def test_a_stratum_does_not_depend_on_the_others_labels_or_order():
    d = strata_data()
    model = _bayes(d)
    # the same strata under labels that sort the other way round
    rename = {"a": "z", "b": "y", "c": "x"}
    other = _bayes(dict(d, strata=np.array([rename[k] for k in d["strata"]])))
    assert other.strata_labels == ["x", "y", "z"]
    t, Z = np.array([1.0, 4.0]), [[0.2, 0.1]]
    for label in "abc":
        new = rename[label]
        assert np.allclose(
            _read(other, t, Z, stratum=new),
            _read(model, t, Z, stratum=label),
            rtol=1e-6,
            atol=0,
        )
        a, b = model.baseline(stratum=label), other.baseline(stratum=new)
        for key in ("H0", "lower", "upper"):
            assert np.allclose(a[key], b[key], rtol=1e-6, atol=0)
        assert np.allclose(
            other.quantile_cri(0.2, Z, stratum=new),
            model.quantile_cri(0.2, Z, stratum=label),
            rtol=1e-6,
        )
        mine = model.target.strata["abc".index(label)].stream
        assert mine == other.target.strata["xyz".index(new)].stream
    # a stratum fitted alone has the same stream of draws, and so has
    # the same stratum with its times in another unit
    alone = d["strata"] == "b"
    one = _bayes({k: v[alone] for k, v in d.items() if k != "strata"})
    assert one.target.strata[0].stream == model.target.strata[1].stream
    scaled = _bayes(dict(d, x=d["x"] * 1000.0))
    assert [s.stream for s in scaled.target.strata] == [
        s.stream for s in model.target.strata
    ]


def test_no_failures_under_the_default_prior_is_the_limits_value():
    """Before the first failure, and in a stratum with none, survival
    is 1 and its interval [1, 1], as CoxPH.fit's are: the limit's value,
    said in the cri docstring. A baseline prior gives them a width."""
    rng = np.random.default_rng(470060)
    n = 60
    Z = rng.normal(size=(n, 1))
    x = 2.0 + rng.exponential(8.0, n)
    strata = np.arange(n) % 2
    c = np.where(strata == 1, 1, 0)
    # one unit of the first stratum leaves before its first failure:
    # the interval up to 1.5 has no failure
    x[0], c[0] = 1.5, 1
    model = quietly(sp.CoxPH.fit_bayes, x, Z, c, strata=strata)
    # a stratum with no failure warns (the maintainer, 9 Dec 2026)
    with pytest.warns(UserWarning, match=r"No events in 1 of 2 strata: 1 "):
        cox = sp.CoxPH.fit(x, Z, c, strata=strata, tie_method="breslow")
    row = [[0.0]]
    assert model.sf(1.0, row, stratum=0) == 1.0  # before the first failure
    assert np.all(model.cri(1.0, row, stratum=0) == 1.0)
    for t in (1.0, 5.0):
        assert model.sf(t, row, stratum=1) == 1.0 == cox.sf(t, row, stratum=1)
        assert np.all(model.cri(t, row, stratum=1) == 1.0)
    assert np.all(model.baseline(stratum=1)["H0"] == 0.0)
    assert "not\n        knowledge" in type(model).cri.__doc__ or (
        "not knowledge" in " ".join(type(model).cri.__doc__.split())
    )
    guessed = quietly(
        sp.CoxPH.fit_bayes,
        x,
        Z,
        c,
        strata=strata,
        baseline_prior=sp.Exponential.from_params([0.1]),
    )
    for stratum, t in ((0, 1.0), (1, 5.0)):
        lo, hi = guessed.cri(t, row, stratum=stratum)
        assert lo < guessed.sf(t, row, stratum=stratum) < hi < 1.0


def test_a_stratum_without_events_warns_once():
    """The maintainer's decision of 9 Dec 2026: fit_bayes and
    fit_bayes_from_df fit as before (survival 1, interval [1, 1] in the
    stratum) and warn once, as CoxPH.fit does, naming the stratum with
    its number of units."""
    import pandas as pd

    rng = np.random.default_rng(20261209)
    Z = rng.normal(size=(60, 1))
    x = rng.weibull(1.5, 60) * 10.0 * np.exp(-0.5 * Z[:, 0])
    c = np.zeros(60, dtype=int)
    c[40:] = 1
    strata = np.array(["A"] * 40 + ["B"] * 20)
    df = pd.DataFrame({"x": x, "z": Z[:, 0], "c": c, "g": strata})
    for fit in (
        lambda: sp.CoxPH.fit_bayes(x, Z, c, strata=strata),
        lambda: sp.CoxPH.fit_bayes_from_df(
            df, x_col="x", Z_cols=["z"], c_col="c", strata_col="g"
        ),
    ):
        with pytest.warns(UserWarning, match="No events in ") as caught:
            model = fit()
        mine = [
            str(w.message) for w in caught if "No events in" in str(w.message)
        ]
        assert len(mine) == 1, mine
        assert mine[0].startswith(
            "No events in 1 of 2 strata: 'B' (20 units)."
        )
        assert "baseline survival is undefined" in mine[0]
        assert "with bounds [1, 1]" in mine[0]
        assert "strata=None" in mine[0]
        assert [
            w.filename for w in caught if "No events in" in str(w.message)
        ] == [__file__]
        row = [[0.0]]
        assert np.all(model.sf([1.0, 5.0], row, stratum="B") == 1.0)
        assert np.all(model.cri(5.0, row, stratum="B") == 1.0)


def test_a_coefficient_that_runs_off_warns_once():
    x = np.arange(1.0, 13.0)
    z = -x[:, None]
    with pytest.warns(UserWarning) as caught:
        model = sp.CoxPH.fit_bayes(x, z)
    said = [str(w.message) for w in caught]
    mine = [m for m in said if m.startswith("No finite maximum")]
    assert len(mine) == 1, said
    assert "coef_0" in mine[0] and "rests on its prior" in mine[0]
    assert "priors={name: surpyval.Normal.from_params" in mine[0]
    assert "fewer covariates" in mine[0]
    assert np.isfinite(model.params[0])
    # data with a maximum say nothing
    d = tied_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.CoxPH.fit_bayes(d["x"], d["Z"], d["c"])


def test_no_hazard_or_density(entry_fit):
    d, model = entry_fit
    for name in ("hf", "df"):
        with pytest.raises(ValueError, match=f"has no {name}") as e:
            getattr(model, name)(1.0, [[0.0, 0.0]])
        assert "WeibullPH.fit_bayes" in str(e.value)
        assert "baseline()" in str(e.value)


def test_more_refusals_from_the_review():
    d = tied_data()
    x, c = d["x"], d["c"]
    # a covariate path as a 3-D array
    with pytest.raises(ValueError, match="fit_tvc"):
        sp.CoxPH.fit_bayes(x, np.zeros((len(x), 3, 2)), c)
    for flag in (True, False, np.True_):
        with pytest.raises(ValueError, match="breakpoints must be"):
            _bayes(d, breakpoints=flag)

    # a guess that is flat over an interval of the grid
    def flat_start(t):
        return np.maximum(np.asarray(t, dtype=float) - 3.0, 0.0) / 10.0

    with pytest.raises(ValueError, match="does not rise between 0 and") as e:
        _bayes(d, baseline_prior=flat_start, breakpoints=[2.0, 6.0, 12.0])
    assert "breakpoints=" in str(e.value)
    s = strata_data()
    with pytest.raises(ValueError, match="of stratum 'a'"):
        _bayes(s, baseline_prior=flat_start, breakpoints=[2.0, 6.0, 12.0])


def test_breakpoints_with_strata_are_checked_against_all_the_data():
    """A stratum's grid ends at its own largest time; the cuts given
    are refused only past the largest time of the data."""
    rng = np.random.default_rng(470070)
    n = 80
    Z = rng.normal(size=(n, 1))
    strata = np.arange(n) % 2
    x = np.where(
        strata == 0, rng.uniform(0.2, 3.7, n), rng.uniform(0.2, 24.6, n)
    )
    x[0], x[1] = 3.7, 24.6
    model = quietly(
        sp.CoxPH.fit_bayes, x, Z, strata=strata, breakpoints=[1.0, 4.5]
    )
    assert np.array_equal(model.target.strata[0].cuts, [0.0, 1.0, 3.7])
    assert np.array_equal(model.target.strata[1].cuts, [0.0, 1.0, 4.5, 24.6])
    # stratum 0 is held after its own last time, 3.7
    assert model.sf(4.0, [[0.0]], stratum=0) == model.sf(
        3.7, [[0.0]], stratum=0
    )
    assert model.sf(4.0, [[0.0]], stratum=1) > model.sf(
        24.6, [[0.0]], stratum=1
    )
    with pytest.raises(ValueError, match=r"largest time in the data \(24.6\)"):
        quietly(
            sp.CoxPH.fit_bayes, x, Z, strata=strata, breakpoints=[1.0, 30.0]
        )


def test_breslows_ties_and_the_origin_of_a_guess():
    """With tied times and Breslow's ties the posterior's peak is the
    Breslow fit's, not the Efron fit's, and the summary says which it
    compares with; a baseline prior is a guess at covariates of 0, so the fit
    then depends on a covariate's origin (the default does not)."""
    d = tied_data()
    model = _bayes(
        d,
        priors={"coef_0": WIDE, "coef_1": WIDE},
        method="laplace",
        tie_method="breslow",
    )
    breslow = _cox(d)
    efron = sp.CoxPH.fit(d["x"], d["Z"], d["c"])
    mode = np.asarray(model.diagnostics["mode"])
    assert np.max(np.abs(mode - breslow.params)) < 1e-5
    assert np.max(np.abs(mode - efron.params)) > 1e-3
    assert "max. partial lik. (Breslow)" in model.summary()
    guess = sp.Weibull.from_params([10.0, 1.2])
    here = _bayes(d, baseline_prior=guess, baseline_strength=20.0)
    there = _bayes(
        dict(d, Z=d["Z"] + 3.0), baseline_prior=guess, baseline_strength=20.0
    )
    assert np.max(np.abs(here.params - there.params)) > 0.05
    assert "depends on where the covariates are measured from" in (
        sp.CoxPH.fit_bayes.__doc__
    )


def test_strata_with_the_same_rows_do_not_share_their_draws():
    """Draws are combined across strata (a contrast between two, by
    function_cri), so two strata whose rows sit at the same places on
    their grids (here, the same times and codes) have streams of their
    own: their baseline draws are not each other's, and are
    uncorrelated given the coefficients."""
    rng = np.random.default_rng(470080)
    n = 40
    x = np.sort(rng.exponential(8.0, n)) + 0.1
    c = (np.arange(n) % 4 == 0).astype(int)
    Z = rng.normal(size=(2 * n, 1))
    model = quietly(
        sp.CoxPH.fit_bayes,
        np.r_[x, x],
        Z,
        np.r_[c, c],
        strata=np.repeat(["a", "b"], n),
    )
    first, second = model.target.strata
    assert np.array_equal(first.d, second.d)
    assert first.stream != second.stream
    a, b = (cum[:, -1] for cum in model._joint()["cum"])
    assert not np.array_equal(a, b)
    # given the coefficients the two are independent; over their draws
    # they share only the coefficient
    resid = np.log(a) - np.log(b)
    assert np.std(resid) > 0.1
    lo, hi = model.function_cri(
        lambda m: m.Hf(x[-1], [[0.0]], stratum="a")
        - m.Hf(x[-1], [[0.0]], stratum="b")
    )
    assert lo < 0 < hi
    # the first of them has the stream it has alone
    alone = quietly(sp.CoxPH.fit_bayes, x, Z[:n], c)
    assert alone.target.strata[0].stream == first.stream


def test_a_group_that_enters_late_can_have_any_risk():
    """Units watched from 15 on, whose covariate is 20 higher: a hazard
    1e13 times that of the first group, with which they share no time. The
    time at risk was a difference of sums, all rounding for the first
    group, and the fit refused the posterior."""
    r = np.random.default_rng(7)
    entry, z = np.repeat([0.0, 15.0], 20), r.normal(size=40)
    life = r.exponential(np.exp(-1.2 * z))
    x, c = np.minimum(life, 8) + entry + 0.001, (life > 8).astype(int)
    fits = [
        sp.CoxPH.fit_bayes(
            x,
            (z + shift * (entry > 0))[:, None],
            c=c,
            tl=entry,
            priors={"coef_0": sp.Normal.from_params([0, 2])},
        )
        for shift in (0.0, 20.0)
    ]
    near, far = (
        [v for v in str(fit.summary()).split("\n") if "coef_0 " in v][-1]
        for fit in fits
    )
    assert near == far

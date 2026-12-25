"""Efron's ties in ``CoxPH.fit_bayes`` (issue 1644).

At a time with ``m`` tied failures the interval's height is split into
``m`` sub-heights, one for each failure, whose risk sums step down as
Efron's do (:mod:`surpyval.bayes.cox`). The rules, seeds and sizes were
fixed before the first run; the first group is issue 1644's (D4), at the
tolerances of the Breslow checks of ``test_cox_bayes.py``.

Against ``CoxPH.fit(tie_method="efron")`` on tied data (seed 470001; seed
470003 with counts and strata; seed 470080 with delayed entry), with the
default grid and no prior on the heights:

- the marginal log-likelihood less Efron's partial log-likelihood is the
  same number at five coefficient vectors, to 1e-9;
- with ``Normal(0, 1000)`` priors the posterior's peak is the estimate to
  1e-5 and the Laplace covariance is ``covariance()`` to a relative 1e-4
  (with delayed entry one entry fails this, by the engine's finite
  differences: kept as an expected failure with its numbers);
- the baseline's mean given the coefficients is Efron's cumulative hazard
  at every time, to a relative 1e-10;
- with no ties the two tie methods agree: the likelihoods to the last
  bit, the results to this suite's relative 1e-6.

Against sums written out here, unit by unit, with nothing of the
package's: Efron's partial likelihood on small tied samples with counts,
strata and delayed entry (seeds 470091 to 470094), a constant apart to
1e-9; and the posterior of one coefficient by adaptive quadrature of that
likelihood times its prior, the mean, median and 95% interval within 0.01
of a posterior standard deviation.

The exact posterior on tiny data with a 2-way and a 3-way tie (seed
470090) and a proper gamma process on the heights, by brute force: the
coefficient on 161 points and each sub-height on 201 (Simpson's rule, on
logs), from the likelihood of each sub-step written row by row. The
marginal likelihood as a difference of logs constant to 1e-4, the
evidence to 1e-3, the coefficient's summaries and ``sf`` within 0.01 of a
posterior standard deviation, and the ends of a cumulative hazard's 95%
interval (from 4,096 draws) within 0.25 of one.

Counts are repetition, and the units of time and a covariate's origin do
not matter, to a relative 1e-6.
"""

import json
import pickle
import warnings

import numpy as np
import pytest
from scipy import integrate, optimize, stats

import surpyval as sp
from surpyval.serialisation import required_schema

WIDE = sp.Normal.from_params([0.0, 1000.0])


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def tied_data(n=80, seed=470001):
    """``test_cox_bayes.py``'s: times rounded up to whole numbers."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    life = rng.exponential(8.0 * np.exp(-0.6 * Z[:, 0] + 0.3 * Z[:, 1]))
    cens = rng.exponential(20.0, n)
    x = np.ceil(np.minimum(life, cens))
    return dict(x=x, Z=Z, c=(cens < life).astype(int))


def counts_data(n=100, seed=470003):
    """``test_cox_bayes.py``'s: three strata, tied times and counts."""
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


def tied_entry_data(n=90, seed=470080):
    """Whole-number times, 40% of the units entering late, censoring."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    life = np.ceil(rng.weibull(1.4, n) * 10.0 * np.exp(-0.5 * Z[:, 0]))
    tl = np.where(rng.random(n) < 0.4, np.floor(rng.uniform(0, 6, n)), 0.0)
    cens = tl + np.ceil(rng.exponential(15.0, n))
    seen = life > tl
    x = np.minimum(life, cens)
    return dict(
        x=x[seen],
        Z=Z[seen],
        c=(cens < life).astype(int)[seen],
        tl=tl[seen],
    )


def untied_data(n=60, seed=470095):
    """Continuous times, late entries and two strata: no ties."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    life = rng.weibull(1.4, n) * 10.0 * np.exp(-0.5 * Z[:, 0])
    tl = np.where(rng.random(n) < 0.3, 0.3 * life, 0.0)
    cens = tl + rng.exponential(15.0, n)
    return dict(
        x=np.minimum(life, cens),
        Z=Z,
        c=(cens < life).astype(int),
        tl=tl,
        strata=np.arange(n) % 2,
    )


TIED = {
    "ties": tied_data,
    "counts and strata": counts_data,
    "delayed entry": tied_entry_data,
}


def _args(d):
    return (d["x"], d["Z"], d.get("c"), d.get("n"))


def _cox(d, tie_method="efron"):
    return sp.CoxPH.fit(
        *_args(d),
        tl=d.get("tl"),
        strata=d.get("strata"),
        tie_method=tie_method,
    )


def _bayes(d, **kw):
    return quietly(
        sp.CoxPH.fit_bayes,
        *_args(d),
        d.get("tl"),
        strata=d.get("strata"),
        **kw,
    )


# ---------------------------------------------------------------------------
# 1. Efron's partial likelihood is the limit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(TIED))
def test_marginal_likelihood_is_efrons_partial_likelihood(name):
    d = TIED[name]()
    cox = _cox(d)
    target = _bayes(d).target
    rng = np.random.default_rng(470010)
    at = np.vstack([cox.params, rng.normal(0.0, 0.7, size=(4, 2))])
    partial = np.array([-float(cox.neg_ll_of(b)) for b in at])
    gap = target.log_lik(at) - partial
    assert np.ptp(gap) < 1e-9, gap
    # and it is not Breslow's: the data are tied
    breslow = _cox(d, "breslow")
    other = np.array([-float(breslow.neg_ll_of(b)) for b in at])
    assert np.ptp(target.log_lik(at) - other) > 1e-2


def _laplace(d):
    wide = {"coef_0": WIDE, "coef_1": WIDE}
    return _bayes(d, priors=wide, method="laplace")


@pytest.mark.parametrize("name", sorted(TIED))
def test_posterior_peak_is_the_efron_fits(name):
    d = TIED[name]()
    mode = np.asarray(_laplace(d).diagnostics["mode"])
    assert np.max(np.abs(mode - _cox(d).params)) < 1e-5
    assert np.max(np.abs(mode - _cox(d, "breslow").params)) > 1e-3


#: The rule fails on one entry, and is kept as it was fixed. The two
#: coefficients there are all but uncorrelated (0.06), so their
#: covariance is small beside the variances, and the error of the Laplace
#: engine's finite differences is 2.6e-4 of it (7e-6 of the variances).
#: It is the engine's, not the ties': with Breslow's ties the same entry
#: is 2.9e-4 out. The curvature itself is checked below.
_COVARIANCE = [
    (
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="covariance of the two coefficients 2.6e-4 out "
                "(rule: a relative 1e-4), by the Laplace engine's finite "
                "differences",
            ),
        )
        if name == "delayed entry"
        else name
    )
    for name in sorted(TIED)
]


@pytest.mark.parametrize("name", _COVARIANCE)
def test_laplace_covariance_is_the_efron_fits(name):
    d = TIED[name]()
    cov = np.asarray(_laplace(d).posterior.normal["cov"])
    assert np.allclose(cov, _cox(d).covariance(), rtol=1e-4, atol=0)


@pytest.mark.parametrize("name", sorted(TIED))
def test_curvature_is_efrons_information(name):
    """The marginal likelihood's own curvature at the estimate, by
    fourth-order differences, against the inverse of the Efron fit's
    covariance: each entry within 1e-6 of the two coefficients'
    information (added when the rule above failed on one entry)."""
    d = TIED[name]()
    cox = _cox(d)
    target = _bayes(d).target
    info = np.linalg.inv(cox.covariance())
    scale = np.sqrt(np.diag(info))
    h = 0.02
    weights = np.array([1.0, -8.0, 8.0, -1.0]) / (12.0 * h)
    at = h * np.array([-2.0, -1.0, 1.0, 2.0])
    points = [cox.params + [a, b] for a in at for b in at]
    cross = target.log_lik(points).reshape(4, 4)
    assert abs(-(weights @ cross @ weights) - info[0, 1]) < 1e-6 * (
        scale[0] * scale[1]
    )
    second = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h**2)
    for k in range(2):
        step = np.zeros((5, 2))
        step[:, k] = h * np.arange(-2, 3)
        line = target.log_lik(cox.params + step)
        assert abs(-(second @ line) - info[k, k]) < 1e-6 * info[k, k]


@pytest.mark.parametrize("name", sorted(TIED))
def test_baseline_given_the_coefficients_is_efrons(name):
    d = TIED[name]()
    cox = _cox(d)
    point = _bayes(d).target.with_params(cox.params)
    zero = np.zeros((1, 2))
    if cox.is_stratified:
        for label in cox.strata_labels:
            base = cox.strata_baselines[label]
            ours = point.Hf(base["x"], zero, stratum=label)
            assert np.allclose(ours, base["H0"], rtol=1e-10, atol=0)
    else:
        ours = point.Hf(cox.x, zero)
        assert np.allclose(ours, cox.H0, rtol=1e-10, atol=0)


def _read(model, t, Z, **kw):
    """The numbers a user reads off a fit."""
    base = model.baseline(**kw)
    return np.concatenate(
        [
            model.params,
            np.ravel([model.param_cri(p) for p in model.parameter_names]),
            np.ravel(model.sf(t, Z, **kw)),
            np.ravel(model.cri(t, Z, **kw)),
            np.ravel(model.qf(0.3, Z, **kw)),
            np.ravel(model.quantile_cri(0.3, Z, **kw)),
            base["H0"],
            base["lower"],
            base["upper"],
        ]
    )


@pytest.mark.parametrize("proper", [False, True])
def test_with_no_ties_the_two_agree(proper):
    d = untied_data()
    kw = (
        dict(baseline_prior=sp.Weibull.from_params([10.0, 1.3]))
        if proper
        else {}
    )
    efron = _bayes(d, tie_method="efron", **kw)
    breslow = _bayes(d, tie_method="breslow", **kw)
    at = np.random.default_rng(470011).normal(size=(20, 2))
    assert np.array_equal(efron.target.log_lik(at), breslow.target.log_lik(at))
    for k in (0, 1):
        assert np.allclose(
            _read(efron, [2.0, 6.0], [[0.3, 0.1]], stratum=k),
            _read(breslow, [2.0, 6.0], [[0.3, 0.1]], stratum=k),
            rtol=1e-6,
            atol=0,
            equal_nan=True,
        )


# ---------------------------------------------------------------------------
# 2. Against sums written out by hand
# ---------------------------------------------------------------------------
def by_hand(d, beta):
    """Efron's partial log-likelihood, one unit at a time: a row of count
    ``k`` is ``k`` units."""
    beta = np.atleast_1d(beta)
    units = []
    strata = d.get("strata", np.zeros(len(d["x"])))
    entry = d.get("tl", np.zeros(len(d["x"])))
    for i in range(len(d["x"])):
        for _ in range(int(d["n"][i]) if "n" in d else 1):
            units.append(
                (
                    strata[i],
                    entry[i],
                    d["x"][i],
                    d["c"][i],
                    float(np.dot(d["Z"][i], beta)),
                )
            )
    total = 0.0
    for s in sorted({u[0] for u in units}):
        mine = [u for u in units if u[0] == s]
        for t in sorted({u[2] for u in mine if u[3] == 0}):
            tied = [u for u in mine if u[2] == t and u[3] == 0]
            risk = sum(np.exp(u[4]) for u in mine if u[1] < t <= u[2])
            fell = sum(np.exp(u[4]) for u in tied)
            total += sum(u[4] for u in tied)
            for step in range(len(tied)):
                total -= np.log(risk - step / len(tied) * fell)
    return total


def small_data(seed, counts=False, strata=False, entry=False, p=2):
    rng = np.random.default_rng(seed)
    n = 24
    Z = rng.normal(size=(n, p))
    tl = rng.integers(0, 3, n).astype(float) if entry else np.zeros(n)
    x = tl + rng.integers(1, 5, n)
    out = dict(x=x, Z=Z, c=(rng.random(n) < 0.25).astype(int))
    if entry:
        out["tl"] = tl
    if counts:
        out["n"] = rng.integers(1, 4, n).astype(float)
    if strata:
        out["strata"] = np.arange(n) % 2
    return out


@pytest.mark.parametrize(
    "seed, options",
    [
        (470091, dict(counts=True)),
        (470092, dict(strata=True)),
        (470093, dict(entry=True)),
        (470094, dict(counts=True, strata=True, entry=True)),
    ],
)
def test_marginal_likelihood_against_efrons_written_out(seed, options):
    d = small_data(seed, **options)
    target = _bayes(d).target
    assert any(s.split for s in target.strata)
    at = np.random.default_rng(470012).normal(0.0, 0.8, size=(6, 2))
    gap = target.log_lik(at) - [by_hand(d, b) for b in at]
    assert np.ptp(gap) < 1e-9, gap


def test_posterior_of_one_coefficient_against_quadrature():
    d = small_data(470094, counts=True, strata=True, entry=True, p=1)
    prior = (0.4, 0.7)
    model = _bayes(d, priors={"coef_0": sp.Normal.from_params(list(prior))})
    top = by_hand(d, prior[0])

    def density(b):
        return np.exp(by_hand(d, b) - top) * stats.norm.pdf(b, *prior)

    def area(f, lo=-3.6, hi=4.4):
        return integrate.quad(f, lo, hi, epsabs=1e-11, epsrel=1e-9, limit=200)[
            0
        ]

    total = area(density)
    mean = area(lambda b: b * density(b)) / total
    sd = np.sqrt(area(lambda b: (b - mean) ** 2 * density(b)) / total)
    points = [
        optimize.brentq(
            lambda q: area(density, hi=q) / total - level,
            mean - 5 * sd,
            mean + 5 * sd,
            xtol=1e-5,
        )
        for level in (0.025, 0.5, 0.975)
    ]
    lo, hi = model.param_cri("coef_0")
    ours = [model.posterior.mean("coef_0"), lo, model.params[0], hi]
    assert np.max(np.abs(np.subtract(ours, [mean] + points))) < 0.01 * sd


# ---------------------------------------------------------------------------
# 3. The exact posterior with a 2- and a 3-way tie, by brute force
# ---------------------------------------------------------------------------
STRENGTH = 2.0
PRIOR = (0.3, 0.8)
CUTS = np.array([0.0, 1.0, 2.5, 4.0])


def _guess(t):
    return (np.asarray(t, dtype=float) / 3.0) ** 1.3


def lattice_data():
    """Two failures at 1, three at 2.5, one at 4; a unit censored at each
    of the last two times, and a late entry at 1."""
    rng = np.random.default_rng(470090)
    return dict(
        x=np.array([1.0, 1.0, 2.5, 2.5, 2.5, 2.5, 4.0, 4.0]),
        c=np.array([0, 0, 0, 0, 0, 1, 0, 1]),
        tl=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        Z=rng.normal(size=(8, 1)),
    )


def _simpson(grid):
    return integrate.simpson(np.eye(grid.size), x=grid, axis=1)


@pytest.fixture(scope="module")
def lattice():
    """Each interval cut into as many equal steps as it has failures, a
    failure in each, and the tied units' weight at risk falling by an
    equal share from step to step. For each step, over (coefficient, log
    height): the prior times the likelihood."""
    d = lattice_data()
    z = d["Z"][:, 0]
    beta = np.linspace(-3.2, 3.8, 161)
    logs = np.linspace(-12.0, 4.0, 201)
    height = np.exp(logs)
    steps = []
    for j in range(3):
        lo, hi = CUTS[j], CUTS[j + 1]
        tied = [i for i in range(8) if d["x"][i] == hi and d["c"][i] == 0]
        m = len(tied)
        length = (hi - lo) / m
        shape = STRENGTH * (_guess(hi) - _guess(lo)) / m
        for step in range(m):
            risk = np.zeros(beta.size)
            for i in range(8):
                if d["tl"][i] <= lo and d["x"][i] >= hi:
                    share = 1.0 - step / m if i in tied else 1.0
                    risk = risk + share * np.exp(beta * z[i])
            logp = (
                stats.gamma.logpdf(
                    height, shape, scale=1 / (STRENGTH * length)
                )
                + logs  # the height on its log
                + logs  # the step's failure
                - risk[:, None] * height * length
            )
            steps.append((j, length, logp))
    failed = float(np.sum(z[d["c"] == 0]))
    logb = stats.norm.logpdf(beta, *PRIOR) + beta * failed
    model = _bayes(
        d,
        priors={"coef_0": sp.Normal.from_params(list(PRIOR))},
        baseline_prior=_guess,
        baseline_strength=STRENGTH,
    )
    assert np.array_equal(model.target.strata[0].cuts, CUTS)
    return model, beta, logs, steps, logb


def _points(values, w):
    v, w = np.ravel(values), np.ravel(w) / np.sum(w)
    mean = float(w @ v)
    sd = float(np.sqrt(w @ (v - mean) ** 2))
    order = np.argsort(v)
    cdf = np.cumsum(w[order]) - 0.5 * w[order]
    return mean, sd, np.interp([0.025, 0.5, 0.975], cdf, v[order])


def _coefficient(lattice):
    """The lattice's log posterior of the coefficient, unnormalised."""
    _, beta, logs, steps, logb = lattice
    out = logb.copy()
    for _, _, logp in steps:
        out = out + np.log(np.exp(logp) @ _simpson(logs))
    return out


def test_lattice_marginal_likelihood_and_evidence(lattice):
    model, beta = lattice[:2]
    theirs = _coefficient(lattice)
    ours = model.target.log_lik(beta[:, None]) + stats.norm.logpdf(
        beta, *PRIOR
    )
    keep = np.abs(beta - 0.3) < 2.0
    # (the constant too: every prior is proper)
    assert np.max(np.abs((ours - theirs)[keep])) < 1e-4
    total = np.log(np.exp(theirs) @ _simpson(beta))
    assert abs(model.log_evidence - total) < 1e-3


def test_lattice_coefficient(lattice):
    model, beta = lattice[:2]
    w = np.exp(_coefficient(lattice)) * _simpson(beta)
    mean, sd, q = _points(beta, w)
    lo, hi = model.param_cri("coef_0")
    ours = [model.posterior.mean("coef_0"), lo, model.params[0], hi]
    assert np.max(np.abs(np.subtract(ours, [mean, *q]))) < 0.01 * sd


def test_lattice_survival_and_baseline(lattice):
    model, beta, logs, steps, _ = lattice
    height = np.exp(logs)
    weights = _simpson(logs)
    wb = np.exp(_coefficient(lattice)) * _simpson(beta)
    wb = wb / wb.sum()
    given = [np.exp(p) * weights for _, _, p in steps]
    given = [g / g.sum(axis=1, keepdims=True) for g in given]
    z = 0.6
    # sf inside the second interval (a 3-way tie at its end), at a third
    # and at the whole of it, and the baseline's mean at the cuts
    for t, share in ((1.5, 1 / 3), (2.5, 1.0)):
        first = np.ones(beta.size)
        for (j, length, _), g in zip(steps, given):
            reach = length * (1.0 if j == 0 else share if j == 1 else 0.0)
            first = first * np.sum(
                g * np.exp(-np.exp(beta * z)[:, None] * height * reach),
                axis=1,
            )
        spread = np.std(model._survival_draws([t], [[z]], None, False))
        assert abs(model.sf(t, [[z]]) - wb @ first) < 0.01 * spread
    base = model.baseline()
    for k in range(3):
        mean = sum(
            wb @ (g @ height) * length
            for (j, length, _), g in zip(steps, given)
            if j <= k
        )
        spread = np.std(model._joint()["cum"][0][:, k + 1])
        assert abs(base["H0"][k] - mean) < 0.01 * spread
    # the cumulative hazard at 1, over the coefficient and both of the
    # first interval's sub-heights
    H = height[:, None] + height[None, :]
    H = steps[0][1] * np.exp(beta * z)[:, None, None] * H
    w = given[0][:, :, None] * given[1][:, None, :] * wb[:, None, None]
    _, sd, q = _points(H, w)
    lo, hi = model.cri(1.0, [[z]], on="Hf")
    assert abs(lo - q[0]) < 0.25 * sd and abs(hi - q[2]) < 0.25 * sd


def test_a_firm_prior_gives_each_method_its_time_at_risk():
    """With the baseline all but known (rate 0.2) and no covariate
    effect, the marginal likelihood is that of a known hazard: each
    failure's log rate less rate times the time at risk, which Breslow's
    ties count to the end of the interval for a tied unit and Efron's
    for ``(m + 1) / 2m`` of it on average. To 1e-4."""
    x = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 3.0])
    d = dict(x=x, Z=np.arange(6.0)[:, None] % 2, c=np.zeros(6, dtype=int))
    kw = dict(
        baseline_prior=lambda t: 0.2 * np.asarray(t), baseline_strength=1e8
    )
    for ties, first, second in (
        ("breslow", 6.0, 2.0),
        ("efron", 6.0 - 4.0 * 3 / 8, 2.0 - 2.0 * 1 / 4),
    ):
        got = _bayes(d, tie_method=ties, **kw).target.log_lik([[0.0]])[0]
        want = 6 * np.log(0.2) - 0.2 * (first + 2.0 * second)
        assert abs(got - want) < 1e-4


# ---------------------------------------------------------------------------
# 4. The default, the choice and the refusals
# ---------------------------------------------------------------------------
def _frame(d):
    import pandas as pd

    return pd.DataFrame(
        {"x": d["x"], "c": d["c"], "z0": d["Z"][:, 0], "z1": d["Z"][:, 1]}
    )


COLUMNS = dict(x_col="x", Z_cols=["z0", "z1"], c_col="c")


def test_efron_is_the_default_as_in_fit():
    d = tied_data()
    default, efron = _bayes(d), _bayes(d, tie_method="efron")
    breslow = _bayes(d, tie_method="breslow")
    assert (default.tie_method, breslow.tie_method) == ("efron", "breslow")
    at, Z = [2.0, 5.0], [[0.1, 0.2]]
    assert np.array_equal(_read(default, at, Z), _read(efron, at, Z))
    assert np.max(np.abs(default.params - breslow.params)) > 1e-3
    assert default.mle.tie_method == sp.CoxPH.fit(*_args(d)).tie_method
    assert "max. partial lik. (Efron)" in default.summary()
    assert "max. partial lik. (Breslow)" in breslow.summary()
    for value in (None, "efron", "breslow"):
        row = sp.CoxPH.fit_bayes_from_df(
            _frame(d), **COLUMNS, tie_method=value
        )
        array = _bayes(d, tie_method=value)
        assert row.tie_method == array.tie_method
        assert np.allclose(row.params, array.params, rtol=1e-12, atol=0)


@pytest.mark.parametrize("value", ["exact", "kalbfleisch-prentice", "x", 3])
def test_other_tie_methods_are_refused(value):
    d = tied_data()
    for call in (
        lambda: sp.CoxPH.fit_bayes(*_args(d), tie_method=value),
        lambda: sp.CoxPH.fit_bayes_from_df(
            _frame(d), **COLUMNS, tie_method=value
        ),
    ):
        with pytest.raises(ValueError) as caught:
            call()
        said = str(caught.value)
        assert "tie_method must be 'efron'" in said and "'breslow'" in said
        assert repr(value) in said and "CoxPH.fit(..., tie_method=" in said


@pytest.mark.parametrize("value", ["efron", "breslow"])
def test_tie_method_with_breakpoints_is_refused(value):
    d = tied_data()
    for cuts in (4, [2.0, 6.0, 12.0]):
        for call in (
            lambda: sp.CoxPH.fit_bayes(
                *_args(d), tie_method=value, breakpoints=cuts
            ),
            lambda: sp.CoxPH.fit_bayes_from_df(
                _frame(d), **COLUMNS, tie_method=value, breakpoints=cuts
            ),
        ):
            with pytest.raises(ValueError, match="tie_method") as caught:
                call()
            said = str(caught.value)
            assert "no tie" in said and "Leave tie_method out" in said
    # left out, the cuts give the piecewise-exponential fit
    model = _bayes(d, breakpoints=4)
    assert model.tie_method is None
    assert not any(s.split for s in model.target.strata)


# ---------------------------------------------------------------------------
# 5. What every fit keeps
# ---------------------------------------------------------------------------
def test_counts_order_units_and_origin():
    d = small_data(470094, counts=True, strata=True, entry=True)
    guess = sp.Weibull.from_params([3.0, 1.3])
    slow = sp.Weibull.from_params([3000.0, 1.3])
    order = np.random.default_rng(470013).permutation(24)
    rows = np.repeat(np.arange(24), d["n"].astype(int))
    shifted = {**d, "Z": d["Z"] + [5.0, -2.0]}
    scaled = {**d, "x": 1000 * d["x"], "tl": 1000 * d["tl"]}
    for prior, late in ((None, None), (guess, slow)):
        kw = dict(baseline_prior=prior)
        t, Z = np.array([1.5, 3.0]), np.array([[0.2, -0.1]])
        model = _bayes(d, **kw)
        others = [
            ({k: v[order] for k, v in d.items()}, kw, t, Z),
            ({k: v[rows] for k, v in d.items() if k != "n"}, kw, t, Z),
        ]
        if prior is None:
            others.append((shifted, kw, t, Z + [5.0, -2.0]))
        for other, kw_, t_, Z_ in others:
            fit = _bayes(other, **kw_)
            for k in (0, 1):
                for name in ("sf", "cri"):
                    assert np.allclose(
                        getattr(fit, name)(t_, Z_, stratum=k),
                        getattr(model, name)(t, Z, stratum=k),
                        rtol=1e-6,
                        atol=0,
                    )
            assert np.allclose(fit.params, model.params, rtol=1e-6, atol=0)
        fit = _bayes(scaled, baseline_prior=late)
        assert np.allclose(fit.params, model.params, rtol=1e-6, atol=0)
        for k in (0, 1):
            assert np.allclose(
                fit.cri(1000 * t, Z, stratum=k),
                model.cri(t, Z, stratum=k),
                rtol=1e-6,
                atol=0,
            )


def test_the_functions_and_the_draws_agree():
    """The closed-form means against the draws' own (rule: 5 Monte Carlo
    standard errors), and the quantile against the function it inverts."""
    d = tied_data()
    model = _bayes(d)
    t, Z = np.array([1.0, 2.5, 7.0, 12.0]), [[0.4, -0.3]]
    draws = model._survival_draws(t, Z, None, False)
    se = draws.std(axis=0) / np.sqrt(len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - model.sf(t, Z)) < 5 * se)
    cum = model.baseline(Z=Z)
    H = np.exp(model._joint()["beta"] @ (np.array(Z[0]) - model.center))
    H = H[:, None] * model._joint()["cum"][0][:, 1:]
    se = H.std(axis=0) / np.sqrt(len(H))
    assert np.all(np.abs(H.mean(axis=0) - cum["H0"]) <= 5 * se)
    q = model.qf([0.2, 0.5], Z)
    assert np.allclose(model.ff(q, Z), [0.2, 0.5], atol=1e-8)
    for m in model.draw_models(5, random_state=1):
        assert np.all(np.diff(m.sf(np.linspace(0, 40, 50), Z)) <= 0)


def test_many_tied_failures_do_not_need_the_memory(monkeypatch):
    """Thousands of failures at a few times: the sub-heights are drawn
    and summed in pieces, and the results do not depend on the pieces
    (relative 1e-9)."""
    from surpyval.bayes import cox

    rng = np.random.default_rng(470014)
    n = 40
    d = dict(
        x=rng.integers(1, 6, n).astype(float),
        Z=rng.normal(size=(n, 1)),
        c=np.zeros(n, dtype=int),
        n=rng.integers(1, 9, n).astype(float),
    )
    whole = _bayes(d)
    beta = np.linspace(-1, 1, 50)[:, None]
    lik, cum = whole.target.log_lik(beta), whole._joint()["cum"][0]
    monkeypatch.setattr(cox, "_CHUNK", 1000.0)
    pieces = _bayes(d)
    assert np.allclose(pieces.target.log_lik(beta), lik, rtol=1e-9, atol=0)
    assert np.allclose(pieces._joint()["cum"][0], cum, rtol=1e-6, atol=0)
    monkeypatch.undo()
    big = _bayes({**d, "n": 500 * d["n"]})
    assert big.diagnostics["baseline_draws"] == cox.DRAWS
    cox_fit = _cox({**d, "n": 500 * d["n"]})
    assert abs(big.params[0] - cox_fit.params[0]) < 1e-2 * np.sqrt(
        cox_fit.covariance()[0, 0]
    ) + abs(0.01 * cox_fit.params[0])
    lo, hi = big.cri(3.0, [[0.0]])
    assert lo < big.sf(3.0, [[0.0]]) < hi


# ---------------------------------------------------------------------------
# 6. Saving
# ---------------------------------------------------------------------------
def test_round_trips_and_the_schema():
    d = tied_data()
    t, Z = [2.0, 5.0], [[0.1, 0.2]]
    for ties, schema in (("efron", 8), ("breslow", None)):
        model = _bayes(d, tie_method=ties)
        saved = json.loads(json.dumps(model.to_dict(), allow_nan=False))
        if schema:
            # a reader before schema 8 would take Breslow's ties
            assert saved["schema"] == schema == required_schema(saved)
        else:
            assert saved["schema"] < 8
        for back in (
            sp.from_dict(saved),
            pickle.loads(pickle.dumps(model)),
        ):
            assert back.tie_method == ties
            assert np.array_equal(_read(back, t, Z), _read(model, t, Z))
            assert back.summary() == model.summary()
    # with no tied failures an earlier reader is right
    assert _bayes(untied_data()).to_dict()["schema"] < 8


def test_a_file_from_before_the_option_is_breslows():
    model = _bayes(tied_data(), tie_method="breslow")
    saved = json.loads(json.dumps(model.to_dict()))
    del saved["target"]["tie_method"]
    back = sp.from_dict(saved)
    assert back.tie_method == "breslow"
    assert np.array_equal(
        _read(back, [2.0], [[0.1, 0.2]]), _read(model, [2.0], [[0.1, 0.2]])
    )

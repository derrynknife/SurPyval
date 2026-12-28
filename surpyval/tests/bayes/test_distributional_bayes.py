"""``fit_bayes`` on the regressions with covariates on every parameter
(``Distributional``, ``ZeroInflated``, ``PromotionTimeCure``; the
mixture-cure regression's own tests are in
``test_mixture_cure_bayes.py``), by the Laplace engine.

The rules were fixed before the first run, with the seeds (470700 on)
and sizes:

- with flat priors on every coefficient and 600 units, each posterior
  median within 0.1 posterior standard deviations of the
  maximum-likelihood estimate and each posterior standard deviation
  within 10% of the estimate's standard error; a zero-inflation
  probability ``f0`` and a promotion-time ``theta`` keep their proper
  defaults (a flat one is refused for ``theta``), whose pull is allowed
  for: within 0.25 standard deviations.

  Restored 9 Dec 2026 (the maintainer's decision, ``DECISIONS.md``);
  the failing case xfails with its numbers (``_RECORDED_MEDIANS``). The
  history: in the zero-inflated case (seed 470712) ``f0``'s coefficient
  is 0.106 sd from the estimate against 0.1, pulled by the default on
  ``f0`` (+0.13 sd) through their correlation (-0.81). On 7 Dec 2026
  the coordinating session restated the rule after that result, giving
  ``f0`` a flat prior too; that restatement is withdrawn. A test that
  asserted the default's pull as measured then
  (``test_the_default_on_f0_moves_it_and_its_coefficient``, added with
  the restatement) was removed on 10 Dec 2026 (the maintainer's
  decision): its values and tolerances were set from the result it
  checks, and the recorded failure above carries the same numbers.
  Seeds and sizes were never changed.
- on small data with at most three free parameters, against the grid
  engine (the exact posterior to its own integration error): the
  reweighted Laplace fit's 2.5%, 50% and 97.5% points of every free
  parameter within 0.1 of the grid's 95% interval's width, and the plain
  fit's within 0.2 of it;
- the unit of time (times 1e-3 and 1e3), the unit of a covariate (times
  1/731 and 731) and, for a family on the whole line, the origin of the
  clock (with entry times given) are reparameterisations: the survival
  function and its credible interval at the rescaled times and
  covariates within 1e-5 of the reference fit's (relative), and every
  parameter's interval, carried to the reference's unit, within 1e-5;
- near the edge (three failures at time 0 among 200 units, and a cure
  fraction next to 0) with the default priors: the fit is refused,
  naming what to do, or every end of a 95% credible interval of a
  probability at the data's own covariates is inside [0, 1], and no draw
  has a likelihood of 0.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import surpyval as sp
from surpyval.bayes.regression import (
    BayesianMixtureCure,
    BayesianRegression,
    BayesianZeroInflated,
    RegressionTarget,
)
from surpyval.tests.bayes.kit import Recorded


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _se(mle, name):
    names = list(mle.parameter_names)
    return float(np.sqrt(np.diag(mle.covariance()))[names.index(name)])


# -- data ---------------------------------------------------------------------


def _weibull(n, seed):
    """Weibull lives whose scale and shape both move with a covariate, a
    fifth censored at one time."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 1))
    scale = 50.0 * np.exp(-0.3 * Z[:, 0])
    shape = 2.0 * np.exp(0.15 * Z[:, 0])
    life = scale * rng.weibull(shape)
    stop = float(np.quantile(life, 0.8))
    return np.minimum(life, stop), Z, (life > stop).astype(int)


def _normal(n, seed):
    """Normal lives (a location in time on the identity link), a fifth
    censored."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 1))
    life = 100.0 + 6.0 * Z[:, 0] + 10.0 * rng.normal(size=n)
    stop = float(np.quantile(life, 0.8))
    return np.minimum(life, stop), Z, (life > stop).astype(int)


def _zero_inflated(n, seed, share=(0.1, 0.3)):
    """Weibull lives with a share failed at time 0 that depends on a
    binary covariate; a fifth of the rest censored."""
    rng = np.random.default_rng(seed)
    Z = rng.binomial(1, 0.5, size=(n, 1)).astype(float)
    dead = rng.uniform(size=n) < np.where(Z[:, 0] > 0, share[1], share[0])
    life = 50.0 * np.exp(-0.3 * Z[:, 0]) * rng.weibull(2.0, size=n)
    stop = float(np.quantile(life, 0.8))
    x = np.where(dead, 0.0, np.minimum(life, stop))
    c = np.where(dead, 0, (life > stop).astype(int))
    return x, Z, c


def _promotion_time(n, seed, theta=1.2, follow=4.0):
    """Promotion-time lives (a Weibull F0, the covariate on theta),
    followed to ``follow`` of F0's scale."""
    rng = np.random.default_rng(seed)
    Z = rng.binomial(1, 0.5, size=(n, 1)).astype(float)
    th = theta * np.exp(0.5 * Z[:, 0])
    # S(t) = exp(-theta F0(t)): F0(T) = -log(U) / theta where below 1
    f0 = -np.log(rng.uniform(size=n)) / th
    life = np.where(
        f0 < 1.0,
        10.0 * (-np.log1p(-np.minimum(f0, 1 - 1e-16))) ** (1 / 2.0),
        np.inf,
    )
    stop = 10.0 * follow
    return np.minimum(life, stop), Z, (life > stop).astype(int)


CASES = {
    "Distributional(Weibull)": (
        lambda: sp.Distributional(sp.Weibull),
        _weibull,
        BayesianRegression,
        None,
    ),
    "Distributional(Normal)": (
        lambda: sp.Distributional(sp.Normal),
        _normal,
        BayesianRegression,
        None,
    ),
    "ZeroInflated(Weibull)": (
        lambda: sp.ZeroInflated(sp.Weibull),
        _zero_inflated,
        BayesianZeroInflated,
        "f0",
    ),
    "PromotionTimeCure(Weibull)": (
        lambda: sp.PromotionTimeCure(sp.Weibull),
        _promotion_time,
        BayesianMixtureCure,
        "theta",
    ),
}


@pytest.fixture(scope="module")
def fitted():
    out = {}
    for k, (name, (make, data, _, _)) in enumerate(CASES.items()):
        x, Z, c = data(150, 470700 + k)
        out[name] = (quietly(make().fit_bayes, x, Z, c), (x, Z, c))
    return out


# -- the posterior against the maximum-likelihood fit -------------------------


# The comparison that fails the restored rule (the maintainer's decision
# of 9 Dec 2026, DECISIONS.md): a strict expected failure of its case
# alone, with its numbers.
_RECORDED_MEDIANS = {
    "ZeroInflated(Weibull)": {
        "f0_coef_0's median": (
            "Each median within 0.1 posterior standard deviations of the "
            "maximum-likelihood estimate, f0 within 0.25 (the rule as "
            "first committed; 600 units, seed 470712): f0_coef_0's median "
            "is 0.106 sd from the estimate (0.0228 against 0.1 x 0.2143). "
            "The default Uniform(0, 1) on f0 pulls f0 (+0.13 sd, inside "
            "its 0.25) and, through their correlation of -0.81 in the "
            "likelihood, the coefficient with it."
        )
    }
}


@pytest.mark.parametrize("name", list(CASES))
def test_flat_priors_and_plenty_of_data_match_the_mle(name):
    make, data, cls, incidence = CASES[name]
    x, Z, c = data(600, 470710 + list(CASES).index(name))
    mle = quietly(make().fit, x, Z, c)
    coefficients = list(mle.parameter_names)[mle.k_dist :]
    model = quietly(
        make().fit_bayes,
        x,
        Z,
        c,
        priors={k: sp.prior.flat() for k in coefficients},
    )
    assert type(model) is cls
    assert sorted(model.default_priors) == ([incidence] if incidence else [])
    post = model.posterior
    rec = Recorded(_RECORDED_MEDIANS.get(name))
    for nm, estimate in zip(model.parameter_names, model.mle.params):
        lo, med, hi = post.quantile(nm, [stats.norm.cdf(-1), 0.5, 0.8413])
        sd = float(hi - lo) / 2
        near = 0.25 if nm == incidence else 0.1
        off = abs(float(med) - float(estimate)) / sd

        def median_near(off=off, near=near, nm=nm):
            assert off <= near, f"{nm}: {off:.4f} sd against {near}"

        rec.check(f"{nm}'s median", median_near)
        assert abs(sd / _se(model.mle, nm) - 1) < 0.1, nm
    rec.finish()


# -- the exact posterior on small data (the grid) -----------------------------


def _small(kind):
    rng = np.random.default_rng(470720)
    n = 60
    Z = rng.binomial(1, 0.5, size=(n, 1)).astype(float)
    life = rng.exponential(1.0 / (0.02 * np.exp(0.6 * Z[:, 0])))
    if kind == "Distributional(Exponential)":
        x, c = np.minimum(life, 90.0), (life > 90.0).astype(int)
        return sp.Distributional(sp.Exponential), (x, Z, c), {}
    if kind == "ZeroInflated(Exponential)":
        dead = rng.uniform(size=n) < np.where(Z[:, 0] > 0, 0.35, 0.15)
        x = np.where(dead, 0.0, np.minimum(life, 90.0))
        c = np.where(dead, 0, (life > 90.0).astype(int))
        fitter = sp.ZeroInflated(sp.Exponential, covariates={"f0": [0]})
        return fitter, (x, Z, c), {}
    th = 1.5 * np.exp(0.5 * Z[:, 0])
    f0 = -np.log(rng.uniform(size=n)) / th
    life = np.where(
        f0 < 1.0, -np.log1p(-np.minimum(f0, 1 - 1e-16)) / 0.05, np.inf
    )
    x, c = np.minimum(life, 150.0), (life > 150.0).astype(int)
    return sp.PromotionTimeCure(sp.Exponential), (x, Z, c), {}


def _log_likelihoods(kind, data, theta):
    """The log-likelihood of ``_small``'s data at each row of ``theta``,
    written out: the law of an Exponential with one covariate ``z`` on its
    rate (``Distributional``), on the ceiling of its hazard
    (``PromotionTimeCure``) or on its share of zeros (``ZeroInflated``)."""
    x, Z, c = data
    z, failed = Z[:, 0], c == 0
    rate, *rest, coef = np.asarray(theta, dtype=float).T[:, :, None]
    if kind == "Distributional(Exponential)":
        own = rate * np.exp(coef * z)
        return np.sum(failed * np.log(own) - own * x, axis=1)
    if kind == "PromotionTimeCure(Exponential)":
        ceiling = rest[0] * np.exp(coef * z)
        log_h = np.log(ceiling * rate) - rate * x
        return np.sum(failed * log_h + ceiling * np.expm1(-rate * x), axis=1)
    odds = np.log(rest[0]) - np.log1p(-rest[0]) + coef * z
    lived = -np.logaddexp(0.0, odds) + failed * np.log(rate) - rate * x
    return np.sum(np.where(x == 0, -np.logaddexp(0.0, -odds), lived), axis=1)


@pytest.fixture
def written_out(monkeypatch):
    """The grid's half a million likelihoods worked out all at once, by the
    formula (``_log_likelihoods``), and not one by one: 40 of each call,
    spread over it, are the model's own too."""

    def use(kind, data):
        own = RegressionTarget.log_lik

        def log_lik(self, theta):
            theta = np.atleast_2d(theta)
            if len(theta) < 1000:
                return own(self, theta)
            with np.errstate(all="ignore"):
                parts = np.array_split(theta, 1 + len(theta) // 20000)
                out = [_log_likelihoods(kind, data, part) for part in parts]
            out = np.concatenate(out)
            out[np.isnan(out)] = -np.inf
            some = np.linspace(0, len(theta) - 1, 40).astype(int)
            np.testing.assert_allclose(
                out[some], own(self, theta[some]), rtol=1e-10
            )
            return out

        monkeypatch.setattr(RegressionTarget, "log_lik", log_lik)

    return use


@pytest.mark.parametrize(
    "kind",
    [
        "Distributional(Exponential)",
        "ZeroInflated(Exponential)",
        "PromotionTimeCure(Exponential)",
    ],
)
def test_small_data_against_the_grid(kind, written_out):
    fitter, (x, Z, c), options = _small(kind)
    written_out(kind, (x, Z, c))
    exact = quietly(fitter.fit_bayes, x, Z, c, method="grid", **options)
    assert exact.method == "grid"
    plain = quietly(fitter.fit_bayes, x, Z, c, **options)
    weighted = quietly(fitter.fit_bayes, x, Z, c, importance=True, **options)
    assert weighted.diagnostics["importance"]
    q = [0.025, 0.5, 0.975]
    for name in exact.parameter_names:
        want = np.asarray(exact.posterior.quantile(name, q))
        width = want[2] - want[0]
        got = np.asarray(weighted.posterior.quantile(name, q))
        assert np.all(np.abs(got - want) <= 0.1 * width), (name, got, want)
        got = np.asarray(plain.posterior.quantile(name, q))
        assert np.all(np.abs(got - want) <= 0.2 * width), (name, got, want)


# -- units and origins --------------------------------------------------------


def _same_predictions(got, ref, k_time, k_cov, shift=0.0, rows=(0.0, 1.0)):
    # (above a zero-inflated model's failures at time 0)
    q = np.array([0.45, 0.6, 0.8])
    for z in rows:
        t = np.asarray(ref.qf(q, [[z]]), dtype=float)
        np.testing.assert_allclose(
            got.sf(t * k_time + shift, [[z * k_cov]]),
            ref.sf(t, [[z]]),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            got.cri(t * k_time + shift, [[z * k_cov]]),
            ref.cri(t, [[z]]),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            (got.quantile_cri(q, [[z * k_cov]]) - shift) / k_time,
            ref.quantile_cri(q, [[z]]),
            rtol=1e-5,
        )


@pytest.mark.parametrize("k", [1e-3, 1e3])
@pytest.mark.parametrize("name", list(CASES))
def test_the_unit_of_time_does_not_change_the_posterior(fitted, name, k):
    make = CASES[name][0]
    ref, (x, Z, c) = fitted[name]
    got = quietly(make().fit_bayes, x * k, Z, c)
    _same_predictions(got, ref, k, 1.0)
    assert set(got.default_priors) == set(ref.default_priors)
    # a time, or a coefficient on the identity link of one, is in the
    # unit; a coefficient on a log or logit link is not
    in_time = {
        "Distributional(Weibull)": ("alpha",),
        "Distributional(Normal)": ("mu", "sigma", "mu_coef_0"),
        "ZeroInflated(Weibull)": ("alpha",),
        "PromotionTimeCure(Weibull)": ("alpha",),
    }[name]
    for nm in ref.parameter_names:
        unit = k if nm in in_time else 1.0
        np.testing.assert_allclose(
            np.ravel(got.param_cri(nm)) / unit,
            np.ravel(ref.param_cri(nm)),
            rtol=1e-5,
        )
    np.testing.assert_allclose(
        got.diagnostics["pareto_k"], ref.diagnostics["pareto_k"], atol=1e-3
    )


@pytest.mark.parametrize("k", [1 / 731.0, 731.0])
@pytest.mark.parametrize("name", list(CASES))
def test_a_covariates_unit_does_not_change_the_posterior(fitted, name, k):
    make = CASES[name][0]
    ref, (x, Z, c) = fitted[name]
    got = quietly(make().fit_bayes, x, Z * k, c)
    _same_predictions(got, ref, 1.0, k)
    for nm in ref.parameter_names:
        unit = k if "coef" in nm else 1.0
        np.testing.assert_allclose(
            np.ravel(got.param_cri(nm)) * unit,
            np.ravel(ref.param_cri(nm)),
            rtol=1e-5,
            atol=1e-9,
        )


def test_the_clocks_origin_does_not_change_a_whole_line_familys_posterior(
    fitted,
):
    """A Normal's location moves with the clock, and nothing else does:
    the default prior of a coefficient of ``mu`` is in the spread of the
    times, not their size."""
    ref, (x, Z, c) = fitted["Distributional(Normal)"]
    fitter = sp.Distributional(sp.Normal)
    shift = 5000.0
    got = quietly(fitter.fit_bayes, x + shift, Z, c)
    _same_predictions(got, ref, 1.0, 1.0, shift=shift)
    assert got.default_priors == ref.default_priors
    for nm in ref.parameter_names:
        move = shift if nm == "mu" else 0.0
        np.testing.assert_allclose(
            np.ravel(got.param_cri(nm)) - move,
            np.ravel(ref.param_cri(nm)),
            rtol=1e-5,
            atol=1e-7,
        )
    # with the entries given (every unit entered 60 before the first
    # time): the same lives on a clock started elsewhere
    entry = np.full(len(x), float(np.min(x)) - 60.0)
    a = quietly(fitter.fit_bayes, x, Z, c, tl=entry)
    b = quietly(fitter.fit_bayes, x + shift, Z, c, tl=entry + shift)
    _same_predictions(b, a, 1.0, 1.0, shift=shift)
    assert a.default_priors == b.default_priors


def test_an_identity_links_default_prior_is_in_the_datas_unit_of_time(fitted):
    model, (x, Z, c) = fitted["Distributional(Normal)"]
    sd = float(np.std(Z[:, 0]))
    spread = float(np.std(x))
    prior = model.priors.single["mu_coef_0"]
    assert prior.scale == pytest.approx(2.5 * spread / sd, rel=1e-12)
    assert (
        "the spread of the data's times" in model.default_priors["mu_coef_0"]
    )
    # a coefficient on sigma's log link has no unit
    assert model.priors.single["sigma_coef_0"].scale == pytest.approx(
        2.5 / sd, rel=1e-12
    )
    # a Gompertz's shape is one over a time
    rng = np.random.default_rng(470730)
    u = rng.uniform(size=150)
    life = np.log1p(-np.log(u) * 0.03 / 0.002) / 0.03
    gz = quietly(
        sp.Distributional(sp.Gompertz, covariates={"shape": [0]}).fit_bayes,
        life,
        Z,
    )
    assert gz.priors.single["shape_coef_0"].scale == pytest.approx(
        2.5 / (float(np.std(life)) * sd), rel=1e-12
    )


# -- the edges ----------------------------------------------------------------


def _inside_unit_interval(model, Z, more=()):
    rows = np.unique(np.asarray(Z, dtype=float), axis=0)
    t = np.asarray(model.mle.qf([0.2, 0.6], rows[:1]), dtype=float)
    t = t[np.isfinite(t)]
    for row in rows:
        for on in ("sf", "ff"):
            ends = np.asarray(model.cri(t, [row], on=on))
            assert np.all((ends >= 0.0) & (ends <= 1.0)), (row, on, ends)
        for method in more:
            ends = np.asarray(getattr(model, method)([row]))
            assert np.all((ends >= 0.0) & (ends <= 1.0)), (row, method, ends)
    # no draw is outside the model: every one has a likelihood
    points = model.posterior.points
    assert np.all(np.isfinite(model.target.log_lik(points)))


def test_a_zero_inflation_next_to_zero_stays_in_range():
    rng = np.random.default_rng(470740)
    n = 200
    Z = rng.binomial(1, 0.5, size=(n, 1)).astype(float)
    life = 50.0 * rng.weibull(2.0, size=n)
    x = life.copy()
    # three failures at time 0, all at Z = 1
    x[np.flatnonzero(Z[:, 0] > 0)[:3]] = 0.0
    fitter = sp.ZeroInflated(sp.Weibull)
    try:
        model = quietly(fitter.fit_bayes, x, Z)
    except ValueError as err:
        assert "cannot be trusted" in str(err) and "f0" in str(err)
        return
    _inside_unit_interval(model, Z, more=("doa_cri",))
    lo, hi = model.doa_cri([[0.0]])
    assert 0.0 < lo < hi < 0.1


def test_a_cure_fraction_next_to_zero_stays_in_range_or_is_refused():
    # followed for long enough to see nearly every unit fail
    x, Z, c = _promotion_time(200, 470741, theta=4.0, follow=3.0)
    fitter = sp.PromotionTimeCure(sp.Weibull)
    try:
        model = quietly(fitter.fit_bayes, x, Z, c)
    except ValueError as err:
        assert "cannot be trusted" in str(err) and "theta" in str(err)
        return
    _inside_unit_interval(model, Z, more=("cure_cri",))


def test_a_laplace_fit_that_cannot_be_trusted_is_refused(monkeypatch):
    """Above a Pareto k of 0.7 the fit refuses, for every one of the
    families, with what to do; the refusal names something that works
    for that fit (a prior, fewer coefficients, the maximum-likelihood
    fit's own bounds): not the grid, which takes three free parameters,
    and not surpyval.pymc, which has no likelihood for these
    regressions."""
    import surpyval.bayes.engines.laplace as laplace

    monkeypatch.setattr(laplace, "K_BAD", -1.0)
    for name, (make, data, _, incidence) in CASES.items():
        x, Z, c = data(150, 470700 + list(CASES).index(name))
        with pytest.raises(ValueError, match="cannot be trusted") as err:
            quietly(make().fit_bayes, x, Z, c)
        said = str(err.value)
        assert "grid" not in said and "pymc" not in said, name
        assert "from_draws" not in said, name
        assert "maximum-likelihood fit (fit)" in said, name
        assert (incidence or "covariates=") in said, name


# -- priors -------------------------------------------------------------------


def test_the_default_priors_are_stated(fitted):
    said = fitted["ZeroInflated(Weibull)"][0].default_priors
    assert said["f0"] == "Uniform(0, 1)"
    assert said["f0_coef_0"].startswith("default: Normal(0, ")
    said = fitted["PromotionTimeCure(Weibull)"][0].default_priors
    assert said["theta"].startswith("Exponential(1)")
    assert sorted(said) == ["theta", "theta_coef_0"]
    summary = fitted["PromotionTimeCure(Weibull)"][0].summary()
    assert "theta" in summary and "default" in summary


def test_a_flat_prior_on_theta_is_always_refused():
    x, Z, c = _promotion_time(150, 470703)
    with pytest.raises(ValueError, match="theta.*cannot have a prior flat"):
        quietly(
            sp.PromotionTimeCure(sp.Weibull).fit_bayes,
            x,
            Z,
            c,
            priors={"theta": sp.prior.flat()},
        )


def test_a_prior_on_a_coefficient_pulls_it(fitted):
    ref, (x, Z, c) = fitted["Distributional(Weibull)"]
    name = "beta_coef_0"
    se = _se(ref.mle, name)
    estimate = float(ref.mle.params[ref.parameter_names.index(name)])
    centre = estimate + 2 * se
    model = quietly(
        sp.Distributional(sp.Weibull).fit_bayes,
        x,
        Z,
        c,
        priors={name: sp.Normal.from_params([centre, se])},
    )
    median = float(model.params[model.parameter_names.index(name)])
    assert estimate < median < centre
    assert name not in model.default_priors


# -- the result ---------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_the_result(fitted, name):
    model, (x, Z, c) = fitted[name]
    cls = CASES[name][2]
    assert type(model) is cls and model.method == "laplace"
    row = [[float(Z[0, 0])]]
    t = np.asarray(model.mle.qf([0.45, 0.6], row), dtype=float)
    sf = model.sf(t, row)
    lo, hi = np.moveaxis(model.cri(t, row), -1, 0)
    assert np.all((0 <= lo) & (lo < sf) & (sf < hi) & (hi <= 1))
    np.testing.assert_allclose(model.ff(t, row), 1 - sf, atol=1e-12)
    assert np.all(model.hf(t, row) > 0) and np.all(model.Hf(t, row) > 0)
    p = float(model.ff(t[0], row))
    assert float(model.qf(p, row)) == pytest.approx(t[0], rel=1e-6)
    q_lo, q_hi = model.quantile_cri(p, row)
    assert q_lo < t[0] < q_hi
    for nm, value in zip(model.parameter_names, model.params):
        p_lo, p_hi = model.param_cri(nm)
        assert p_lo < value < p_hi, nm
    assert model.posterior.draws(50, random_state=1).shape == (
        50,
        len(model.parameter_names),
    )
    for nm in model.parameter_names:
        assert nm in model.summary()
    # row log-likelihoods: their sum is the likelihood, so loo and waic
    # are the regressions'
    theta = np.asarray(model.params, dtype=float)
    rows = model.target.unit_log_lik(theta)[0]
    total = float(np.sum(rows * model.target.unit_counts()))
    assert total == pytest.approx(-model.target.neg_ll(theta), rel=1e-10)
    assert np.isfinite(model.loo().elpd) and np.isfinite(model.waic().elpd)
    # saving
    again = sp.from_dict(model.to_dict())
    assert type(again) is cls
    np.testing.assert_array_equal(again.sf(t, row), sf)
    np.testing.assert_array_equal(again.cri(t, row), model.cri(t, row))
    pickled = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(pickled.sf(t, row), sf)
    # the frequentist bounds point to the credible intervals
    for call, instead in (
        (lambda: model.cb(t, row), "cri"),
        (lambda: model.quantile_cb(0.1, row), "quantile_cri"),
        (lambda: model.param_cb(model.parameter_names[0]), "param_cri"),
    ):
        with pytest.raises(ValueError, match=instead):
            call()


def test_the_probabilities_of_the_cure_and_zero_inflated_fits(fitted):
    model, (x, Z, c) = fitted["ZeroInflated(Weibull)"]
    for z, share in ((0.0, 0.1), (1.0, 0.3)):
        lo, hi = model.doa_cri([[z]])
        assert 0 < lo < model.doa_probability([[z]]) < hi < 1
        assert lo < share < hi
        # the survival function starts below 1 by that probability
        assert float(model.sf(0.0, [[z]])) == pytest.approx(
            1 - model.doa_probability([[z]]), abs=1e-12
        )
    assert model.doa_cri([[1.0]], bound="lower") > 0
    model, _ = fitted["PromotionTimeCure(Weibull)"]
    for z in (0.0, 1.0):
        lo, hi = model.cure_cri([[z]])
        assert 0 < lo < model.cure_probability([[z]]) < hi < 1
        assert lo < np.exp(-1.2 * np.exp(0.5 * z)) < hi


def test_from_a_data_frame(fitted):
    for name, cols in (
        ("Distributional(Weibull)", {}),
        ("ZeroInflated(Weibull)", {}),
        ("PromotionTimeCure(Weibull)", {}),
    ):
        make = CASES[name][0]
        ref, (x, Z, c) = fitted[name]
        df = pd.DataFrame({"hours": x, "load": Z[:, 0], "cens": c})
        model = quietly(
            make().fit_bayes_from_df,
            df,
            x_col="hours",
            Z_cols=["load"],
            c_col="cens",
        )
        assert all(
            "coef_0" not in nm and (nm in ref.parameter_names or "load" in nm)
            for nm in model.parameter_names
        )
        np.testing.assert_allclose(model.params, ref.params, rtol=1e-8)


def test_covariates_and_links_go_to_the_fit():
    x, Z, c = _weibull(150, 470700)
    model = quietly(
        sp.Distributional(sp.Weibull).fit_bayes,
        x,
        Z,
        c,
        covariates={"alpha": [0]},
    )
    assert model.parameter_names == ["alpha", "beta", "alpha_coef_0"]
    same = quietly(sp.WeibullAFT.fit_bayes, x, Z, c)
    # the accelerated failure time model, coefficient for coefficient
    np.testing.assert_allclose(model.params, same.params, rtol=1e-4)


def test_refusals_say_what_to_do(fitted):
    _, (x, Z, c) = fitted["Distributional(Weibull)"]
    fitter = sp.Distributional(sp.Weibull)
    with pytest.raises(ValueError, match="does not take w.*counts n"):
        fitter.fit_bayes(x, Z, c, w=np.ones(len(x)))
    with pytest.raises(ValueError, match="does not take penalizer.*prior"):
        fitter.fit_bayes(x, Z, c, penalizer=0.1)
    with pytest.raises(ValueError, match="does not take center"):
        fitter.fit_bayes(x, Z, c, center=True)
    with pytest.raises(ValueError, match="does not take w"):
        fitter.fit_bayes_from_df(
            pd.DataFrame({"x": x, "z": Z[:, 0], "w": 1.0}),
            x_col="x",
            Z_cols=["z"],
            w_col="w",
        )
    schedule = {0: [(0.0, [0.0]), (5.0, [1.0])]}
    with pytest.raises(ValueError, match="time-varying.*fit_tvc"):
        fitter.fit_bayes(x[:1], schedule)
    with pytest.raises(ValueError, match="alpha_coef_0.*Leave the column"):
        quietly(fitter.fit_bayes, x, np.ones_like(Z), c)


def test_a_quantile_at_below_and_above_the_failures_at_time_zero(fitted):
    """A zero-inflated model's predictive distribution has an atom at 0
    of mass ``doa_probability``: a quantile is 0 up to that mass, itself
    included, as the maximum-likelihood model's is ("0 up to the
    probability of being dead on arrival"), and above it the time at
    which the predictive failure probability reaches ``p``. (The search
    raised below the atom's mass: both ends of its bracket were above.)"""
    model, _ = fitted["ZeroInflated(Weibull)"]
    for z in (0.0, 1.0):
        row = [[z]]
        p0 = model.doa_probability(row)
        assert float(model.ff(0.0, row)) == pytest.approx(p0, abs=1e-12)
        for p in (0.0, 1e-6, 0.5 * p0, p0 - 1e-9, p0):
            assert float(model.qf(p, row)) == 0.0, (z, p)
        for p in (p0 + 1e-6, p0 + 0.05, 0.9):
            t = float(model.qf(p, row))
            assert t > 0.0, (z, p)
            assert float(model.ff(t, row)) == pytest.approx(p, abs=1e-9)
        # the maximum-likelihood model's own convention, at its own mass
        mle = model.mle
        m0 = float(mle.doa_probability(row))
        assert float(mle.qf(0.5 * m0, row)) == 0.0
        assert float(mle.qf(m0, row)) == 0.0
        assert float(mle.qf(m0 + 0.05, row)) > 0.0
        # each draw's own quantile is 0 for the draws whose atom holds p
        lo, hi = model.quantile_cri(0.5 * p0, row)
        assert lo == 0.0 and hi == 0.0
        lo, hi = model.quantile_cri(p0, row)
        assert lo == 0.0 and hi > 0.0


def test_a_promotion_time_fit_warns_of_short_follow_up_by_its_own_names():
    """Followed for too short a time to show a plateau, the fit warns as
    the mixture-cure fit does, and names its own cure parameter
    (``theta``, not the mixture-cure model's ``lfp_p``)."""
    x, Z, c = _promotion_time(150, 470705, follow=0.8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            sp.PromotionTimeCure(sp.Weibull).fit_bayes(x, Z, c)
        except ValueError as err:
            assert "theta" in str(err)
    said = [str(w.message) for w in caught if "follow-up" in str(w.message)]
    assert said, [str(w.message)[:60] for w in caught]
    assert "posterior of theta" in said[0] and "lfp_p" not in said[0]


def _no_failure_at_zero_in_a_group(seed):
    """120 units of a Weibull in two groups of 60 (``z`` 0 and 1), with
    some failures at time 0 in the ``z = 1`` group and none in the
    ``z = 0`` group."""
    rng = np.random.default_rng(seed)
    Z = np.tile([0.0, 1.0], 60)[:, None]
    x = 10.0 * rng.weibull(1.5, size=120)
    x[np.flatnonzero(Z[:, 0] > 0)[:9]] = 0.0
    return x, Z


def _warned_here(caught, part):
    found = [w for w in caught if part in str(w.message)]
    assert len(found) == 1, [str(w.message)[:80] for w in caught]
    assert found[0].filename == __file__, found[0].filename
    return str(found[0].message)


def test_a_group_with_no_failure_at_zero_is_warned_of():
    """The maintainer's decision of 9 Dec 2026: a zero-inflated
    ``fit_bayes`` (and ``fit_bayes_from_df``) warns, at the caller's
    line, where a group of f0's covariates has no failure at time 0,
    naming the group, its count of units and the coefficient, saying
    that the posterior there is the prior's, and what to do. The
    default prior is unchanged, and data with a failure at 0 in every
    group get no such warning."""
    x, Z = _no_failure_at_zero_in_a_group(470790)
    fitter = sp.ZeroInflated(sp.Weibull)
    for fit, coef in (
        (lambda: fitter.fit_bayes(x, Z), "f0_coef_0"),
        (
            lambda: fitter.fit_bayes_from_df(
                pd.DataFrame({"t": x, "z": Z[:, 0]}), x_col="t", Z_cols=["z"]
            ),
            "f0_z",
        ),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = fit()
        said = _warned_here(caught, "failed at time 0")
        assert "in 1 of the 2 groups of f0's covariates" in said
        assert "Z[:, 0] = 0: 60 units" in said
        assert f"coefficients {coef})" in said
        assert "the prior's" in said and "say nothing about f0" in said
        assert f"priors={{'{coef}'" in said
        assert coef in model.default_priors
    # the advice followed (a prior on the coefficient, or the
    # coefficient fixed): no warning of it
    for more in (
        {"priors": {"f0_coef_0": sp.Normal.from_params([0.0, 1.0])}},
        {"fixed": {"f0_coef_0": 0.0}},
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fitter.fit_bayes(x, Z, **more)
            except ValueError:
                pass
        assert not [w for w in caught if "failed at time 0" in str(w.message)]
    # a failure at 0 in each group: no warning of it
    x[np.flatnonzero(Z[:, 0] == 0)[:4]] = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitter.fit_bayes(x, Z)
    assert not [w for w in caught if "failed at time 0" in str(w.message)]


def test_a_covariate_that_separates_the_failures_at_zero_is_warned_of():
    """A continuous covariate of f0 with every failure at time 0 above
    every other unit: the warning names the coefficient and the counts."""
    rng = np.random.default_rng(470791)
    Z = rng.normal(size=(120, 1))
    x = 10.0 * rng.weibull(1.5, size=120)
    x[Z[:, 0] > 1.0] = 0.0
    k = int(np.sum(Z[:, 0] > 1.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            sp.ZeroInflated(sp.Weibull).fit_bayes(x, Z)
        except ValueError as err:
            assert "cannot be trusted" in str(err)
    said = _warned_here(caught, "failed at time 0")
    assert "f0_coef_0 separate" in said
    assert (
        f"the {k} units that failed at time 0 from the other {120 - k}" in said
    )
    assert "the prior's" in said and "priors={'f0_coef_0'" in said


def test_groups_the_model_does_not_saturate_are_not_warned_of():
    """Where f0's covariates take more distinct values than f0 has
    parameters, a value with no failure at time 0 is not a group the
    data say nothing about: f0 there follows from the others through the
    link. An integer covariate (ages 20 to 69), and two binary
    covariates with one empty cell of four, fit with a finite maximum
    and get no warning."""
    rng = np.random.default_rng(470792)
    age = rng.integers(20, 70, size=600).astype(float)
    x = 10.0 * rng.weibull(1.5, size=600)
    x[rng.uniform(size=600) < 0.05] = 0.0
    a, b = rng.integers(0, 2, size=(2, 400)).astype(float)
    y = 10.0 * rng.weibull(1.5, size=400)
    y[(rng.uniform(size=400) < 0.15) & ~((a == 1) & (b == 1))] = 0.0
    for t, Z in ((x, age[:, None]), (y, np.column_stack([a, b]))):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                sp.ZeroInflated(sp.Weibull).fit_bayes(t, Z)
            except ValueError as err:
                assert "cannot be trusted" in str(err)
        assert not [w for w in caught if "failed at time 0" in str(w.message)]

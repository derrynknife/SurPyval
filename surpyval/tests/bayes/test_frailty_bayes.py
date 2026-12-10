"""``fit_bayes`` on the parametric shared-frailty regressions
(``WeibullFrailty`` and the other baselines; gamma, log-normal, inverse
Gaussian and positive stable frailties), by the Laplace engine with its
draws always reweighted by the exact posterior.

The rules were fixed before the first run on these data, with the seeds
(470900 on) and sizes (they are the rules of the Royston-Parmar fits,
the other always-reweighted family; a probe of the grid comparison at
another seed was seen first, and agreed to 2% of the interval's width):

- with a flat prior on the coefficient, the default on ``theta``
  (Exponential with rate 1, whose density on ``log(theta)`` is level at
  ``theta = 1``, the truth here) and 150 groups of 4: each posterior
  median within 0.2 posterior standard deviations of the
  maximum-likelihood estimate, each posterior standard deviation within
  10% of the estimate's standard error;
- on small data with two free parameters (an exponential baseline, no
  covariate), against the grid engine (the exact posterior to its own
  integration error), with a frailty the data show and without: the
  2.5%, 50% and 97.5% points of every parameter within 0.1 of the
  grid's 95% interval's width.

  Restored 9 Dec 2026 (the maintainer's decision, ``DECISIONS.md``);
  the failing case xfails with its numbers (``_RECORDED_GRID``). The
  history: on the data simulated with no frailty (seed 470920, the
  maximum-likelihood ``theta`` 0.043) there is nothing to compare: the
  fit is refused, Pareto k 0.71 against the limit of 0.7, with the
  refusal designed for such data. (A probe at another seed, 21, had
  given k 0.67 and a fit within 1.4% of the grid's width, which is why
  the rule did not allow for the refusal.) On 7 Dec 2026 the
  no-frailty half was restated twice after that result, by the
  coordinating session: first to "refused, naming what works, or within
  0.1, and the grid's 2.5% point of ``theta`` below a hundredth of its
  97.5% point" (which failed: 0.00535 and 0.3247, a ratio of 0.0165),
  then to a skew on the log scale, ``log(q50 / q2.5) > log(q97.5 /
  q50)`` (2.81 against 1.30). Both restatements are withdrawn. The seed
  and the sizes were never changed;
- the unit of time (times 1e-3 and 1e3), the unit of a covariate (times
  1/731 and 731) and a covariate's origin (plus 50) are
  reparameterisations: ``sf``, the engine's working normal and the ends
  of credible intervals within 1e-5, the reweighting itself the same
  (the rules of the Royston-Parmar tests, restored 9 Dec 2026: see
  there). The origin of the clock is not one: the baselines start at
  time 0 and the fit takes no entry times;
- ``theta`` at or near 0: over twelve small data sets simulated with no
  frailty, a fit is refused or made in the same way in three units of
  time; a refusal names the fit without frailty and an informative
  prior on ``theta``, and both of those then fit the same data; no
  credible interval of a probability at the data's covariates leaves
  [0, 1], and no draw has a likelihood of 0.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import surpyval as sp
from surpyval.bayes.frailty import BayesianFrailty
from surpyval.tests.bayes.kit import (
    ENDS,
    Recorded,
    same_reweighting,
    same_working_normal,
)


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _groups(G, m, theta, seed, family="gamma", beta=0.5, covariate=True):
    """``G`` groups of ``m`` units: a Weibull baseline (scale 10, shape
    2), a binary covariate with coefficient ``beta`` and a frailty of
    the family with parameter ``theta`` (none at 0); censored at 20."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(G), m)
    if theta <= 0:
        u = np.ones(G)
    elif family == "gamma":
        u = rng.gamma(1.0 / theta, theta, G)
    else:  # a log-normal frailty, for the other families' fits
        u = np.exp(rng.normal(0.0, np.sqrt(theta), G))
    Z = rng.binomial(1, 0.5, size=(G * m, 1)).astype(float)
    rate = u[g] * np.exp(beta * Z[:, 0] if covariate else 0.0)
    life = 10.0 * (rng.exponential(1.0, G * m) / rate) ** 0.5
    x, c = np.minimum(life, 20.0), (life > 20.0).astype(int)
    return x, (Z if covariate else None), c, g


@pytest.fixture(scope="module")
def fitted():
    x, Z, c, g = _groups(40, 6, 0.5, 470900)
    model = quietly(sp.WeibullFrailty.fit_bayes, x, Z, c, groups=g)
    return model, (x, Z, c, g)


# -- the posterior against the maximum-likelihood fit -------------------------


def test_flat_priors_and_plenty_of_data_match_the_mle():
    x, Z, c, g = _groups(150, 4, 1.0, 470910)
    model = quietly(
        sp.WeibullFrailty.fit_bayes,
        x,
        Z,
        c,
        groups=g,
        priors={"coef_0": sp.prior.flat()},
    )
    assert model.default_priors == {"theta": "Exponential(1)"}
    se = np.sqrt(np.diag(model.mle.covariance()))
    post = model.posterior
    for i, (name, estimate) in enumerate(
        zip(model.parameter_names, model.mle.params)
    ):
        lo, med, hi = post.quantile(name, [stats.norm.cdf(-1), 0.5, 0.8413])
        sd = float(hi - lo) / 2
        assert abs(float(med) - float(estimate)) <= 0.2 * sd, name
        assert abs(sd / se[i] - 1) < 0.1, name


# -- the exact posterior on small data (the grid) -----------------------------


# The case that fails the restored rule (the maintainer's decision of
# 9 Dec 2026, DECISIONS.md): a strict expected failure, with its
# numbers. If the fit is made, its comparison with the grid is checked
# as for any other case, and the record is out of date.
_RECORDED_GRID = {
    0.0: {
        "the Laplace fit": (
            "The Laplace fit's 2.5%, 50% and 97.5% points within 0.1 of "
            "the grid's 95% width (the rule as first committed; an "
            "exponential baseline, 25 groups of 4 simulated with no "
            "frailty, seed 470920; the maximum-likelihood theta 0.043): "
            "the fit is refused, Pareto k 0.71 against 0.7, so there is "
            "nothing to compare. The rule asks for a comparison where "
            "the fit is designed to refuse (data with little or no "
            "frailty)."
        )
    }
}


@pytest.mark.parametrize("theta", [0.7, 0.0])
def test_small_data_against_the_grid(theta):
    rng = np.random.default_rng(470920 + int(10 * theta))
    G, m = 25, 4
    g = np.repeat(np.arange(G), m)
    u = rng.gamma(1 / theta, theta, G)[g] if theta > 0 else np.ones(G * m)
    life = rng.exponential(1 / 0.05, G * m) / u
    x, c = np.minimum(life, 60.0), (life > 60.0).astype(int)
    fitter = sp.ExponentialFrailty
    exact = quietly(fitter.fit_bayes, x, c=c, groups=g, method="grid")
    assert exact.method == "grid"
    rec = Recorded(_RECORDED_GRID.get(theta))
    made = {}

    def laplace_fit():
        try:
            made["got"] = quietly(fitter.fit_bayes, x, c=c, groups=g)
        except ValueError as err:
            # (only the refusal designed for such data is the recorded
            # failure; any other error is raised as it is)
            if "cannot be trusted for this frailty fit" not in str(err):
                raise
            raise AssertionError(f"refused: {err}") from None

    rec.check("the Laplace fit", laplace_fit)
    if "got" not in made:
        rec.finish()
    got = made["got"]
    q = [0.025, 0.5, 0.975]
    assert got.method == "laplace"
    assert got.diagnostics["importance"]
    for name in exact.parameter_names:
        want = np.asarray(exact.posterior.quantile(name, q))
        have = np.asarray(got.posterior.quantile(name, q))
        width = want[2] - want[0]
        assert np.all(np.abs(have - want) <= 0.1 * width), (name, have, want)
    t = np.array([5.0, 20.0, 50.0])
    np.testing.assert_allclose(got.sf(t), exact.sf(t), atol=0.01)
    rec.finish()


# -- units and origins --------------------------------------------------------


def test_units_and_origins_do_not_change_the_posterior(fitted):
    ref, (x, Z, c, g) = fitted
    fitter = sp.WeibullFrailty
    t = np.quantile(x, [0.1, 0.5, 0.9])
    q = np.array([0.1, 0.5, 0.8])

    def same(got, k_time=1.0, k_cov=1.0, shift=0.0):
        for z in (0.0, 1.0):
            row = [[z * k_cov + shift]]
            np.testing.assert_allclose(
                got.sf(t * k_time, row), ref.sf(t, [[z]]), rtol=1e-5
            )
            np.testing.assert_allclose(
                got.cri(t * k_time, row), ref.cri(t, [[z]]), rtol=ENDS
            )
            np.testing.assert_allclose(
                got.quantile_cri(q, row) / k_time,
                ref.quantile_cri(q, [[z]]),
                rtol=ENDS,
            )
        for name, unit in (
            ("alpha", 1.0 / k_time),
            ("beta", 1.0),
            ("coef_0", k_cov),
            ("theta", 1.0),
        ):
            if name == "alpha" and shift:
                continue  # (the baseline at Z = 0 is another one)
            np.testing.assert_allclose(
                np.ravel(got.param_cri(name)) * unit,
                np.ravel(ref.param_cri(name)),
                rtol=ENDS,
            )
        # the working coordinates: log alpha at the covariates' means
        # (which the unit of time shifts), log beta, the coefficient
        # (per unit of the covariate) and log theta
        same_working_normal(
            got,
            ref,
            scale=[1.0, 1.0, k_cov, 1.0],
            shift=[-np.log(k_time), 0.0, 0.0, 0.0],
        )
        same_reweighting(got, ref)
        assert got.default_priors["theta"] == ref.default_priors["theta"]

    for k in (1e-3, 1e3):
        same(quietly(fitter.fit_bayes, x * k, Z, c, groups=g), k_time=k)
    for k in (1 / 731.0, 731.0):
        same(quietly(fitter.fit_bayes, x, Z * k, c, groups=g), k_cov=k)
    same(quietly(fitter.fit_bayes, x, Z + 50.0, c, groups=g), shift=50.0)


# -- theta at or near 0 -------------------------------------------------------


def _outcome(x, Z, c, g):
    try:
        model = quietly(sp.WeibullFrailty.fit_bayes, x, Z, c, groups=g)
    except ValueError as err:
        return "refused: " + str(err)[:60], None
    return "fitted", model


def test_no_frailty_is_treated_alike_in_every_unit_of_time():
    """Twelve small data sets simulated with no frailty, most of whose
    maximum-likelihood ``theta`` is on its boundary: each is refused, or
    fitted with the same interval of ``theta``, in seconds, hours and
    months alike."""
    on_the_boundary = 0
    for r in range(12):
        x, Z, c, g = _groups(15, 4, 0.0, 470930 + r)
        mle = quietly(sp.WeibullFrailty.fit, x, Z, c, groups=g)
        on_the_boundary += int(mle.theta < 1e-6)
        got = [_outcome(x * k, Z, c, g) for k in (1.0, 1e-3, 1e3)]
        assert got[0][0] == got[1][0] == got[2][0], (r, [o[0] for o in got])
        if got[0][1] is None:
            assert "PH.fit_bayes" in got[0][0] or "frailty" in got[0][0]
            continue
        ref = got[0][1]
        lo, hi = ref.param_cri("theta")
        assert 0 < lo < hi
        for other in (got[1][1], got[2][1]):
            np.testing.assert_allclose(
                other.param_cri("theta"), ref.param_cri("theta"), rtol=ENDS
            )
            assert (
                abs(
                    other.diagnostics["pareto_k"] - ref.diagnostics["pareto_k"]
                )
                <= 1e-5
            )
    # (the check means something: the boundary is there)
    assert on_the_boundary >= 3


def test_a_fit_that_cannot_be_reweighted_is_refused_naming_what_works(
    monkeypatch,
):
    import surpyval.bayes.engines.laplace as laplace

    x, Z, c, g = _groups(15, 4, 0.0, 470930)
    with monkeypatch.context() as patch:
        patch.setattr(laplace, "K_BAD", -1.0)
        with pytest.raises(ValueError, match="cannot be trusted") as err:
            quietly(sp.WeibullFrailty.fit_bayes, x, Z, c, groups=g)
    said = str(err.value)
    assert "WeibullPH.fit_bayes" in said and "prior.between" in said
    assert "grid" not in said and "pymc" not in said
    assert "from_draws" not in said
    # what it names works on these data
    plain = quietly(sp.WeibullPH.fit_bayes, x, Z, c)
    assert plain.parameter_names == ["alpha", "beta", "coef_0"]
    informed = quietly(
        sp.WeibullFrailty.fit_bayes,
        x,
        Z,
        c,
        groups=g,
        priors={"theta": sp.prior.between(0.2, 1.0)},
    )
    lo, hi = informed.param_cri("theta")
    assert 0.05 < lo < hi < 2.0
    assert "theta" not in informed.default_priors


def test_a_flat_prior_on_theta_is_always_refused(fitted):
    _, (x, Z, c, g) = fitted
    with pytest.raises(ValueError, match="theta cannot have a prior flat"):
        quietly(
            sp.WeibullFrailty.fit_bayes,
            x,
            Z,
            c,
            groups=g,
            priors={"theta": sp.prior.flat()},
        )


def test_intervals_stay_in_range_with_theta_next_to_zero():
    x, Z, c, g = _groups(20, 5, 0.02, 470950)
    model, fit = None, _outcome(x, Z, c, g)
    if fit[1] is None:
        assert "PH.fit_bayes" in fit[0] or "frailty" in fit[0]
        return
    model = fit[1]
    t = np.quantile(x, [0.1, 0.5, 0.9])
    for z in (0.0, 1.0):
        for on in ("sf", "ff"):
            ends = model.cri(t, [[z]], on=on)
            assert np.all((ends >= 0) & (ends <= 1)), (z, on)
    lo, hi = model.param_cri("theta")
    assert 0 < lo < hi
    points = model.posterior.points
    assert np.all(points[:, -1] > 0)
    assert np.all(np.isfinite(model.target.log_lik(points)))


# -- priors -------------------------------------------------------------------


def test_the_default_priors_are_stated(fitted):
    model, (x, Z, c, g) = fitted
    said = model.default_priors
    assert sorted(said) == ["coef_0", "theta"]
    assert said["theta"] == "Exponential(1)"
    sd = float(np.std(Z[:, 0]))
    assert model.priors.single["coef_0"].scale == pytest.approx(2.5 / sd)
    summary = model.summary()
    assert "theta: Exponential(1)" in summary and "40 groups" in summary
    stable = quietly(
        sp.Frailty(sp.Weibull, family="positive_stable").fit_bayes,
        x,
        Z,
        c,
        groups=g,
    )
    assert stable.default_priors["theta"] == "Uniform(0, 1)"
    lo, hi = stable.param_cri("theta")
    assert 0 < lo < hi < 1


def test_a_prior_on_theta_pulls_it(fitted):
    ref, (x, Z, c, g) = fitted
    model = quietly(
        sp.WeibullFrailty.fit_bayes,
        x,
        Z,
        c,
        groups=g,
        priors={"theta": sp.prior.between(1.5, 2.5)},
    )
    assert float(ref.params[-1]) < float(model.params[-1]) < 2.5


# -- the result ---------------------------------------------------------------


def test_the_result(fitted):
    model, (x, Z, c, g) = fitted
    assert type(model) is BayesianFrailty and model.method == "laplace"
    assert model.parameter_names == ["alpha", "beta", "coef_0", "theta"]
    assert model.family == "gamma" and model.diagnostics["importance"]
    t = np.quantile(x, [0.2, 0.5])
    for z in (0.0, 1.0):
        row = [[z]]
        sf = model.sf(t, row)
        lo, hi = np.moveaxis(model.cri(t, row), -1, 0)
        assert np.all((0 < lo) & (lo < sf) & (sf < hi) & (hi < 1))
        np.testing.assert_allclose(model.ff(t, row), 1 - sf, atol=1e-12)
        np.testing.assert_allclose(model.Hf(t, row), -np.log(sf), atol=1e-12)
        np.testing.assert_allclose(
            model.hf(t, row), model.df(t, row) / sf, rtol=1e-12
        )
        for on in ("ff", "Hf", "hf", "df"):
            a, b = np.moveaxis(model.cri(t, row, on=on), -1, 0)
            assert np.all(a < b), on
        p = float(model.ff(t[0], row))
        assert float(model.qf(p, row)) == pytest.approx(t[0], rel=1e-6)
        q_lo, q_hi = model.quantile_cri(p, row)
        assert q_lo < t[0] < q_hi
    # the population's curve against a unit's with a given frailty
    assert model.sf(t[1], [[0.0]], frailty=2.0) < model.sf(
        t[1], [[0.0]], frailty=0.5
    )
    lo, hi = model.cri(t[1], [[0.0]], frailty=1.0)
    assert lo < model.sf(t[1], [[0.0]], frailty=1.0) < hi
    for name, value in zip(model.parameter_names, model.params):
        a, b = model.param_cri(name)
        assert a < value < b, name
    tau = model.function_cri(lambda m: m.kendall_tau)
    assert 0 < tau[0] < model.mle.kendall_tau < tau[1] < 1
    with pytest.raises(ValueError, match="'Z' is required"):
        model.sf(t)
    with pytest.raises(ValueError, match="on must be one of"):
        model.cri(t, [[0.0]], on="mean")
    # the unit is the group: their log-likelihoods sum to the fitter's
    theta = np.asarray(model.mle.params, dtype=float)
    rows = model.target.unit_log_lik(theta)[0]
    assert rows.shape == (40,)
    assert float(rows.sum()) == pytest.approx(
        -model.target.neg_ll(theta), rel=1e-12
    )
    assert float(rows.sum()) == pytest.approx(-model.mle._neg_ll, rel=1e-9)
    loo, waic = model.loo(), model.waic()
    assert int(loo.units) == 40
    assert np.isfinite(loo.elpd) and np.isfinite(waic.elpd)
    # a frailty fit's pointwise terms are its groups, and say so
    assert loo.unit == waic.unit == "group"
    assert "of 40 groups" in repr(loo) and "rows" not in repr(loo)
    assert sorted(model.compare().table) == sorted(model.parameter_names)
    for call, instead in (
        (lambda: model.cb(t, [[0.0]]), "cri"),
        (lambda: model.quantile_cb(0.1, [[0.0]]), "quantile_cri"),
        (lambda: model.param_cb("theta"), "param_cri"),
    ):
        with pytest.raises(ValueError, match=instead):
            call()
    with pytest.raises(ValueError, match="no posterior predictive check"):
        model.ppc()


def test_saving_and_loading(fitted):
    model, (x, Z, c, g) = fitted
    t = np.quantile(x, [0.2, 0.5])
    again = sp.from_dict(model.to_dict())
    assert type(again) is BayesianFrailty
    np.testing.assert_array_equal(again.params, model.params)
    np.testing.assert_array_equal(again.cri(t, [[1.0]]), model.cri(t, [[1.0]]))
    assert again.loo().elpd == pytest.approx(model.loo().elpd, rel=1e-10)
    pickled = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        pickled.cri(t, [[1.0]]), model.cri(t, [[1.0]])
    )


@pytest.mark.parametrize(
    "family", ["gamma", "lognormal", "inverse_gaussian", "positive_stable"]
)
@pytest.mark.parametrize("baseline", ["Weibull", "Exponential"])
def test_every_frailty_family(family, baseline):
    rng = np.random.default_rng(470960)
    G, m = 40, 5
    g = np.repeat(np.arange(G), m)
    u = np.exp(rng.normal(0.0, 0.7, G))[g]
    Z = rng.binomial(1, 0.5, size=(G * m, 1)).astype(float)
    shape = 2.0 if baseline == "Weibull" else 1.0
    rate = u * np.exp(0.5 * Z[:, 0])
    x = 10.0 * (rng.exponential(1.0, G * m) / rate) ** (1 / shape)
    fitter = sp.Frailty(getattr(sp, baseline), family=family)
    model = quietly(fitter.fit_bayes, x, Z, groups=g)
    assert model.family == family
    upper = 1.0 if family == "positive_stable" else np.inf
    lo, hi = model.param_cri("theta")
    assert 0 < lo < hi < upper
    t = np.quantile(x, [0.2, 0.6])
    ends = model.cri(t, [[1.0]])
    assert np.all((ends > 0) & (ends < 1))
    assert np.all(ends[:, 0] < model.sf(t, [[1.0]]))
    assert np.all(model.sf(t, [[1.0]]) < ends[:, 1])
    theta = np.asarray(model.params, dtype=float)
    rows = model.target.unit_log_lik(theta)[0]
    assert float(rows.sum()) == pytest.approx(
        -model.target.neg_ll(theta), rel=1e-10
    )


def test_without_covariates():
    x, _, c, g = _groups(40, 5, 0.6, 470970, covariate=False)
    model = quietly(sp.WeibullFrailty.fit_bayes, x, c=c, groups=g)
    assert model.parameter_names == ["alpha", "beta", "theta"]
    assert list(model.default_priors) == ["theta"]
    lo, hi = model.cri(8.0)
    assert 0 < lo < model.sf(8.0) < hi < 1
    assert float(model.ff(model.qf(0.25))) == pytest.approx(0.25, abs=1e-8)


def test_from_a_data_frame(fitted):
    ref, (x, Z, c, g) = fitted
    frame = pd.DataFrame(
        {"hours": x, "load": Z[:, 0], "running": c, "site": g}
    )
    model = quietly(
        sp.WeibullFrailty.fit_bayes_from_df,
        frame,
        x_col="hours",
        group_col="site",
        Z_cols=["load"],
        c_col="running",
    )
    assert model.parameter_names == ["alpha", "beta", "load", "theta"]
    np.testing.assert_allclose(model.params, ref.params, rtol=1e-8)
    # predicting from a frame of the same columns
    at = pd.DataFrame({"load": [1.0]})
    assert float(model.sf(8.0, at)) == pytest.approx(
        float(ref.sf(8.0, [[1.0]])), rel=1e-8
    )


def test_refusals_say_what_to_do(fitted):
    _, (x, Z, c, g) = fitted
    fit = sp.WeibullFrailty.fit_bayes
    with pytest.raises(ValueError, match="does not take weights.*counts n"):
        fit(x, Z, c, groups=g, w=np.ones(len(x)))
    with pytest.raises(ValueError, match="does not take penalizer.*prior"):
        fit(x, Z, c, groups=g, penalizer=0.1)
    with pytest.raises(ValueError, match="does not take init"):
        fit(x, Z, c, groups=g, init=[10.0, 2.0, 0.0, 0.5])
    with pytest.raises(ValueError, match="does not take colour"):
        fit(x, Z, c, groups=g, colour="red")
    schedule = {0: [(0.0, [0.0]), (5.0, [1.0])]}
    with pytest.raises(ValueError, match="time-varying"):
        fit(x[:1], schedule, groups=g[:1])
    with pytest.raises(ValueError, match="maximum-likelihood fit.*groups"):
        fit(x, Z, c)
    left = np.where(np.arange(len(c)) == 0, -1, c)
    with pytest.raises(
        ValueError, match="maximum-likelihood fit.*right-censored"
    ):
        fit(x, Z, left, groups=g)
    with pytest.raises(ValueError, match="coef_1.*Leave the column"):
        quietly(fit, x, np.column_stack([Z, 2 * Z]), c, groups=g)
    with pytest.raises(ValueError, match="does not take a formula"):
        sp.WeibullFrailty.fit_bayes_from_df(
            pd.DataFrame({"x": x, "z": Z[:, 0], "g": g}),
            x_col="x",
            group_col="g",
            formula="z",
        )

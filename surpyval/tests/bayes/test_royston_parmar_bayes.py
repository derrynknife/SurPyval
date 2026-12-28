"""``fit_bayes`` on the Royston-Parmar (spline) models: the univariate
``RoystonParmar`` and the regressions (``RoystonParmarPH``,
``RoystonParmarPO``), by the Laplace engine with its draws always
reweighted by the exact posterior.

The rules were fixed before the first run, with the seeds (470800 on)
and sizes:

- with flat priors and 600 units, each posterior median within 0.2
  posterior standard deviations of the maximum-likelihood estimate and
  each posterior standard deviation within 10% of the estimate's
  standard error. (0.2, not the regressions' 0.1: these quantiles are
  those of 1,024 reweighted draws, not the normal's own, and the
  posterior is cut off where the spline stops rising.)
- on small data with at most three free parameters, against the grid
  engine (the exact posterior to its own integration error, 0 where the
  spline is not a survival curve): the Laplace fit's 2.5%, 50% and 97.5%
  points of every parameter within 0.1 of the grid's 95% interval's
  width. There is no fit without reweighting to compare: the draws are
  always reweighted.
- the unit of time (times 1e-3 and 1e3), the unit of a covariate (times
  1/731 and 731) and a covariate's origin (plus 50) are
  reparameterisations: the survival function, the quantiles and the
  ends of every credible interval at the rescaled times and covariates
  within 1e-5 of the reference fit's (relative), and the normal the
  engine laid in its working coordinates (its mean within 1e-5 of a
  standard deviation, its covariance within 1e-5 of the standard
  deviations' products); the reweighting the same
  (``kit.same_reweighting``: the same number of draws outside the
  model, each sorted weight to 1e-5 of itself or of the mean weight,
  whichever is larger, Pareto k to 1e-5);
  ``gamma_0`` moved by ``-gamma_1 log k``; over twelve small data sets
  the same fits are refused, and the same number of draws is outside
  the model, in every unit of time. (The origin of the clock is not
  one: the spline is in log time from 0.)

  Restored 9 Dec 2026 (the maintainer's decision, ``DECISIONS.md``),
  then changed on 16 Dec 2026 (the maintainer's decision): the weights
  to 1e-5 of themselves or of the mean weight, and one end (below) to
  the resolution of a weighted quantile. The history: the interval
  ends were first
  held to 1e-5 (a rule written before the first run but never
  committed), and in the regression on the hazard scale (seed 470801)
  the upper 97.5% point of ``sf`` at the median time at ``z = 0`` is
  3.85e-5 from the reference's in each of the five rescaled fits, which
  agree with each other to 1e-7. The cause is the smoothing of the
  importance weights, which gives the largest ones their values by
  rank: two draws with nearly tied ratios swap ranks when the peak
  search stops 1e-7 away. The weights were first compared each to 1e-5
  of itself, and in the univariate fit at times x 0.001 (seed 470800)
  one of 1,022, the smallest (4e-9, 4e-6 of the mean), is 7.0e-5 of
  itself away. On 7 Dec 2026 the coordinating session restated these
  rules after those results (1e-4 on interval ends; the weights to 1e-5
  of the mean weight, then by their total variation to 1e-6); the
  restatements are withdrawn. On 9 Dec 2026 the two failures were
  recorded as strict expected failures, but which comparisons fail
  depends on the platform and library build (on arm64 the end is
  within 1e-7 and a weight fails at times x 1000 instead), so on 16 Dec
  2026 the recorded failures were dropped for the rules above. Seeds
  and sizes were never changed.
- no draw outside the model counts: every posterior point is a survival
  curve, every end of a 95% interval of ``sf`` at the data's covariates
  is inside [0, 1], and each draw's cumulative hazard rises with time; a
  fit the engine cannot reweight is refused, naming a smaller ``df``.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import surpyval as sp
from surpyval.bayes import BayesianRegression
from surpyval.bayes.spline import (
    BayesianRoystonParmar,
    inside_model,
    lowest_slopes,
)
from surpyval.tests.bayes.kit import (
    ENDS,
    Recorded,
    same_reweighting,
    same_weighted_quantile,
    same_working_normal,
)
from surpyval.univariate.parametric.royston_parmar import _lowest_slope


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _lives(n, seed, censor=0.8):
    """Lives from a mixture of two Weibulls (a shape no Weibull has), a
    fifth censored at one time."""
    rng = np.random.default_rng(seed)
    early = rng.uniform(size=n) < 0.3
    life = np.where(
        early, 4.0 * rng.weibull(1.2, size=n), 12.0 * rng.weibull(3.0, size=n)
    )
    stop = float(np.quantile(life, censor))
    return np.minimum(life, stop), (life > stop).astype(int)


def _regression(n, seed, scale="hazard"):
    """Proportional hazards (or odds) lives with one binary covariate, a
    fifth censored."""
    rng = np.random.default_rng(seed)
    Z = rng.binomial(1, 0.5, size=(n, 1)).astype(float)
    u = rng.uniform(size=n)
    if scale == "hazard":
        life = 10.0 * (-np.log(u) * np.exp(-0.5 * Z[:, 0])) ** (1 / 1.5)
    else:
        # the survival odds multiplied by exp(0.5 z): a log-logistic
        odds = (1 - u) / u * np.exp(-0.5 * Z[:, 0])
        life = 10.0 * odds ** (1 / 2.0)
    stop = float(np.quantile(life, 0.8))
    return np.minimum(life, stop), Z, (life > stop).astype(int)


@pytest.fixture(scope="module")
def univariate():
    x, c = _lives(150, 470800)
    return quietly(sp.RoystonParmar.fit_bayes, x, c, df=3), (x, c)


@pytest.fixture(scope="module")
def regressions():
    out = {}
    for k, scale in enumerate(("hazard", "odds")):
        x, Z, c = _regression(150, 470801 + k, scale)
        fitter = sp.RoystonParmarRegression(df=2, scale=scale)
        out[scale] = (quietly(fitter.fit_bayes, x, Z, c), (x, Z, c), fitter)
    return out


# -- the model's edge ---------------------------------------------------------


def test_the_lowest_slope_is_the_models_own():
    rng = np.random.default_rng(470810)
    knots = np.sort(rng.normal(size=5))
    gamma = rng.normal(size=(500, 5))
    want = np.array([_lowest_slope(knots, g)[0] for g in gamma])
    got, first, last = lowest_slopes(knots, gamma)
    np.testing.assert_allclose(got, want, atol=1e-12)
    # inside exactly where with_params takes the coefficients
    model = sp.RoystonParmar.fit(np.exp(rng.normal(size=60)), knots=knots)
    for g, inside in zip(gamma[:200], inside_model(knots, gamma[:200])):
        try:
            model.with_params(g)
            taken = True
        except ValueError:
            taken = False
        assert taken == bool(inside)


def _all_inside(model, knots, k):
    points = model.posterior.points[:, :k]
    assert np.all(inside_model(knots, points))
    assert np.all(model.posterior.weights > 0)
    kept = len(model.posterior.weights)
    assert kept + model.diagnostics["outside_model"] == 1024


def test_no_draw_outside_the_model_counts(univariate, regressions):
    model, (x, c) = univariate
    _all_inside(model, model.knots, 4)
    t = np.quantile(x, [0.05, 0.3, 0.6, 0.9])
    ends = model.cri(t)
    assert np.all((ends >= 0) & (ends <= 1))
    # every draw's cumulative hazard rises with time
    grid = np.exp(np.linspace(np.log(x.min()) - 2, np.log(x.max()) + 2, 400))
    H = model._per_draw("Hf", grid)
    assert np.all(np.diff(H, axis=1) >= 0)
    for scale, (fit, (x, Z, c), _) in regressions.items():
        _all_inside(fit, fit.target.knots, 3)
        for z in (0.0, 1.0):
            ends = fit.cri(t, [[z]])
            assert np.all((ends >= 0) & (ends <= 1)), scale
            lo, hi = np.moveaxis(fit.cri(grid, [[z]], on="Hf"), -1, 0)
            assert np.all(np.diff(lo) >= -1e-12), scale
            assert np.all(np.diff(hi) >= -1e-12), scale


def test_a_spline_near_its_edge_leaves_out_what_is_outside():
    """Twenty-five units and four knots: a good share of the normal's
    draws are splines that fall somewhere. None is in the result, and
    the intervals are of survival curves."""
    x, c = _lives(25, 470811, censor=1.0)
    try:
        model = quietly(sp.RoystonParmar.fit_bayes, x, df=3)
    except ValueError as err:
        assert "smaller df" in str(err)
        return
    assert model.diagnostics["outside_model"] > 0
    _all_inside(model, model.knots, 4)
    assert model.diagnostics["importance"]
    t = np.quantile(x, [0.1, 0.5, 0.9])
    lo, hi = np.moveaxis(model.cri(t), -1, 0)
    assert np.all((0 <= lo) & (lo < model.sf(t)) & (model.sf(t) < hi))
    assert np.all(hi <= 1)


def test_a_fit_that_cannot_be_reweighted_is_refused(monkeypatch):
    import surpyval.bayes.engines.laplace as laplace

    monkeypatch.setattr(laplace, "K_BAD", -1.0)
    x, c = _lives(150, 470800)
    with pytest.raises(ValueError, match="too far.*reweighted") as err:
        quietly(sp.RoystonParmar.fit_bayes, x, c, df=3)
    said = str(err.value)
    assert "smaller df" in said and "RoystonParmar.fit_bayes" in said
    assert "Weibull.fit_bayes" in said
    assert "grid" not in said and "from_draws" not in said
    xr, Z, cr = _regression(150, 470801)
    with pytest.raises(ValueError, match="too far.*reweighted") as err:
        quietly(sp.RoystonParmarPH.fit_bayes, xr, Z, cr)
    said = str(err.value)
    assert "RoystonParmarRegression(df=...)" in said
    assert "WeibullPH.fit_bayes" in said
    assert "grid" not in said and "from_draws" not in said


def test_a_refusal_to_reweight_says_what_happened(monkeypatch):
    """The refusal states Pareto k and how many draws were outside the
    model, says so when none was, and names a smaller ``df`` only where
    there is one."""
    import surpyval.bayes.engines.laplace as laplace

    monkeypatch.setattr(laplace, "K_BAD", -1.0)
    x = sp.Weibull.random(100, 10.0, 2.0, random_state=470812)
    with pytest.raises(ValueError, match="too far.*reweighted") as err:
        quietly(sp.RoystonParmar.fit_bayes, x, df=1)
    said = str(err.value)
    assert "Pareto k" in said and "cut off" not in said
    assert "None of its 1024 draws is outside the model" in said
    assert "no smaller df" in said and "fit with a smaller df" not in said
    assert "Weibull.fit_bayes" in said
    from surpyval.bayes.spline import unweighted_refusal

    said = str(
        unweighted_refusal("fit", "RP(df=...)", "Weibull", 0.9, 3, 12, 1024)
    )
    assert "12 of its 1024 draws are outside the model" in said
    assert "fit with a smaller df (RP(df=...); this fit has df=3" in said
    said = str(
        unweighted_refusal("fit", "RP(df=...)", "Weibull", 0.9, 2, 1, 9)
    )
    assert "1 of its 9 draws is outside the model" in said


def test_a_peak_on_the_edge_is_refused(monkeypatch):
    import surpyval.bayes.spline as spline

    def on_the_edge(*args, **kwargs):
        raise ValueError(
            "The posterior's curvature at its peak is not finite (the "
            "peak is at the edge of where the density is defined)"
        )

    monkeypatch.setattr(spline, "fit_target", on_the_edge)
    x, c = _lives(150, 470800)
    with pytest.raises(ValueError, match="peaks on the edge") as err:
        quietly(sp.RoystonParmar.fit_bayes, x, c, df=3)
    assert "smaller df" in str(err.value)
    assert "Weibull.fit_bayes" in str(err.value)
    assert "from_draws" not in str(err.value)


# -- the posterior against the maximum-likelihood fit -------------------------


def _matches_the_mle(model, se):
    post = model.posterior
    for i, (name, estimate) in enumerate(
        zip(model.parameter_names, model.mle.params)
    ):
        lo, med, hi = post.quantile(name, [stats.norm.cdf(-1), 0.5, 0.8413])
        sd = float(hi - lo) / 2
        assert abs(float(med) - float(estimate)) <= 0.2 * sd, name
        assert abs(sd / se[i] - 1) < 0.1, name


def test_flat_priors_and_plenty_of_data_match_the_mle():
    x, c = _lives(600, 470820)
    model = quietly(sp.RoystonParmar.fit_bayes, x, c, df=3)
    assert model.default_priors == {}
    _matches_the_mle(model, np.sqrt(np.diag(model.mle.covariance())))
    t = np.quantile(x, [0.2, 0.6])
    np.testing.assert_allclose(model.sf(t), model.mle.sf(t), atol=5e-3)


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_a_regressions_flat_priors_and_plenty_of_data_match_the_mle(scale):
    x, Z, c = _regression(600, 470821, scale)
    fitter = sp.RoystonParmarRegression(df=3, scale=scale)
    model = quietly(
        fitter.fit_bayes, x, Z, c, priors={"coef_0": sp.prior.flat()}
    )
    assert model.default_priors == {}
    _matches_the_mle(model, np.sqrt(np.diag(model.mle.covariance())))


# -- the exact posterior on small data (the grid) -----------------------------


def _against_the_grid(exact, got):
    assert exact.method == "grid" and got.method == "laplace"
    assert got.diagnostics["importance"]
    q = [0.025, 0.5, 0.975]
    for name in exact.parameter_names:
        want = np.asarray(exact.posterior.quantile(name, q))
        have = np.asarray(got.posterior.quantile(name, q))
        width = want[2] - want[0]
        assert np.all(np.abs(have - want) <= 0.1 * width), (name, have, want)


@pytest.mark.parametrize("df", [1, 2])
def test_small_data_against_the_grid(df):
    x, c = _lives(30, 470830 + df)
    exact = quietly(sp.RoystonParmar.fit_bayes, x, c, df=df, method="grid")
    got = quietly(sp.RoystonParmar.fit_bayes, x, c, df=df)
    _against_the_grid(exact, got)
    t = np.quantile(x, [0.2, 0.6])
    np.testing.assert_allclose(got.sf(t), exact.sf(t), atol=0.01)


def test_a_small_regression_against_the_grid():
    x, Z, c = _regression(40, 470833)
    fitter = sp.RoystonParmarRegression(df=1)
    exact = quietly(fitter.fit_bayes, x, Z, c, method="grid")
    got = quietly(fitter.fit_bayes, x, Z, c)
    _against_the_grid(exact, got)


# -- units and origins --------------------------------------------------------


@pytest.mark.parametrize("k", [1e-3, 1e3])
def test_the_unit_of_time_does_not_change_the_posterior(univariate, k):
    ref, (x, c) = univariate
    got = quietly(sp.RoystonParmar.fit_bayes, x * k, c, df=3)
    t = np.quantile(x, [0.1, 0.5, 0.9])
    q = np.array([0.1, 0.5, 0.8])
    np.testing.assert_allclose(got.sf(t * k), ref.sf(t), rtol=1e-5)
    np.testing.assert_allclose(got.qf(q) / k, ref.qf(q), rtol=1e-5)
    same_working_normal(got, ref)
    same_reweighting(got, ref)
    np.testing.assert_allclose(got.cri(t * k), ref.cri(t), rtol=ENDS)
    np.testing.assert_allclose(
        got.cri(t * k, on="hf") * k, ref.cri(t, on="hf"), rtol=ENDS
    )
    np.testing.assert_allclose(
        got.quantile_cri(q) / k, ref.quantile_cri(q), rtol=ENDS
    )
    for name in ref.parameter_names[1:]:
        np.testing.assert_allclose(
            got.param_cri(name), ref.param_cri(name), rtol=ENDS, atol=1e-7
        )
    # gamma_0 moves by -gamma_1 log k, draw by draw
    a, b = got.posterior.points, ref.posterior.points
    np.testing.assert_allclose(
        a[:, 0] + a[:, 1] * np.log(k), b[:, 0], rtol=1e-5, atol=1e-6
    )


# The upper 97.5% end of sf at the median time (at z = 0, on the hazard
# scale, seed 470801) is a weighted quantile of 1,024 reweighted draws,
# whose smoothed weights are set by rank. It is compared in probability,
# to the weight of one draw at that level (``kit.same_weighted_quantile``;
# the maintainer's decision of 16 Dec 2026), not to 1e-5 in value: the
# resolution of a weighted quantile is the mass of the draws it falls
# between, and in probability the check does not depend on which of two
# nearly tied draws ranks first. Measured (16 Dec 2026, arm64): the end is
# 0.642455, between draws of weight 1.40e-3 and 1.50e-3 whose values are
# 0.64021 and 0.64743, so one draw's weight there spans 7.5e-3 in value
# (1.2% of the end). The rescaled fits' ends were 3.85e-5 (relative) from
# the reference's on Linux 3.13 (0.64246 against 0.64248), about 5e-6 in
# probability at that slope, and are within 1.4e-7 on arm64 (2e-8 in
# probability): both far inside one draw's weight, which a mistaken
# transformation of the unit (moving every draw) would not be.
def _sf_draws(model, t, row):
    """Each draw's sf at time ``t`` and covariates ``row``, and the
    draws' weights: what ``cri`` takes the quantiles of."""
    values = model._per_draw("sf")(np.array([t]), np.asarray(row, float))
    return values[:, 0], model._weights()


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_units_and_origins_do_not_change_a_regressions_posterior(
    regressions, scale
):
    ref, (x, Z, c), fitter = regressions[scale]
    t = np.quantile(x, [0.1, 0.5, 0.9])
    q = np.array([0.1, 0.5, 0.8])
    # The reference's own answers, asked for once: each of the five fits is
    # compared with the same ones
    of_ref = {
        z: {
            "sf": ref.sf(t, [[z]]),
            "cri": np.asarray(ref.cri(t, [[z]])),
            "draws": _sf_draws(ref, t[1], [[z]]),
            "quantile_cri": ref.quantile_cri(q, [[z]]),
        }
        for z in (0.0, 1.0)
    }
    coef_of_ref = np.ravel(ref.param_cri("coef_0"))

    def same(got, k_time=1.0, k_cov=1.0, shift=0.0):
        for z in (0.0, 1.0):
            row = [[z * k_cov + shift]]
            np.testing.assert_allclose(
                got.sf(t * k_time, row), of_ref[z]["sf"], rtol=1e-5
            )
            have = np.asarray(got.cri(t * k_time, row))
            want = of_ref[z]["cri"]
            # every end but the upper end at the median time, then that
            # end alone, to the resolution of a weighted quantile
            # (_sf_draws)
            rest = np.ones(want.shape, dtype=bool)
            rest[1, 1] = False
            np.testing.assert_allclose(have[rest], want[rest], rtol=ENDS)
            same_weighted_quantile(
                _sf_draws(got, t[1] * k_time, row),
                of_ref[z]["draws"],
                have[1, 1],
                want[1, 1],
                0.975,
            )
            np.testing.assert_allclose(
                got.quantile_cri(q, row) / k_time,
                of_ref[z]["quantile_cri"],
                rtol=ENDS,
            )
        np.testing.assert_allclose(
            np.ravel(got.param_cri("coef_0")) * k_cov,
            coef_of_ref,
            rtol=ENDS,
        )
        # the working coordinates: the spline at the middle of its
        # knots and at the covariates' means, gamma_1, gamma_2 and the
        # coefficient, which alone is in the covariate's unit
        same_working_normal(got, ref, [1.0, 1.0, 1.0, k_cov])
        same_reweighting(got, ref)

    for k in (1e-3, 1e3):
        same(quietly(fitter.fit_bayes, x * k, Z, c), k_time=k)
    for k in (1 / 731.0, 731.0):
        same(quietly(fitter.fit_bayes, x, Z * k, c), k_cov=k)
    same(quietly(fitter.fit_bayes, x, Z + 50.0, c), shift=50.0)


def test_the_same_fits_are_refused_in_every_unit_of_time():
    """Twelve small data sets with four knots, where some fits are near
    the edge: whether each is refused, and how many of its draws are
    outside the model, is the same in every unit of time."""

    def outcome(x, c):
        try:
            model = quietly(sp.RoystonParmar.fit_bayes, x, c, df=3)
        except ValueError as err:
            return str(err)[:40]
        return int(model.diagnostics["outside_model"])

    seen = []
    for r in range(12):
        x, c = _lives(20, 470840 + r)
        got = [outcome(x * k, c) for k in (1.0, 1e-3, 1e3)]
        assert got[0] == got[1] == got[2], (r, got)
        seen.append(got[0])
    # (the check means something: some of them have draws outside)
    assert any(isinstance(v, int) and v > 0 for v in seen) or any(
        isinstance(v, str) for v in seen
    )


def test_a_far_covariate_origin_is_not_a_loss_of_draws():
    """With covariates of 0 a thousand units from the data's, the
    baseline there is past the largest double for many draws although
    every row's own cumulative hazard is moderate: the likelihood is
    computed at the covariates' means, so no such draw is given a
    likelihood of 0."""
    x, Z, c = _regression(150, 470801)
    fitter = sp.RoystonParmarRegression(df=2)
    ref = quietly(fitter.fit_bayes, x, Z, c)
    t = np.quantile(x, [0.1, 0.5, 0.9])
    for shift in (-1000.0, 1000.0):
        got = quietly(fitter.fit_bayes, x, Z + shift, c)
        same_working_normal(got, ref)
        same_reweighting(got, ref)
        np.testing.assert_allclose(
            got.sf(t, [[1.0 + shift]]), ref.sf(t, [[1.0]]), rtol=1e-5
        )
        np.testing.assert_allclose(
            got.cri(t, [[1.0 + shift]]), ref.cri(t, [[1.0]]), rtol=ENDS
        )


# -- priors -------------------------------------------------------------------


def test_the_default_priors_are_stated(univariate, regressions):
    model, _ = univariate
    assert model.default_priors == {}
    assert "gamma_0: no prior given; flat" in model.summary()
    fit, (x, Z, c), _ = regressions["hazard"]
    assert list(fit.default_priors) == ["coef_0"]
    sd = float(np.std(Z[:, 0]))
    assert fit.priors.single["coef_0"].scale == pytest.approx(2.5 / sd)


def test_a_prior_on_a_spline_coefficient_pulls_it(univariate):
    ref, (x, c) = univariate
    se = float(np.sqrt(ref.mle.covariance()[2, 2]))
    estimate = float(ref.mle.params[2])
    centre = estimate + 2 * se
    model = quietly(
        sp.RoystonParmar.fit_bayes,
        x,
        c,
        df=3,
        priors={"gamma_2": sp.Normal.from_params([centre, se])},
    )
    assert estimate < float(model.params[2]) < centre


# -- the results --------------------------------------------------------------


def test_the_univariate_result(univariate):
    model, (x, c) = univariate
    assert type(model) is BayesianRoystonParmar and model.method == "laplace"
    assert model.parameter_names == [f"gamma_{i}" for i in range(4)]
    t = np.quantile(x, [0.2, 0.5])
    sf = model.sf(t)
    lo, hi = np.moveaxis(model.cri(t), -1, 0)
    assert np.all((0 < lo) & (lo < sf) & (sf < hi) & (hi < 1))
    np.testing.assert_allclose(model.ff(t), 1 - sf, atol=1e-12)
    np.testing.assert_allclose(model.Hf(t), -np.log(sf), atol=1e-12)
    np.testing.assert_allclose(model.hf(t), model.df(t) / sf, rtol=1e-12)
    for on in ("ff", "Hf", "hf", "df"):
        a, b = np.moveaxis(model.cri(t, on=on), -1, 0)
        assert np.all(a < b), on
    np.testing.assert_allclose(model.cri(t, on="F"), model.cri(t, on="ff"))
    np.testing.assert_allclose(
        model.cri(t, on="ff"), 1 - model.cri(t)[:, ::-1], atol=1e-12
    )
    assert model.cri(t, bound="lower").shape == (2,)
    assert model.sf(0.0) == 1.0 and model.sf(np.inf) == 0.0
    p = np.array([0.1, 0.5])
    np.testing.assert_allclose(model.ff(model.qf(p)), p, atol=1e-8)
    q_lo, q_hi = np.moveaxis(model.quantile_cri(p), -1, 0)
    assert np.all((q_lo < model.qf(p)) & (model.qf(p) < q_hi))
    lives = model.random(400, random_state=3)
    assert lives.shape == (400,) and np.all(lives > 0)
    np.testing.assert_array_equal(lives, model.random(400, random_state=3))
    assert abs(np.mean(lives > t[1]) - sf[1]) < 0.08
    for name, value in zip(model.parameter_names, model.params):
        a, b = model.param_cri(name)
        assert a < value < b
    # rows: their sum is the likelihood fit maximises
    theta = np.asarray(model.mle.params, dtype=float)
    rows = model.target.unit_log_lik(theta)[0]
    total = float(rows @ model.target.unit_counts())
    assert total == pytest.approx(-model.mle._objective(theta), rel=1e-12)
    assert np.isfinite(model.loo().elpd) and np.isfinite(model.waic().elpd)
    assert model.diagnose().ok in (True, False)
    assert sorted(model.compare().table) == model.parameter_names
    with pytest.raises(ValueError, match="on must be one of"):
        model.cri(t, on="mean")
    for call, instead in (
        (lambda: model.cb(t), "cri"),
        (lambda: model.quantile_cb(0.1), "quantile_cri"),
        (lambda: model.param_cb("gamma_0"), "param_cri"),
    ):
        with pytest.raises(ValueError, match=instead):
            call()


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_survival_is_exactly_one_at_and_below_the_origin(seed):
    # Every draw's survival is exactly 1 there, but their posterior mean
    # was the sum of the weights, 1 only to a rounding: for seeds 2 and 3
    # 1.0000000000000004 (on arm64), a survival above 1 and a negative
    # cumulative hazard. The predictive is now exact there, as the
    # parametric fits' is, and sf + ff is 1 everywhere.
    x = sp.Weibull.random(80, 10.0, 2.0, random_state=seed)
    model = quietly(sp.RoystonParmar.fit_bayes, x, df=2)
    at = np.array([-1.0, 0.0])
    np.testing.assert_array_equal(model.sf(at), [1.0, 1.0])
    np.testing.assert_array_equal(model.ff(at), [0.0, 0.0])
    np.testing.assert_array_equal(model.Hf(at), [0.0, 0.0])
    t = np.quantile(x, [0.01, 0.2, 0.5, 0.9])
    sf, ff = model.sf(t), model.ff(t)
    assert np.all((0 < sf) & (sf < 1))
    np.testing.assert_array_equal(sf + ff, 1.0)
    assert model.sf(np.inf) == 0.0 and model.ff(np.inf) == 1.0


def test_saving_and_loading(univariate, regressions):
    model, (x, c) = univariate
    t = np.quantile(x, [0.2, 0.5])
    again = sp.from_dict(model.to_dict())
    assert type(again) is BayesianRoystonParmar
    np.testing.assert_array_equal(again.sf(t), model.sf(t))
    np.testing.assert_array_equal(again.cri(t), model.cri(t))
    np.testing.assert_array_equal(again.params, model.params)
    assert again.loo().elpd == pytest.approx(model.loo().elpd, rel=1e-10)
    pickled = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(pickled.cri(t), model.cri(t))
    for scale, (fit, (x, Z, c), _) in regressions.items():
        again = sp.from_dict(fit.to_dict())
        assert type(again) is BayesianRegression
        np.testing.assert_array_equal(
            again.cri(t, [[1.0]]), fit.cri(t, [[1.0]])
        )
        # the loaded target still knows the model's edge
        assert again.target.knots is not None
        assert np.isinf(again.target.neg_ll([-3.0, -1.0, 0.0, 0.0]))
        pickled = pickle.loads(pickle.dumps(fit))
        np.testing.assert_array_equal(
            pickled.cri(t, [[1.0]]), fit.cri(t, [[1.0]])
        )


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_the_regressions_result(regressions, scale):
    model, (x, Z, c), fitter = regressions[scale]
    assert type(model) is BayesianRegression and model.method == "laplace"
    assert model.parameter_names == ["gamma_0", "gamma_1", "gamma_2", "coef_0"]
    t = np.quantile(x, [0.2, 0.5])
    for z in (0.0, 1.0):
        row = [[z]]
        sf = model.sf(t, row)
        lo, hi = np.moveaxis(model.cri(t, row), -1, 0)
        assert np.all((0 < lo) & (lo < sf) & (sf < hi) & (hi < 1))
        for on in ("hf", "Hf"):
            a, b = np.moveaxis(model.cri(t, row, on=on), -1, 0)
            value = getattr(model, on)(t, row)
            assert np.all((0 < a) & (a < value) & (value < b)), on
        p = float(model.ff(t[0], row))
        assert float(model.qf(p, row)) == pytest.approx(t[0], rel=1e-6)
        q_lo, q_hi = model.quantile_cri(p, row)
        assert q_lo < t[0] < q_hi
    # the coefficient's interval holds the maximum-likelihood estimate
    lo, hi = model.param_cri("coef_0")
    assert lo < float(model.mle.params[-1]) < hi
    theta = np.asarray(model.params, dtype=float)
    rows = model.target.unit_log_lik(theta)[0]
    total = float(np.sum(rows * model.target.unit_counts()))
    assert total == pytest.approx(-model.target.neg_ll(theta), rel=1e-10)
    # the likelihood at the covariates' means is the fitter's own
    assert model.target.neg_ll(theta) == pytest.approx(
        float(model.target.fitter.neg_ll(model.target.data, *theta)),
        rel=1e-10,
    )
    assert np.isfinite(model.loo().elpd) and np.isfinite(model.waic().elpd)
    assert model.loo().unit == "row"
    for call, instead in (
        (lambda: model.cb(t, [[0.0]]), "cri"),
        (lambda: model.quantile_cb(0.1, [[0.0]]), "quantile_cri"),
        (lambda: model.param_cb("coef_0"), "param_cri"),
    ):
        with pytest.raises(ValueError, match=instead):
            call()


def test_every_censoring_and_truncation_and_the_other_scales():
    rng = np.random.default_rng(470850)
    life = 10.0 * rng.weibull(2.0, size=120)
    lo = np.floor(life / 4.0) * 4.0
    x = np.column_stack([life, life])
    c = np.zeros(120, dtype=int)
    inspected = np.arange(120) % 4 == 1
    interval = inspected & (lo > 0)
    x[interval] = np.column_stack([lo, lo + 4.0])[interval]
    c[interval] = 2
    # (found failed at the first inspection: left-censored at 4)
    left = inspected & (lo == 0)
    x[left] = 4.0
    c[left] = -1
    right = np.arange(120) % 4 == 2
    x[right] = (0.6 * life)[right, None]
    c[right] = 1
    entry = np.where(np.arange(120) % 3 == 0, 0.2 * life, 0.0)
    entry = np.where(inspected, 0.0, entry)
    assert left.any() and interval.any()
    for scale in ("hazard", "odds", "normal"):
        model = quietly(
            sp.RoystonParmar.fit_bayes, x, c, tl=entry, df=2, scale=scale
        )
        assert model.scale == scale
        theta = np.asarray(model.mle.params, dtype=float)
        rows = model.target.unit_log_lik(theta)[0]
        total = float(rows @ model.target.unit_counts())
        assert total == pytest.approx(-model.mle._objective(theta), rel=1e-10)
        lo95, hi95 = model.cri(8.0)
        assert 0 < lo95 < model.sf(8.0) < hi95 < 1


def _cut_by_their_windows():
    """Every censoring code with and without a truncation bound on
    either side, and counts above one: a right-censored row with a
    finite ``tr`` and a left-censored row with a finite ``tl`` among
    them, which the data hand to a likelihood as the intervals inside
    their windows (``docs/Conventions.rst``)."""
    life = list(sp.Weibull.random(30, 10.0, 2.0, random_state=470860))
    x = [[v, v] for v in life] + [
        [9.0, 9.0],  # right-censored, tr = 12: (9, 12]
        [9.0, 9.0],  # left-censored, tl = 6: (6, 9]
        [7.0, 7.0],  # right-censored, tl = 2 only
        [5.0, 5.0],  # left-censored, tr = 14 only
        [4.0, 8.0],  # interval, tl = 1 and tr = 15
        [8.0, 8.0],  # failed, tl = 3 and tr = 16
        [11.0, 11.0],  # right-censored, tl = 4 and tr = 18
        [7.5, 7.5],  # left-censored, tl = 5 and tr = 20
    ]
    c = [0] * 30 + [1, -1, 1, -1, 2, 0, 1, -1]
    n = [1] * 30 + [3, 2, 1, 2, 4, 1, 2, 3]
    tl = [0.0] * 30 + [0.0, 6.0, 2.0, 0.0, 1.0, 3.0, 4.0, 5.0]
    tr = [np.inf] * 30 + [12.0, np.inf, np.inf, 14.0, 15.0, 16.0, 18.0, 20.0]
    return np.array(x), np.array(c), np.array(n), np.array(tl), np.array(tr)


@pytest.mark.parametrize("scale", ["hazard", "odds", "normal"])
def test_a_censored_row_cut_by_its_window_is_the_interval_inside_it(scale):
    """The per-row likelihood the posterior, WAIC and LOO use is the
    one ``fit`` maximises, row by row, where a censored row has a
    truncation bound on its censored side: each row against its value
    from the fitted model's own ``sf`` and ``df``, and their sum, by the
    counts, against the maximum-likelihood objective."""
    from surpyval.bayes.spline import SplineTarget
    from surpyval.utils.surpyval_data import SurpyvalData

    x, c, n, tl, tr = _cut_by_their_windows()
    data = SurpyvalData(x=x, c=c, n=n, tl=tl, tr=tr, group_and_sort=True)
    mle = sp.RoystonParmar.fit(data, df=2, scale=scale)
    target = SplineTarget(mle, data)
    theta = np.asarray(mle.params, dtype=float)
    rows = target.unit_log_lik(theta)[0]
    expected = []
    for xi, ci, ti in zip(data.x, data.c, data.t):
        a, b = (float(xi[0]), float(xi[-1])) if np.ndim(xi) else (xi, xi)

        def sf(v):
            return 1.0 if v <= 0 else float(np.atleast_1d(mle.sf(v))[0])

        lo_t, hi_t = float(ti[0]), float(ti[1])
        if ci == 0:
            num = float(np.atleast_1d(mle.df(a))[0])
        elif ci == 1:
            num = sf(a) - (0.0 if np.isinf(hi_t) else sf(hi_t))
        elif ci == -1:
            num = (sf(lo_t) if np.isfinite(lo_t) else 1.0) - sf(b)
        else:
            num = sf(a) - sf(b)
        window = (sf(lo_t) if np.isfinite(lo_t) else 1.0) - (
            0.0 if np.isinf(hi_t) else sf(hi_t)
        )
        expected.append(np.log(num) - np.log(window))
    np.testing.assert_allclose(rows, expected, rtol=1e-8)
    total = float(rows @ target.unit_counts())
    assert total == pytest.approx(-mle._objective(theta), rel=1e-10)
    assert float(target.log_lik(theta[None])[0]) == pytest.approx(
        -target.neg_ll(theta), rel=1e-10
    )


def test_flat_priors_peak_at_the_mle_on_rows_cut_by_their_windows():
    """With flat priors on every coefficient the posterior's peak is the
    maximum-likelihood estimate, on data whose censored rows are cut by
    their truncation bounds."""
    x, c, n, tl, tr = _cut_by_their_windows()
    model = quietly(sp.RoystonParmar.fit_bayes, x, c, n, tl=tl, tr=tr, df=2)
    assert model.default_priors == {}
    np.testing.assert_allclose(
        model.diagnostics["mode"], model.mle.params, rtol=1e-5, atol=1e-6
    )


def test_a_prior_from_an_earlier_fit_on_other_knots_is_refused(
    univariate, regressions
):
    """A spline's coefficients are a curve only on their own knots: a
    prior from an earlier Bayesian fit (exact, a normal summary, or one
    coefficient's) is refused on other knots, naming ``knots=``, and
    taken on the same knots. ``prior.from_data`` is refused naming
    ``from_model`` of a Bayesian fit, and saying that ``from_model``
    does not take a maximum-likelihood fit (which it refuses)."""
    earlier, (x, c) = univariate
    later = _lives(80, 470870)
    for prior in (
        sp.prior.from_model(earlier),
        sp.prior.from_model(earlier, widen=2),
        {"gamma_1": sp.prior.from_model(earlier, param="gamma_1")},
    ):
        with pytest.raises(ValueError, match="other knots") as err:
            quietly(sp.RoystonParmar.fit_bayes, *later, df=3, priors=prior)
        said = str(err.value)
        assert "knots=K" in said
        assert repr(float(earlier.knots[0])) in said
        model = quietly(
            sp.RoystonParmar.fit_bayes,
            *later,
            knots=earlier.knots,
            priors=prior,
        )
        np.testing.assert_array_equal(model.knots, earlier.knots)
    with pytest.raises(ValueError, match="from_model does not take") as err:
        quietly(
            sp.RoystonParmar.fit_bayes,
            x,
            c,
            df=3,
            priors=sp.prior.from_data(x, c),
        )
    assert "earlier_bayesian_fit" in str(err.value)
    with pytest.raises(ValueError, match="RoystonParmarModel"):
        sp.prior.from_model(earlier.mle)
    ref, (xr, Z, cr), fitter = regressions["hazard"]
    keep = slice(0, 100)
    with pytest.raises(ValueError, match="other knots") as err:
        quietly(
            sp.RoystonParmarRegression(df=2).fit_bayes,
            xr[keep],
            Z[keep],
            cr[keep],
            priors=sp.prior.from_model(ref),
        )
    assert "RoystonParmarRegression(knots=K)" in str(err.value)
    knots = ref.target.knots
    model = quietly(
        sp.RoystonParmarRegression(knots=knots).fit_bayes,
        xr[keep],
        Z[keep],
        cr[keep],
        priors=sp.prior.from_model(ref),
    )
    np.testing.assert_array_equal(model.target.knots, knots)


def test_from_a_data_frame(univariate, regressions):
    ref, (x, c) = univariate
    frame = pd.DataFrame({"hours": x, "running": c})
    model = quietly(
        sp.RoystonParmar.fit_bayes_from_df,
        frame,
        x_col="hours",
        c_col="running",
        df=3,
    )
    np.testing.assert_array_equal(model.params, ref.params)
    ref, (x, Z, c), fitter = regressions["hazard"]
    frame = pd.DataFrame({"hours": x, "load": Z[:, 0], "running": c})
    model = quietly(
        fitter.fit_bayes_from_df,
        frame,
        x_col="hours",
        Z_cols=["load"],
        c_col="running",
    )
    assert model.parameter_names[-1] == "load"
    np.testing.assert_allclose(model.params, ref.params, rtol=1e-8)


def test_refusals_say_what_to_do(univariate, regressions):
    _, (x, c) = univariate
    with pytest.raises(ValueError, match="does not take weights.*counts n"):
        sp.RoystonParmar.fit_bayes(x, c, w=np.ones(len(x)))
    with pytest.raises(ValueError, match="does not take penalizer.*prior"):
        sp.RoystonParmar.fit_bayes(x, c, penalizer=0.1)
    with pytest.raises(ValueError, match="does not take colour"):
        sp.RoystonParmar.fit_bayes(x, c, colour="red")
    with pytest.raises(ValueError, match="starts from the maximum-likeli"):
        sp.RoystonParmar.fit_bayes(x[:3], df=5)
    _, (x, Z, c), fitter = regressions["hazard"]
    with pytest.raises(ValueError, match="does not take w.*counts n"):
        fitter.fit_bayes(x, Z, c, w=np.ones(len(x)))
    with pytest.raises(ValueError, match="does not take penalizer.*prior"):
        fitter.fit_bayes(x, Z, c, penalizer=0.1)
    with pytest.raises(ValueError, match="does not take center"):
        fitter.fit_bayes(x, Z, c, center=True)
    schedule = {0: [(0.0, [0.0]), (5.0, [1.0])]}
    with pytest.raises(ValueError, match="time-varying.*fit_tvc"):
        fitter.fit_bayes(x[:1], schedule)
    with pytest.raises(ValueError, match="normal.*not available"):
        sp.RoystonParmarRegression(scale="normal")


def test_a_recorded_comparison_is_excused_alone():
    """``kit.Recorded`` itself (no fit): a recorded comparison that fails
    makes the case an expected failure with the measured value; one that
    passes fails the case (the record is out of date); a comparison not
    recorded fails as usual, recorded or not beside it; and the other
    comparisons of a case with a recorded one still run."""

    def fails():
        assert 3.85e-5 <= 1e-5, "3.85e-5 against 1e-5"

    def passes():
        assert True

    rec = Recorded({"end": "the reason."})
    rec.check("end", fails)
    ran = []
    rec.check("other", lambda: ran.append(1))
    assert ran == [1]
    with pytest.raises(pytest.xfail.Exception, match="3.85e-5.*the reason"):
        rec.finish()
    rec = Recorded({"end": "the reason."})
    rec.check("end", passes)
    with pytest.raises(AssertionError, match="now passes.*end"):
        rec.finish()
    rec = Recorded({"end": "the reason."})
    with pytest.raises(AssertionError, match="3.85e-5"):
        rec.check("other", fails)
    rec = Recorded()
    with pytest.raises(AssertionError, match="3.85e-5"):
        rec.check("end", fails)
    rec.finish()

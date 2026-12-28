"""The Bayesian peak search is the same whatever the unit of time.

The search (``find_mode``) uses absolute gradient tolerances and
finite-difference steps, so it works in each coordinate divided by a
typical size: the maximum-likelihood standard error on the unconstrained
scale (a regression coefficient keeps one over its covariate's spread).
Time multiplied by ``k`` is then a reparameterisation the posterior
follows exactly: a location (``mu``, a Normal's or a Gumbel's) and a
scale are multiplied by ``k``, a log-scale family's ``log alpha`` moves
by ``log k``, and every prediction at time ``k t`` is the one at ``t``.
Before, a Normal or Gumbel location in a unit of millionths was refused
("curvature not finite"), and in a unit of millions moved ``sf`` by up to
1e-3.

Rules fixed before the run: ``sf`` at the rescaled times and its
credible interval within 1e-6 of the unscaled fit's, relative, for
``k`` in 1e-6, 1e-3, 1e3 and 1e6. The regressions' check is on ``log
sf`` (to 1e-6, or 1e-6 of ``|log sf|`` in the far tail), which is that
rule wherever ``sf`` is not tiny: a parameter that moves by its search's
tolerance moves ``log sf`` in proportion to ``|log sf|``, so a value of
2.8e-21 (``log sf`` = -47) moved by 2.5e-6 relative on x86-64 Linux, 5e-8
of its log, from the peak search's last digits.
"""

import json

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.tests.bayes.test_fit_regression import _binary_covariate_data
from surpyval.utils.warnings import ignoring_warnings

FACTORS = [1e-6, 1e-3, 1e3, 1e6]
T = np.array([0.5, 2.0, 7.0, 14.0, 30.0])


def quietly(f, *args, **kwargs):
    with ignoring_warnings():
        return f(*args, **kwargs)


@pytest.mark.parametrize("k", FACTORS)
@pytest.mark.parametrize(
    "fitter",
    # location families (on the time scale itself) and log-scale ones
    [sp.NormalAFT, sp.GumbelPH, sp.WeibullPH, sp.LogNormalAFT],
    ids=["NormalAFT", "GumbelPH", "WeibullPH", "LogNormalAFT"],
)
def test_a_regressions_posterior_follows_the_unit_of_time(fitter, k):
    x, Z, c, n = _binary_covariate_data()
    ref = quietly(fitter.fit_bayes, x, Z, c, n)
    got = quietly(fitter.fit_bayes, x * k, Z, c, n)
    for z in (0.0, 1.0):
        np.testing.assert_allclose(
            np.log(got.sf(T * k, [[z]])),
            np.log(ref.sf(T, [[z]])),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.log(got.cri(T * k, [[z]], on="sf")),
            np.log(ref.cri(T, [[z]], on="sf")),
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize("k", FACTORS)
@pytest.mark.parametrize(
    "dist, method",
    [
        (sp.Normal, "grid"),
        (sp.Gumbel, "grid"),
        (sp.Weibull, "grid"),
        (sp.Normal, "laplace"),
        (sp.Weibull, "laplace"),
    ],
    ids=[
        "Normal-grid",
        "Gumbel-grid",
        "Weibull-grid",
        "Normal-laplace",
        "Weibull-laplace",
    ],
)
def test_a_distributions_posterior_follows_the_unit_of_time(dist, method, k):
    x, _, c, n = _binary_covariate_data()
    ref = quietly(dist.fit_bayes, x, c, n, method=method)
    got = quietly(dist.fit_bayes, x * k, c, n, method=method)
    np.testing.assert_allclose(got.sf(T * k), ref.sf(T), rtol=1e-6)
    np.testing.assert_allclose(
        got.cri(T * k, on="sf"), ref.cri(T, on="sf"), rtol=1e-6
    )


@pytest.mark.parametrize("k", [1e-6, 1e6])
def test_a_prior_on_a_location_is_in_the_users_unit_of_time(k):
    """The search's units are not the prior's: ``Normal(12, 0.5)`` on
    ``mu`` in the data's unit, and the same belief in a unit ``k`` times
    smaller, ``Normal(12 k, 0.5 k)``, give the same posterior (every
    interval within 1e-6, relative, the location and scale times k);
    and the tight prior pulls the posterior median to within 1 of 12."""
    x, _, c, n = _binary_covariate_data()
    ref = quietly(
        sp.Normal.fit_bayes,
        x,
        c,
        n,
        priors={"mu": sp.Normal.from_params([12.0, 0.5])},
    )
    got = quietly(
        sp.Normal.fit_bayes,
        x * k,
        c,
        n,
        priors={"mu": sp.Normal.from_params([12.0 * k, 0.5 * k])},
    )
    assert abs(float(ref.params[0]) - 12.0) < 1.0
    for name in ("mu", "sigma"):
        np.testing.assert_allclose(
            np.ravel(got.param_cri(name)) / k,
            np.ravel(ref.param_cri(name)),
            rtol=1e-6,
        )


# -- covariates far from 0: the engines work at the covariates' means --


def _non_centred(seed, mean):
    """40 Weibull lives whose hazard rises by exp(0.3) per unit of a
    covariate near ``mean`` (spread 1) and exp(0.4) with a binary one."""
    rng = np.random.default_rng(seed)
    n = 40
    z1 = rng.normal(mean, 1.0, n)
    z0 = np.tile([0.0, 1.0], n // 2)
    x = sp.Weibull.random(n, 10.0, 1.5, random_state=seed + 1)
    return x * np.exp(-0.3 * (z1 - mean) - 0.4 * z0), z1, z0


#: The (seed, mean) designs whose Weibull PH baseline at covariates of 0
#: some of the posterior's points cannot hold: test_a_baseline_past_the_
#: largest_number_is_held_at_the_means.
_OVERFLOWS = {(seed, 1000.0) for seed in (460211, 460212, 460214, 460215)}


@pytest.mark.parametrize("mean", [0.0, 50.0, 1000.0])
@pytest.mark.parametrize(
    "fitter",
    [sp.WeibullPH, sp.LogNormalAFT],
    ids=["WeibullPH", "LogNormalAFT"],
)
@pytest.mark.parametrize("seed", range(460210, 460216))
def test_a_covariates_origin_does_not_change_the_posterior(seed, fitter, mean):
    """Moving a covariate's origin is a change of the baseline the model
    has in closed form (Weibull PH, LogNormal AFT): with the covariate
    centred, or near ``mean``, the coefficient's posterior and every
    prediction at the same physical covariate values are the same.
    Rule (fixed before this run, after the predictions were moved to the
    covariates' means): the coefficient's interval, ``sf`` at t = 10 at
    the covariate's mean and its interval within 1e-5 relative, at every
    mean, for all six designs, those held at the means
    (``_OVERFLOWS``) included."""
    x, z1, z0 = _non_centred(seed, mean)
    fits = []
    for z in (z1, z1 - z1.mean()):
        model = quietly(fitter.fit_bayes, x, np.column_stack([z, z0]))
        at = [[float(z.mean()), 0.5]]
        fits.append(
            (
                np.ravel(model.param_cri("coef_0")),
                np.ravel(model.sf(10.0, at)),
                np.ravel(model.cri(10.0, at, on="sf")),
            )
        )
    for got, ref in zip(*fits):
        np.testing.assert_allclose(got, ref, rtol=1e-5)


FAR = 1e4
#: (test_a_covariates_origin_does_not_change_the_posterior's)
RULE = 1e-5


@pytest.fixture(scope="module")
def far():
    """A fit whose maximum-likelihood baseline at 0 cannot be held either,
    and the same with the covariates less the means."""
    x, z1, z0 = _non_centred(460210, FAR)
    Z = np.column_stack([z1, z0])
    model = quietly(sp.WeibullPH.fit_bayes, x, Z)
    return x, Z, model, quietly(sp.WeibullPH.fit_bayes, x, Z - Z.mean(axis=0))


def test_every_prediction_of_a_baseline_held_at_the_means(far):
    x, Z, model, centred = far
    t, q = np.array([3.0, 10.0]), Z[:2]
    qc = q - Z.mean(axis=0)
    for name in ("sf", "ff", "df", "hf", "Hf"):
        np.testing.assert_allclose(
            getattr(model, name)(t, q), getattr(centred, name)(t, qc), RULE
        )
        np.testing.assert_allclose(
            model.cri(t, q, on=name), centred.cri(t, qc, on=name), RULE
        )
    np.testing.assert_allclose(
        model.qf([0.1, 0.5], q), centred.qf([0.1, 0.5], qc), RULE
    )
    np.testing.assert_allclose(
        model.quantile_cri(0.1, q[:1]), centred.quantile_cri(0.1, qc[:1]), RULE
    )
    lives, rows = model.random(4, q, random_state=1)
    np.testing.assert_allclose(
        lives, centred.random(4, qc, random_state=1)[0], RULE
    )
    np.testing.assert_array_equal(
        np.unique(rows, axis=0), np.unique(q, axis=0)
    )
    # and through the ordinary models it gives out
    np.testing.assert_allclose(
        model.function_cri(lambda m: m.sf(10.0, q[:1])),
        centred.function_cri(lambda m: m.sf(10.0, qc[:1])),
        RULE,
    )
    plug = model.at_params()
    medians = [model.posterior.quantile("alpha_at_means", 0.5)]
    np.testing.assert_allclose(
        plug.sf(t, q),
        centred.mle.with_params([*medians, *model.params[1:]]).sf(t, qc),
        RULE,
    )
    np.testing.assert_allclose(model.mle.sf(t, q), centred.mle.sf(t, qc), RULE)
    np.testing.assert_allclose(model.loo().elpd, centred.loo().elpd, RULE)
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(again.sf(t, q), model.sf(t, q))
    with pytest.raises(ValueError, match="alpha_at_means"):
        again.param_cri("alpha")


def test_what_a_baseline_held_at_the_means_reports(far):
    x, Z, model, centred = far
    # (off the draws, as a fit with its baseline at 0 reads them; the
    # centred fit's are its normal's)
    for name, own in (("coef_0", "coef_0"), ("alpha", "alpha_at_means")):
        post = centred.posterior
        column = post.points[:, post.parameter_names.index(name)]
        np.testing.assert_allclose(
            model.param_cri(own), post.wquantile(column, [0.025, 0.975]), RULE
        )
    said = model.summary()
    assert "alpha is the baseline's at covariates of 0" in said
    (row,) = [s for s in said.splitlines() if s.startswith("  alpha_at_means")]
    middle = model.posterior.quantile("alpha_at_means", 0.5)
    assert float(row.split()[1]) == pytest.approx(middle, rel=1e-3)
    assert float(row.split()[-1]) == pytest.approx(
        centred.mle.params[0], rel=1e-3
    )
    assert sorted(model.compare().table) == ["beta", "coef_0", "coef_1"]
    # it compares with another fit of the same rows, and only of them
    other = quietly(sp.LogNormalAFT.fit_bayes, x, Z)
    quietly(sp.bayes.compare, [model, other])
    with pytest.raises(ValueError):
        quietly(sp.bayes.compare, [model, centred])
    # as a prior, the parameters that have a number
    belief = {"coef_0": model.as_prior(param="coef_0")}
    quietly(sp.WeibullPH.fit_bayes, x, Z, priors=belief)
    with pytest.raises(ValueError, match="name the other parameters"):
        model.as_prior()


def test_a_belief_about_a_baseline_that_has_no_number():
    # at a mean of 1e4 the maximum-likelihood fit itself refuses, and
    # the Bayesian fit with it where a prior or a value is of that baseline
    x, z1, z0 = _non_centred(460210, FAR)
    Z = np.column_stack([z1, z0])
    prior = {"alpha": sp.prior.around(10, between=(5, 20))}
    with pytest.raises(ValueError, match="maximum-likelihood fit"):
        quietly(sp.WeibullPH.fit_bayes, x, Z, priors=prior)
    # held at a value at 0 it is there, and the fit with it
    model = quietly(sp.WeibullPH.fit_bayes, x, Z, fixed={"alpha": 10.0})
    assert model.center is None and model.params[0] == 10.0
    # (a prior on another parameter is no matter)
    prior = {"beta": sp.prior.around(1.5, between=(1, 2))}
    model = quietly(sp.WeibullPH.fit_bayes, x, Z, priors=prior)
    assert model.center is not None


def test_a_far_covariate_from_a_dataframe():
    x, z1, z0 = _non_centred(460210, FAR)
    df = pd.DataFrame({"t": x, "year": z1, "new": z0})
    model = quietly(
        sp.WeibullPH.fit_bayes_from_df, df, x_col="t", Z_cols=["year", "new"]
    )
    plain = quietly(sp.WeibullPH.fit_bayes, x, np.column_stack([z1, z0]))
    assert model.parameter_names == ["alpha", "beta", "year", "new"]
    np.testing.assert_allclose(
        model.sf(10.0, df[["year", "new"]].iloc[:3]),
        plain.sf(10.0, np.column_stack([z1, z0])[:3]),
        1e-12,
    )


def test_a_rate_too_small_to_hold_is_held_at_the_means():
    # (the draws' rates at 0 are e^{-beta' 1000}: some rounded to 0, and
    # their predictions were lost)
    x, z1, z0 = _non_centred(460210, 2500.0)
    fits = [
        quietly(sp.ExponentialPH.fit_bayes, x, np.column_stack([z, z0]))
        for z in (z1, z1 - z1.mean())
    ]
    assert fits[0].center is not None
    np.testing.assert_allclose(
        fits[0].cri(10.0, [[z1.mean(), 0.5]]),
        fits[1].cri(10.0, [[0.0, 0.5]]),
        1e-5,
    )


@pytest.mark.parametrize("mean", [50.0, 1000.0])
@pytest.mark.parametrize("seed", range(460210, 460216))
def test_the_laplace_normal_at_the_means_has_the_exact_curvature(seed, mean):
    """Rule (the existing pin's, fixed before): every working
    coordinate's standard deviation within 3% of the exact Hessian's
    (Richardson-extrapolated central differences at 1e-3 and 5e-4
    standard deviations), for the six seeded designs at a covariate
    mean of 50 and of 1000 (strongly correlated in the parameters' own
    coordinates: their correlation matrix's smallest eigenvalue about
    3e-7), those whose baseline is held at the means included."""
    from surpyval.bayes.regression import RegressionTarget
    from surpyval.bayes.result import bind, log_posterior

    x, z1, z0 = _non_centred(seed, mean)
    model = quietly(sp.WeibullPH.fit_bayes, x, np.column_stack([z1, z0]))
    held = (seed, mean) in _OVERFLOWS
    assert (model.center is not None) == held
    if held:
        # (its engine's normal is that of the fit to the covariates less
        # their means, in the parameters there)
        Z = np.column_stack([z1, z0]) - model.center
        model = quietly(sp.WeibullPH.fit_bayes, x, Z)
    working = (
        model.posterior.normal if held else model.diagnostics["working_normal"]
    )
    mode = np.asarray(working["mean"])
    sd = np.sqrt(np.diag(np.asarray(working["cov"])))
    target = model.target if held else RegressionTarget(model.mle)
    bound, _ = bind(target, None)
    log_post = log_posterior(target, bound)
    rp = target.reparam(bound)

    def in_u(u):
        u = np.atleast_2d(u)
        if rp is None:
            return log_post(u)
        return log_post(rp.inverse(u)) + rp.log_det(u)

    d = mode.size

    def hessian(h):
        out = np.empty((d, d))
        for i in range(d):
            for j in range(d):
                ei, ej = np.zeros(d), np.zeros(d)
                ei[i], ej[j] = h[i], h[j]
                out[i, j] = (
                    in_u((mode + ei + ej)[None])[0]
                    - in_u((mode + ei - ej)[None])[0]
                    - in_u((mode - ei + ej)[None])[0]
                    + in_u((mode - ei - ej)[None])[0]
                ) / (4 * h[i] * h[j])
        return out

    exact = (4 * hessian(5e-4 * sd) - hessian(1e-3 * sd)) / 3
    exact_sd = np.sqrt(np.diag(np.linalg.inv(-exact)))
    np.testing.assert_allclose(sd, exact_sd, rtol=0.03)


@pytest.mark.parametrize(
    "fitter", [sp.GammaPH, sp.LogNormalPH], ids=["GammaPH", "LogNormalPH"]
)
@pytest.mark.parametrize("mean", [5.0, 50.0, 1000.0])
def test_a_family_with_no_centring_is_refused_when_nearly_collinear(
    fitter, mean
):
    # These families have no closed-form baseline at the means; with a
    # covariate 5 or more spreads from 0 the estimates' correlation
    # matrix has a smallest eigenvalue below 3e-2 and the fit is refused,
    # saying to centre the covariate. (Uncentred, GammaPH at 50 had
    # given sf(10) at the mean 0.362 with a 95% interval [0, 0.945].)
    x, z1, z0 = _non_centred(460210, mean)
    with pytest.raises(ValueError, match="centre it"):
        quietly(fitter.fit_bayes, x, np.column_stack([z1, z0]))
    # centred it fits
    quietly(fitter.fit_bayes, x, np.column_stack([z1 - z1.mean(), z0]))


def test_a_well_conditioned_design_is_not_refused():
    # A rare binary covariate and a normal one (an eigenvalue well above
    # the cut), for a family with no centring
    rng = np.random.default_rng(470100)
    n = 60
    Z = np.column_stack(
        [(rng.random(n) < 0.1).astype(float), rng.normal(size=n)]
    )
    x = sp.Weibull.random(n, 10.0, 1.5, random_state=470101)
    x = x * np.exp(-0.5 * Z[:, 0] - 0.3 * Z[:, 1])
    quietly(sp.GammaPH.fit_bayes, x, Z)


#: The location-scale AFT designs refused at a covariate mean of 1000 for
#: overflowing on the user's scale (``mu = mu_c e^{beta' zbar}``), and
#: since held at the means.
_AFT_OVERFLOWS = {
    (460214, "LogisticAFT"),
    (460215, "NormalAFT"),
    (460215, "GumbelAFT"),
    (460215, "LogisticAFT"),
}


@pytest.mark.parametrize("seed, name", sorted(_AFT_OVERFLOWS))
def test_a_location_scale_aft_that_overflows_is_held(seed, name):
    # 1 to 13 of 1024 points have an infinite mu at covariates of 0, and
    # sigma with it
    x, z1, z0 = _non_centred(seed, 1000.0)
    Z = np.column_stack([z1, z0])
    model = quietly(getattr(sp, name).fit_bayes, x, Z)
    assert np.isnan(model.params).tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="sigma_at_means"):
        model.param_cri("sigma")


@pytest.mark.parametrize("mean", [50.0, 1000.0])
@pytest.mark.parametrize(
    "fitter",
    [sp.NormalAFT, sp.GumbelAFT, sp.LogisticAFT],
    ids=["NormalAFT", "GumbelAFT", "LogisticAFT"],
)
@pytest.mark.parametrize("seed", range(460210, 460216))
def test_the_default_location_prior_is_flat_at_the_means(seed, fitter, mean):
    """For the accelerated failure time families on the whole line the
    default prior on ``mu`` is flat at the covariates' means (the
    maintainer's decision, 27 Nov 2026): time is multiplicative, so one
    flat on the user's ``mu`` had tilted the coefficients by ``e^{beta'
    zbar}`` (NormalAFT with a covariate near 50: the coefficient's
    interval [0.603, 1.367] where the centred fit's is [0.146, 0.476]).
    Rule (fixed before the run): with the covariate centred or near
    ``mean``, the coefficient's interval, ``sf`` at t = 10 at the
    covariate's mean and its interval within 1e-5 relative, those held
    at the means (``_AFT_OVERFLOWS``) included."""
    x, z1, z0 = _non_centred(seed, mean)
    fits = []
    for z in (z1, z1 - z1.mean()):
        model = quietly(fitter.fit_bayes, x, np.column_stack([z, z0]))
        at = [[float(z.mean()), 0.5]]
        fits.append(
            (
                np.ravel(model.param_cri("coef_0")),
                np.ravel(model.sf(10.0, at)),
                np.ravel(model.cri(10.0, at, on="sf")),
            )
        )
    for got, ref in zip(*fits):
        np.testing.assert_allclose(got, ref, rtol=1e-5)
    assert "covariates' means" in model.default_priors["mu"]


def test_an_explicit_flat_prior_on_mu_is_the_users():
    # prior.flat() on mu is flat on the user's mu, as stated: no
    # adjustment, so with a covariate near 50 it differs from the default
    x, z1, z0 = _non_centred(460210, 50.0)
    Z = np.column_stack([z1, z0])
    default = quietly(sp.NormalAFT.fit_bayes, x, Z)
    stated = quietly(
        sp.NormalAFT.fit_bayes, x, Z, priors={"mu": sp.prior.flat()}
    )
    assert (
        np.ravel(stated.param_cri("coef_0"))[0]
        > np.ravel(default.param_cri("coef_0"))[1]
    )


@pytest.mark.parametrize(
    "dist, centre",
    [(sp.Normal, 12.0), (sp.Gumbel, 11.0)],
    ids=["Normal", "Gumbel"],
)
@pytest.mark.parametrize("k", [1e-6, 1e6])
def test_the_prior_data_conflict_check_follows_the_unit_of_time(
    dist, centre, k
):
    """``prior_data_conflict`` runs the same search: with times and the
    prior on ``mu`` multiplied by ``k`` its gaps and p-values are the
    unscaled check's (rule: 1e-6 relative). With times in millions it had
    said the data do not pin the parameters down."""
    from surpyval.diagnostics.bayes import prior_data_conflict

    x = sp.Normal.random(40, 10, 2, random_state=1)

    def check(scale):
        prior = sp.Normal.from_params([centre * scale, 0.5 * scale])
        model = quietly(dist.fit_bayes, x * scale, priors={"mu": prior})
        return quietly(prior_data_conflict, model)

    ref, got = check(1.0), check(k)
    assert got["reason"] is None
    assert got["z"]["mu"] == pytest.approx(ref["z"]["mu"], rel=1e-6)
    assert got["p"]["mu"] == pytest.approx(ref["p"]["mu"], rel=1e-6)


@pytest.mark.parametrize("seed", sorted(seed for seed, _ in _OVERFLOWS))
def test_a_baseline_past_the_largest_number_is_held_at_the_means(seed):
    # At a covariate mean of 1000 the baseline at a covariate of 0 is
    # alpha e^{beta' zbar / shape}: for these four designs 1 to 3 of the
    # 1024 points overflow to an infinite alpha (for seed 460215, 248 of
    # 4000 draws, which gave an sf interval reaching 1). The posterior is
    # held at the covariates' means, where nothing overflows; alpha alone
    # has no number. (That the rest is unchanged:
    # test_a_covariates_origin_does_not_change_the_posterior.)
    x, z1, z0 = _non_centred(seed, 1000.0)
    with pytest.warns(UserWarning, match="Every prediction is unchanged"):
        model = sp.WeibullPH.fit_bayes(x, np.column_stack([z1, z0]))
    np.testing.assert_allclose(model.center, [z1.mean(), 0.5])
    assert model.parameter_names == ["alpha", "beta", "coef_0", "coef_1"]
    assert np.isnan(model.params[0]) and np.all(np.isfinite(model.params[1:]))
    with pytest.raises(ValueError, match="'alpha_at_means' is the baseline"):
        model.param_cri("alpha")


def test_a_scale_far_from_the_posteriors_is_searched_again():
    """A scale from a maximum-likelihood fit whose estimate ran off
    towards infinity (a standard error of 5e-9 on a log scale, where the
    posterior's spread is 0.2) made the search stop where it started:
    its gradient, divided by the scale, was below the tolerance
    everywhere. The search is made again in the posterior's own units
    where they are 1e3 times the scale's or more."""
    from surpyval.bayes.engines.grid import find_mode

    peak, sd = np.array([0.5, 2.0]), np.array([0.2, 0.3])

    def log_post(x):
        return -0.5 * np.sum(((np.atleast_2d(x) - peak) / sd) ** 2, axis=1)

    mode, cov, _ = find_mode(log_post, [np.zeros(2)], np.full(2, 5e-9))
    np.testing.assert_allclose(mode, peak, atol=1e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), sd, rtol=1e-4)


@pytest.mark.parametrize("last_digits", [0.0, 4e-15])
def test_the_search_in_the_right_units_is_kept_at_the_same_height(
    last_digits, monkeypatch
):
    """A scale 1e5 times the posterior's, and a start at the peak: the second
    search ends where the first did, and by the rounding of its units its
    height can be a last digit lower. The first one's covariance was kept
    then (a spread of 2e5 for one of 0.3), from which no curvature at the
    peak was finite: the fit was refused, on some processors only."""
    from surpyval.bayes.engines import grid

    peak, sd = np.array([-0.5, -0.95]), np.array([0.2, 0.3])

    def log_post(x):
        x = np.atleast_2d(x)
        out = -13.3 - 0.5 * np.sum(((x - peak) / sd) ** 2, axis=1)
        # (nothing has a chance far from the peak, as with a prior's range)
        return np.where(np.all(np.abs(x) < 50, axis=1), out, -np.inf)

    real, made = grid._scaled_search, []

    def lower(*args):
        mode, cov, height = real(*args)
        made.append(1)
        return mode, cov, height - last_digits * (len(made) > 1)

    monkeypatch.setattr(grid, "_scaled_search", lower)
    mode, cov, _ = grid.find_mode(log_post, [peak], np.array([0.5, 2e5]))
    assert len(made) == 2
    np.testing.assert_allclose(mode, peak, atol=1e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), sd, rtol=1e-4)

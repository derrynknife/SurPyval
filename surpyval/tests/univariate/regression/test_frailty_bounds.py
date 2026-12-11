"""The likelihood-ratio bound on a Cox frailty's theta and the cluster
and case bootstraps of the frailty, mixed-effects and proportional odds
models (#1633), checked against their definitions.

- The likelihood-ratio interval on theta is ``{theta : D(theta) <=
  chi2_1(1 - alpha)}``, ``D`` the profile deviance of the integrated
  likelihood (Therneau & Grambsch 2000, section 9.6). Each end is checked
  by refitting with ``theta`` fixed there: an independent fit of the
  profile, whose deviance must be the critical value.
- At the edge, the interval inverts the test of ``theta = 0`` against the
  even mixture of 0 and chi2_1 (Self & Liang 1987). As ``D`` is continuous
  at 0 the lower end is 0 where ``D(0) <= chi2_1(0.95) = 3.841`` (0 itself
  in the set where ``D(0) <= chi2_1(0.90) = 2.706``): three data sets put
  ``D(0)`` below 2.706, between 2.706 and 3.841, and above 3.841.
- The cluster bootstrap's refits are the model refitted to the clusters
  drawn, a cluster drawn twice being two (Davison & Hinkley 1997, section
  3.8): checked against fits of the resampled rows through the public
  ``fit``.
"""

import re
import warnings

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval._bootstrap import Resampling, percentile_interval
from surpyval.datasets import load_kidney
from surpyval.univariate.regression.frailty._frailty_bounds import (
    cluster_rows,
)
from surpyval.utils.rng import as_generator

CRIT = chi2.ppf(0.95, 1)


def _clustered(seed):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(25), 4)
    u = rng.gamma(1 / 0.3, 0.3, 25)[g]
    z = rng.binomial(1, 0.5, 100)
    t = rng.exponential(1 / (u * np.exp(0.5 * z)))
    return np.minimum(t, 2.0), z[:, None], (t > 2.0).astype(int), g


def _deviance(model, x, Z, c, g, theta):
    """The profile deviance at ``theta``, by a fit with it fixed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fixed = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g, theta=theta)
    return 2.0 * (model.log_likelihood - fixed.log_likelihood)


@pytest.mark.parametrize("seed, band", [(3, 0), (1, 1), (0, 2)])
def test_theta_lr_ends_are_on_the_critical_value(seed, band):
    x, Z, c, g = _clustered(seed)
    model = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g)
    d0 = 2.0 * (model.log_likelihood - model.log_likelihood_no_frailty)
    edges = (chi2.ppf(0.90, 1), CRIT)
    assert band == int(np.searchsorted(edges, d0))
    lo, hi = model.param_cb("theta", method="lr")
    assert hi > model.theta
    assert _deviance(model, x, Z, c, g, hi) == pytest.approx(CRIT, abs=1e-4)
    if band < 2:
        # D(0) <= 3.841: the interior next to 0 is in the set, and the
        # lower end is 0 (0 itself in it only for D(0) <= 2.706)
        assert lo == 0.0
    else:
        assert 0 < lo < model.theta
        dev = _deviance(model, x, Z, c, g, lo)
        assert dev == pytest.approx(CRIT, abs=1e-4)
    # one connected set: the deviance falls from the lower end to the
    # estimate and rises from it to the upper end
    grid = np.linspace(lo, hi, 7)
    devs = [_deviance(model, x, Z, c, g, t) if t > 0 else d0 for t in grid]
    assert max(devs) <= CRIT + 1e-4


def test_lognormal_theta_lr_is_the_mixed_models_variance_bound():
    # The log-normal Cox frailty is the random-intercept mixed-effects Cox
    # model: the likelihood-ratio bound on its theta (profile_bounds) and
    # the mixed model's variance_cb (its own root finding on the same
    # integrated likelihood) are two searches for one interval.
    df = load_kidney()
    Z = np.column_stack([df["age"], df["sex"] == 2])
    args = (df["time"],)
    kw = dict(Z=Z, c=1 - df["status"], groups=df["id"])
    frailty = sp.CoxFrailty.fit(*args, family="lognormal", **kw)
    mixed = sp.CoxMixedEffects.fit(*args, **kw)
    table = mixed.variance_cb()
    np.testing.assert_allclose(
        frailty.param_cb("theta", method="lr"),
        table[["lower", "upper"]].to_numpy()[0],
        rtol=1e-4,
    )


def test_a_cluster_drawn_twice_is_two_clusters():
    rows, labels = cluster_rows(np.array([0, 0, 1, 2]), np.array([2, 0, 2]))
    assert rows.tolist() == [3, 0, 1, 3]
    assert labels.tolist() == [0, 1, 1, 2]


def test_cluster_bootstrap_refits_are_the_public_fits():
    x, Z, c, g = _clustered(3)
    model = sp.WeibullFrailty.fit(x, Z=Z, c=c, groups=g)
    inv = np.unique(g, return_inverse=True)[1]
    rs = Resampling(np.ones(x.size), lambda r: r, units=inv)
    rng = as_generator(2)
    coefs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(15):
            drawn = rs.draw(rng).drawn
            members = [np.flatnonzero(inv == k) for k in drawn]
            rows = np.concatenate(members)
            groups = np.concatenate(
                [np.full(m.size, j) for j, m in enumerate(members)]
            )
            refit = sp.WeibullFrailty.fit(
                x[rows], Z=Z[rows], c=c[rows], groups=groups
            )
            coefs.append(refit.beta[0])
        ours = model.param_cb(
            "coef_0", method="bootstrap", n_boot=15, random_state=2
        )
    # the fit's rows are sorted, so its clusters are drawn in the same
    # order as here: the same resamples, refitted
    np.testing.assert_allclose(
        ours,
        percentile_interval(np.array(coefs)[:, None], 0.05)[0],
        rtol=1e-5,
    )


def test_the_cox_frailty_and_mixed_model_bootstraps_agree():
    # One model (a log-normal random intercept), two fits: the same
    # clusters drawn give the same refits.
    df = load_kidney()
    Z = np.column_stack([df["age"], df["sex"] == 2])
    kw = dict(Z=Z, c=1 - df["status"], groups=df["id"])
    frailty = sp.CoxFrailty.fit(df["time"], family="lognormal", **kw)
    mixed = sp.CoxMixedEffects.fit(df["time"], **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(
            frailty.param_cb(
                "coef_1", method="bootstrap", n_boot=20, random_state=1
            ),
            mixed.param_cb(
                "coef_1", method="bootstrap", n_boot=20, random_state=1
            ),
            rtol=1e-4,
        )


def test_proportional_odds_case_bootstrap_refits_are_the_public_fits():
    from surpyval import ProportionalOdds

    rng = np.random.default_rng(5)
    Z = rng.binomial(1, 0.5, (60, 1))
    x = rng.exponential(5, 60) * np.exp(-0.5 * Z[:, 0])
    c = (x > 8).astype(int)
    x = np.minimum(x, 8)
    model = ProportionalOdds.fit(x, Z, c=c)
    data = model._fit_data
    rs = Resampling(data["n"], lambda r: r)
    rng = as_generator(4)
    coefs = []
    for _ in range(20):
        counts = rs.draw(rng).counts
        keep = counts > 0
        refit = ProportionalOdds.fit(
            data["x"][keep],
            data["Z"][keep],
            c=data["c"][keep],
            n=counts[keep],
        )
        coefs.append(refit.params[0])
    np.testing.assert_allclose(
        model.param_cb(
            "coef_0", method="bootstrap", n_boot=20, random_state=4
        ),
        percentile_interval(np.array(coefs)[:, None], 0.05)[0],
    )


def test_refusals_say_why_and_what_to_do():
    x, Z, c, g = _clustered(3)
    model = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g)
    with pytest.raises(ValueError, match="bounds theta.*bootstrap") as no:
        model.param_cb("coef_0", method="lr")
    # a documented gap (#1726): the refusal names no issue
    assert not re.search(r"#\d", str(no.value))
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError, match="computed from the data"):
        restored.param_cb("theta", method="lr")
    with pytest.raises(ValueError, match="computed from the data"):
        restored.param_cb("coef_0", method="bootstrap")
    mixed = sp.CoxMixedEffects.fit(x, Z=Z, c=c, groups=g)
    with pytest.raises(ValueError, match="variance_cb") as no:
        mixed.param_cb("coef_0", method="lr")
    assert not re.search(r"#\d", str(no.value))
    crossed = sp.CoxMixedEffects.fit(
        x,
        Z=Z,
        c=c,
        random_effects=[
            sp.RandomEffect(g, name="a"),
            sp.RandomEffect(np.arange(100) % 7, name="b"),
        ],
    )
    with pytest.raises(ValueError, match="crossed.*McCullagh"):
        crossed.param_cb("coef_0", method="bootstrap")


def test_laplace_families_bootstrap_on_their_own_ties():
    # An inverse Gaussian frailty is fitted on Breslow's ties (with no
    # ties, Efron's are the same): a resample drawing a cluster twice has
    # ties, and is refitted on Breslow's, not refused.
    x, Z, c, g = _clustered(3)
    model = sp.CoxFrailty.fit(x, Z=Z, c=c, groups=g, family="inverse_gaussian")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo, hi = model.param_cb(
            "theta", method="bootstrap", n_boot=20, random_state=1
        )
    assert np.isfinite(hi) and hi > model.theta
    assert not any("failed" in str(w.message) for w in caught)


def test_refits_keep_the_fits_center():
    # Covariates far from 0, fitted with center=True: the refits are too
    # (refitted without it, each refused its baseline at Z = 0).
    x, Z, c, g = _clustered(3)
    far = Z + 2000.0
    from surpyval import ProportionalOdds

    for model in (
        sp.CoxFrailty.fit(x, Z=far, c=c, groups=g, center=True),
        ProportionalOdds.fit(x, far, c=c, center=True),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lo, hi = model.param_cb(
                "coef_0", method="bootstrap", n_boot=15, random_state=1
            )
        assert lo < model.params[0] < hi
        assert not any("failed" in str(w.message) for w in caught)


def test_refits_start_where_the_fit_did():
    # theta estimated on its edge (no frailty in the data): a refit
    # started there stays there; from the fit's own start it does not.
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 4)
    z = rng.normal(size=120)
    x = rng.weibull(1.5, 120) * np.exp(-0.3 * z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullFrailty.fit(x, Z=z[:, None], groups=g)
        assert model.theta < 1e-6
        lo, hi = model.param_cb(
            "theta", method="bootstrap", n_boot=30, random_state=1
        )
    assert hi > 0.05


def test_a_level_absent_from_a_resample_keeps_the_refit_for_the_others():
    # coef_0's covariate is non-zero in one cluster only: a resample that
    # does not draw that cluster has an all-0 column, whose coefficient is
    # absent from its likelihood. The refit is kept for the others (parent,
    # 11 Dec 2026), and coef_0 is read from the refits that have it.
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(20), 4)
    z = (g == 0).astype(float)
    z2 = rng.normal(size=80)
    u = rng.gamma(2, 0.5, 20)[g]
    x = rng.weibull(1.5, 80) / (u * np.exp(0.3 * z2)) ** (1 / 1.5)
    model = sp.WeibullFrailty.fit(x, Z=np.column_stack([z, z2]), groups=g)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo, hi = model.param_cb(
            "coef_1", method="bootstrap", n_boot=30, random_state=0
        )
    assert lo < model.beta[1] < hi
    assert not caught
    fits = model._refit_bounds.refits(30, 0)
    assert fits.failed == 0 and len(fits.fits) == 30
    absent = sum(np.isnan(f.beta[0]) for f in fits.fits)
    assert 0 < absent < 30
    with pytest.warns(UserWarning, match=rf"of 'coef_0' in {absent}"):
        coef0 = model.param_cb(
            "coef_0", method="bootstrap", n_boot=30, random_state=0
        )
    np.testing.assert_allclose(
        coef0,
        percentile_interval(
            np.array([f.beta[0] for f in fits.fits])[:, None],
            0.05,
            nan_skip=True,
        )[0],
    )


def test_proportional_odds_keeps_a_refit_with_a_level_absent():
    from surpyval import ProportionalOdds

    rng = np.random.default_rng(5)
    one = np.zeros(60)
    one[0] = 1.0
    Z = np.column_stack([rng.binomial(1, 0.5, 60), one])
    x = rng.exponential(5, 60) * np.exp(-0.5 * Z[:, 0])
    model = ProportionalOdds.fit(x, Z)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.param_cb("coef_0", method="bootstrap", n_boot=40, random_state=1)
    assert not caught
    fits = model._refit_bounds.refits(40, 1)
    assert fits.failed == 0 and len(fits.fits) == 40
    with pytest.warns(UserWarning, match=r"no unit at the level of 'coef_1'"):
        model.param_cb("coef_1", method="bootstrap", n_boot=40, random_state=1)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_a_coefficient_more_than_half_the_refits_miss_is_refused(
    monkeypatch, method
):
    # The engine's past-half rule (#1752) on the absent-level rule, on
    # resamples given, not drawn: 4 of 7 leave out cluster 0, the one
    # where coef_0's covariate is not 0, more than half, so coef_0's
    # bound is refused (nan), for the percentile and the BCa interval
    # alike; coef_1, which every refit estimates, keeps its bound.
    from surpyval.tests._helpers import script_resamples, without

    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(20), 4)
    z = (g == 0).astype(float)
    z2 = rng.normal(size=80)
    u = rng.gamma(2, 0.5, 20)[g]
    x = rng.weibull(1.5, 80) / (u * np.exp(0.3 * z2)) ** (1 / 1.5)
    model = sp.WeibullFrailty.fit(x, Z=np.column_stack([z, z2]), groups=g)
    kw = dict(method=method, n_boot=7, random_state=0)
    resamples = without(0, 20, n_with=3, n_without=4)
    script_resamples(monkeypatch, resamples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = model.param_cb("coef_1", **kw)
    assert np.isfinite(lo) and np.isfinite(hi)
    fits = model._refit_bounds.refits(7, 0)
    assert fits.failed == 0
    assert sum(np.isnan(f.beta[0]) for f in fits.fits) == 4
    with pytest.warns(UserWarning, match="bound on coef_0 is refused.*4 of "):
        coef0 = model.param_cb("coef_0", **kw)
    assert np.all(np.isnan(coef0))

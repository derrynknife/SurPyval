"""The likelihood-ratio and bootstrap bounds of the recurrence models with
a frailty, ``SharedFrailtyModel`` and ``JointFrailtyModel`` (#1634, part
4).

- The shared gamma frailty against its closed form. With every system
  observed to the same age ``T``, the marginal likelihood is a part in
  the shape alone (the events' ages given their number) times the
  negative binomial likelihood of the counts, with mean ``mu =
  Lambda(T)`` and variance ``mu + theta mu^2``. So the profile of
  ``cif(T)`` is the negative binomial's profile of its mean, and the
  profile of ``theta`` is the negative binomial's with ``mu`` at the
  mean count (its maximum for every ``theta``); on an interior age the
  shape's part is profiled by this test's own search. Each refit's
  ``cif(T)`` is the mean count of its resample, so the bootstrap is that
  of the mean count over the clusters, drawn as the engine draws them.
- The joint frailty model has no closed form: its likelihood-ratio
  bounds are checked against their definition (the deviance at each end,
  maximised by this test's own constrained search, is the chi-squared
  quantile), and its bootstrap against the public fit of the drawn
  units' rows.
- ``theta`` estimated at 0: its interval is ``[0, upper]``, and the joint
  model's ``alpha``, undetermined there, has the whole line.
- A restored model refuses, saying to refit.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2

from surpyval._bootstrap import (
    bca_interval,
    jackknife_acceleration,
    percentile_interval,
)
from surpyval.recurrent import (
    CrowAMSAA,
    JointFrailty,
    JointFrailtyModel,
    SharedFrailtyModel,
)

CRIT = chi2.ppf(0.95, 1)
T = 60.0


def _fleet(counts):
    """Systems observed to T, each with its events spread evenly."""
    x = np.concatenate(
        [np.r_[T * (np.arange(n) + 0.5) / n, T] for n in counts]
    )
    i = np.repeat(np.arange(1, len(counts) + 1), np.asarray(counts) + 1)
    return x, i, (x == T).astype(int)


COUNTS = np.array([1, 1, 2, 3, 8, 11])
EQUAL = np.array([3, 3, 3, 3, 3, 3])


def _fit(counts, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CrowAMSAA.fit(*_fleet(counts), frailty="gamma", **kw)


def _nb(mu, theta, counts):
    """The counts' part of the log likelihood (a negative binomial with
    mean mu and variance mu + theta mu^2; Poisson at theta = 0), without
    the terms in neither."""
    n = np.asarray(counts, dtype=float)
    if theta == 0:
        return float(np.sum(n * np.log(mu) - mu))
    r = 1.0 / theta
    return float(
        np.sum(
            gammaln(n + r)
            - gammaln(r)
            + r * np.log(r)
            - (n + r) * np.log(r + mu)
            + n * np.log(mu)
        )
    )


def _nb_profile(mu, counts):
    """max over theta >= 0 of the counts' part at mean mu."""
    res = minimize_scalar(
        lambda lt: -_nb(mu, np.exp(lt), counts),
        bounds=(-30.0, 5.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return max(-res.fun, _nb(mu, 0.0, counts))


def _shape_part(beta, counts):
    """The events' ages given their number: sum of log(beta t^(beta-1) /
    T^beta) over the events."""
    x, _, c = _fleet(counts)
    t = x[c == 0]
    return float(np.sum(np.log(beta) + (beta - 1) * np.log(t / T)))


def _roots(deviance, at, lo, hi):
    return (
        brentq(lambda v: deviance(v) - CRIT, lo, at, xtol=1e-13),
        brentq(lambda v: deviance(v) - CRIT, at, hi, xtol=1e-13),
    )


def test_shared_cif_at_the_end_is_the_negative_binomial_mean_profile():
    model = _fit(COUNTS)
    mean = COUNTS.mean()
    np.testing.assert_allclose(model.cif(T), mean, rtol=1e-6)
    top = _nb_profile(mean, COUNTS)

    def deviance(mu):
        return 2 * (top - _nb_profile(mu, COUNTS))

    want = _roots(deviance, mean, 0.5, 40.0)
    np.testing.assert_allclose(model.cif_cb(T, method="lr"), want, rtol=1e-5)
    np.testing.assert_allclose(model.mcf_cb(T, method="lr"), want, rtol=1e-5)
    # Zero at age 0
    np.testing.assert_array_equal(model.cif_cb(0.0, method="lr"), [0, 0])


def test_shared_cif_inside_profiles_the_shape_too():
    # cif(30) = mu (1/2)^beta: the shape's part and the counts' part,
    # beta searched here, mu given by the value and beta
    model = _fit(COUNTS)
    top = (
        _nb_profile(COUNTS.mean(), COUNTS)
        - minimize_scalar(
            lambda b: -_shape_part(b, COUNTS),
            bounds=(0.05, 5.0),
            method="bounded",
            options={"xatol": 1e-12},
        ).fun
    )

    def profile(v):
        res = minimize_scalar(
            lambda b: -(
                _shape_part(b, COUNTS)
                + _nb_profile(np.exp(v - b * np.log(0.5)), COUNTS)
            ),
            bounds=(0.05, 5.0),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return -res.fun

    at = np.log(model.cif(30.0))
    lo, hi = _roots(lambda v: 2 * (top - profile(v)), at, at - 3, at + 3)
    np.testing.assert_allclose(
        model.cif_cb(30.0, method="lr"), np.exp([lo, hi]), rtol=1e-5
    )


def test_shared_theta_is_the_negative_binomial_dispersion_profile():
    model = _fit(COUNTS)
    mean = COUNTS.mean()

    def deviance(theta):
        return 2 * (_nb(mean, model.theta, COUNTS) - _nb(mean, theta, COUNTS))

    want = _roots(deviance, model.theta, 1e-6, 20.0)
    np.testing.assert_allclose(
        model.param_cb("theta", method="lr"), want, rtol=1e-5
    )


def test_shared_theta_at_zero_has_its_interval_from_zero():
    # Equal counts: theta is estimated at 0; the region holds theta on
    # [0, inf), so the interval is [0, the root above]
    model = _fit(EQUAL)
    assert model.theta == 0

    def deviance(theta):
        return 2 * (_nb(3.0, 0.0, EQUAL) - _nb(3.0, theta, EQUAL))

    upper = brentq(lambda t: deviance(t) - CRIT, 1e-6, 20.0, xtol=1e-13)
    got = model.param_cb("theta", method="lr")
    assert got[0] == 0
    np.testing.assert_allclose(got[1], upper, rtol=1e-5)


def _draws(n_units, n_boot, seed):
    from surpyval.utils.rng import as_generator

    rng = as_generator(seed)
    return [rng.integers(0, n_units, size=n_units) for _ in range(n_boot)]


def test_shared_bootstrap_is_the_mean_count_of_the_resampled_systems():
    model = _fit(COUNTS)
    means = np.array([COUNTS[d].mean() for d in _draws(6, 60, 5)])
    kw = {"n_boot": 60, "random_state": 5}
    np.testing.assert_allclose(
        model.cif_cb(T, method="bootstrap", **kw),
        percentile_interval(means[:, None], 0.05)[0],
        rtol=1e-5,
    )
    leave = np.array([np.delete(COUNTS, k).mean() for k in range(6)])
    a = jackknife_acceleration(leave[:, None], np.ones(6))
    np.testing.assert_allclose(
        model.cif_cb(T, method="bca", **kw),
        bca_interval(means[:, None], [COUNTS.mean()], a, 0.05)[0],
        rtol=1e-5,
    )


def test_shared_bootstrap_resamples_the_clusters():
    # Three clusters of two systems: the unit is the cluster, and each
    # copy is a cluster of its own (the mean over the systems is the
    # refit's cif(T) whatever the clusters)
    cluster = {1: "a", 2: "a", 3: "b", 4: "b", 5: "c", 6: "c"}
    model = _fit(COUNTS, cluster=cluster)
    pairs = COUNTS.reshape(3, 2)
    means = np.array([pairs[d].mean() for d in _draws(3, 40, 2)])
    np.testing.assert_allclose(
        model.cif_cb(T, method="bootstrap", n_boot=40, random_state=2),
        percentile_interval(means[:, None], 0.05)[0],
        rtol=1e-5,
    )


def test_shared_bootstrap_theta_refits_each_copy_as_a_cluster():
    # theta (the spread of the clusters' frailties) is what a copy sharing
    # another's frailty would change: the public fit of the drawn
    # clusters' rows, each copy a cluster of its own
    cluster = {1: "a", 2: "a", 3: "b", 4: "b", 5: "c", 6: "c"}
    model = _fit(COUNTS, cluster=cluster)
    x, i, c = _fleet(COUNTS)
    members = {0: (1, 2), 1: (3, 4), 2: (5, 6)}
    thetas = []
    for drawn in _draws(3, 15, 8):
        rows, ids, labels = [], [], {}
        for j, k in enumerate(drawn):
            for item in members[k]:
                pick = np.flatnonzero(i == item)
                rows.append(pick)
                ids.append(np.full(pick.size, 10 * j + item))
                labels[10 * j + item] = j
        rows = np.concatenate(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = CrowAMSAA.fit(
                x[rows],
                np.concatenate(ids),
                c[rows],
                frailty="gamma",
                cluster=labels,
            )
        thetas.append(refit.theta)
    np.testing.assert_allclose(
        model.param_cb("theta", method="bootstrap", n_boot=15, random_state=8),
        percentile_interval(np.array(thetas)[:, None], 0.05)[0],
        rtol=1e-6,
        atol=1e-9,
    )


# The joint frailty model: 60 units to 15 (the class's example, smaller)


def _jf_truth():
    return JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 0.5, 1.0)


JF_TRUTH = _jf_truth()
JF_ROWS = JF_TRUTH.random(60, end=15.0, random_state=3)


def _jf_fit(rows):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return JointFrailty.fit(**rows)


def _constrained_deviance(model, f, value):
    """2 (the maximum log likelihood - its maximum with f(params) =
    value), by this test's own search (SLSQP from the estimate, the
    positive parameters on their log)."""
    mle = model._p()
    pos = np.arange(5)

    def natural(u):
        out = np.asarray(u, dtype=float).copy()
        out[pos] = np.exp(out[pos])
        return out

    start = mle.copy()
    start[pos] = np.log(np.maximum(start[pos], 1e-8))
    nll = model._neg_ll
    res = minimize(
        lambda u: float(nll(natural(u))),
        start,
        method="SLSQP",
        constraints=[
            {
                "type": "eq",
                "fun": lambda u: np.log(f(natural(u))) - np.log(value),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return 2 * (res.fun - float(nll(mle)))


@pytest.mark.parametrize("name, at", [("sf", 10.0), ("cif", 5.0)])
def test_joint_lr_ends_have_the_chi_squared_deviance(name, at):
    model = _jf_fit(JF_ROWS)
    lo, hi = getattr(model, f"{name}_cb")(at, method="lr")
    x = np.array([at])
    Zr = np.zeros((1, 0))

    def f(params):
        return float(model._f(name, params, x, Zr, None)[0])

    for end in (lo, hi):
        np.testing.assert_allclose(
            _constrained_deviance(model, f, end), CRIT, atol=2e-3
        )
    # The sides: each end is the one-sided bound at half the level (the
    # same critical value), on its own side of the estimate
    assert lo < float(f(model._p())) < hi
    for bound, end in (("lower", lo), ("upper", hi)):
        np.testing.assert_allclose(
            getattr(model, f"{name}_cb")(
                at, alpha_ci=0.025, bound=bound, method="lr"
            ),
            end,
            rtol=1e-6,
        )


def _unit_rows(rows, drawn):
    """The rows of the drawn units (in the order of their ids), each copy
    a unit of its own."""
    ids = np.unique(rows["i"])
    pick = [np.flatnonzero(rows["i"] == ids[k]) for k in drawn]
    idx = np.concatenate(pick)
    out = {key: np.asarray(value)[idx] for key, value in rows.items()}
    out["i"] = np.concatenate([np.full(p.size, j) for j, p in enumerate(pick)])
    return out


def test_joint_bootstrap_refits_the_resampled_units():
    model = _jf_fit(JF_ROWS)
    thetas, sfs = [], []
    for drawn in _draws(60, 8, 4):
        refit = _jf_fit(_unit_rows(JF_ROWS, drawn))
        thetas.append(refit.theta)
        sfs.append(refit.sf(10.0))
    kw = {"n_boot": 8, "random_state": 4}
    np.testing.assert_allclose(
        model.param_cb("theta", method="bootstrap", **kw),
        percentile_interval(np.array(thetas)[:, None], 0.05)[0],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        model.sf_cb(10.0, method="bootstrap", **kw),
        percentile_interval(np.array(sfs)[:, None], 0.05)[0],
        rtol=1e-6,
    )


def test_joint_bootstrap_with_covariates_on_the_gap_scale():
    # A covariate per unit and the gap time scale: the refits are the
    # public fit of the drawn units' rows, as the model was fitted
    rows = JF_TRUTH.random(40, end=15.0, random_state=11)
    rows["Z"] = (np.asarray(rows["i"]) % 2).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointFrailty.fit(**rows, time_scale="gap")
    values = []
    for drawn in _draws(40, 5, 12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = JointFrailty.fit(
                **_unit_rows(rows, drawn), time_scale="gap"
            )
        values.append(refit.params[6])
    np.testing.assert_allclose(
        model.param_cb(
            model.parameter_names[6],
            method="bootstrap",
            n_boot=5,
            random_state=12,
        ),
        percentile_interval(np.array(values)[:, None], 0.05)[0],
        rtol=1e-6,
    )


def test_joint_theta_at_zero_leaves_alpha_the_whole_line():
    # theta estimated at 0: every alpha has the maximum's likelihood (at
    # theta = 0), so its interval is the whole line; theta's starts at 0
    truth = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 1e-9, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointFrailty.fit(**truth.random(60, end=15.0, random_state=6))
    assert model.theta == 0 and np.isnan(model.alpha)
    # The deviance of every alpha is 0: the likelihood at theta = 0 does
    # not involve alpha (exactly, not as a search reads it)
    top = float(model._neg_ll(model._p()))
    for a in (-50.0, -1.0, 3.0, 50.0):
        at = model._p().copy()
        at[5] = a
        assert float(model._neg_ll(at)) == top
    np.testing.assert_array_equal(
        model.param_cb("alpha", method="lr"), [-np.inf, np.inf]
    )
    assert model.param_cb("theta", method="lr")[0] == 0


@pytest.mark.parametrize("method", ["lr", "bootstrap", "bca"])
def test_restored_models_say_to_refit(method):
    shared = SharedFrailtyModel.from_dict(_fit(COUNTS).to_dict())
    joint = JointFrailtyModel.from_dict(_jf_fit(JF_ROWS).to_dict())
    for call in (
        lambda: shared.cif_cb(T, method=method),
        lambda: shared.param_cb("theta", method=method),
        lambda: joint.sf_cb(10.0, method=method),
        lambda: joint.param_cb("theta", method=method),
    ):
        with pytest.raises(ValueError, match="refit the model to its data"):
            call()


def test_a_joint_model_from_parameters_refuses_wald_parameter_bounds():
    # No data and no covariance: the refusal says why (it raised
    # AttributeError on _mle in this PR's first form)
    model = _jf_truth()
    with pytest.raises(ValueError, match="carry no data"):
        model.param_cb("theta")
    with pytest.raises(ValueError, match="carry no data"):
        model.param_cb("alpha", method="wald", bound="lower")

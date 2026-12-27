"""Bayesian fits of the other NHPP forms, the proportional intensity
models and the cause-specific intensities
(``surpyval.recurrent.bayes``).

Checked against:

- the maximum-likelihood fit (with no priors the posterior's peak);
- closed forms: a proportional intensity with a constant baseline and a
  two-level covariate is two separate rates, each Gamma(events, time
  watched) with priors flat on their logs; cause-specific constant
  rates with Gamma priors are Gamma posteriors, and their total (the
  same rate parameter) a Gamma too;
- the grid against the Laplace approximation on small cases;
- coverage, in ``tests/calibration/test_sbc_recurrent_bayes.py``.
"""

import json
import pickle
import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
import surpyval.recurrent as rc
from surpyval.recurrent.bayes import (
    BayesianCauseSpecific,
    BayesianProportionalIntensity,
)

X = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
C = [0] * 11 + [1]
#: A prior on a coefficient wide enough to be flat over the posterior.
WIDE = {"coef_0": sp.Normal.from_params([0.0, 1000.0])}


def fleet(seed, systems=12, beta=1.0, coef=(0.7,), alpha=60.0, end=300.0):
    """Power-law systems with covariates: two-level ones for up to two
    covariates, normal ones beyond."""
    rng = np.random.default_rng(seed)
    x, Z, i, c = [], [], [], []
    for k in range(systems):
        if len(coef) < 3:
            z = [float((k >> j) & 1) for j in range(len(coef))]
        else:
            z = list(rng.normal(size=len(coef)))
        total = (end / alpha) ** beta * np.exp(np.dot(coef, z))
        m = rng.poisson(total)
        u = np.sort((end / alpha) ** beta * rng.uniform(size=m))
        x += [*(alpha * u ** (1 / beta)), end]
        Z += [z] * (m + 1)
        i += [k] * (m + 1)
        c += [0] * m + [1]
    return x, Z, i, c


def _worst(grid, other):
    """The largest difference between two fits' 95% intervals, as a
    share of the first's width."""
    worst = 0.0
    for name in grid.parameter_names:
        g = grid.param_cri(name)
        d = np.max(np.abs(other.param_cri(name) - g)) / (g[1] - g[0])
        worst = max(worst, float(d))
    return worst


# -- the other NHPP forms ---------------------------------------


@pytest.mark.parametrize("name", ["Duane", "CoxLewis"])
def test_other_intensities_peak_at_the_mle_with_no_priors(name):
    fitter = getattr(rc, name)
    model = fitter.fit_bayes(X, c=C)
    assert model.method == "grid"
    mle = fitter.fit(X, c=C)
    np.testing.assert_allclose(
        model.diagnostics["mode"], mle.params, rtol=2e-4
    )
    lo, hi = model.mtbf_cri()
    assert lo < float(model.mtbf(400.0)) < hi
    assert model.count(duration=100.0).mean > 0
    assert model.target.family == f"{fitter.name} process"


def test_the_power_law_in_two_forms_gives_one_mtbf():
    # Duane's intensity is Crow-AMSAA's in other parameters: with the
    # same belief about the MTBF and the shape, the same posterior of
    # the MTBF
    shape = sp.prior.between(0.5, 1.2)
    mtbf = {400.0: sp.prior.between(30.0, 70.0)}
    crow = rc.CrowAMSAA.fit_bayes(
        X,
        c=C,
        priors=sp.prior.on_quantities(rc.CrowAMSAA, mtbf_at=mtbf, beta=shape),
    )
    duane = rc.Duane.fit_bayes(
        X,
        c=C,
        priors=sp.prior.on_quantities(rc.Duane, mtbf_at=mtbf, alpha=shape),
    )
    np.testing.assert_allclose(duane.mtbf_cri(), crow.mtbf_cri(), rtol=2e-3)
    np.testing.assert_allclose(
        duane.param_cri("alpha"), crow.param_cri("beta"), rtol=2e-3
    )


def test_a_finite_fault_model_needs_priors_on_growing_data():
    # these data show no levelling off, so a model with a finite number
    # of faults has no maximum in it without a prior
    with pytest.raises(ValueError, match="no finite mass|no prior"):
        rc.GoelOkumoto.fit_bayes(X, c=C)
    model = rc.GoelOkumoto.fit_bayes(
        X,
        c=C,
        priors={
            "a": sp.prior.between(12, 40),
            "b": sp.prior.between(0.001, 0.01),
        },
    )
    assert model.method == "grid"
    lo, hi = model.param_cri("a")
    assert 8 < lo < hi < 60


# -- proportional intensity ---------------------------------------


def test_pi_hpp_with_two_levels_is_two_gamma_rates():
    x, Z, i, c = fleet(1)
    model = rc.ProportionalIntensityHPP.fit_bayes(x, Z, i, c, priors=WIDE)
    assert isinstance(model, BayesianProportionalIntensity)
    assert model.method == "grid"
    xa, za, ca = np.array(x), np.array(Z)[:, 0], np.array(c)
    for level in (0.0, 1.0):
        events = np.sum((za == level) & (ca == 0))
        watched = 300.0 * 6
        exact = stats.gamma(events, scale=1 / watched)
        np.testing.assert_allclose(
            model.cri(100.0, [level], on="iif"),
            exact.ppf([0.025, 0.975]),
            rtol=3e-3,
        )
        np.testing.assert_allclose(
            model.cri(100.0, [level], on="mtbf"),
            1 / exact.ppf([0.975, 0.025]),
            rtol=3e-3,
        )
        assert model.mtbf_probability(40.0, [level]) == pytest.approx(
            exact.cdf(1 / 40.0), abs=5e-3
        )
        nxt = model.count([level], duration=100.0, systems=2)
        nb = stats.nbinom(events, watched / (watched + 200.0))
        np.testing.assert_allclose(
            nxt.pmf(np.arange(12)), nb.pmf(np.arange(12)), atol=2e-4
        )
    assert xa.size == len(x)


def test_pi_default_priors_and_the_mle_at_the_peak():
    x, Z, i, c = fleet(1)
    model = rc.ProportionalIntensityNHPP.fit_bayes(
        x, Z, i, c, baseline=rc.CrowAMSAA, priors=WIDE
    )
    assert model.method == "grid"
    assert model.parameter_names == ["alpha", "beta", "coef_0"]
    np.testing.assert_allclose(
        model.diagnostics["mode"], model.mle._mle, rtol=2e-4
    )
    plain = rc.ProportionalIntensityHPP.fit_bayes(x, Z, i, c)
    assert list(plain.default_priors) == ["coef_0"]
    assert "default: Normal(0, 5), which is 2.5 over" in plain.summary()
    assert plain.summary().startswith(
        "Proportional intensity (Homogeneous Poisson Process baseline): "
        "Bayesian fit, 12 systems"
    )
    stated = rc.ProportionalIntensityHPP.fit_bayes(
        x, Z, i, c, priors={"coef_0": sp.Normal.from_params([0.5, 0.2])}
    )
    assert stated.default_priors == {}
    assert np.diff(stated.param_cri("coef_0")) < np.diff(
        plain.param_cri("coef_0")
    )


@pytest.mark.parametrize(
    "fitter, kw, allowed",
    [
        ("ProportionalIntensityHPP", {}, 0.08),
        ("ProportionalIntensityNHPP", {"baseline": "CrowAMSAA"}, 0.05),
    ],
)
def test_pi_grid_against_laplace(fitter, kw, allowed):
    x, Z, i, c = fleet(1)
    kw = {k: getattr(rc, v) for k, v in kw.items()}
    f = getattr(rc, fitter)
    grid = f.fit_bayes(x, Z, i, c, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        laplace = f.fit_bayes(x, Z, i, c, method="laplace", **kw)
        reweighted = f.fit_bayes(
            x, Z, i, c, method="laplace", importance=True, **kw
        )
    assert grid.method == "grid" and laplace.method == "laplace"
    assert laplace.diagnostics["approximation"] == "good"
    print(
        fitter,
        f"Laplace {_worst(grid, laplace):.3f}, "
        f"reweighted {_worst(grid, reweighted):.3f} of the 95% width",
    )
    assert _worst(grid, laplace) < allowed
    assert _worst(grid, reweighted) < 0.03


def test_pi_beyond_three_parameters_is_laplace_with_its_checks():
    x, Z, i, c = fleet(2, systems=30, coef=(0.5, -0.4, 0.3))
    model = rc.ProportionalIntensityNHPP.fit_bayes(
        x, Z, i, c, baseline=rc.CrowAMSAA
    )
    assert model.method == "laplace"
    d = model.diagnostics
    assert d["approximation"] == "good" and d["pareto_k"] < 0.5
    assert sorted(model.default_priors) == ["coef_0", "coef_1", "coef_2"]
    for k, truth in enumerate((0.5, -0.4, 0.3)):
        lo, hi = model.param_cri(f"coef_{k}", alpha_ci=0.01)
        assert lo < truth < hi
    assert model.diagnose().ok
    with pytest.raises(ValueError, match="the grid takes 1 to 3"):
        rc.ProportionalIntensityNHPP.fit_bayes(
            x, Z, i, c, baseline=rc.CrowAMSAA, method="grid"
        )


def test_pi_units_checks_saving_and_earlier_fits():
    x, Z, i, c = fleet(1)
    model = rc.ProportionalIntensityHPP.fit_bayes(x, Z, i, c)
    target = model.target
    theta = np.array([model.params, model.params * 1.1])
    np.testing.assert_allclose(
        target.unit_log_lik(theta).sum(axis=1),
        [-target.neg_ll(t) for t in theta],
        rtol=1e-10,
    )
    assert model.loo().units == 12
    without = rc.ProportionalIntensityHPP.fit_bayes(
        x, Z, i, c, priors={"coef_0": sp.prior.fixed(0.0)}
    )
    table = sp.bayes.compare({"with": model, "without": without})
    assert table.best == "with"
    assert model.diagnose().ok
    one = model.at_params()
    assert float(one.cif(100.0, [[1.0]])) == pytest.approx(
        100 * model.params[0] * np.exp(model.params[1])
    )
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert isinstance(again, BayesianProportionalIntensity)
    np.testing.assert_array_equal(
        again.cri(100.0, [1.0]), model.cri(100.0, [1.0])
    )
    pickled = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        pickled.mtbf_cri([1.0]), model.mtbf_cri([1.0])
    )
    # an earlier fleet as the prior: at weight 1, the two fleets together
    xa, Za, ia, ca = (np.asarray(v) for v in (x, Z, i, c))
    old, new = ia < 6, ia >= 6
    slope = {"coef_0": sp.Normal.from_params([0.0, 2.0])}
    earlier = rc.ProportionalIntensityHPP.fit(
        xa[old], Za[old], ia[old], ca[old]
    )
    pooled = rc.ProportionalIntensityHPP.fit_bayes(x, Z, i, c, priors=slope)
    power = rc.ProportionalIntensityHPP.fit_bayes(
        xa[new],
        Za[new],
        ia[new],
        ca[new],
        priors=[sp.prior.from_fit(earlier), slope],
    )
    for name in pooled.parameter_names:
        np.testing.assert_allclose(
            power.param_cri(name), pooled.param_cri(name), rtol=2e-3
        )
    normal = rc.ProportionalIntensityHPP.fit_bayes(
        xa[new], Za[new], ia[new], ca[new], priors=sp.prior.from_model(earlier)
    )
    assert normal.default_priors == {}


def test_pi_refusals_say_what_to_do():
    x, Z, i, c = fleet(1)
    model = rc.ProportionalIntensityHPP.fit_bayes(x, Z, i, c)
    with pytest.raises(ValueError, match="one covariate set"):
        model.cif(100.0, [[0.0], [1.0]])
    with pytest.raises(ValueError, match="on must be one of"):
        model.cri(100.0, [1.0], on="sf")
    with pytest.raises(ValueError, match="positive MTBF"):
        model.mtbf_probability(-1.0, [1.0])
    with pytest.raises(ValueError, match="Leave the column out"):
        rc.ProportionalIntensityHPP.fit_bayes(x, np.ones((len(x), 1)), i, c)


# -- cause-specific intensities ---------------------------------------


def _causes():
    rng = np.random.default_rng(7)
    x, i, c, e = [], [], [], []
    for k in range(4):
        end = 250.0
        for cause, rate in (("pump", 0.012), ("seal", 0.03)):
            m = rng.poisson(rate * end)
            x += list(end * rng.uniform(size=m))
            i += [k] * m
            c += [0] * m
            e += [cause] * m
        x.append(end)
        i.append(k)
        c.append(1)
        e.append(None)
    order = np.lexsort((x, i))
    pick = lambda v: [v[j] for j in order]  # noqa: E731
    return pick(x), pick(i), pick(c), pick(e)


def test_cause_specific_rates_are_separate_gamma_posteriors():
    x, i, c, e = _causes()
    prior = {"lambda": sp.Gamma.from_params([2.0, 100.0])}
    model = rc.CauseSpecificNHPP.fit_bayes(
        x, i, c, e=e, dist=rc.HPP, priors=prior
    )
    assert isinstance(model, BayesianCauseSpecific)
    assert model.event_types == ["pump", "seal"]
    counts = {k: sum(1 for v in e if v == k) for k in ("pump", "seal")}
    for cause, n in counts.items():
        assert model.method[cause] == "conjugate"
        exact = stats.gamma(2.0 + n, scale=1 / (100.0 + 1000.0))
        np.testing.assert_allclose(
            model.param_cri(cause, "lambda"),
            exact.ppf([0.025, 0.975]),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            model.cri(100.0, cause, on="iif"),
            exact.ppf([0.025, 0.975]),
            rtol=1e-12,
        )
        assert model.mtbf_probability(40.0, cause) == pytest.approx(
            exact.cdf(1 / 40.0), rel=1e-12
        )
    # all causes: independent gammas with one rate parameter sum to a
    # gamma (joint draws, so to Monte Carlo accuracy)
    total = stats.gamma(4.0 + sum(counts.values()), scale=1 / 1100.0)
    lo, hi = total.ppf([0.025, 0.975])
    np.testing.assert_allclose(
        model.cri(100.0, on="iif"), [lo, hi], atol=0.03 * (hi - lo)
    )
    assert model.mtbf_probability(20.0) == pytest.approx(
        total.cdf(1 / 20.0), abs=0.02
    )
    assert float(model.iif(100.0)) == pytest.approx(total.mean(), rel=1e-9)
    nxt = model.count(duration=100.0)
    assert nxt.mean == pytest.approx(100 * total.mean(), rel=0.02)
    assert model.count("seal", duration=100.0).mean < nxt.mean


def test_cause_specific_priors_by_cause_and_the_power_law():
    x, i, c, e = _causes()
    belief = sp.prior.around(1.0, between=(0.7, 1.4))
    model = rc.CauseSpecificNHPP.fit_bayes(
        x, i, c, e=e, priors={"seal": {"beta": belief}}
    )
    assert model.method == {"pump": "grid", "seal": "grid"}
    seal, pump = model.models["seal"], model.models["pump"]
    assert "beta: about 1" in seal.summary()
    assert "beta: no prior given" in pump.summary()
    # each cause's fit is the process's own fit of that cause's events
    rows = model.mle.models["seal"].data
    alone = rc.CrowAMSAA.fit_bayes(rows, priors={"beta": belief})
    np.testing.assert_array_equal(
        alone.param_cri("beta"), model.param_cri("seal", "beta")
    )
    every = rc.CauseSpecificNHPP.fit_bayes(
        x, i, c, e=e, priors={"beta": belief}
    )
    assert "beta: about 1" in every.models["pump"].summary()
    assert "Cause 'pump'" in model.summary()
    assert set(model.diagnose()) == {"pump", "seal"}
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(
        again.cri(200.0, "seal", on="mtbf"),
        model.cri(200.0, "seal", on="mtbf"),
    )
    with pytest.raises(ValueError, match="No cause 'valve'"):
        model.cif(100.0, "valve")
    with pytest.raises(ValueError, match="mixes causes and parameter"):
        rc.CauseSpecificNHPP.fit_bayes(
            x, i, c, e=e, priors={"seal": {"beta": belief}, "beta": belief}
        )


def _three_systems(with_Z=False, with_e=False):
    from surpyval.tests.conformance.registry_fixtures import recurrent_data

    return recurrent_data(with_Z, with_e)


def test_a_point_of_no_weight_adds_nothing_to_a_mean():
    """The grid's outer cells reach a scale whose cumulative intensity is
    infinite; with no weight there, the means are numbers (they were NaN:
    0 times inf)."""
    d = _three_systems(with_e=True)
    model = rc.CauseSpecificNHPP.fit_bayes(
        d["x"], d["i"], d["c"], d["n"], e=d["e"]
    )
    total = model.cif(55.0)
    assert np.isfinite(total)
    assert total == pytest.approx(4.0927, abs=1e-3)
    assert np.isfinite(model.cif(55.0, event="a"))
    assert np.isfinite(model.iif(30.0, event="b"))


def test_a_covariate_in_very_small_units_gives_the_same_fit():
    """A direction curving less than 1e-8 at the peak is still given its
    own width, so the coefficient's very wide posterior is reached."""
    d = _three_systems(with_Z=True)
    base = rc.ProportionalIntensityHPP.fit_bayes(
        d["x"], d["Z"], d["i"], d["c"], d["n"]
    )
    small = rc.ProportionalIntensityHPP.fit_bayes(
        d["x"], d["Z"] * 1e-7, d["i"], d["c"], d["n"]
    )
    assert small.cif(30.0, [0.5e-7]) == pytest.approx(
        base.cif(30.0, [0.5]), rel=1e-5
    )
    assert small.params[1] * 1e-7 == pytest.approx(base.params[1], rel=1e-4)


def test_a_missing_time_or_covariate_gives_nan():
    d = _three_systems()
    model = rc.CrowAMSAA.fit_bayes(d["x"], d["i"], d["c"])
    out = model.mtbf(np.array([np.nan, 30.0]))
    assert np.isnan(out[0]) and np.isfinite(out[1])
    lower, upper = model.cri(np.array([np.nan, 30.0]), on="cif")
    assert np.isnan(lower[0]) and np.isfinite(upper[1])
    hpp = rc.HPP.fit_bayes(
        d["x"],
        d["i"],
        d["c"],
        priors={"lambda": sp.Gamma.from_params([2, 20])},
    )
    assert np.isnan(hpp.iif(np.array([np.nan]))[0])
    dz = _three_systems(with_Z=True)
    pi = rc.ProportionalIntensityHPP.fit_bayes(
        dz["x"], dz["Z"], dz["i"], dz["c"], dz["n"]
    )
    assert np.all(np.isnan(pi.cri(np.array([10.0, 30.0]), [np.nan])))


# -- covariates far from 0: the baseline at their means --------------------


@pytest.mark.parametrize(
    "name", ["HPP", "CrowAMSAA", "Duane", "CoxLewis", "GoelOkumoto"]
)
def test_each_baseline_at_the_means_is_its_intensity_times_e_to_the_s(name):
    """The engines and the predictions take a proportional intensity's
    baseline at the covariates' means: its parameters there must give
    ``e^s`` times the cumulative intensity at covariates of 0, and map
    back."""
    from surpyval.recurrent.bayes import _pi_centring

    baseline = getattr(rc, name)
    to_c, from_c, _, _ = _pi_centring(baseline)
    theta = {
        "HPP": [[0.02], [3.0]],
        "CrowAMSAA": [[60.0, 1.3], [5.0, 0.6]],
        "Duane": [[1.2, 0.01], [0.5, 2.0]],
        "CoxLewis": [[-3.0, 0.004], [1.0, -0.2]],
        "GoelOkumoto": [[40.0, 0.01], [3.0, 0.5]],
    }[name]
    theta = np.asarray(theta, dtype=float)
    s = np.array([2.5, -40.0])
    x = np.array([[0.5], [7.0], [300.0]])
    for row in range(2):
        th, centred = theta[row], to_c(theta, s)[row]
        np.testing.assert_allclose(
            baseline.cif(x, *centred),
            np.exp(s[row]) * baseline.cif(x, *th),
            rtol=1e-12,
        )
    np.testing.assert_allclose(from_c(to_c(theta, s), s), theta, rtol=1e-12)


@pytest.mark.parametrize(
    "fitter, kw",
    [
        ("ProportionalIntensityHPP", {}),
        ("ProportionalIntensityNHPP", {"baseline": "CrowAMSAA"}),
        ("ProportionalIntensityNHPP", {"baseline": "Duane"}),
        ("ProportionalIntensityNHPP", {"baseline": "CoxLewis"}),
    ],
)
def test_a_covariate_far_from_0_gives_the_posterior_of_the_centred_one(
    fitter, kw
):
    """A covariate 100 of its spreads from 0 (two levels, 0.5 either
    side of 50): the engines work with the baseline at the covariates'
    means, so the grid finds the same posterior as with the covariate at
    0.5 either side of 0.5, moved by 50. (Before, it did not reach its
    accuracy there, nor at 10 spreads for Crow-AMSAA.)"""
    x, Z, i, c = fleet(7)
    kw = {k: getattr(rc, v) for k, v in kw.items()}
    f = getattr(rc, fitter)
    near = f.fit_bayes(x, Z, i, c, **kw)
    far = f.fit_bayes(x, np.asarray(Z) + 50.0, i, c, **kw)
    assert near.method == far.method == "grid"
    width = np.diff(near.param_cri("coef_0"))[0]
    assert np.max(
        np.abs(far.param_cri("coef_0") - near.param_cri("coef_0"))
    ) < (0.01 * width)
    for z in (0.0, 1.0):
        a = near.cri(300.0, [z])
        b = far.cri(300.0, [z + 50.0])
        assert np.max(np.abs(b - a)) < 0.01 * (a[1] - a[0])
        assert far.cif(300.0, [z + 50.0]) == pytest.approx(
            near.cif(300.0, [z]), rel=0.01
        )
    assert far.target.centre == pytest.approx([50.5])


def test_a_baseline_at_0_with_no_number_is_held_at_the_means():
    """At 2000 spreads from 0 the rate at covariates of 0 is about e^-645,
    much of its posterior below the smallest double (the normal
    approximation) or too spread out for the grid's accuracy. The fit is
    held at the covariates' means, as the regressions': ``lambda`` keeps
    its name with no number, ``lambda_at_means`` is the posterior's, and
    every prediction is the centred fit's."""
    import surpyval

    x, Z, i, c = fleet(7)
    far_Z = np.asarray(Z) + 1000.0
    near = rc.ProportionalIntensityHPP.fit_bayes(x, far_Z - 1000.5, i, c)
    for method, cause in (("auto", "grid"), ("laplace", "double precision")):
        with pytest.warns(UserWarning, match="'lambda_at_means'") as said:
            far = rc.ProportionalIntensityHPP.fit_bayes(
                x, far_Z, i, c, method=method
            )
        assert any(cause in str(w.message) for w in said)
        assert far.center == pytest.approx([1000.5])
        assert far.parameter_names == ["lambda", "coef_0"]
        assert far.posterior.parameter_names == ["lambda_at_means", "coef_0"]
        assert np.isnan(far.params[0]) and np.isfinite(far.params[1])
        with pytest.raises(ValueError, match="'lambda_at_means' is"):
            far.param_cri("lambda")
        share = 0.01 if method == "auto" else 0.1
        for a, b in (
            (near.param_cri("lambda"), far.param_cri("lambda_at_means")),
            (near.cri(300.0, [0.5]), far.cri(300.0, [1001.0])),
        ):
            assert np.max(np.abs(b - a)) < share * (a[1] - a[0])
        lo, hi = far.cri(300.0, [1001.0])
        assert lo < far.at_params().cif(300.0, [1001.0]) < hi
        drawn = far.draw_models(20, random_state=1)
        assert all(np.isfinite(m.cif(300.0, [1001.0])) for m in drawn)
        assert "lambda_at_means" in str(far)
        back = surpyval.from_dict(json.loads(json.dumps(far.to_dict())))
        np.testing.assert_allclose(
            back.cri(300.0, [1001.0]), far.cri(300.0, [1001.0])
        )
        assert back.posterior.parameter_names == ["lambda_at_means", "coef_0"]
        with pytest.raises(ValueError, match="param="):
            far.as_prior()
        far.as_prior(param="coef_0")
    # A prior on the baseline at 0 is about it: refused there, not moved
    with pytest.raises(ValueError, match="Centre the covariates"):
        rc.ProportionalIntensityHPP.fit_bayes(
            x,
            far_Z,
            i,
            c,
            method="laplace",
            priors={"lambda": sp.LogNormal.from_params([-645.0, 50.0])},
        )


def test_a_coefficient_past_where_exp_overflows_keeps_its_posterior():
    """At a covariate near 500, ``exp(Z beta)`` overflows for a
    coefficient above 1.42, and the likelihood used to be cut off
    there; it is computed with the covariates less their means, and the
    posterior (to 1.95 here) is the centred one. Cox-Lewis's baseline
    at 0 stays in double precision (a log intensity of about -600)."""
    x, Z, i, c = fleet(7, systems=6, coef=(1.2,))
    near = rc.ProportionalIntensityNHPP.fit_bayes(
        x, Z, i, c, baseline=rc.CoxLewis
    )
    far = rc.ProportionalIntensityNHPP.fit_bayes(
        x, np.asarray(Z) + 500.0, i, c, baseline=rc.CoxLewis
    )
    a, b = near.param_cri("coef_0"), far.param_cri("coef_0")
    assert a[1] > 1.9
    assert np.max(np.abs(b - a)) < 0.01 * (a[1] - a[0])
    a, b = near.cri(300.0, [1.0]), far.cri(300.0, [501.0])
    assert np.max(np.abs(b - a)) < 0.01 * (a[1] - a[0])


def test_a_baseline_with_no_form_at_the_means_refuses_a_far_covariate():
    """Musa-Okumoto's intensity times ``e^s`` is not a Musa-Okumoto
    intensity, so there is no centring: the Laplace approximation
    refuses a covariate far from 0 (the regressions' collinearity
    check), saying to centre it, and fits one near 0."""
    x, Z, i, c = fleet(7)
    kw = {"baseline": rc.MusaOkumoto, "method": "laplace"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        near = rc.ProportionalIntensityNHPP.fit_bayes(x, Z, i, c, **kw)
        assert near.target.centre is None
        with pytest.raises(ValueError, match="centre it"):
            rc.ProportionalIntensityNHPP.fit_bayes(
                x, np.asarray(Z) + 50.0, i, c, **kw
            )


def test_duane_s_laplace_fit_follows_the_expected_events_by_the_end():
    """Duane's posterior in ``(log alpha, log b)`` is a curved ridge: the
    normal approximation there was a quarter to a half of the 95% width
    off the expected events by the end of observation (here 25%, and
    21% as a proportional intensity's baseline), with its parameters
    within 14%, and said nothing. It works with ``log b + alpha log T``
    in place of ``log b`` (Crow-AMSAA's remedy)."""
    x, Z, i, c = fleet(3, beta=1.3)
    grid = rc.Duane.fit_bayes(x, i=i, c=c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        laplace = rc.Duane.fit_bayes(x, i=i, c=c, method="laplace")
    assert grid.method == "grid"
    a = grid.function_cri(lambda m: m.cif(300.0))
    b = laplace.function_cri(lambda m: m.cif(300.0))
    assert np.max(np.abs(b - a)) < 0.1 * (a[1] - a[0])
    assert _worst(grid, laplace) < 0.12
    kw = {"baseline": rc.Duane}
    grid = rc.ProportionalIntensityNHPP.fit_bayes(x, Z, i, c, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        laplace = rc.ProportionalIntensityNHPP.fit_bayes(
            x, Z, i, c, method="laplace", **kw
        )
    for z in ([0.0], [1.0]):
        a, b = grid.cri(300.0, z), laplace.cri(300.0, z)
        assert np.max(np.abs(b - a)) < 0.1 * (a[1] - a[0])


_BASELINES = (
    "HPP",
    "CrowAMSAA",
    "Duane",
    "CoxLewis",
    "GoelOkumoto",
    "YamadaDelayedS",
    "InflectionS",
    "MusaOkumoto",
)


def _outcome(name, x, Z, i, c, method):
    """The fit, or the refusal, of one baseline's proportional intensity
    model (no other exception is caught)."""
    if name == "HPP":
        fitter, kw = rc.ProportionalIntensityHPP, {}
    else:
        fitter, kw = rc.ProportionalIntensityNHPP, {
            "baseline": getattr(rc, name)
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fitter.fit_bayes(x, Z, i, c, method=method, **kw)
        except ValueError as error:
            return error


@pytest.mark.parametrize("method", ["auto", "laplace"])
@pytest.mark.parametrize("name", _BASELINES)
def test_a_far_covariate_fits_as_a_centred_one_or_refuses_saying_so(
    name, method
):
    """Every baseline, with a covariate of 50 or 51 and of 2020 or 2021
    (100 and 4040 of its spreads from 0): the fit is the one with the
    covariate centred (0.5 either side of 0), held at the means where the
    baseline at 0 has no number; or, where that one refuses too (data a
    finite-fault model does not fit), the same refusal; or, for a baseline
    with no form at the means, the normal approximation's refusal saying
    to centre the covariate. Never numpy's LinAlgError or another error
    (Musa-Okumoto's grid fit raised one at 50 and 51)."""
    import re

    x, Z, i, c = fleet(2)
    Z = np.asarray(Z, dtype=float)
    centred = _outcome(name, x, Z - 0.5, i, c, method)

    def words(error):
        return re.sub(r"[\d.]+", "#", str(error))

    for offset in (50.0, 2020.0):
        far = _outcome(name, x, Z + offset, i, c, method)
        if isinstance(far, Exception):
            assert type(far).__name__ != "LinAlgError", (offset, far)
            said_centre = "entre" in str(far)
            if isinstance(centred, Exception):
                assert said_centre or words(far) == words(centred), far
            else:
                assert said_centre, (offset, far)
            continue
        assert not isinstance(centred, Exception), (offset, centred)
        a, b = centred.param_cri("coef_0"), far.param_cri("coef_0")
        share = 0.02 if far.method == "grid" else 0.2
        assert np.max(np.abs(b - a)) < share * (a[1] - a[0]), offset


@pytest.mark.parametrize("shift", [1e3, -1e6])
def test_a_covariate_very_far_from_0_gives_no_warning_of_numpys(shift):
    # The rate at covariates of 0 is e^12000 and more: infinite, and the
    # difference of two such is no number. That is said in words. The
    # systems are half at 0 and half at 1, so the means are at 0.5
    x, Z, i, c = fleet(7)
    far = np.asarray(Z) + shift
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = rc.ProportionalIntensityHPP.fit_bayes(x, far, i, c)
        str(model)
    assert [w.category for w in said] == [UserWarning]
    assert "'lambda_at_means'" in str(said[0].message)
    near = rc.ProportionalIntensityHPP.fit_bayes(x, np.asarray(Z) - 0.5, i, c)
    for name, same in (("lambda", "lambda_at_means"), ("coef_0", "coef_0")):
        a, b = near.param_cri(name), model.param_cri(same)
        assert np.max(np.abs(b - a)) < 0.01 * (a[1] - a[0])


@pytest.mark.parametrize("seed", [5, 13, 37])
@pytest.mark.parametrize("name", ["HPP", "NHPP"])
def test_a_covariate_10000_from_0_is_not_given_another_ones_interval(
    name, seed
):
    """The NHPP gave the coefficient the interval -0.0435 to 0.1856 for each
    of these fleets, whose own are 0.26 to 1.29, 0.23 to 0.78 and -0.23 to
    0.79: the check grid had missed the posterior, which passed for no
    difference. It is refined to theirs; without numpy's warnings."""
    rng = np.random.default_rng([95, seed])
    x, Z, i, c = [], [], [], []
    for k in range(8):
        z = float(rng.normal())
        m = rng.poisson(4 * np.exp(0.5 * z))
        x += [*np.sort(10 * rng.uniform(size=m)), 10.0]
        Z += [[z]] * (m + 1)
        i += [k] * (m + 1)
        c += [0] * m + [1]
    fitter = getattr(rc, f"ProportionalIntensity{name}")
    near = fitter.fit_bayes(x, np.asarray(Z), i, c)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.warns(UserWarning, match="_at_means' is"):
            far = fitter.fit_bayes(x, np.asarray(Z) - 1e4, i, c)
    a, b = near.param_cri("coef_0"), far.param_cri("coef_0")
    assert np.max(np.abs(b - a)) < 0.01 * (a[1] - a[0])

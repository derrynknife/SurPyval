"""What an additive hazards fit on the boundary of its support says of
itself: the observation that holds it there (``held_at``), and whether it is
the maximum of the likelihood, which is proven where the hazard is linear in
the parameters (``additive_hazards._proof``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.tests.univariate.regression.test_additive_hazards_boundary import (  # noqa: E501
    EDGES,
    _edge_data,
    stop_at_the_support_boundary,
)
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression.additive_hazards import _proof
from surpyval.univariate.regression.additive_hazards._linear_region import (
    linear_region,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    BootstrapRefitWarning,
    ordinary_maximum,
)

RayleighAH = sp.AH(sp.Rayleigh)


def _hazards(name, x, Z, theta):
    """The hazard and its integral, written out, at every parameter vector
    ``theta``: ``w`` (a rate, or 1 / sigma^2) and the coefficients."""
    g, G = (x, x**2 / 2) if name == "Rayleigh" else (np.ones(x.size), x)
    add = theta[:, 1:] @ Z.T
    return theta[:, :1] * g + add, theta[:, :1] * G + add * x


def _log_likelihood(name, x, Z, c, theta):
    """The log-likelihood there, ``-inf`` outside the support."""
    h, H = _hazards(name, x, Z, np.atleast_2d(theta))
    with np.errstate(all="ignore"):
        out = np.where(c == 0, np.log(h), 0.0).sum(axis=1) - H.sum(axis=1)
    # (a hazard of 0 is one rounding away from below 0)
    inside = (h >= -1e-12 * np.abs(h).max(axis=1)[:, None]).all(axis=1)
    inside &= (H >= -1e-12 * np.abs(H).max(axis=1)[:, None]).all(axis=1)
    return np.where(inside & ~np.isnan(out), out, -np.inf)


def _own(model):
    """The model's parameters with ``w`` for the baseline's."""
    w, *rest = (float(p) for p in model.params)
    return np.r_[w**-2.0 if model.dist.name == "Rayleigh" else w, rest]


# -- proven, on the boundary and inside it ---------------------------------


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("name", EDGES)
def test_the_gap_covers_what_the_fit_is_short_of_the_closed_form(name, unit):
    x, Z, c, _, greatest = _edge_data(name)
    m = quietly(sp.ExponentialAH.fit, x * unit, Z, c=c)
    assert m.maximum == "verified"
    np.testing.assert_allclose(m.held_at, EDGES[name][3] * unit)
    short = greatest - np.sum(c == 0) * np.log(unit) + m.neg_ll()
    assert -1e-11 < short <= m.maximum_gap <= PROVEN_WITHIN


@pytest.mark.parametrize("fitter", [sp.ExponentialAH, RayleighAH])
@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("none_in", [0, 1])
def test_a_group_with_no_failures_in_closed_form(none_in, unit, fitter):
    # Its hazard is 0, and the other's failures over what it lived through.
    # Nothing curves the likelihood in the direction of the first one's
    n = 400
    rng = np.random.default_rng(97)
    x = (np.round(rng.exponential(10.0, n), 2) + 0.01) * unit
    Z = np.repeat([0.0, 1.0], n // 2)
    c = np.where(Z == none_in, 1, rng.random(n) < 0.3).astype(int)
    m = quietly(fitter.fit, x, Z[:, None], c=c)
    if none_in == 1 and fitter is RayleighAH:
        # (a multiple of t less a constant is 0 at one time alone)
        assert m.held_at == np.min(x[Z == 1])
    else:
        # (the first group's hazard is the baseline's, which is at 0)
        assert (m.held_at is None) == (none_in == 0)
    d, T = np.sum(c == 0), np.sum(x[Z != none_in])
    short = d * np.log(d / T) - d + m.neg_ll()
    if none_in == 1:
        assert m.maximum == "verified" and m.maximum_gap <= PROVEN_WITHIN
        assert fitter is RayleighAH or short <= m.maximum_gap
    else:
        # A baseline of 0 is not among the parameters. The fit stops near it,
        # and claims no more than that where it is not near enough
        near = short <= PROVEN_WITHIN
        assert m.maximum == ("verified" if near else "not proven")
        assert (m.maximum_gap is not None) == near


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
def test_no_parameters_are_above_the_ceiling(name, seed):
    # Points all over the support, near the fit and far from it, on a
    # likelihood written here
    rng = np.random.default_rng(7300 + seed)
    n = int(rng.choice([10, 25, 60]))
    Z = np.round(rng.uniform(-1, 1, (n, 2)), 2)
    x = np.round(10 * rng.weibull(1.5, n) * np.exp(-0.8 * Z[:, 0]), 2) + 0.01
    c = (rng.random(n) < 0.3).astype(int)
    m = quietly(sp.AH(getattr(sp, name)).fit, x, Z, c=c)
    assert m.maximum == "verified" and 0 <= m.maximum_gap <= PROVEN_WITHIN
    best = _own(m)
    top = float(_log_likelihood(name, x, Z, c, best)[0])
    np.testing.assert_allclose(top, -m.neg_ll(), rtol=1e-10)
    size = np.max(np.abs(best)) * np.logspace(-6, 1, 40000)[:, None]
    there = best + size * rng.standard_normal((40000, 3))
    found = _log_likelihood(name, x, Z, c, there)
    assert np.sum(np.isfinite(found)) > 500
    assert np.max(found) <= top + m.maximum_gap + 1e-10


@pytest.mark.parametrize("fitter", [sp.ExponentialAH, RayleighAH])
def test_a_fit_that_stopped_short_is_taken_to_the_maximum(fitter, monkeypatch):
    x, Z, c, best, _ = _edge_data("8 units")
    proven = quietly(fitter.fit, x, Z, c=c)
    with monkeypatch.context() as patch:
        # The search alone stops where it meets the boundary
        stop_at_the_support_boundary(patch)
        patch.setattr(
            "surpyval.univariate.regression.additive_hazards."
            "additive_hazards_fitter.prove",
            lambda *a: None,
        )
        short = quietly(fitter.fit, x, Z, c=c)
    assert short.maximum == "unverified" and short.maximum_gap is None
    assert short.held_at is not None
    assert short.neg_ll() > proven.neg_ll() + 1e-3
    with monkeypatch.context() as patch:
        stop_at_the_support_boundary(patch)
        with pytest.warns(UserWarning, match="boundary of the") as said:
            m = fitter.fit(x, Z, c=c)
    assert m.maximum == "verified" and len(said) == 1
    assert "stopped short" not in str(said[0].message)
    np.testing.assert_allclose(m.neg_ll(), proven.neg_ll(), atol=1e-6)
    if fitter is sp.ExponentialAH:
        np.testing.assert_allclose(m.params, best, rtol=1e-5)


def test_a_large_sample_on_the_boundary_is_proven():
    # A group in which nobody of a thousand failed, and a second covariate
    # that the hazard cannot fall with: 350 observations share the limits
    # that hold the fit, whose pushes add up to the time the group lived
    n = 2000
    rng = np.random.default_rng(n)
    Z = np.round(rng.uniform(0, 1, (n, 2)), 2)
    x = 10 * rng.weibull(1.0, n) * np.exp(0.9 * Z[:, 0]) + 0.01
    c = (rng.random(n) < 0.3).astype(int)
    Z[:, 1] = rng.integers(0, 2, n)
    c = np.where(Z[:, 1] == 1, 1, c)
    m = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    assert m.maximum == "verified" and m.held_at in x[Z[:, 1] == 1]
    # The hazard is the failures over the time at risk in the first group
    d, T = np.sum(c == 0), np.sum(x[Z[:, 1] == 0])
    short = d * np.log(d / T) - d + m.neg_ll()
    assert short <= m.maximum_gap <= PROVEN_WITHIN


def _with_a_brief_group():
    # A million failures in a group of two covariates at 0, and nobody failed
    # in the other two: one at (1, 1) that lived for long, one unit at (0, 1)
    # that lived for 1
    q = (np.arange(1000) + 0.5) / 1000
    x = np.r_[-np.log1p(-q), np.full(10, 1e5), 1.0]
    Z = np.r_[np.zeros((1000, 2)), np.ones((10, 2)), [[0.0, 1.0]]]
    c = np.r_[np.zeros(1000, dtype=int), np.ones(11, dtype=int)]
    n = np.r_[np.full(1000, 1000), np.ones(11, dtype=int)]
    d, T = 1e6, 1000 * float(np.sum(x[:1000]))
    return {"x": x, "Z": Z, "c": c, "n": n}, d / T, d * np.log(d / T) - d


@pytest.mark.parametrize("off", [0.0, 1e-7])
def test_a_slope_that_is_small_beside_the_others_is_not_nothing(off):
    # At (w, -w, 0), the best without the last unit, all the slope that is
    # left is that unit's life of 1, a billionth of the others' and nothing
    # curves the likelihood along it. It is worth 1 in the log-likelihood
    data, w, greatest = _with_a_brief_group()
    m = quietly(
        sp.ExponentialAH.fit, **data, init=[w, -w * (1 - 10 * off), off]
    )
    short = greatest + m.neg_ll()
    assert m.maximum == "verified" and m.maximum_gap <= PROVEN_WITHIN
    # (the log-likelihood is about 1e6: 1e-9 is its rounding)
    assert short <= m.maximum_gap + 1e-9
    region = linear_region(lr_search(m, False))
    region.estimate = np.array([w, -w * (1 - 10 * off), off])
    found = _proof.ceiling_over(region)
    assert found is None or found.gap > 0.999


@pytest.mark.parametrize("off", [1e3, 1e6, 1e9, 1e12, 1e14])
def test_a_covariate_far_from_0(off):
    # Two groups, at ``off`` and one more. The search stops 3.3 short, where
    # the likelihood curves in one direction ``off`` squared times less than
    # in the other, and said "No finite maximum"
    x = [1.0, 2.0, 3.0, 0.2, 0.3, 0.1]
    group = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    m = quietly(sp.ExponentialAH.fit, x, (off + group)[:, None])
    greatest = 3 * np.log(3 / 6) + 3 * np.log(3 / 0.6) - 6
    # (each hazard is a difference of two numbers of about 4.5 off, in which
    # rounding leaves 1e-15 off)
    rounding = 1e-14 * off
    short = greatest + m.neg_ll()
    if m.maximum == "verified":
        assert short <= m.maximum_gap + min(rounding, 1e-7)
    assert off > 1e12 or m.maximum in ("verified", "not proven")
    # (where rounding costs the fit more than 0.001 it says so)
    assert m.maximum == "unverified" or short < 1e-3 + rounding
    assert off > 1e6 or m.maximum == "verified"


@pytest.mark.parametrize("ratio", [1e4, 1e6, 1e8, 1e10, 1e12])
def test_two_groups_whose_hazards_are_far_apart(ratio):
    # The search stopped 23 to 93 short, with "No finite maximum"
    x = np.array([0.5, 1.0, 1.5, 0.7, 1.3])
    other = ratio * np.array([0.4, 1.0, 1.6, 0.6, 1.4])
    Z = np.repeat([0.0, 1.0], 5)[:, None]
    m = quietly(sp.ExponentialAH.fit, np.r_[x, other], Z)
    greatest = -5 * np.log(ratio) - 10  # (each group's mean is 1 or ratio)
    # (a hazard of 1 / ratio is a difference of two of about 1: at 1e10 they
    # are just good for a proof to 1e-6, 9.0e-7 on some processors, or not)
    said = {1e10: ("verified", "not proven"), 1e12: ("not proven",)}
    assert m.maximum in said.get(ratio, ("verified",))
    assert greatest + m.neg_ll() <= 1e-6 + 1e-15 * ratio
    np.testing.assert_allclose(np.sum(m.params) * ratio, 1.0, rtol=1e-3)


@pytest.mark.parametrize("seed", range(4))
def test_the_ceiling_is_above_the_maximum_from_anywhere(seed):
    # The best of the data without some of the units, and points on the way
    # from it, are on the boundary or close to it, and not the maximum
    rng = np.random.default_rng(8800 + seed)
    group = rng.integers(0, 3, 60)
    Z = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]])[group]
    x = 10 * rng.exponential(1.0, 60) + 0.05
    x = np.where(group == 2, 10.0 ** -(2 * seed) * x, x)
    c = np.where(group == 0, 0, 1)
    d, T = np.sum(c == 0), np.sum(x[group == 0])
    greatest = d * np.log(d / T) - d
    best = np.array([d / T, 0.0, -d / T])
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    region = linear_region(lr_search(model, False))
    proven = 0
    for there in ([d / T, -d / T, 0.0], [d / T, 0.0, 0.0], 1.1 * best):
        for share in 10.0 ** -np.arange(0.0, 9.0):
            at = best + share * (np.array(there) - best)
            level = _log_likelihood("Exponential", x, Z, c, at)[0]
            region.estimate = at
            found = _proof.ceiling_over(region)
            if found is not None and np.isfinite(level):
                proven += found.near
                assert greatest - level <= found.gap + 1e-10
    assert proven


def test_the_proof_is_of_the_maximum_alone():
    x, Z, c, best, _ = _edge_data("8 units")
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    region = linear_region(lr_search(model, False))
    found = _proof.ceiling_over(region)
    assert found.gap <= PROVEN_WITHIN
    assert found.held and not found.no_baseline
    held = region.estimate.copy()
    # Further along the edge (just inside it, for rounding), and off it
    for there in (1.05 * held, 0.9 * held, [np.sum(c == 0) / np.sum(x), 0, 0]):
        region.estimate = np.array(there, dtype=float)
        found = _proof.ceiling_over(region)
        assert found is None or found.gap > PROVEN_WITHIN
    # and outside it
    region.estimate = held - [1e-3, 0.0, 0.0]
    assert _proof.ceiling_over(region) is None


def test_nothing_is_claimed_of_a_likelihood_not_known_to_be_concave():
    x, Z, c, _, _ = _edge_data("8 units")
    weibull = quietly(sp.WeibullAH.fit, x, Z, c=c)
    assert (weibull.maximum, weibull.maximum_gap) == ("not proven", None)
    assert weibull.held_at == 8.7
    # Units seen only because they failed before a time (with a constant
    # baseline it is concave: ``concave.rate_coordinates``)
    late = quietly(sp.AH(sp.Rayleigh).fit, x[:6], Z[:6, :1], tr=20.0)
    assert late.maximum != "verified" and late.maximum_gap is None
    rate = quietly(sp.ExponentialAH.fit, x[:6], Z[:6, :1], tr=20.0)
    assert rate.maximum == "verified" and rate.held_at is None


@pytest.mark.parametrize("fitter", [sp.WeibullAH, sp.AH(sp.Gompertz)])
def test_a_fit_short_of_the_best_point_is_held_and_unverified(
    fitter, monkeypatch
):
    stop_at_the_support_boundary(monkeypatch)
    x, Z, c, _, _ = _edge_data("7 units")
    with pytest.warns(UserWarning, match="may also have stopped short"):
        m = fitter.fit(x, Z, c=c)
    assert m.maximum == "unverified" and m.held_at is not None
    assert not ordinary_maximum(m)


def test_one_influential_failure_leaves_the_word_as_the_search_found_it():
    # One failure in a protected group, whose hazard is nearly 0 there, and
    # which carries most of the information: the warning is given, and the
    # fit is at a zero gradient all the same
    rng = np.random.default_rng(0)
    x = np.r_[rng.exponential(10, 60), 1.0, np.full(30, 50.0)]
    Z = np.r_[np.zeros(60), np.ones(31)].reshape(-1, 1)
    c = np.r_[np.zeros(61, dtype=int), np.ones(30, dtype=int)]
    for fitter, fixed, word in (
        (sp.ExponentialAH, None, "verified"),
        (sp.WeibullAH, {"beta": 1.0}, "not proven"),
    ):
        with pytest.warns(UserWarning, match="positivity boundary") as said:
            m = fitter.fit(x, Z, c=c, fixed=fixed)
        assert len(said) == 1 and "stopped short" not in str(said[0].message)
        assert m.maximum == word and m.held_at is None
        assert ordinary_maximum(m)


# -- what reads it ---------------------------------------------------------


def _edge_fit(fitter=sp.ExponentialAH):
    x, Z, c, _, _ = _edge_data("8 units")
    return quietly(fitter.fit, x, Z, c=c)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("time", [1e-4, 1.0, 1e4])
def test_the_record_does_not_depend_on_the_units(time, unit):
    # H at (t, z) is w t ** 2 / 2 + b t z: with long times and small covariates
    # what it reads of the parameters is nearly what the baseline's does
    x = np.array([1.0, 2.0, 3.0, 0.5, 4.0, 2.5])
    Z = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])[:, None]
    with pytest.warns(UserWarning, match="ended on the boundary"):
        m = RayleighAH.fit(x * time, Z * unit, c=[0, 1, 1, 0, 1, 1])
    assert m.maximum == "verified" and m.held_at == 2.0 * time


def test_the_baselines_own_limit_beside_a_coefficient_that_is_held():
    # The baseline is best at 0, and no observation holds it, wherever the
    # covariates are measured from
    x = np.array([0.6505, 5.3974, 0.1983, 0.4619, 10.451, 89.206, 8.154])
    Z = np.array([[2, 1], [0, 1], [2, 0], [0, 1], [0, 1], [0, 0], [0, 1.0]])
    c = [0, 0, 0, 0, 0, 1, 0]
    m = quietly(sp.ExponentialAH.fit, x, Z, c=c, fixed={"coef_1": 0.1})
    assert m.held_at is None
    params = np.asarray(m.params, dtype=float)
    for region in _proof._views(m.model, m.data, params, [0, 1]):
        assert region.settle()
        found = _proof.ceiling_over(region)
        assert found.near and found.at_0


def test_it_is_printed_saved_and_restored():
    m = _edge_fit()
    inside = quietly(sp.ExponentialAH.fit, [2.0, 3.0, 5.0, 9.0], [0, 1, 0, 1])
    assert "Boundary" in repr(m) and "observation at x = 8.7" in repr(m)
    assert "Boundary" not in repr(inside)
    saved = m.to_dict()
    assert saved["held_at"] == 8.7 and "held_at" not in inside.to_dict()
    back = sp.from_dict(saved)
    assert (back.held_at, back.maximum) == (8.7, "verified")
    assert back.maximum_gap == m.maximum_gap and repr(back) == repr(m)
    assert not ordinary_maximum(back) and ordinary_maximum(inside)
    # A file from before it was saved
    del saved["held_at"]
    assert sp.from_dict(saved).held_at is None
    # Parameters of one's own are not a fit
    given = inside.with_params([0.3, 0.1])
    assert given.held_at is None and given.maximum_gap is None


def _of_two_causes():
    # Nobody in the second group failed of cause 2
    x = np.array([2.1, 3.4, 4.9, 5.6, 6.8, 7.7, 5.1, 7.9, 9.6, 11.2, 12.4])
    Z = np.repeat([0.0, 1.0], [6, 5])[:, None]
    return x, Z, np.array([1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1])


def test_a_model_of_several_parts_reports_theirs():
    x, Z, e = _of_two_causes()
    causes = quietly(
        sp.ParametricCompetingRisksRegression.fit,
        x,
        Z,
        e,
        model=sp.ExponentialAH,
    )
    assert causes.maximum == "verified"
    assert causes.held_at == {2: causes.models[2].held_at}
    assert causes.held_at[2] in x[6:] and not ordinary_maximum(causes)
    assert sp.from_dict(causes.to_dict()).held_at == causes.held_at
    states = quietly(
        sp.ParametricMultiStateRegression.fit,
        x,
        Z,
        e,
        np.zeros(x.size, dtype=int),
        model=sp.ExponentialAH,
    )
    assert states.held_at == {(0, 2): causes.held_at[2]}
    assert sp.from_dict(states.to_dict()).held_at == states.held_at
    e[7] = 2
    other = quietly(
        sp.ParametricCompetingRisksRegression.fit,
        x,
        Z,
        e,
        model=sp.ExponentialAH,
    )
    assert other.held_at is None


@pytest.mark.parametrize("fitter", [sp.ExponentialAH, sp.WeibullAH])
def test_a_prior_is_not_made_from_it(fitter):
    with pytest.raises(ValueError, match="on the boundary of its support"):
        sp.prior.from_model(_edge_fit(fitter))


def test_a_bootstrap_counts_the_refits_on_the_boundary():
    m = _edge_fit()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        m.cb(1.0, [[0.0, 0.0]], method="bootstrap", n_boot=20, random_state=1)
    (said,) = (
        w.message
        for w in record
        if isinstance(w.message, BootstrapRefitWarning)
    )
    assert said.held > 10 and said.unverified == 0
    assert "did not reach an ordinary maximum" in str(said)
    assert f"{said.held} at a maximum on the boundary of the model's" in str(
        said
    )

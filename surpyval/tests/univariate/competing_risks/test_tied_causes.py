"""
Competing-risks causes that fail at the same instant (#1781's leftover).

A cause's own fit counts a unit that another cause failed at an age as at
risk there and not failed, so at one instant the causes' discrete hazards
add: ``S(t) = S(t-) (1 - sum h_k)`` and cause k gets ``S(t-) h_k``. Where
they add to more than 1 all units left fail there, split in proportion to
``h_k``. The product of the causes' own survivals, used before, lost
``S(t-) h_a h_b`` at every shared instant: with ``f0`` of 0.2 and 0.3 the
incidences added to 0.38 where ``ff(0)`` was 0.44, for ever.

References are exact: fractions, and closed forms for counts beside a
continuous cause.
"""

import pickle
import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval import (
    ExactEventTime,
    Geometric,
    KaplanMeier,
    LogNormal,
    Poisson,
    Weibull,
)
from surpyval.univariate.competing_risks import ParametricCompetingRisks


def model_of(**causes):
    return ParametricCompetingRisks.from_fitted(causes)


def geometrics(*ps):
    return ParametricCompetingRisks.from_fitted(
        {k: Geometric.from_params([p]) for k, p in zip("abc", ps)}
    )


def shares_add_to_ff(model, t):
    total = sum(model.cif(t, k) for k in model.causes)
    np.testing.assert_allclose(total, model.ff(t), rtol=1e-11, atol=1e-15)


@pytest.mark.parametrize(
    "hazards",
    [
        (Fraction(3, 10), Fraction(1, 5)),
        (Fraction(3, 10), Fraction(1, 5), Fraction(1, 10)),
    ],
    ids=["two", "three"],
)
def test_hazards_on_counts_add_exactly(hazards):
    model = geometrics(*[float(h) for h in hazards])
    q = 1 - sum(hazards)
    counts = [1, 2, 3, 7, 20]
    t = np.array(counts, dtype=float)
    for k, h in zip(model.causes, hazards):
        exact = [float(h * (1 - q**n) / (1 - q)) for n in counts]
        np.testing.assert_allclose(model.cif(t, k), exact, rtol=1e-12)
        np.testing.assert_allclose(
            model.cif(np.inf, k), float(h / (1 - q)), rtol=1e-12
        )
    np.testing.assert_allclose(
        model.sf(t), [float(q**n) for n in counts], rtol=1e-12
    )
    np.testing.assert_allclose(model.Hf(t), -t * np.log(float(q)), rtol=1e-12)
    np.testing.assert_allclose(model.mean(), float(1 / (1 - q)), rtol=1e-11)
    np.testing.assert_allclose(model.hf(3.0), float(sum(hazards)), rtol=1e-12)
    np.testing.assert_allclose(
        model.iif(t, "a"),
        [float(hazards[0] * q ** (n - 1)) for n in counts],
        rtol=1e-12,
    )
    shares_add_to_ff(model, t)


def test_a_quantile_at_a_shared_count_is_the_count():
    # ff(1) = 0.5, ff(2) = 0.75, ff(3) = 0.875
    model = geometrics(0.3, 0.2)
    np.testing.assert_array_equal(
        model.qf([0.1, 0.45, 0.5, 0.6, 0.75, 0.8, 0.875, 1.0]),
        [1, 1, 1, 2, 2, 3, 3, np.inf],
    )


def test_masses_at_zero_add():
    model = model_of(
        a=Weibull.from_params([10, 2], f0=0.2),
        b=Weibull.from_params([5, 2], f0=0.3),
    )
    assert float(model.ff(0)) == pytest.approx(0.5, rel=1e-12)
    np.testing.assert_allclose(model.cif(0, "a"), 0.2, rtol=1e-12)
    np.testing.assert_allclose(model.cif(0, "b"), 0.3, rtol=1e-12)
    np.testing.assert_array_equal(model.qf([0.0, 0.45, 0.5]), [0, 0, 0])
    t = np.array([0.0, 1.0, 5.0, 20.0, np.inf])
    shares_add_to_ff(model, t)
    # Past 0 the survival is what is left times the causes' own.
    left = 0.5 * np.exp(-((t[1:-1] / 10) ** 2) - (t[1:-1] / 5) ** 2)
    np.testing.assert_allclose(model.sf(t[1:-1]), left, rtol=1e-12)
    # a unit running at age 2: its conditional survival is the continuous one
    np.testing.assert_allclose(
        model.sf(5.0) / model.sf(2.0),
        np.exp(-(25 - 4) / 100 - (25 - 4) / 25),
        rtol=1e-12,
    )


def test_dead_on_arrival_from_data():
    # 100 units: 15 failed of a and 25 of b at time 0, so 40% at 0.
    rng = np.random.default_rng(0)
    later = rng.weibull(2.0, 60) * 10
    x = np.concatenate([np.zeros(40), later])
    e = np.array(["a"] * 15 + ["b"] * 25 + ["a", "b"] * 30)
    models = {
        k: Weibull.fit(x, c=np.where(e == k, 0, 1), zi=True) for k in "ab"
    }
    np.testing.assert_allclose(models["a"].f0, 0.15, rtol=1e-6)
    np.testing.assert_allclose(models["b"].f0, 0.25, rtol=1e-6)
    model = ParametricCompetingRisks.from_fitted(models)
    np.testing.assert_allclose(model.ff(0), 0.40, rtol=1e-6)
    np.testing.assert_allclose(model.cif(0, "a"), 0.15, rtol=1e-6)
    np.testing.assert_allclose(model.cif(0, "b"), 0.25, rtol=1e-6)


def test_masses_at_zero_of_more_than_one_are_refused():
    with pytest.raises(ValueError, match="f0 add to 1.1 .*lower the f0"):
        model_of(
            a=Weibull.from_params([10, 2], f0=0.6),
            b=Weibull.from_params([5, 2], f0=0.5),
        )


def test_two_certain_failures_at_one_time_share_it():
    model = model_of(
        a=ExactEventTime.from_params([3]), b=ExactEventTime.from_params([3])
    )
    t = np.array([1.0, 3.0, 5.0])
    with pytest.warns(UserWarning, match="add to 2, .* 100% of units"):
        np.testing.assert_allclose(model.cif(t, "a"), [0, 0.5, 0.5])
    np.testing.assert_allclose(model.cif(t, "b"), [0, 0.5, 0.5])
    np.testing.assert_allclose(model.ff(t), [0, 1, 1])
    np.testing.assert_allclose(model.qf([0.1, 1.0]), [3, 3])


def test_hazards_over_one_are_split_in_proportion():
    model = geometrics(0.5, 0.4, 0.3)
    t = np.array([1.0, 2.0, np.inf])
    with pytest.warns(UserWarning, match="add to 1.2, more than 1, at 1"):
        for k, h in zip(model.causes, (5, 4, 3)):
            np.testing.assert_allclose(model.cif(t, k), h / 12, rtol=1e-12)
    np.testing.assert_allclose(model.sf(t), 0.0)
    np.testing.assert_allclose(model.hf(1.0), 1.0)


def test_hazards_over_one_that_few_units_reach_do_not_warn():
    # The Poisson's hazard passes 0.7 only far past its mean, where the
    # Geometric has left next to nothing.
    model = model_of(
        a=Geometric.from_params([0.3]), b=Poisson.from_params([30])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = np.array([5.0, 40.0, 60.0, np.inf])
        shares_add_to_ff(model, t)


@pytest.mark.parametrize("h", [(0.3, 0.2), (0.02, 0.01)])
def test_a_continuous_cause_beside_shared_counts(h):
    """Counts with hazards h1, h2 and a Weibull with f0: between the counts
    k and k + 1 the survival is q^k S_w, q = 1 - h1 - h2, so every
    incidence is a finite sum."""
    w = Weibull.from_params([5, 2], f0=0.1)
    model = model_of(
        a=Geometric.from_params([h[0]]),
        b=Geometric.from_params([h[1]]),
        w=w,
    )
    q = 1 - h[0] - h[1]
    t = np.array([0.0, 0.5, 1.0, 2.5, 7.0, 31.0])
    for i, at in enumerate(t):
        counts = np.arange(1, np.floor(at) + 1)
        for k, hk in zip("ab", h):
            exact = np.sum(q ** (counts - 1) * w.sf(counts)) * hk
            np.testing.assert_allclose(model.cif(at, k), exact, rtol=1e-10)
        lo = np.arange(0, np.floor(at) + 1)
        steps = w.ff(np.minimum(at, lo + 1)) - w.ff(lo)
        exact = 0.1 + np.sum(q**lo * steps)
        np.testing.assert_allclose(model.cif(at, "w"), exact, rtol=1e-10)
    shares_add_to_ff(model, np.append(t, np.inf))
    together = {k: model.cif(t, k) for k in model.causes}
    for k, values in together.items():
        assert np.all(np.diff(values) >= -1e-15)
        np.testing.assert_allclose(
            values, [model.cif(v, k) for v in t], rtol=1e-12
        )


@pytest.mark.parametrize(
    "causes",
    [
        {
            "a": Geometric.from_params([0.3]),
            "b": Poisson.from_params([2]),
            "c": Weibull.from_params([5, 2], f0=0.1),
            "d": LogNormal.from_params([1, 1], f0=0.2),
        },
        {
            "a": ExactEventTime.from_params([2]),
            "b": Geometric.from_params([0.25]),
            "c": Weibull.from_params([8, 1.5], f0=0.15, lfp_p=0.8),
        },
        {
            # counts half a count apart share nothing but the Weibulls' 0
            "a": Geometric.from_params([0.3], gamma=0.5),
            "b": Geometric.from_params([0.2]),
            "c": Weibull.from_params([5, 2], f0=0.1),
            "d": Weibull.from_params([9, 2], f0=0.3),
        },
    ],
    ids=["counts-and-f0", "an-exact-time", "offset-counts"],
)
def test_mixes_add_to_ff_and_match_draws(causes):
    model = ParametricCompetingRisks.from_fitted(causes)
    t = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 12.0, np.inf])
    with warnings.catch_warnings():
        # (the ExactEventTime takes every unit left at its time)
        warnings.filterwarnings("ignore", message=".*discrete hazards add")
        shares_add_to_ff(model, t)
        size = 200_000
        draws = model.random(size, random_state=1)
        for k in model.causes:
            cif = model.cif(t, k)
            drawn = [np.mean((draws["x"] <= v) & (draws["e"] == k)) for v in t]
            se = np.sqrt(cif * (1 - cif) / size)
            np.testing.assert_array_less(np.abs(drawn - cif), 5 * se + 1e-12)


def test_a_fit_to_draws_gives_the_hazards_back():
    truth = geometrics(0.2, 0.1)
    draws = truth.random(20_000, random_state=2)
    x, e = draws["x"], draws["e"]
    model = ParametricCompetingRisks.fit(x, e, dist=Geometric)
    for k in "ab":
        # the maximum likelihood estimate of a cause's hazard: its failures
        # over the counts its units were at risk at
        hazard = np.sum(e == k) / np.sum(x)
        np.testing.assert_allclose(model.models[k].params[0], hazard, 1e-6)
        t = np.array([1.0, 3.0, 8.0])
        drawn = np.array([np.mean((x <= v) & (e == k)) for v in t])
        # (about 5 binomial standard errors of 20,000 units)
        np.testing.assert_allclose(model.cif(t, k), drawn, atol=0.017)

    t = np.array([1.0, 3.0])
    for method in ("wald", "lr"):
        bounds = model.cb(t, on="ff", method=method)
        assert np.all(bounds[:, 0] < model.ff(t))
        assert np.all(bounds[:, 1] > model.ff(t))
        bounds = model.cb(t, event="a", method=method)
        assert np.all(bounds[:, 0] < model.cif(t, "a"))
        assert np.all(bounds[:, 1] > model.cif(t, "a"))

    for other in (
        pickle.loads(pickle.dumps(model)),
        ParametricCompetingRisks.from_dict(model.to_dict()),
    ):
        np.testing.assert_array_equal(other.cif(t, "a"), model.cif(t, "a"))
    # the time lost to a cause is the area under its incidence
    np.testing.assert_allclose(
        model.rmtl("a", 8.0)["rmtl"],
        np.sum(model.cif(np.arange(1.0, 8.0), "a")),
        rtol=1e-11,
    )


@pytest.mark.parametrize(
    "causes",
    [
        {
            "a": Weibull.from_params([10, 2], f0=0.2),
            "b": Weibull.from_params([5, 2]),
        },
        {
            "a": Geometric.from_params([0.3]),
            "b": Weibull.from_params([5, 2]),
        },
        {
            "a": ExactEventTime.from_params([2.5]),
            "b": Geometric.from_params([0.3]),
        },
        {
            "a": Geometric.from_params([0.3], gamma=0.5),
            "b": Geometric.from_params([0.2]),
        },
    ],
    ids=["one-f0", "one-on-counts", "apart", "offset-counts"],
)
def test_with_no_shared_instant_nothing_changes(causes):
    model = ParametricCompetingRisks.from_fitted(causes)
    assert model._ties() is None
    t = np.array([0.0, 1.0, 2.5, 7.0, np.inf])
    for k in model.causes:
        np.testing.assert_array_equal(
            model.cif(t, k), model._incidence_apart(t, k, ())
        )
    np.testing.assert_array_equal(
        model.Hf(t), sum(model.models[k].Hf(t) for k in model.causes)
    )


def test_past_the_most_counts_looked_at_it_warns(monkeypatch):
    from surpyval.univariate.competing_risks import _ties

    monkeypatch.setattr(_ties, "_MOST_COUNTS", 64)
    model = geometrics(0.002, 0.001)
    with pytest.warns(RuntimeWarning, match="share more than 64 counts"):
        survival = model.sf(np.array([10.0, 500.0]))
    # the hazards add up to the last count looked at, and not past it
    last = model._ties()[1].at[-1]
    assert 64 <= last < 500
    np.testing.assert_allclose(survival[0], 0.997**10, rtol=1e-12)
    np.testing.assert_allclose(
        survival[1],
        0.997**last * (0.998 * 0.999) ** (500 - last),
        rtol=1e-12,
    )


def test_non_parametric_causes_are_refused_with_what_to_use():
    km = KaplanMeier.fit([1, 2, 3, 5, 8])
    with pytest.raises(ValueError, match=r"CompetingRisks.fit\(x, e\)"):
        model_of(a=km, b=Weibull.from_params([5, 2]))

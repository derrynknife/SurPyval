"""A GeneralizedF with something held, at its generalised gamma edge (#2043).

As P falls to 0 the family tends to a generalised gamma that it never
reaches. A fit with nothing held is compared with that limit. One with a
parameter held was not: with Q held next to 0 it said "verified", in
silence, or "No finite maximum", by the rounding where its search stopped."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import PASSED_CHECKS

F, G = sp.GeneralizedF, sp.GeneralizedGamma


def _log_normal():
    # The lives that the fault was first seen on
    rng = np.random.default_rng([77, 104])
    return np.exp(rng.normal(1, 0.5, 400))


def _fitted(x, c=None, **fixed):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = F.fit(x, c=c, fixed=fixed)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("Q", [1e-5, -1e-5, 1e-4])
def test_q_held_next_to_0(Q):
    x = _log_normal()
    model, said = _fitted(x, Q=Q)
    assert model.maximum == "no finite maximum"
    (text,) = said
    assert "as P falls to 0" in text and "generalised gamma" in text
    assert f"fit surpyval.GeneralizedGamma with fixed={{'Q': {Q:g}}}" in text
    # the estimates are the limit's
    limit = G.fit(x, fixed={"Q": Q})
    np.testing.assert_allclose(model.params[:2], limit.params[:2], rtol=1e-4)
    # and the family is less likely, the further from it the more
    data = model.surv_data
    least = [
        F._neg_ll_func(data, *limit.params, P, 0.0, 0.0, 1.0)
        for P in (1e-4, 1e-3, 1e-2)
    ]
    assert limit.neg_ll() < least[0] < least[1] < least[2]


@pytest.mark.parametrize("held", [{"sigma": 0.5}, {"mu": 1.0}, {"Q": 0.5}])
def test_another_parameter_held(held):
    # Of the lives of a generalised gamma: "unverified", some of these
    x = G.qf((np.arange(1, 151) - 0.5) / 150, 1.0, 0.5, 0.5)
    model, said = _fitted(x, **held)
    assert model.maximum == "no finite maximum"
    ((name, value),) = held.items()
    assert f"with fixed={{'{name}': {value:g}}} instead" in said[-1]


def test_the_rounding_does_not_decide():
    # The rounding there moves the likelihood by up to 1e-5, either way:
    # above the limit's by as much, the fit is still at the edge
    x = _log_normal()
    data = sp.SurpyvalData(x=x)
    limit = G.fit(x, fixed={"Q": 1e-5})
    for gain in (-3e-6, 0.0, 3e-6):
        results = {
            "params": np.array([*limit.params, 3e-7]),
            "_neg_ll": limit.neg_ll() - gain,
            "gamma": 0.0,
            "fixed": {"Q": 1e-5},
        }
        with pytest.warns(UserWarning, match="as P falls to 0") as said:
            assert F._warn_if_at_limit(data, results, False, False)
        assert ("to rounding" in str(said[0].message)) == (gain > 0)


def test_a_maximum_off_the_edge_is_kept():
    # Tails heavier than any lognormal's: P is not next to 0
    p = (np.arange(1, 201) - 0.5) / 200
    x = F.qf(p, 1.0, 0.5, 0.0, 1.0)
    model, said = _fitted(x, Q=1e-5)
    assert model.maximum in PASSED_CHECKS and said == []
    assert model.params[3] > 0.5
    # A search that stopped by the edge has not shown there is none
    results = {
        "params": np.array([1.0, 0.7, 1e-5, 3e-7]),
        "_neg_ll": G.fit(x, fixed={"Q": 1e-5}).neg_ll() - 1e-6,
        "gamma": 0.0,
        "fixed": {"Q": 1e-5},
    }
    data = sp.SurpyvalData(x=x)
    assert not F._warn_if_at_limit(data, results, False, False)


def test_p_held_has_no_edge():
    model, said = _fitted(_log_normal(), P=1e-6)
    assert model.params[3] == pytest.approx(1e-6)
    assert not [text for text in said if "P falls to 0" in text]

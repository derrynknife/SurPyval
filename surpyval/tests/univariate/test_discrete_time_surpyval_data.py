"""``fit(data)`` of the discrete-time models, ``data`` a ``SurpyvalData``:
the fit of its arrays, or a refusal that says what to use instead."""

import numpy as np
import pandas as pd
import pytest

from surpyval import (
    DiscreteTimeCompetingRisks,
    DiscreteTimeRegression,
    ItemLifetime,
    StepSchedule,
    SurpyvalData,
)

RNG = np.random.default_rng(0)
N = 60
X = RNG.integers(1, 9, N)
C = RNG.integers(0, 2, N)
NOW = RNG.integers(1, 3, N)
TL = np.minimum(RNG.integers(0, 3, N), X - 1)
Z = pd.DataFrame({"a": RNG.normal(size=N), "b": RNG.normal(size=N)})
E = RNG.choice(["p", "q"], N).astype(object)
E[C != 0] = None


@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_a_life_is_read_as_its_arrays(baseline):
    fit = DiscreteTimeRegression.fit
    want = fit(X, Z, C, NOW, TL, baseline=baseline)
    found = fit(
        SurpyvalData(X, c=C, n=NOW, tl=TL, Z=Z),
        baseline=baseline,
    )
    np.testing.assert_allclose(found.params, want.params, rtol=1e-9)
    assert found.parameter_names == want.parameter_names
    assert found.feature_names == ["a", "b"]
    # (no entry given is an entry at 0)
    bare = fit(SurpyvalData(X, c=C), baseline=baseline)
    np.testing.assert_allclose(
        bare.params, fit(X, c=C, baseline=baseline).params, rtol=1e-9
    )


@pytest.mark.parametrize("Zs", [None, Z])
def test_causes_are_read_as_their_arrays(Zs):
    fit = DiscreteTimeCompetingRisks.fit
    want = fit(X, Zs, E, n=NOW, tl=TL, baseline="constant")
    data = SurpyvalData(X, c=C, n=NOW, tl=TL, e=E, Z=Zs)
    found = fit(data, baseline="constant")
    np.testing.assert_allclose(found.params, want.params, rtol=1e-9)
    assert found.parameter_names == want.parameter_names


def test_what_has_no_place_is_refused():
    fit = DiscreteTimeRegression.fit
    with pytest.raises(ValueError, match="IntervalCoxPH"):
        fit(SurpyvalData(np.c_[X, X + 1], c=np.full(N, 2)))
    with pytest.raises(ValueError, match="Right truncation"):
        fit(SurpyvalData(X, tr=X + 3.0))
    with pytest.raises(ValueError, match="does not take weights"):
        fit(SurpyvalData(X, c=C, w=np.full(N, 2.0)))
    with pytest.raises(ValueError, match="event types"):
        fit(SurpyvalData(X, c=C, e=E))
    with pytest.raises(TypeError, match="leave out 'c'"):
        fit(SurpyvalData(X, c=C), c=C)
    with pytest.raises(TypeError, match="needs event types"):
        DiscreteTimeCompetingRisks.fit(SurpyvalData(X, c=C))


def _items(causes):
    """Lives with one covariate, 0 to a count and 1 from it on."""
    rng = np.random.default_rng(6)
    items, rows = [], []
    for i in range(40):
        x, c, moves = int(rng.integers(3, 9)), int(rng.random() < 0.3), 2
        end = {"right_censored": x} if c else {"observed": x}
        if causes and not c:
            end["event_type"] = "pq"[int(rng.integers(2))]
        path = StepSchedule.from_changepoints([0, moves], [0.0, i % 2])
        items.append(ItemLifetime(i, time_varying_covariates=path, **end))
        rows += [(i, 0, moves, 1, 0.0), (i, moves, x, c, float(i % 2))]
    return SurpyvalData.from_items(items), np.array(rows).T


def test_covariates_that_change_are_fitted_by_fit_tvc():
    data, (i, xl, xr, c, z) = _items(False)
    found = DiscreteTimeRegression.fit(data, baseline="constant")
    want = DiscreteTimeRegression.fit_tvc(i, xl, xr, c, z, baseline="constant")
    assert found.is_tvc
    np.testing.assert_allclose(found.params, want.params, rtol=1e-9)


def test_covariates_that_change_with_causes_are_refused():
    """``fit_tvc`` of the causes has no place for them in a data set, and
    they were on the way to being read as one cause called 0."""
    data, _ = _items(True)
    with pytest.raises(ValueError, match="fit_tvc as start-stop rows"):
        DiscreteTimeCompetingRisks.fit(data)


def test_new_covariates_are_read_by_their_names():
    row = pd.DataFrame({"a": [1.0], "b": [-0.5]})
    for m in (
        DiscreteTimeRegression.fit(X, Z, C),
        DiscreteTimeCompetingRisks.fit(X, Z, E),
    ):
        want = m.sf(3, [[1.0, -0.5]])
        np.testing.assert_allclose(m.sf(3, row), want)
        np.testing.assert_allclose(m.sf(3, row[["b", "a"]]), want)

"""Fits by spacings and by least squares take the data that are proven to have
a best answer, and say so where they are proven to have none.

The count of distinct failures (``_check_identifiable``) refused some of the
first. Every sample of up to three units at the ages 1, 2 and 4 is looked at.
"""

import itertools
import warnings

import pytest

import surpyval as sp
from surpyval.univariate.parametric._fit_inputs import too_few_distinct
from surpyval.univariate.parametric.fitters import mse
from surpyval.univariate.parametric.fitters.spacings_proof import (
    best_exists,
    spacings_of,
)
from surpyval.univariate.parametric.fitters.squares_proof import (
    best_exists as least_exists,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

SAMPLES = [
    (list(x), list(c))
    for size in (1, 2, 3)
    for x in itertools.combinations_with_replacement([1.0, 2.0, 4.0], size)
    for c in itertools.product([0, 1, -1], repeat=size)
    if set(c) not in ({1}, {-1})
]


def _exists(dist, how, data):
    """Whether there is a best answer, and whether there are many."""
    if how == "MPS":
        exists, many = best_exists(dist, spacings_of(data.x, data.c, data.n))
        return exists, bool(exists and many)
    points = mse.plotted_points(data.x, data.c, data.n, data.t)
    return least_exists(dist, *points)[0], False


def _said(caught, how):
    begins = "No finite maximum" if how == "MPS" else "No best least-squares"
    return any(str(w.message).startswith(begins) for w in caught)


@pytest.mark.parametrize("how", ["MPS", "MSE"])
@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "GumbelLEV", "Gamma"]
)
def test_every_small_sample(name, how):
    dist = getattr(sp, name)
    overruled = 0
    every = 20 if name == "Gamma" else 5  # (its fits take longer)
    for k, (x, c) in enumerate(SAMPLES):
        data = sp.SurpyvalData(x, c)
        exists, many = _exists(dist, how, data)
        counted_out = too_few_distinct(data, 2) is not None
        # (all that the count gets wrong, and some of the others)
        if not (counted_out and exists) and k % every:
            continue
        # With no failure at a known age the product of spacings is the
        # likelihood, and what that refuses is refused, in its words
        same = how == "MPS" and 0 not in c
        if (counted_out or same) and (many or not exists):
            why = f"{name} likelihood has no|" * same + "too few to pin"
            with pytest.raises(NoFiniteMaximumError, match=why):
                dist.fit(x, c=c, how=how)
            continue
        overruled += counted_out
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = dist.fit(x, c=c, how=how)
        if exists is not None:
            assert model.maximum_exists is exists, (x, c)
            assert _said(caught, how) is not exists, (x, c)
    assert overruled >= 3


def test_none_is_said_from_the_proof_alone(monkeypatch):
    # Whatever the search reached: found failed by 4, still running at 5, so
    # that the plotted chance is the same at both
    monkeypatch.setattr(mse, "_lowest_limit", _below_all)
    with pytest.warns(UserWarning, match="No best least-squares"):
        model = sp.Weibull.fit([4, 5], c=[-1, 1], how="MSE")
    assert model.maximum_exists is False


def _below_all(*args):
    return 1e9, "it is a step", "fit something else"

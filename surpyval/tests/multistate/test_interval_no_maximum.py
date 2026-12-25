"""A joint fit to interval-censored moves on a likelihood with no finite
maximum: ``maximum`` and the warning agree, and are about that likelihood.

The transitions' own fits, to each interval's middle, start the search.
They warned "No finite maximum" of their data while the joint fit called
itself "verified", and said nothing where only the intervals lack a
maximum.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import (
    ParametricMultiState,
    ParametricMultiStateRegression,
)

#: Rows of one transition: seen to have made it in ``(l, r]``, at ``l`` where
#: the two are equal, or (``None``) not to have made it by ``l``.
_ROWS = [
    (0, 1),
    (0, 2),
    (1, 2),
    (1, 3),
    (2, 2),
    (3, 3),
    (1, None),
    (2, None),
    (3, None),
]


def _fit(rows, Z, model=sp.ExponentialPH, **options):
    """The regression of ``up -> down`` and its warnings of the maximum."""
    x = [[l_, l_ if r is None else r] for l_, r in rows]
    e = [None if r is None else "down" for _, r in rows]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = ParametricMultiStateRegression.fit(
            x, Z=Z, state=["up"] * len(x), e=e, model=model, **options
        )
    said = [str(w.message) for w in caught]
    return fit, [m for m in said if "aximum" in m]


def _group_has_maximum(rows):
    """Whether an exponential rate has a maximum above 0 and below
    infinity: some row has the move behind it, and some row starts after
    0. (The likelihood is concave in the log of the rate; it never falls as
    the rate falls to 0 when no row ends, nor as it grows when each says
    only that the move came after 0.)"""
    ends = any(r is not None for _, r in rows)
    return ends and any(l_ > 0 for l_, _ in rows)


def test_the_verdict_is_exact_on_small_samples():
    """Two groups, each with a rate of its own: there is a finite maximum
    exactly when each group has one."""
    rng = np.random.default_rng(20261225)
    count = {True: 0, False: 0}
    while min(count.values()) < 25:
        n = int(rng.integers(4, 7))
        rows = [_ROWS[k] for k in rng.integers(0, len(_ROWS), n)]
        z = rng.integers(0, 2, n)
        between = [r is not None and r > l_ for l_, r in rows]
        if len(set(z)) < 2 or not any(between):
            continue
        truth = all(
            _group_has_maximum([q for q, g in zip(rows, z) if g == group])
            for group in (0, 1)
        )
        model, said = _fit(rows, z[:, None].astype(float))
        if truth:
            assert model.maximum == "verified" and not said, (rows, z)
        else:
            assert model.maximum == "no finite maximum", (rows, z)
            assert len(said) == 1 and "z0" in said[0], (rows, z)
        count[truth] += 1


@pytest.mark.parametrize("model", ["ExponentialPH", "WeibullPH", "WeibullAFT"])
@pytest.mark.parametrize("unit", [1.0, 1000.0])
def test_a_group_that_never_moved(model, unit):
    rows = [(1, 2), (5, 5), (9, 9), (10, None), (10, None), (10, None)]
    Z = unit * np.array([[0.0], [0], [0], [1], [1], [1]])
    fit, said = _fit(rows, Z, getattr(sp, model))
    assert fit.maximum == "no finite maximum"
    assert len(said) == 1
    assert said[0].startswith("No finite maximum: ")
    assert "up -> down: z0 (" in said[0] and "one level with no" in said[0]
    restored = type(fit).from_dict(fit.to_dict())
    assert restored.maximum == "no finite maximum"
    # The rest of the fit is that of the group that moved
    alone = ParametricMultiState.fit(
        [[1, 2], [5, 5], [9, 9]],
        state=["up"] * 3,
        e=["down"] * 3,
        dist=sp.Weibull if "Weibull" in model else sp.Exponential,
    )
    np.testing.assert_allclose(fit.neg_ll(), alone.neg_ll(), atol=1e-4)


def test_only_the_transition_that_runs_off_is_named():
    """Two ways out of the first state, the second never taken where the
    covariate is 1."""
    x = [[1, 2], [3, 3], [4, 6], [5, 5], [2, 3], [4, 4], [7, 7], [8, 8]]
    e = ["ill", "dead", "ill", "dead", "ill", "ill", None, None]
    Z = np.array([[0.0], [0], [0], [0], [1], [1], [0], [1]])
    with pytest.warns(UserWarning, match="No finite maximum") as caught:
        fit = ParametricMultiStateRegression.fit(
            x, Z=Z, state=["well"] * 8, e=e, model=sp.ExponentialPH
        )
    text = str(caught[0].message)
    assert len(caught) == 1 and fit.maximum == "no finite maximum"
    assert "well -> dead: z0" in text and "well -> ill" not in text


def test_a_maximum_is_still_verified_in_silence():
    rows = [(1, 2), (5, 5), (9, 9), (3, 4), (10, None), (10, None)]
    fit, said = _fit(rows, np.array([[0.0], [0], [1], [1], [0], [1]]))
    assert fit.maximum == "verified" and not said
    # Each group's rate, with its own maximum
    rate = fit.params[0] * np.exp(fit.params[1] * np.array([0, 1]))
    for group, r in zip(([(1, 2), (5, 5)], [(9, 9), (3, 4)]), rate):

        def neg_ll(u, group=group):
            total = 10 * u
            for lo, hi in group:
                total -= (
                    np.log(u) - u * lo
                    if lo == hi
                    else np.log(np.exp(-u * lo) - np.exp(-u * hi))
                )
            return total

        assert neg_ll(r) < min(neg_ll(0.999 * r), neg_ll(1.001 * r))

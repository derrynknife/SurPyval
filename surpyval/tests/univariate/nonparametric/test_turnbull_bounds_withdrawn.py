"""The variance of a Turnbull estimate with inspection intervals or units
found failed, and units withdrawn (#2452): the counts observed, so a unit
withdrawn before the failures says nothing of the survival after it. The
study of the coverage is ``research/turnbull_bounds``."""

import numpy as np
import pytest

import surpyval as sp

ESTIMATORS = ["Fleming-Harrington", "Nelson-Aalen", "Kaplan-Meier"]

#: The issue's data, one failure between two inspections
X = [[3.0, 3], [5, 5], [8, 8], [9, 9], [4, 7]]
C = [0, 0, 0, 0, 2]


AT = [3.5, 5.5, 8.5]


@pytest.mark.parametrize(
    "estimator, algorithm",
    [*((e, "EMICM") for e in ESTIMATORS), ("Kaplan-Meier", "EM")],
)
def test_issue_2452_units_withdrawn_before_the_failures(estimator, algorithm):
    how = {"turnbull_estimator": estimator, "turnbull_algorithm": algorithm}
    alone = sp.Turnbull.fit(X, c=C, **how)
    more = sp.Turnbull.fit([*X, [1, 1]], c=[*C, 1], n=[1] * 5 + [300], **how)
    # (one time more, that of the withdrawals; the EM is not compared for the
    # hazards' estimators, whose own curve it iterates with, and which the
    # withdrawn units move)
    np.testing.assert_allclose(more.greenwood[1:], alone.greenwood, rtol=1e-6)
    if estimator == "Fleming-Harrington":
        # Its estimate moves: the withdrawn units, shared out over the later
        # ages, are ties there
        return
    for on in ("sf", "ff", "Hf"):
        for bound_type in ("log-log", "plain"):
            a, b = (
                m.cb(AT, on=on, bound_type=bound_type) for m in (alone, more)
            )
            np.testing.assert_allclose(b, a, rtol=1e-6)
    np.testing.assert_allclose(more.quantile_cb(0.4), alone.quantile_cb(0.4))


def _sample(seed, withdrawn, left):
    """40 units inspected at every whole age, some of them found failed at
    their first inspection, or withdrawn by age 4; with ties."""
    rng = np.random.default_rng([2452, seed])
    low = np.floor(10 * rng.weibull(2, 40))
    x, c = np.column_stack([low, low + 1]), np.full(40, 2)
    if left:
        c[:8] = -1
        x[:8, 0] = x[:8, 1]
    if withdrawn:
        gone = low[20:] >= 1
        ages = np.minimum(np.floor(rng.uniform(1, 4, 20)), low[20:])
        x[20:][gone] = ages[gone][:, None]
        c[20:][gone] = 1
    return x, c, rng.integers(1, 4, 40)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_with_nobody_withdrawn_the_counts_are_the_estimates(estimator, left):
    for seed in range(3):
        x, c, n = _sample(seed, False, left)
        model = sp.Turnbull.fit(x, c=c, n=n, turnbull_estimator=estimator)
        expected = sp.Turnbull._compute_var(estimator, model.r, model.d)
        np.testing.assert_allclose(
            model.greenwood, expected, rtol=1e-6, atol=1e-9
        )


@pytest.mark.parametrize("left", [False, True])
def test_a_window_that_says_nothing_changes_nothing(left):
    for seed in range(3):
        x, c, n = _sample(seed, True, left)
        how = {"n": n, "turnbull_estimator": "Kaplan-Meier"}
        model = sp.Turnbull.fit(x, c=c, tol=1e-13, max_iter=20_000, **how)
        seen = sp.Turnbull.fit(
            x, c=c, tl=-1e6, tol=1e-13, max_iter=20_000, **how
        )
        at = [2.0, 5.0, 8.0, 11.0]
        np.testing.assert_allclose(model.sf(at), seen.sf(at), rtol=1e-5)
        np.testing.assert_allclose(model.cb(at), seen.cb(at), rtol=1e-4)
        # Wider than the expected counts had them
        was = sp.Turnbull._compute_var("Kaplan-Meier", model.r, model.d)
        k = np.searchsorted(model.x, 8.0)
        assert model.greenwood[k] > 1.05 * was[k]


def test_the_standard_error_of_the_mean_goes_with_it():
    how = {"turnbull_estimator": "Nelson-Aalen"}
    alone = sp.Turnbull.fit(X, c=C, **how)
    more = sp.Turnbull.fit([*X, [1, 1]], c=[*C, 1], n=[1] * 5 + [300], **how)
    np.testing.assert_allclose(more.mean_cb(8), alone.mean_cb(8), rtol=1e-6)


def test_weights_still_have_no_formula():
    model = sp.Turnbull.fit(X, c=C, w=[1, 2, 1, 1, 1])
    assert model.greenwood is None

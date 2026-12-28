"""A likelihood that levels off as coefficients run away has no peak there,
whatever sign the rounding gives its curvature.

A fit with ``penalizer=0`` (or one that leaves the coefficients that run away
all but unpenalised), and a plain ``ProportionalOdds`` fit, ended where the
gradient was 0 and the curvature 1e-15 and not -1e-15, and said that they had
passed the checks of a maximum: on one kind of processor and not on
another."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression._penalised import curves_at_a_peak
from surpyval.univariate.regression.proportional_odds import (
    proportional_odds as po,
)

# Five failures, three of them entered late: the likelihood rises along both
# coefficients together, to -8.910236
X, TL = np.array([3.0, 6.0, 2.0, 4.0, 6.0]), np.array([0.0, 0, 1, 0, 2])
Z = np.array([[0, 0], [1, -1], [1, 1], [0, 0], [-1, 1]], dtype=float)
BOTH = np.array([True, True])


def _at(beta):
    """The Hessian and the gradient, per row, of the profile likelihood of
    these data at the coefficients ``beta`` of the centred covariates."""
    n, c = np.ones(5), np.zeros(5)
    lik = po._POLikelihood(X, c, n, TL, Z - Z.mean(axis=0))
    with np.errstate(all="ignore"):
        _, der = po._inner(lik, -beta, lik.start(X, n, TL), 1e-12)
        return po._safe_schur(lik, der) / 5, der["grad_gamma"] / 5


@pytest.mark.parametrize("far", [6, 10, 14, 18, 21.95562262, 25, 30, 33.5, 40])
def test_the_stretch_that_a_likelihood_levels_off_on_is_no_peak(far):
    H, g = _at(np.array([-far, -far]))
    assert not curves_at_a_peak(H, g, BOTH)


@pytest.mark.parametrize("far", [21.95562262, 25.0, 30.0, 40.0])
@pytest.mark.parametrize("noise", [1e-16, 1e-15, 1e-14, 1e-13])
def test_nor_is_it_with_a_curvature_above_0_by_rounding(far, noise):
    # The matrix that decided it on one processor: 0.6 across the run, and
    # along it exp(-far), of which the slope is as much, or what rounding
    # leaves
    along = np.array([1.0, 1.0]) / np.sqrt(2)
    across = np.array([1.0, -1.0]) / np.sqrt(2)
    left = max(noise, float(np.exp(-far)))
    H = 0.6 * np.outer(across, across) + left * np.outer(along, along)
    g = np.exp(-far) * along + noise * across
    assert not curves_at_a_peak(H, g, BOTH)


def test_peaks_are_still_peaks():
    # A rare event, one in a million rows, and a gradient at the tolerance
    assert curves_at_a_peak(
        np.array([[1e-6]]), np.array([1e-9]), np.array([True])
    )
    # A baseline's parameter in units of its own (a scale of 1e8 hours) is
    # not held to the coefficients' curvature
    H = np.array([[1e-16, 1e-9], [1e-9, 0.2]])
    assert curves_at_a_peak(H, np.zeros(2), np.array([False, True]))
    # nor where the ridge with it leaves the coefficient nothing
    H = np.array([[1e-16, 1e-9], [1e-9, 1e-2 + 1e-13]])
    assert not curves_at_a_peak(H, np.zeros(2), np.array([False, True]))
    assert not curves_at_a_peak(np.diag([np.nan, 1.0]), np.zeros(2), BOTH)


@pytest.mark.parametrize("penalizer", [0.0, 1e-14])
def test_the_fit_says_so(penalizer):
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = sp.ProportionalOdds.fit(X, Z, tl=TL, penalizer=penalizer)
    assert model.maximum == "unverified"
    held = sp.ProportionalOdds.fit(X, Z, tl=TL, penalizer=0.1)
    assert held.maximum == "not proven"


# Late entries on which the likelihood levels off, or is level along a line:
# where the search stops is up to the rounding, and on some processor it was
# said to have passed far out, at coefficients of 16 to 52
RUN_OFFS = [
    (
        "ProportionalOdds",
        [1, 1, 1, 6, 3],
        [0, 0, 0, 5, 0],
        [[0, 0], [-1, 1], [1, -1], [-1, -1], [1, -1]],
    ),
    (
        "ProportionalOdds",
        [5, 1, 7, 4],
        [0, 0, 5, 0],
        [[0, 1], [-1, -1], [1, -1], [1, -1]],
    ),
    (
        "ProportionalOdds",
        [2, 1, 3, 5, 4],
        [1, 0, 0, 4, 0],
        [[-1, 1], [1, 0], [-1, 1], [1, 1], [-1, 0]],
    ),
    (
        "ProportionalOdds",
        [3, 3, 1, 4, 4],
        [0, 0, 0, 3, 0],
        [[0, 0], [0, 0], [-1, -1], [-1, 1], [-1, 1]],
    ),
    ("CoxPH", [2, 2, 6, 1], [1, 0, 3, 0], [[0, 1], [-1, 1], [1, -1], [0, 1]]),
]


@pytest.mark.parametrize("name, x, tl, Z", RUN_OFFS)
def test_other_level_stretches(name, x, tl, Z):
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = getattr(sp, name).fit(x, Z, tl=tl, penalizer=0.0)
    assert model.maximum == "unverified"


PLAIN = [
    (
        [3, 6, 4, 4, 2],
        [2, 1, 0, 2, 1],
        [[1, -1], [0, 1], [0, 1], [1, -1], [-1, -1]],
    ),
    ([3, 6, 2, 4, 6], [0, 0, 1, 0, 2], Z.tolist()),
]


@pytest.mark.parametrize("x, tl, Z", PLAIN)
def test_a_plain_fit_asks_the_same(x, tl, Z):
    # Each coefficient alone keeps its information: together they have none
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = sp.ProportionalOdds.fit(x, Z, tl=tl)
    assert model.maximum == "unverified"


def test_a_plain_fit_that_converged_on_a_level_stretch():
    # The step to where it stopped was short enough on some processor: the
    # check is called with what it was given
    S = np.array([[1.0, -1.0], [-1.0, 1.0]]) + 1e-15
    scale, kept = np.ones(2), np.arange(2)
    with pytest.warns(
        UserWarning, match="or two covariates are nearly the same"
    ):
        assert po._check_maximum(S, scale, kept, True, 9, False) == (
            "unverified"
        )
    assert po._check_maximum(S, scale, kept, True, 9, True) == "not proven"


def test_covariates_that_are_nearly_the_same_have_a_peak():
    rng = np.random.default_rng(11)
    z = rng.normal(size=200)
    Z = np.column_stack([z, z + 1e-4 * rng.normal(size=200)])
    x = np.ceil(np.exp(rng.logistic(size=200) + 0.5 * z) * 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = sp.ProportionalOdds.fit(x, Z)
        free = sp.ProportionalOdds.fit(x, Z, penalizer=0.0)
    assert plain.maximum == "verified" and free.maximum == "not proven"


def test_a_peak_far_out_is_kept():
    # Coefficients of 9 and 19, which the plain fit proves to be the best
    x, tl = [7.0, 3.0, 3.0, 1.0], [6.0, 0.0, 0.0, 0.0]
    Z = [[-1, -1], [1, -1], [-1, 0], [-1, 1]]
    plain = sp.WeibullPH.fit(x, Z, tl=tl)
    model = sp.WeibullPH.fit(x, Z, tl=tl, penalizer=0.0)
    assert plain.maximum == "verified" and model.maximum == "not proven"
    np.testing.assert_allclose(model.params, plain.params, rtol=1e-5)


def test_grouped_penalties_ask_the_same():
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = sp.CoxPH.fit(
            [2, 2, 6, 1],
            [[0, 1], [-1, 1], [1, -1], [0, 1]],
            tl=[1, 0, 3, 0],
            penalizer=1e-14,
            penalty_groups=[0, 0],
        )
    assert model.maximum == "unverified"


@pytest.mark.parametrize("apart", [1e-5, 1.5e-6])
def test_two_covariates_that_differ_by_almost_nothing(apart):
    # z and z + apart * d are the same model as z and d. The peak is real and
    # its curvature apart ** 2 / 2, below what is asked elsewhere: a step to
    # either side says that it is a peak
    rng = np.random.default_rng([99, 0])
    z, d = rng.normal(size=60), rng.normal(size=60)
    t = np.exp(0.6 * rng.logistic(size=60) - 0.5 * z + 0.3 * d + 1)
    for fitter in (sp.CoxPH, sp.WeibullPH, sp.WeibullAFT, sp.ProportionalOdds):
        same = fitter.fit(t, np.column_stack([z, d]), penalizer=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = fitter.fit(
                t, np.column_stack([z, z + apart * d]), penalizer=0.0
            )
        assert model.maximum == "not proven"
        coefficient = np.ravel(model.params)[-1] * apart
        assert coefficient == pytest.approx(
            np.ravel(same.params)[-1], rel=1e-3
        )


def test_a_step_to_either_side_tells_a_peak_from_a_level_stretch():
    one, small = np.array([True]), 1e-13

    def bowl(step):
        return 0.5 * small * float(step[0]) ** 2

    def levels_off(step):
        # exp(-b) from where it is 1e-13
        return small * float(np.expm1(-step[0]))

    H, g = np.array([[small]]), np.zeros(1)
    assert not curves_at_a_peak(H, g, one)
    assert curves_at_a_peak(H, g, one, rise=bowl)
    with np.errstate(over="ignore"):
        assert not curves_at_a_peak(H, g, one, rise=levels_off)
        # and with a curvature that is large enough, and a step of 1
        f = np.array([[np.exp(-10.0)]])
        assert not curves_at_a_peak(
            f, -f[0], one, rise=lambda s: f[0, 0] * float(np.expm1(-s[0]))
        )


LEVELS = [
    ([7, 6, 4, 6], [0, 0, 0, 5], [[-1, -1], [0, -1], [0, 1], [0, 1]]),
    (
        [1, 5, 7, 1, 3],
        [0, 0, 2, 0, 0],
        [[1, 0], [-1, -1], [-1, -1], [1, -1], [1, -1]],
    ),
    (
        [7, 3, 7, 2, 1],
        [0, 0, 0, 1, 0],
        [[1, 1], [-1, -1], [1, 1], [1, 0], [0, -1]],
    ),
    ([6, 6, 7, 1], [1, 0, 3, 0], [[-1, 1], [-1, 1], [0, 1], [-1, -1]]),
]


@pytest.mark.parametrize("x, tl, Z", LEVELS)
def test_a_look_far_away_does_not_lose_the_baseline(x, tl, Z):
    # The baseline of each point is solved from another's. From one far away
    # it ended where the likelihood is lower by 100 and more
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ProportionalOdds.fit(x, Z, tl=tl, penalizer=0.0)
        plain = sp.ProportionalOdds.fit(x, Z, tl=tl)
    assert model.maximum == "unverified"
    # (both level off at the same height)
    assert model.log_likelihood == pytest.approx(
        plain.log_likelihood, abs=1e-6
    )


def _late_entries(seed):
    rng = np.random.default_rng([88, seed])
    n, p = int(rng.integers(5, 16)), int(rng.integers(1, 4))
    Z = rng.normal(size=(n, p)).round(3)
    x = rng.exponential(size=n) * np.exp(-Z[:, 0] * rng.normal() * 2)
    x = (x * 5 + 0.1).round(2)
    tl = np.where(rng.random(n) < 0.5, x * rng.random(n), 0.0).round(3)
    c = (rng.random(n) < 0.3).astype(int)
    c[0] = 0
    return x, Z, c, tl, n


@pytest.mark.parametrize("penalizer", [0.0, 1e-8])
def test_the_baseline_far_out_is_the_best_one(penalizer):
    # Late entry, and coefficients of 20 and more: from the usual start the
    # baseline's search ends 90 lower. How far the coefficients run before
    # the search stops is a matter of rounding, so the baseline is checked
    # where they are, against searches from 60 random starts
    x, Z, c, tl, n = _late_entries(94)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ProportionalOdds.fit(x, Z, c=c, tl=tl, penalizer=penalizer)
    assert model.maximum == "unverified"
    ones = np.ones(n)
    lik = po._POLikelihood(x, c, ones, tl, Z - Z.mean(axis=0))
    usual = lik.start(x, ones, tl)
    rng, best = np.random.default_rng([88, 94, 1]), -np.inf
    with np.errstate(all="ignore"):
        for spread in np.repeat([1.0, 3.0, 10.0, 30.0], 15):
            start = usual + spread * rng.normal(size=usual.size)
            _, found = po._inner(lik, -model.beta, start, 1e-12)
            best = max(best, float(np.nan_to_num(found["value"], nan=-1e9)))
    assert model.log_likelihood >= best - 1e-6


def test_a_peak_on_a_low_baseline_is_no_peak():
    # The search came to rest at a baseline that is lower by 55 than the best
    # one at the same coefficients, and its verdict was taken for that one.
    # The likelihood rises for ever, to -16.29573
    x, Z, c, tl, _ = _late_entries(98)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ProportionalOdds.fit(
            x, Z, c=c, tl=tl, penalizer=0.0, center=True
        )
        plain = sp.ProportionalOdds.fit(x, Z, c=c, tl=tl)
    assert plain.maximum == "no finite maximum"
    assert model.maximum == "unverified"

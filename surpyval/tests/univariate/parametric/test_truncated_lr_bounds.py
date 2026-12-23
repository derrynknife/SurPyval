"""Likelihood-ratio bounds on truncated data: the region can go on past the
first extreme that a search from the estimate finds, or have a second piece
towards a simpler model the family tends to (``univariate/_lr_outline.py``,
#2100). The regressions' are in ``univariate/regression/test_truncation.py``.
"""

import warnings

import numpy as np
import pytest
from scipy.special import log_ndtr
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate import _lr_one_half
from surpyval.univariate._lr_outline import RegionOutline, RegionValleys
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

LIVES = [1.74615, 1.10631, 0.62432, 3.1228, 2.94021, 4.06795, 1.29778, 3.94442]
STARTS = [0.08479, 0.30546, 0.55904, 0.35951, 1.94731, 0.12529, 0.28622]
STARTS += [0.63189]
SIXTY = [8.59226, 1.231274, 5.118191, 2.71903, 4.308221, 0.163799, 3.073126]
SIXTY += [2.047097, 1.926311, 0.2851424, 6.868993, 1.861697, 0.2515802]
SIXTY += [2.646238, 0.2602409, 1.141987, 1.477389, 0.6554371, 9.558841]
SIXTY += [1.76094, 0.4960857, 1.354516, 1.178648, 0.2437767, 2.211463]
SIXTY += [4.008842, 3.057515, 0.08778637, 5.477979, 0.6662831, 0.7332562]
SIXTY += [0.6188068, 4.184594, 0.672278, 8.891645, 10.13401, 1.177778]
SIXTY += [1.501465, 1.768182, 4.867485, 0.2973951, 0.2317096, 0.09661213]
SIXTY += [1.048728, 0.2236949, 0.5418456, 1.193529, 1.42225, 2.256873]
SIXTY += [0.9459686, 3.982508, 0.4282804, 0.2103, 4.362039, 1.172566]
SIXTY += [0.9947401, 0.2975231, 1.542595, 11.54217, 6.848583]


def silent(ask):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return np.ravel(ask())


def test_issue_2100_a_weibull_quantile_past_the_nearer_extreme():
    x = [14.35938, 5.29379, 11.15654, 14.90296, 9.88154, 21.47183]
    model = sp.Weibull.fit(x, tr=28.95773)
    bound = silent(lambda: model.quantile_cb(0.1, method="lr"))
    # (the upper end was 10.50778; from a likelihood written separately)
    assert np.allclose(bound, [2.009751, 10.945355], rtol=1e-6)
    assert model.bound_check(0.1, on="quantile", method="lr").agrees


def test_issue_2100_a_gamma_mean_past_the_nearer_extreme():
    x = [348.6012, 367.2607, 359.5858, 375.8476, 380.4056, 388.5498]
    x += [380.9094, 335.4387, 388.2826, 381.593, 381.9278, 336.4212]
    x += [381.3141] + [388.7726] * 33
    model = sp.Gamma.fit(x, c=[0] * 13 + [1] * 33, tl=330.224)
    # (396.0146)
    lower = silent(
        lambda: model.mean_cb(bound="lower", alpha_ci=0.025, method="lr")
    )
    assert np.allclose(lower, 393.427190, rtol=1e-6)


def birnbaum_saunders_deviance(alpha, beta, at=None):
    """The deviance of ``LIVES``, each seen because it is past its own
    ``STARTS``, less its least, by the density written out."""
    x, tl = np.array(LIVES), np.array(STARTS)

    def nll(a, b):
        def xi(t):
            return (np.sqrt(t / b) - np.sqrt(b / t)) / a

        density = (
            -0.5 * xi(x) ** 2
            - 0.5 * np.log(2 * np.pi)
            + np.log((np.sqrt(x / b) + np.sqrt(b / x)) / (2 * a * x))
        )
        return -np.sum(density - log_ndtr(-xi(tl)))

    return 2 * (nll(alpha, beta) - nll(*at))


def test_issue_2100_a_second_piece_of_a_birnbaum_saunders_region():
    # It is at alpha of 1e8 and beta of 2e-16, where the family tends to a
    # simpler one, and ``bound_check`` agreed with the 0.126 given before.
    model = sp.BirnbaumSaunders.fit(LIVES, tl=STARTS)
    time = 2.343177
    bound = silent(lambda: model.cb(time, on="sf", method="lr"))
    assert np.allclose(bound, [0.0502671, 0.6152532], rtol=1e-5)
    # A member of the family with that survival is inside the region: along
    # the path sqrt(beta) = r / alpha, xi(t) tends to sqrt(t) / r.
    crit = chi2.isf(0.05, 1)
    inside = [
        float(np.exp(log_ndtr(-np.sqrt(time) / r)))
        for r in np.linspace(0.5, 3.0, 2001)
        if birnbaum_saunders_deviance(1e7, (r / 1e7) ** 2, at=model.params)
        <= crit
    ]
    assert np.isclose(min(inside), bound[0], rtol=5e-3)


def test_a_piece_with_a_rejected_value_before_it_does_not_count():
    # The same second piece, at alpha of about 6 and more: the values of
    # alpha between it and the estimate's piece are rejected, so the
    # interval on alpha ends at the first crossing.
    model = sp.BirnbaumSaunders.fit(LIVES, tl=STARTS)
    bound = silent(lambda: model.param_cb("alpha", method="lr"))
    # (infinity, with a warning)
    assert np.allclose(bound, [0.433235, 1.582241], rtol=1e-6)
    crit = chi2.isf(0.05, 1)
    betas = np.exp(np.linspace(-12.0, 4.0, 4001))

    def least(alpha):
        return min(
            birnbaum_saunders_deviance(alpha, b, at=model.params)
            for b in betas
        )

    assert least(1.75) > crit
    assert least(20.0) < crit


def test_issue_2100_a_second_piece_on_sixty_lives():
    model = sp.BirnbaumSaunders.fit(SIXTY, tr=12.52171)
    bound = silent(lambda: model.quantile_cb(0.1, alpha_ci=0.2, method="lr"))
    assert np.allclose(bound, [0.1880950, 0.4758933], rtol=1e-6)
    # Its values of beta start past others that are rejected (73.29)
    bound = silent(lambda: model.param_cb("beta", alpha_ci=0.2, method="lr"))
    assert np.allclose(bound, [1.130551, 2.787356], rtol=1e-6)


def test_issue_2100_a_shape_with_no_lower_end():
    # (0.00665, where alpha ran out of doubles: the profile is level at
    # 2.69 from there down)
    x = [67.2741, 67.2741, 67.2741, 66.71703, 62.71986, 67.2741, 59.69459]
    x += [67.2741, 67.2741]
    model = sp.Weibull.fit(x, c=[1, 1, 1, 0, 0, 1, 0, 1, 1], tl=52.60166)
    bound = silent(lambda: model.param_cb("beta", method="lr"))
    assert bound[0] == 0.0
    assert np.isclose(bound[1], 40.686736, rtol=1e-6)


def test_a_bound_does_not_depend_on_what_was_asked_before():
    x = [14.35938, 5.29379, 11.15654, 14.90296, 9.88154, 21.47183]
    one = sp.Weibull.fit(x, tr=28.95773)
    two = sp.Weibull.fit(x, tr=28.95773)
    for name in ("alpha", "beta"):
        two.param_cb(name, method="lr")
    two.cb(8.0, method="lr", alpha_ci=0.2)
    assert np.array_equal(
        one.quantile_cb(0.1, method="lr"), two.quantile_cb(0.1, method="lr")
    )
    upper = two.quantile_cb(0.1, method="lr", bound="upper", alpha_ci=0.025)
    assert np.isclose(upper, one.quantile_cb(0.1, method="lr").ravel()[1])


def asked(model):
    first = model.dist.parameter_names[0]
    return np.concatenate(
        [
            np.ravel(model.param_cb(first, method="lr")),
            np.ravel(model.cb([20.0, 60.0], method="lr")),
            np.ravel(model.quantile_cb(0.1, method="lr", alpha_ci=0.01)),
            np.ravel(model.mean_cb(method="lr", alpha_ci=0.2)),
        ]
    )


ORDINARY = sp.Weibull.random(40, 50.0, 2.0, random_state=1)


@pytest.mark.parametrize("dist", ["Weibull", "LogNormal", "Gumbel"])
def test_a_right_bound_on_truncated_data_keeps_every_bit(dist, monkeypatch):
    x = ORDINARY[ORDINARY > 15.0]
    look = asked(getattr(sp, dist).fit(x, tl=15.0))
    monkeypatch.setattr(
        _lr_one_half.EstimateAtOneHalf, "_lr_outline", lambda self, crit: None
    )
    assert np.array_equal(look, asked(getattr(sp, dist).fit(x, tl=15.0)))


@pytest.mark.parametrize("dist", ["Weibull", "LogNormal", "Gumbel"])
def test_data_without_truncation_are_not_looked_at_twice(dist, monkeypatch):
    def refuse(*args):
        raise AssertionError("looked at a second time")

    monkeypatch.setattr(_lr_one_half, "RegionOutline", refuse)
    c = (ORDINARY > 60.0).astype(int)
    x = np.minimum(ORDINARY, 60.0)
    assert np.all(np.isfinite(asked(getattr(sp, dist).fit(x, c=c))))


class TwoPieces(LikelihoodRegion):
    """The deviance is the lesser of ``a^2 + b^2`` and, about ``(6, 1)``,
    ``(a - 6)^2 + (b - 1)^2 + 1/2`` (each and the squares of any further
    parameters): the region is two discs."""

    def __init__(self, further=0):
        def neg_ll(theta):
            a, b, *rest = theta
            near, far = a**2 + b**2, (a - 6) ** 2 + (b - 1) ** 2 + 0.5
            return 0.5 * (min(near, far) + sum(v**2 for v in rest))

        p = 2 + further
        names = ["a", "b", "c"][:p]
        super().__init__(
            neg_ll, np.zeros(p), names, [(None, None)] * p, set(), np.eye(p)
        )


@pytest.mark.parametrize(
    "outline, further", [(RegionOutline, 0), (RegionValleys, 1)]
)
def test_a_second_piece_counts_where_its_values_join(outline, further):
    region = TwoPieces(further)
    look = outline(region, list(range(2 + further)))
    crit = 3.841458820694124
    root, other = np.sqrt(crit), np.sqrt(crit - 0.5)
    bounds = (-root, root)
    # b: the discs' values overlap, and the far one's go further up
    lower, upper = look.beyond(lambda theta: theta[1], crit, bounds)
    assert lower is None
    assert np.isclose(upper[0], 1 + other, rtol=1e-6) and upper[1]
    # a: they do not, and the interval is the piece about the estimate
    assert look.beyond(lambda theta: theta[0], crit, bounds) == (None, None)
    # a bound short in the near disc itself
    lower, _ = look.beyond(lambda theta: theta[0], crit, (-1.5, root))
    assert np.isclose(lower[0], -root, rtol=1e-6)


def test_a_walk_that_stepped_over_a_gap_ends_before_it():
    look = RegionOutline(TwoPieces(), [0, 1])
    crit = 3.841458820694124
    root, other = np.sqrt(crit), np.sqrt(crit - 0.5)
    # a at the far end of the far disc: the values from 1.96 to 4.17 are
    # rejected
    end = look.before_a_gap(0, 1, 6 + other, crit)
    assert np.isclose(end, root, rtol=1e-6)
    # b at the far end of the far disc: none are
    assert look.before_a_gap(1, 1, 1 + other, crit) is None
    # and a bound that is where the near disc ends is let be
    assert look.before_a_gap(0, 1, root, crit) is None

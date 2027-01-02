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
from surpyval._likelihood_ratio import precision
from surpyval.univariate import _lr_one_half
from surpyval.univariate._lr_outline import (
    RegionOutline,
    RegionValleys,
    subtraction_lost,
)
from surpyval.univariate.parametric.fitters import _truncated_bounds
from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
    RegressionLikelihoodRatio,
    lr_search,
)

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


LR = {"method": "lr"}


def without_its_own_look(monkeypatch):
    """A regression's quantiles from here on as for a model whose region is
    not looked at in coordinates of its own (``_linear_region.py``: a Gamma
    baseline's)."""
    monkeypatch.setattr(
        RegressionLikelihoodRatio, "_straight_region", lambda self, crit: None
    )


@pytest.fixture
def no_direct(monkeypatch):
    """A Weibull's bounds are searched for, as another family's are
    (``test_truncated_bounds.py`` has those that are worked out)."""
    monkeypatch.setattr(
        _truncated_bounds, "truncated_bounds", lambda *args: None
    )


def silent(ask):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return np.ravel(ask())


def past_a_gap(ask):
    """The bounds, and that one warning says that there is a second range."""
    with pytest.warns(RuntimeWarning) as caught:
        found = np.ravel(ask())
    (said,) = (str(w.message) for w in caught)
    assert "also allows a separate range further out" in said
    return found


def test_issue_2100_a_weibull_quantile_past_the_nearer_extreme(no_direct):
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
    bound = past_a_gap(lambda: model.param_cb("alpha", method="lr"))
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
    bound = past_a_gap(
        lambda: model.param_cb("beta", alpha_ci=0.2, method="lr")
    )
    assert np.allclose(bound, [1.130551, 2.787356], rtol=1e-6)


def test_issue_2100_a_shape_with_no_lower_end(monkeypatch, no_direct):
    # (0.00665, where alpha ran out of doubles: the profile is level at
    # 2.69 from there down)
    x = [67.2741, 67.2741, 67.2741, 66.71703, 62.71986, 67.2741, 59.69459]
    x += [67.2741, 67.2741]
    model = sp.Weibull.fit(x, c=[1, 1, 1, 0, 0, 1, 0, 1, 1], tl=52.60166)
    bound = silent(lambda: model.param_cb("beta", method="lr"))
    assert bound[0] == 0.0
    assert np.isclose(bound[1], 40.686736, rtol=1e-6)

    # One whose profile still climbs at 50 digits is not known to be open:
    # 2.69 where the doubles read a crossing, and 0.05 more for each unit of
    # the log of beta from there
    def climbs(neg_ll, theta, *args):
        return 2.69 + 0.05 * (np.log(0.00637) - np.log(theta[1]))

    monkeypatch.setattr(precision, "deviance_at", climbs)
    model = sp.Weibull.fit(x, c=[1, 1, 1, 0, 0, 1, 0, 1, 1], tl=52.60166)
    with pytest.warns(RuntimeWarning, match="'beta' has no lower end that"):
        model.param_cb("beta", method="lr")


def test_a_bound_does_not_depend_on_what_was_asked_before(no_direct):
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
def test_a_right_bound_on_truncated_data_keeps_every_bit(
    dist, monkeypatch, no_direct
):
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


# One of 24 lives, each with its own right truncation: `alpha`'s profile
# rises to 6.668 between two points of the outline at 6.622 and 6.444
RIDGE = {
    "x": [8.1012, 3.821, 8.0039, 7.4759, 10.0015, 16.4679, 9.084, 9.0767]
    + [7.5872, 10.5351, 10.873, 6.5317, 5.1975, 6.1229, 6.119, 2.7061]
    + [5.8342, 22.2923, 2.1076, 9.6627, 18.2703, 6.095, 11.6256, 6.275],
    "tr": [23.0549, 21.9525, 22.9697, 21.7188, 25.2913, 27.9981, 19.866]
    + [22.7444, 30.8583, 33.6141, 22.1846, 20.3925, 25.1251, 22.7196]
    + [22.1686, 20.2304, 23.5346, 28.945, 31.8056, 30.2037, 29.1061]
    + [28.2641, 21.1058, 28.8058],
}


def test_a_gap_between_two_points_of_a_profile_is_a_gap():
    model = sp.BirnbaumSaunders.fit(**RIDGE)
    level = {"alpha_ci": 0.01, "method": "lr"}
    # (6.635 is allowed; the searches had these right, and the outline
    # took them over the gap: 0.915, 3e124 and 3e247)
    sf = silent(lambda: model.cb(9.0837, on="sf", **level))
    assert np.isclose(np.ravel(sf)[1], 0.76076, rtol=1e-4)
    beta = silent(lambda: model.param_cb("beta", **level))
    assert np.isclose(beta[1], 23.8203, rtol=1e-4)
    mean = silent(lambda: model.mean_cb(**level))
    assert np.isclose(np.ravel(mean)[1], 47.922, rtol=1e-4)
    # alpha's own interval ends where the gap begins, not at infinity
    alpha = past_a_gap(lambda: model.param_cb("alpha", **level))
    assert np.isclose(alpha[1], 1.4273, rtol=1e-4)

    def least(value):
        def drop(log_beta):
            theta = value, np.exp(log_beta), 0.0, 0.0, 1.0
            nll = model.dist._neg_ll_func(model.surv_data, *theta)
            return 2.0 * (nll - model.neg_ll())

        return min(drop(b) for b in np.linspace(1.5, 6.0, 2001))

    assert least(1.42) < 6.635 < least(1.5)


@pytest.mark.parametrize(
    "outline, k", [(RegionOutline, 0), (RegionValleys, 1)]
)
@pytest.mark.parametrize("under, gap", [(0.01, True), (-0.01, False)])
def test_a_rise_between_two_points_is_looked_for(outline, k, under, gap):
    def neg_ll(theta):
        # (along a, a rise to 5 at 2.5 and back to 0 at 5)
        a, *rest = theta
        return 2.5 * np.sin(np.pi * a / 5) ** 2 + sum(v**2 for v in rest)

    p = 2 + k
    names = ["a", "b", "c"][:p]
    region = LikelihoodRegion(
        neg_ll, np.zeros(p), names, [(None, None)] * p, set(), np.eye(p)
    )
    look = outline(region, list(range(p)))
    if outline is RegionOutline:
        points = [(w, 0.0, 5 * np.sin(np.pi * w / 5) ** 2) for w in (2.3, 2.9)]
        found = len(look._gaps_in(0, points, 5.0 - under)) == 3
    else:
        points = [
            (np.array([w, 0.0, 0.0]), 5 * np.sin(np.pi * w / 5) ** 2)
            for w in (2.3, 2.9)
        ]
        found = look._gaps_in(0, points, 5.0 - under)[1]
    assert found is gap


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


FIFTEEN = [8.4786, 7.9692, 2.5651, 8.7026, 3.3185, 10.1034, 8.8686, 4.0003]
FIFTEEN += [4.6587, 12.6383, 6.3708, 5.3103, 11.3063, 5.8761, 4.8622]


def test_a_mean_with_no_upper_end_is_infinite():
    # The deviance with mu held levels off at 1.6481 as mu grows (a separate
    # likelihood: 1.6351 at 100), so a 95% bound (3.84) has no upper end,
    # and an 80% one (1.642) ends between 100 and 10,000. It was 2.1e162.
    model = sp.InverseGaussian.fit(FIFTEEN, tr=14.45)
    lower, upper = silent(lambda: model.mean_cb(method="lr"))
    assert np.isclose(lower, 5.792827, rtol=1e-6) and upper == np.inf
    ordinary = silent(lambda: model.mean_cb(alpha_ci=0.2, method="lr"))
    assert np.allclose(ordinary, [6.340428, 150.1957], rtol=1e-5)


def test_a_quantile_that_runs_to_the_last_double_is_infinite():
    # (1.7976931348622732e+308, with no warning)
    x = [
        0.8777,
        2.8478,
        2.7698,
        0.8893,
        2.0013,
        3.3274,
        5.0302,
        5.9139,
        1.8644,
        4.08,
        2.5723,
        4.6434,
        0.9386,
        4.8785,
        1.9688,
    ]
    model = sp.LogNormal.fit(x, tr=6.0)
    upper = silent(lambda: model.quantile_cb(0.9, bound="upper", method="lr"))
    assert upper[0] == np.inf


def test_one_free_parameter_with_no_upper_end():
    # The deviance tends to 1.741 (Rayleigh) and 0.284 as the scale grows,
    # where 3.84 is allowed. (1.80e308 and 1.66e308, with no warning)
    x = [9.0, 4.5, 2.4, 2.0, 9.5]
    rayleigh = sp.Rayleigh.fit(x, tr=11.0)
    lower, upper = silent(lambda: rayleigh.quantile_cb(0.9, method="lr"))
    assert np.isclose(lower, 6.787, rtol=1e-3) and upper == np.inf
    weibull = sp.Weibull.fit(x, tr=11.0, fixed={"beta": 1.3})
    for ask in (
        lambda: weibull.quantile_cb(0.9, method="lr"),
        lambda: weibull.mean_cb(method="lr"),
    ):
        assert silent(ask)[1] == np.inf


@pytest.mark.parametrize("bound", ["two-sided", "upper"])
def test_a_far_time_not_seen_to_have_no_end_says_so(bound, monkeypatch):
    model = sp.InverseGaussian.fit(FIFTEEN, tr=14.45)
    monkeypatch.setattr(RegionOutline, "open_side", lambda *args: False)
    with pytest.warns(RuntimeWarning, match="on mean"):
        out = np.ravel(model.mean_cb(bound=bound, method="lr"))
    assert 1e100 < out[-1] < np.inf


def test_a_far_time_without_truncation_is_the_regions_own():
    # Two lives: the region is closed, and the mean's upper end far out
    searches = sp.LogNormal.fit(LIVES)._lr_searches()
    far = np.array([[1.0, 1e150]])
    unsettled = []
    same = searches._lr_without_end(far, 3.84, "two-sided", unsettled)
    assert same is far and unsettled == []


class FarOut(LikelihoodRegion):
    """Three parameters, the first positive: the deviance is ``rise`` of
    its log, plus the squares of the other two."""

    def __init__(self, rise):
        def neg_ll(theta):
            a, b, c = theta
            return 0.5 * (rise(np.log(a)) + b**2 + c**2)

        limits = [(0, None), (None, None), (None, None)]
        names, start = ["a", "b", "c"], np.array([1.0, 0.0, 0.0])
        super().__init__(neg_ll, start, names, limits, set(), np.eye(3))


def test_a_function_has_no_end_only_where_it_grows_and_the_region_goes_on():
    crit = 6.6349
    bounds = (np.nan, 0.5)

    def upper(rise, psi):
        look = RegionValleys(FarOut(rise), [0, 1, 2])
        return look.beyond(psi, crit, bounds)[1]

    def levels(u):  # to 5, below the critical value
        return 5.0 * u**2 / (1.0 + u**2)

    assert upper(levels, lambda t: np.log(t[0])) == (np.inf, True)
    # one that tends to a value along the same profile ends there
    assert np.isclose(upper(levels, lambda t: t[0] / (1 + t[0]))[0], 1.0)
    # a far end of the region is an end: a factor of e**129
    far = upper(lambda u: (u / 50.0) ** 2, lambda t: np.log(t[0]))[0]
    assert np.isclose(far, 50.0 * np.sqrt(crit), rtol=1e-6)


@pytest.mark.parametrize("ends", [True, False])
def test_a_profile_that_comes_back_from_the_end_of_another_parameter(ends):
    """The second parameter jumps by 200 as the first passes 2.5, so the
    straight-line guess at the next point is past the end of its range. The
    search comes back from there, and the profile goes on: over the critical
    value or, where it levels off, not."""

    def rise(u):
        return (u / 3.0) ** 2 if ends else u**2 / (9.0 + u**2)

    def neg_ll(theta):
        u = np.log(theta)
        there = 200.0 / (1.0 + np.exp(-10.0 * (u[0] - 2.5)))
        off = 1e-2 * ((u[1] - there) ** 2 + u[2] ** 2)
        return 0.5 * (rise(u[0]) + off)

    region = LikelihoodRegion(
        neg_ll, np.ones(3), ["a", "b", "c"], [(0, None)] * 3, set(), np.eye(3)
    )
    crit = 6.6349
    look = RegionValleys(region, [0, 1, 2])
    profile = look.profiles()[1]
    out = look._out[0, 1.0]
    assert max(d for _, d in profile[: out - 1]) < crit
    assert out < len(profile)
    assert (max(d for _, d in profile) > crit) == ends
    assert look.open_side(0, 1.0, crit) != ends


def test_a_regression_quantile_with_no_upper_end(monkeypatch):
    # Held at 10, 1e4, 1e17 and 1e65, the quantile's deviance is 6.10, 5.09,
    # 4.28 and 4.17 (the odds of each window worked out without a
    # difference), below 6.63. The bound was 1.58e17, with no warning.
    r = np.random.default_rng([34, 2])
    p, n = int(r.integers(1, 4)), int(r.integers(25, 90))
    Z = np.round(r.normal(size=(6 * n, p)), 3)
    phi = np.exp(Z @ r.normal(0, 0.5, p))
    u = r.random(6 * n)
    H = np.log1p((1 / u - 1) / phi)
    x = np.maximum(np.round(10 * H ** (1 / r.uniform(0.8, 2.5)), 3), 1e-3)
    q = np.quantile(x, [0.05, 0.35, 0.65, 0.95])
    tl = np.round(r.uniform(0, q[1], x.size), 3)
    tr = np.round(r.uniform(q[2], 1.6 * q[3], x.size), 3)
    k = np.flatnonzero((x > tl + 1e-3) & (x < tr - 1e-3))[:n]
    model = sp.WeibullPO.fit(x[k], Z[k], tl=tl[k], tr=tr[k])
    z = np.round(Z[k].mean(0), 2)
    # The lower end is 0: the deviance is 5.06 at 0.0436, where the search
    # stopped, and at 1e-12, with both coefficients run off together.
    bound = silent(lambda: model.quantile_cb(0.1, z, alpha_ci=0.01, **LR))
    assert bound.tolist() == [0.0, np.inf]
    # Without a look of its own (another baseline's), its profile is not
    # followed far enough to say so without a warning
    without_its_own_look(monkeypatch)
    with pytest.warns(RuntimeWarning, match="confirmed as the region"):
        lower, upper = model.quantile_cb(0.1, z, alpha_ci=0.01, **LR)
    assert lower <= 0.04364
    assert upper == np.inf


def test_a_regressions_windows_lose_their_digits_near_1():
    # a regression's bounds judge a window by `ff` alone: both ends near 1
    # leave it few digits, however small `sf` is there
    low, high = np.array([1 - 1e-13]), np.array([1 - 1e-15])
    one = np.ones(1)
    assert not subtraction_lost(low, high, 1 - low, 1 - high, one)
    assert subtraction_lost(low, high, None, None, one)


def test_a_huge_end_of_a_truncated_regression_says_it_may_be_none(
    monkeypatch,
):
    # Its deviance is 5.41 at any distance, below 6.63: there is no end, and
    # 4.2e15 came with no warning. Whether the second look gets that far
    # hangs on the last digits, and so on the processor: it is given here
    x = [
        5.413,
        26.348,
        6.311,
        7.156,
        8.864,
        1.67,
        7.091,
        5.369,
        5.19,
        12.248,
        21.364,
        5.901,
        4.299,
        5.397,
        25.767,
        5.828,
        12.677,
        6.791,
        5.771,
        6.568,
        2.71,
    ]
    z = [
        -0.609,
        -1.38,
        0.765,
        -0.538,
        -0.393,
        -1.247,
        -1.087,
        0.682,
        -1.383,
        0.485,
        1.23,
        -1.617,
        0.683,
        0.011,
        -1.349,
        -2.592,
        1.471,
        0.275,
        0.705,
        0.682,
        0.936,
    ]
    tl = [
        3.423,
        2.848,
        1.267,
        3.362,
        2.255,
        1.1,
        2.45,
        3.478,
        4.947,
        2.176,
        3.543,
        0.615,
        0.019,
        4.004,
        2.966,
        3.533,
        3.366,
        4.46,
        1.194,
        1.135,
        2.006,
    ]
    tr = [
        16.557,
        37.239,
        36.112,
        50.415,
        50.715,
        20.293,
        30.894,
        43.706,
        40.981,
        13.452,
        43.815,
        28.437,
        32.955,
        26.129,
        34.546,
        38.569,
        32.416,
        16.505,
        16.748,
        24.592,
        49.032,
    ]
    model = sp.LogNormalAFT.fit(x, np.c_[z], tl=tl, tr=tr)
    # (an ordinary end says nothing)
    silent(lambda: model.quantile_cb(0.1, [-0.2], alpha_ci=0.2, method="lr"))
    without_its_own_look(monkeypatch)
    monkeypatch.setattr(
        RegionValleys, "beyond", lambda *_: ((-np.inf, True), (35.98752, True))
    )
    with pytest.warns(RuntimeWarning, match="more than 1e\\+06 times"):
        lower, upper = model.quantile_cb(
            0.1, [-0.2], alpha_ci=0.01, method="lr"
        )
    assert lower == 0
    np.testing.assert_allclose(upper, np.exp(35.98752))


def test_a_far_extrapolation_is_not_said_to_have_no_end():
    # An accelerated test at z = 1 to 3, a factor of 50 a unit of z, asked
    # for the median at z = -3: two million times the longest life, between
    # ends that are within a factor of 6 of each other
    r = np.random.default_rng(1)
    z = np.repeat([1.0, 2.0, 3.0], 30)
    x = sp.Weibull.random(90, 1.0, 2.0, random_state=1) * 5e5 / 50.0**z
    tl = r.uniform(0.0, 0.5, 90) * x
    model = sp.WeibullAFT.fit(x, z[:, None], tl=tl)
    ask = {"alpha_ci": 0.05, "method": "lr"}
    estimate = model.qf(0.5, [-3.0]).item()
    assert estimate > 1e6 * max(x)
    lower, upper = silent(lambda: model.quantile_cb(0.5, [-3.0], **ask))
    assert estimate / 10 < lower < estimate < upper < 10 * estimate
    silent(lambda: model.mean_cb([-3.0], **ask))


# 10 lives in one window. At this level `beta`'s profile rises to 1.755
# between two pieces, where 1.735 is allowed
TEN = [80.22521, 48.65821, 76.54869, 76.14525, 45.76515, 82.76776, 43.69887]
TEN += [24.83593, 103.3286, 33.60549]


def test_a_functions_bound_ends_before_a_gap_as_a_parameters_does():
    # The search had stepped over the gap: 2.2e-308 for the median and 10.10
    # for the mean, with no warning
    model = sp.BirnbaumSaunders.fit(TEN, tl=24.31058)
    level = {"alpha_ci": 0.1877957392485511, "method": "lr"}
    beta = past_a_gap(lambda: model.param_cb("beta", **level))
    median = past_a_gap(lambda: model.quantile_cb(0.5, **level))
    # (kept from the first call, and said again; not of the side that the
    # search ended itself)
    np.testing.assert_array_equal(
        past_a_gap(lambda: model.quantile_cb([0.5, 0.4], **level))[:2], median
    )
    one_sided = {**level, "alpha_ci": level["alpha_ci"] / 2}
    silent(lambda: model.quantile_cb(0.5, bound="upper", **one_sided))
    # (a parameter's too, two-sided or one side of it)
    np.testing.assert_array_equal(
        past_a_gap(lambda: model.param_cb("beta", **level)), beta
    )
    lower = past_a_gap(
        lambda: model.param_cb("beta", bound="lower", **one_sided)
    )
    np.testing.assert_allclose(lower, beta[:1], rtol=1e-12)
    np.testing.assert_allclose(median, beta, rtol=1e-5)
    np.testing.assert_allclose(median[0], 17.5706, rtol=1e-4)
    # (30.345 by a likelihood written separately)
    mean = past_a_gap(lambda: model.mean_cb(**level))
    np.testing.assert_allclose(mean[0], 30.3450, rtol=1e-4)
    # A little past it no member with that mean is inside the region: with
    # alpha given, beta is the mean over 1 + alpha^2 / 2
    crit = chi2.isf(level["alpha_ci"], 1)
    for value, inside in ((mean[0] * 0.999, False), (mean[0] * 1.001, True)):
        least = min(
            model.dist._neg_ll_func(
                model.surv_data, a, value / (1 + a**2 / 2), 0.0, 0.0, 1.0
            )
            for a in np.exp(np.linspace(-3, 7, 4001))
        )
        assert (2 * (least - model.neg_ll()) < crit) == inside


def test_a_gap_whose_far_piece_the_outline_lacks_ends_a_bound(monkeypatch):
    # The search went to a mean of 1.2e31, in a piece that no profile meets.
    # The least drop with the mean held is over 0.9396, the level's, from
    # 83.97 on, and falls back only past 1e6
    x = [58.16215, 56.35857, 39.68157, 43.74536, 36.1632, 45.26057, 67.12439]
    x += [39.03016, 50.28548, 82.74124]
    model = sp.BirnbaumSaunders.fit(x, tl=30.68639, tr=85.25757)
    level = 0.33239008525300495
    right = [39.93080, 83.96972]

    def ask():
        return model.mean_cb(alpha_ci=level, method="lr")

    # Whether the search goes out there hangs on its last digits, and so on
    # the processor, and with it the warning: the bound is the same
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(np.ravel(ask()), right, rtol=1e-5)
    known = RegionOutline.function_before_a_gap

    def from_far_out(self, psi, crit, bounds):
        return known(self, psi, crit, (bounds[0], np.log(1.2e31)))

    monkeypatch.setattr(RegionOutline, "function_before_a_gap", from_far_out)
    np.testing.assert_allclose(past_a_gap(ask), right, rtol=1e-5)


def test_no_gap_is_claimed_where_the_likelihood_loses_its_digits():
    # A piece left open where the doubles run out can go on to any value: a
    # value past what the profiles met is not known to be rejected
    look = RegionOutline(TwoPieces(), [0, 1])
    crit = 3.841458820694124
    far = (np.nan, 6 + np.sqrt(crit - 0.5))

    def a(theta):
        return theta[0]

    assert look.function_before_a_gap(a, crit, far)[1] is not None
    about = next(r for r in look.runs(crit) if r.w[0] < 0 < r.w[-1])
    about.ends[0] = False
    assert look.function_before_a_gap(a, crit, far) == (None, None)
    about.ends[0] = True
    # nor where the deviance is lost on the line of the value
    look.deviance = lambda k, w, v: np.inf
    assert not look._rejected_value(a, 2.5, crit)


def test_a_function_that_stepped_over_a_gap_ends_before_it():
    look = RegionOutline(TwoPieces(), [0, 1])
    crit = 3.841458820694124
    root, other = np.sqrt(crit), np.sqrt(crit - 0.5)
    # as for the parameters themselves, on either side
    for sign in (1.0, -1.0):
        bounds = (np.nan, 6 + other) if sign > 0 else (-6 - other, np.nan)
        ends = look.function_before_a_gap(
            lambda theta, sign=sign: sign * theta[0], crit, bounds
        )
        k = 1 if sign > 0 else 0
        assert np.isclose(ends[k], sign * root, rtol=1e-6)
        assert ends[1 - k] is None
    # where the pieces' values join, and at the near disc's end
    assert look.function_before_a_gap(
        lambda theta: theta[1], crit, (-root, 1 + other)
    ) == (None, None)
    assert look.function_before_a_gap(
        lambda theta: theta[0], crit, (-root, root)
    ) == (None, None)


@pytest.mark.parametrize(
    "out, closed, warns",
    [(30, True, True), (45, True, False), (45, False, True)],
)
def test_a_far_end_looked_at_again_is_not_said_to_be_none(
    out, closed, warns, monkeypatch
):
    # More than e^40 from the estimate `quantiles` shows an end or says that
    # it is not settled, where the quantile has a closed form
    from surpyval.univariate.regression import _likelihood_ratio as lr

    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    model = sp.WeibullPH.fit(x, np.c_[[0, 1, 0, 1, 1, 0]], tl=0.5)
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio,
        "quantiles",
        lambda self, p, rows, t_hat, *_: (
            t_hat,
            t_hat * np.exp(out),
            [],
            [],
            [],
        ),
    )
    if not closed:
        monkeypatch.setattr(lr, "_closed_quantile", lambda model: None)

    def ask():
        return model.quantile_cb(0.5, [0.0], method="lr")

    if warns:
        with pytest.warns(RuntimeWarning, match="with no end"):
            ask()
    else:
        silent(ask)


def narrow_windows(seed):
    # 40 to 60 lives, each in a narrow window of its own
    r = np.random.default_rng(seed)
    n = int(r.integers(40, 61))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)], 3)
    x = 10 * r.weibull(1.8, n) * np.exp(-Z @ [0.3, -0.4]) + 0.05
    x = np.round(x, 4)
    tl = np.round(x * r.uniform(0.4, 0.97, n), 3)
    tr = np.round(x * r.uniform(1.02, 1.7, n), 3)
    return sp.WeibullPH.fit(x, Z, tl=tl, tr=tr), Z[:1]


def test_no_end_is_not_said_in_silence_where_it_was_not_seen():
    # The 0.1 quantile's lower end at 99% is near 1e-7: held at 1e-6 the drop
    # is 0.94 of the critical value, and 1.03 at 1e-8. A profile was followed
    # to 0.22 only, and the end was 0 with no warning
    model, z = narrow_windows(9002)
    search = lr_search(model, reported=False)
    look = search._lr_outline(6.6349)
    z = model._centred(z, search.center)[0]

    def log_quantile(theta):
        log_h = np.log(-np.log(0.9)) - z @ theta[2:]
        return np.log(theta[0]) + log_h / theta[1]

    lower, _ = look.beyond(log_quantile, 6.6349, (0.024, np.nan))
    assert lower == (-np.inf, False)


def test_a_climb_that_met_lost_digits_is_not_settled(monkeypatch):
    # There is no upper end: held at 42.4 the drop is 0.976 of the critical
    # value, and 0.972 at 1e15. It was 42.4 with no warning
    model, z = narrow_windows(9030)
    bound = silent(lambda: model.quantile_cb(0.5, z, alpha_ci=0.01, **LR))
    np.testing.assert_allclose(bound, [1.998236, np.inf], rtol=1e-5)
    # (without a look of its own, by the climb)
    without_its_own_look(monkeypatch)
    with pytest.warns(RuntimeWarning, match="confirmed as the region"):
        model.quantile_cb(0.5, z, alpha_ci=0.01, **LR)


def test_a_far_lower_end_that_a_look_of_its_own_finds():
    # The end near 1e-7 of the test above: 0.94 of the critical value at
    # 1e-6, and 1.03 at 1e-8
    model, z = narrow_windows(9002)
    bound = silent(lambda: model.quantile_cb(0.1, z, alpha_ci=0.01, **LR))
    np.testing.assert_allclose(bound, [5.21916e-8, np.inf], rtol=1e-4)


def test_a_far_valley_is_climbed_from_too():
    # Right truncated only. Held at 38.773 the least drop is the critical
    # value (from a likelihood written separately), and 0.82 of it at 30.09,
    # where the bound was. The search was from the profiles' largest value,
    # which is near the estimate and not on the valley that goes on
    r = np.random.default_rng(9001)
    n = int(r.integers(40, 61))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)], 3)
    x = 10 * r.weibull(1.8, n) * np.exp(-Z @ [0.3, -0.4]) + 0.05
    x = np.round(x, 4)
    r.uniform(0.4, 0.97, n)
    tr = np.round(x * r.uniform(1.02, 1.7, n), 3)
    model = sp.WeibullPO.fit(x, Z, tr=tr)
    bound = silent(
        lambda: model.quantile_cb(0.1, Z[:1], alpha_ci=0.01, method="lr")
    )
    np.testing.assert_allclose(bound, [15.083644, 38.772982], rtol=1e-5)


def test_a_locations_end_on_a_level_profile_is_not_settled():
    # A time that can be negative. The median's lower end is minus infinity:
    # held at -64 or at -1e7 the least drop is 5.1224, of 6.6349 (from a
    # likelihood written separately). It was -7099.9 with no warning on some
    # processors. (The digits of ``tl`` matter to that.)
    x = [
        13.6617,
        3.6289,
        12.7809,
        4.7536,
        14.908,
        4.1976,
        3.3141,
        8.6325,
        1.6041,
        6.6798,
        11.1298,
        1.9172,
        8.5547,
        15.2494,
        8.5788,
        6.2188,
        7.1949,
        7.3933,
        16.8513,
        23.8812,
        0.7356,
        14.148,
        17.2095,
        14.3355,
        10.057,
        10.8926,
        10.5393,
        2.2195,
        8.4593,
        5.8927,
        3.1996,
        19.547,
        0.2862,
        10.6266,
        5.5752,
        1.4898,
        5.2399,
        14.8992,
        0.9129,
        14.7314,
        8.4592,
        15.3611,
        10.3757,
        4.5623,
        19.7409,
        5.3035,
        6.0858,
        13.2928,
        12.0365,
        18.3021,
        12.0566,
        13.6991,
        4.5544,
        5.206,
        18.2837,
        7.3708,
    ]
    c = [
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
    ]
    tl = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        2.1842874271812596,
        0.6255761009246797,
        1.2108927268917618,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        6.578911020740676,
        2.008574570481844,
        0.0,
        3.9333110919853627,
        1.4202932270338269,
        0.0,
        0.0,
        0.0,
        0.0,
        1.144608327996103,
        0.0,
        0.22173223129563024,
        8.026079630734637,
        0.0,
        0.0,
        0.0,
        0.0,
        0.46620802723708993,
        0.0,
        3.0333891112404086,
        9.471838751655605,
        0.0,
        0.33044022097248615,
        11.041910167178173,
        0.0,
        0.0,
        6.301324265548735,
        0.0,
        0.0,
        1.3124348622318345,
        0.0,
        0.0,
        0.6312814967705609,
        0.0,
        3.3926340613085797,
    ]
    Z = np.array(
        [
            [1, 1],
            [0, 0],
            [1, 0],
            [0, 0],
            [1, 1],
            [0, 1],
            [0, 0],
            [1, 1],
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 0],
            [1, 0],
            [1, 1],
            [0, 0],
            [1, 0],
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
            [1, 1],
            [1, 0],
            [1, 1],
            [1, 0],
            [0, 1],
            [0, 1],
            [1, 1],
            [0, 0],
            [1, 0],
            [0, 1],
            [0, 0],
            [1, 1],
            [0, 1],
            [1, 1],
            [0, 1],
            [0, 0],
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
            [0, 1],
            [1, 1],
            [0, 1],
            [1, 0],
            [0, 0],
            [1, 0],
            [1, 1],
            [1, 1],
            [1, 1],
            [0, 1],
            [1, 1],
            [1, 0],
            [0, 0],
            [0, 0],
            [0, 1],
            [1, 0],
        ]
    )
    model = sp.LogisticPO.fit(x, Z, c=c, tl=tl)
    look = lr_search(model, reported=False)._lr_outline(6.6349)
    z = model._centred(np.array([[0.5, 0.5]]), look.searches.center)[0]

    def median(theta):
        # (a proportional odds model's: its log odds are 0)
        return theta[0] + theta[1] * (z @ theta[2:])

    assert np.isclose(median(look.theta), model.qf(0.5, [[0.5, 0.5]]))
    assert look.goes_on(median, 6.6349, -1.0)
    assert not look.goes_on(median, 6.6349, 1.0)
    # what the search found there, as settled
    ends, sides = (-np.finfo(float).max, np.finfo(float).max), set()
    found = look.searches._taken_out(
        look, median, 6.6349, ends, (-7099.92, 13.223557), sides
    )
    np.testing.assert_allclose(found, [-7099.92, 13.223557], rtol=1e-6)
    assert sides == {-1.0}

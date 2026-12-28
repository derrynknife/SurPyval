"""The case bootstrap engine (``surpyval._bootstrap``, #1630): the draw of
the units, the refit loop's edges and the percentile interval."""

import itertools
import math
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from surpyval._bootstrap import (
    Resampling,
    bootstrap_draws,
    check_n_boot,
    percentile_interval,
)
from surpyval.utils.no_maximum import (
    BootstrapRefitWarning,
    NoFiniteMaximumError,
)


def _exact_resample_probabilities(n):
    """Each row-count vector of a resample of ``n`` single units, with its
    probability: the multinomial of ``n`` draws over ``n`` rows."""
    out = {}
    for draw in itertools.product(range(n), repeat=n):
        counts = tuple(np.bincount(draw, minlength=n))
        out[counts] = out.get(counts, 0) + 1
    return {k: v / n**n for k, v in out.items()}


@pytest.mark.parametrize("multinomial", [False, True])
def test_resamples_follow_the_full_enumeration(multinomial):
    # All 3^3 = 27 draws of three units, enumerated: the bootstrap's
    # resamples are the multinomial over them, by either draw. 20000
    # seeded resamples; each frequency within 5 binomial standard errors.
    exact = _exact_resample_probabilities(3)
    rs = Resampling([1, 1, 1], lambda r: r, multinomial=multinomial)
    rng = np.random.default_rng(20261210)
    draws = 20000
    seen: dict = {}
    for _ in range(draws):
        counts = tuple(rs.draw(rng).counts)
        seen[counts] = seen.get(counts, 0) + 1
    assert set(seen) <= set(exact)
    for counts, p in exact.items():
        se = math.sqrt(p * (1 - p) / draws)
        assert abs(seen.get(counts, 0) / draws - p) < 5 * se


def test_the_bootstrap_of_a_mean_against_its_full_enumeration():
    # The bootstrap distribution of the mean of (1, 2, 6) is the 27
    # equally likely means; the percentile interval of the enumeration
    # is read by the (n + 1) p rule, and the engine's draws of the mean
    # reach the same interval to within the draw's noise.
    x = np.array([1.0, 2.0, 6.0])
    means = np.sort([np.mean(d) for d in itertools.product(x, repeat=3)])
    exact = percentile_interval(means, 0.2)
    assert_allclose(exact, [4 / 3, 14 / 3])
    rs = Resampling([1, 1, 1], lambda r: x[r.drawn])
    fits = bootstrap_draws(rs, np.mean, 4000, random_state=3)
    assert fits.values.shape == (4000,)
    assert set(np.round(fits.values * 3).astype(int)) <= set(
        np.round(means * 3).astype(int)
    )
    assert_allclose(percentile_interval(fits.values, 0.2), exact)


def test_a_row_of_count_n_is_n_units():
    # A row counted 3 is three units: the unit draw and the multinomial
    # draw both give it a share 3/4 of the resample, on average.
    for multinomial in (False, True):
        rs = Resampling([3, 1], lambda r: r, multinomial=multinomial)
        rng = np.random.default_rng(5)
        counts = np.array([rs.draw(rng).counts for _ in range(4000)])
        assert np.all(counts.sum(axis=1) == 4)
        assert abs(counts[:, 0].mean() / 4 - 0.75) < 0.01


def test_the_unit_is_the_subject_on_recurrent_data():
    # Three subjects with 2, 1 and 3 rows (counts 1, 2, 1 ...): each
    # resample draws three subjects, each with every row it has, its
    # rows' counts multiplied by the times it was drawn.
    units = np.array([0, 0, 1, 2, 2, 2])
    counts = np.array([1, 2, 1, 1, 1, 4])
    rs = Resampling(counts, lambda r: r, units=units)
    rng = np.random.default_rng(11)
    for _ in range(200):
        r = rs.draw(rng)
        assert r.drawn.size == 3
        times = np.bincount(r.drawn, minlength=3)
        assert_array_equal(r.counts, counts * times[units])


def test_the_unit_draw_reports_the_rows_in_draw_order():
    rs = Resampling([2, 0, 1], lambda r: r)
    r = rs.draw(np.random.default_rng(2))
    assert r.drawn.size == 3
    assert set(r.drawn) <= {0, 2}
    assert_array_equal(r.counts, np.bincount(r.drawn, minlength=3))


def test_fractional_counts_are_refused():
    with pytest.raises(ValueError, match="whole numbers"):
        Resampling([1.5, 1.0], lambda r: r)


@pytest.mark.parametrize("n_boot", [0, 1, 2.0, True, "200"])
def test_n_boot_is_refused_below_two_or_not_an_integer(n_boot):
    with pytest.raises(ValueError, match="'n_boot'"):
        check_n_boot(n_boot)


class _Fit:
    def __init__(self, value, maximum="verified"):
        self.value = value
        self.maximum = maximum


def test_edges_of_the_refit_loop_are_counted():
    # The b-th refit: raises (left out, failed), has no likelihood maximum
    # at all (left out, no estimate), runs off (kept at its limit), stops
    # unverified (kept), or is fine.
    outcomes = iter(range(10))

    def refit(resample):
        b = next(outcomes)
        if b == 0:
            raise np.linalg.LinAlgError("singular")
        if b == 1:
            raise NoFiniteMaximumError("no failures")
        if b == 2:
            return _Fit(np.inf, "no finite maximum")
        if b == 3:
            return _Fit(3.0, "unverified")
        return _Fit(float(b))

    rs = Resampling([1, 1, 1], refit)
    fits = bootstrap_draws(rs, lambda f: f.value, 10, random_state=0)
    assert (fits.failed, fits.no_estimate) == (1, 1)
    assert (fits.no_maximum, fits.unverified) == (1, 1)
    assert_array_equal(fits.index, np.arange(2, 10))
    assert_array_equal(fits.values, [np.inf] + list(range(3, 10)))
    with pytest.warns(BootstrapRefitWarning) as caught:
        fits.warn(advice="use more data")
    found = caught[0].message
    assert (found.n_boot, found.no_maximum, found.no_estimate) == (10, 1, 1)
    assert (found.unverified, found.failed) == (1, 1)
    assert "use more data" in str(found)


def test_an_error_not_listed_propagates():
    def refit(resample):
        raise KeyError("a bug, not a failed fit")

    with pytest.raises(KeyError):
        bootstrap_draws(Resampling([1, 1], refit), None, 2, random_state=0)


def test_the_refits_warnings_are_held_back():
    def refit(resample):
        warnings.warn("a refit's own warning")
        return _Fit(1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits = bootstrap_draws(
            Resampling([1, 1], refit), lambda f: f.value, 3, random_state=0
        )
    assert fits.values.size == 3


def test_a_seed_gives_the_same_draws_and_a_generator_continues():
    rs = Resampling([1, 1, 1, 1], lambda r: r.counts)
    a = bootstrap_draws(rs, lambda c: c, 5, random_state=9).values
    b = bootstrap_draws(rs, lambda c: c, 5, random_state=9).values
    assert_array_equal(a, b)
    rng = np.random.default_rng(9)
    first = bootstrap_draws(rs, lambda c: c, 5, rng).values
    second = bootstrap_draws(rs, lambda c: c, 5, rng).values
    assert_array_equal(first, a)
    assert not np.array_equal(first, second)


def test_fewer_than_two_refits_give_nan_with_a_warning():
    # (as after refits that say nothing: those of one resample have said why)
    bootstrap_draws(Resampling([1, 1], lambda r: 1.0), None, 2, 0).warn()
    with pytest.warns(UserWarning, match="Only 1 bootstrap refit"):
        out = percentile_interval(np.array([[1.0, 2.0]]), 0.1)
    assert out.shape == (2, 2) and np.all(np.isnan(out))
    with pytest.warns(UserWarning, match="Only 0 bootstrap refits"):
        out = percentile_interval(np.empty((0,)), 0.1, bound="lower")
    assert out.shape == () and np.isnan(out)


def test_a_degenerate_bootstrap_distribution_gives_a_point_interval():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = percentile_interval(np.full(50, 0.3), 0.05, estimate=0.3)
    assert_array_equal(out, [0.3, 0.3])


def test_every_refit_on_one_side_of_the_estimate_is_said_with_the_count():
    # The maximum of a sample is never exceeded by a resample's maximum:
    # every refit at or below it. Strictly below in the first column,
    # mixed in the second.
    draws = np.column_stack([np.linspace(1, 2, 20), np.linspace(1, 3, 20)])
    with pytest.warns(UserWarning, match="In 1 of 2 values, every one of"):
        out = percentile_interval(draws, 0.1, estimate=[2.5, 2.0])
    assert out.shape == (2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        percentile_interval(draws, 0.1, estimate=[1.5, 2.0])


def test_percentile_interval_sides():
    draws = np.arange(1.0, 100.0)
    two = percentile_interval(draws, 0.1)
    assert_allclose(two, [5.0, 95.0])
    assert_allclose(percentile_interval(draws, 0.05, "lower"), 5.0)
    assert_allclose(percentile_interval(draws, 0.05, "upper"), 95.0)


def test_one_refit_left_out_is_said_with_the_count():
    # Below FAILED_SHARE of the refits, a refit that raises is still
    # said: every refit left out narrows the bounds.
    calls = iter(range(200))

    def refit(resample):
        if next(calls) == 0:
            raise np.linalg.LinAlgError("singular")
        return _Fit(1.0)

    fits = bootstrap_draws(
        Resampling([1, 1, 1], refit), lambda f: f.value, 200, random_state=0
    )
    with pytest.warns(BootstrapRefitWarning, match="1 of the 200 bootstrap"):
        fits.warn(advice="use more data")
    with pytest.warns(BootstrapRefitWarning, match="the other 199"):
        fits.warn(likelihood=False, advice="use more data")


def test_an_estimator_with_no_likelihood_is_not_said_to_have_one():
    calls = iter(range(10))

    def refit(resample):
        b = next(calls)
        if b < 2:
            raise ValueError("no event in the resample")
        return _Fit(1.0, "unverified" if b == 2 else "verified")

    fits = bootstrap_draws(
        Resampling([1, 1, 1], refit), lambda f: f.value, 10, random_state=0
    )
    with pytest.warns(BootstrapRefitWarning) as caught:
        fits.warn(likelihood=False, advice="raise n_boot")
    said = str(caught[0].message)
    assert "likelihood" not in said
    assert "2 of the 10 bootstrap refits failed" in said
    assert "1 of the 10 bootstrap refits did not converge" in said


def test_no_usable_refit_gives_nan_of_the_estimate_shape():
    with pytest.warns(UserWarning, match="Only 0"):
        out = percentile_interval(np.empty((0,)), 0.1, estimate=[1.0, 2.0])
    assert out.shape == (2, 2) and np.all(np.isnan(out))


@pytest.mark.parametrize("which", ["CoxPH", "IntervalCoxPH"])
def test_every_refit_failing_gives_nan_coefficients(which, monkeypatch):
    # (a crash, "shape mismatch", when the engine first came in)
    import surpyval as sp
    from surpyval.univariate.regression.proportional_hazards import (
        cox_npmle,
        interval_cox,
    )

    x = [[1, 3], [2, 5], [4, 8], [1, 2], [3, 6], [5, 9], [2, 4], [6, 10]]
    Z = [0, 0, 0, 0, 1, 1, 1, 1]
    c = [2] * 8

    def fails(*args, **kwargs):
        raise ValueError("the refit fails")

    if which == "CoxPH":
        model = sp.CoxPH.fit(x, Z, c=c)
        monkeypatch.setattr(cox_npmle, "_refit", fails)
        with pytest.warns(BootstrapRefitWarning):
            out = model._bootstrap(5, 1)[0]
    else:
        model = sp.IntervalCoxPH.fit(x, Z, c=c)
        monkeypatch.setattr(interval_cox, "_Fit", fails)
        with pytest.warns(BootstrapRefitWarning):
            out = model._bootstrap(5, 1)
    assert out.shape == (5, 1) and np.all(np.isnan(out))


def test_nan_skip_leaves_out_the_refits_a_column_does_not_define():
    # A curve past a refit's last determined time is nan in that refit:
    # with nan_skip the column is read from its other refits, and a column
    # left with fewer than 2 is nan. (Past half the refits, its bound is
    # refused, with a warning: the past-half rule, tested below; here
    # the part column misses 7 of 21, under half.)
    full = np.linspace(0.0, 1.0, 21)
    part = full.copy()
    part[::3] = np.nan
    draws = np.column_stack([full, part])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = percentile_interval(
            draws, 0.2, estimate=[0.5, 0.5], nan_skip=True
        )
    assert_array_equal(out[0], percentile_interval(full, 0.2))
    assert_array_equal(out[1], percentile_interval(part[~np.isnan(part)], 0.2))
    assert np.all(np.isnan(percentile_interval(draws, 0.2)[1:]))
    # Two refits, one with the value: fewer than 2 left, nan, and not past
    # half, so nothing said.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        two = percentile_interval([[0.5], [np.nan]], 0.2, nan_skip=True)
    assert np.all(np.isnan(two))
    # The one-sided warning counts a column's defined refits only.
    with pytest.warns(UserWarning, match="In 1 of 2 values, every one of"):
        percentile_interval(
            draws[:, :2], 0.2, estimate=[0.5, -1.0], nan_skip=True
        )


def test_1632_the_jackknife_acceleration_counts_units_not_rows():
    # Grouped rows (each left out one unit at a time, weighted by its
    # count) give the N-unit jackknife's acceleration (Efron & Tibshirani
    # 1993, eq. 14.15): here 2 events and 3 non-events, two rows, against
    # the same five units one row each, and the closed form of a mean of
    # 0/1 values, (1 - 2 p) / (6 sqrt(N p (1 - p))).
    from surpyval._bootstrap import (
        Resampling,
        jackknife_acceleration,
        jackknife_draws,
    )

    def share(r):
        return [r.counts[1] / r.counts.sum()]

    grouped = Resampling([3, 2], share)
    values, weights = jackknife_draws(grouped, lambda f: f)
    np.testing.assert_array_equal(weights, [3.0, 2.0])
    a_grouped = jackknife_acceleration(values, weights)

    units = np.array([0, 0, 0, 1, 1])

    def share_units(r):
        return [r.counts[units == 1].sum() / r.counts.sum()]

    expanded = Resampling([1, 1, 1, 1, 1], share_units)
    values, weights = jackknife_draws(expanded, lambda f: f)
    a_units = jackknife_acceleration(values, weights)
    p, n = 0.4, 5
    closed = (1 - 2 * p) / (6 * np.sqrt(n * p * (1 - p)))
    np.testing.assert_allclose(a_grouped, a_units, rtol=1e-12)
    np.testing.assert_allclose(a_grouped, [closed], rtol=1e-12)
    # Fewer than 3 units have no acceleration
    assert jackknife_acceleration([[1.0], [2.0]], [1, 1])[0] == 0


# -- the past-half rule (#1752) ----------------------------------------------


def test_past_half_keeps_exactly_half_and_refuses_one_more():
    from surpyval._bootstrap import past_half

    # Exactly half (an even count) or the larger minority (an odd one) is
    # kept; the next count up is refused.
    for kept in range(1, 12):
        assert not past_half([kept // 2], kept)[0]
        assert past_half([kept // 2 + 1], kept)[0]


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_a_value_past_half_missing_is_refused_and_the_others_kept(bound):
    # Six refits; column 0 misses 3 (exactly half: kept, its bound that of
    # the other 3), column 1 misses 4 (one more: refused, nan), column 2
    # misses none.
    from surpyval._bootstrap import percentile_interval

    nan = np.nan
    draws = np.array(
        [
            [1.0, 5.0, 0.1],
            [2.0, 6.0, 0.2],
            [3.0, nan, 0.3],
            [nan, nan, 0.4],
            [nan, nan, 0.5],
            [nan, nan, 0.6],
        ]
    )
    with pytest.warns(UserWarning) as caught:
        got = percentile_interval(
            draws, 0.5, bound, nan_skip=True, instead="method='wald'"
        )
    refusal = [str(w.message) for w in caught if "refused" in str(w.message)]
    assert refusal == [
        "The bootstrap bounds of 1 of the 3 values are refused (nan), each "
        "lacking in more than half of the 6 kept refits: index 1 (4 of 6). "
        "A percentile end read from the others would come from a minority "
        "of the resamples. Use method='wald'."
    ]
    assert np.isnan(got[1]).all()
    np.testing.assert_array_equal(
        got[0], percentile_interval(draws[:3, :1], 0.5, bound)[0]
    )
    np.testing.assert_array_equal(
        got[2], percentile_interval(draws[:, 2:], 0.5, bound)[0]
    )


def test_below_half_nothing_is_refused_and_nothing_said():
    from surpyval._bootstrap import percentile_interval

    draws = np.array([[1.0], [2.0], [3.0], [np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (so few refits warn that they are few)
        warnings.filterwarnings("ignore", message=".*refits are few")
        got = percentile_interval(draws, 0.5, nan_skip=True)
    np.testing.assert_array_equal(got, percentile_interval(draws[:3], 0.5))


def test_the_refusal_names_each_value_with_its_count():
    from surpyval._bootstrap import NAMED, warn_past_half
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    with pytest.warns(BootstrapRefitWarning) as caught:
        warn_past_half([4, 5], 7, 5, names=["t=3", "t=4"])
    message = str(caught[0].message)
    assert "2 of the 5 values" in message
    assert "t=3 (4 of 7), t=4 (5 of 7)." in message
    assert caught[0].message.n_boot == 7
    with pytest.warns(
        BootstrapRefitWarning,
        match=r"^The bootstrap bound "
        r"on alpha is refused \(nan\): 4 of the 7 kept refits",
    ):
        warn_past_half([4], 7, 1, names="alpha")
    # A long list names the first NAMED and counts the rest
    with pytest.warns(
        BootstrapRefitWarning, match=r"index 19 \(4 of 7\), " r"and 5 more\."
    ):
        warn_past_half([4] * (NAMED + 5), 7, 100)


def test_a_refused_value_is_not_also_said_to_be_one_sided():
    # Column 1's two values are both above its estimate, but its bound is
    # refused, so the one-sided warning does not count it.
    from surpyval._bootstrap import percentile_interval

    draws = np.array(
        [[1.0, 5.0], [2.0, 6.0], [3.0, np.nan]] + [[2.5, np.nan]] * 2
    )
    with pytest.warns(UserWarning) as caught:
        percentile_interval(draws, 0.5, estimate=[2.0, 0.0], nan_skip=True)
    assert not [w for w in caught if "strictly on one side" in str(w.message)]


@pytest.mark.parametrize("bca", [False, True])
def test_the_recurrent_bootstrap_refuses_past_half_for_both_kinds(
    monkeypatch, bca
):
    # The recurrent fits' own interval (percentile and BCa), on resamples
    # given, not drawn: the second value is defined only where unit 9 is
    # drawn, and 4 of 7 resamples leave it out, more than half, so its
    # bound is refused (nan); the first, defined in every refit, is kept.
    from surpyval._bootstrap import Resampling
    from surpyval.recurrent.parametric._bounds import interval
    from surpyval.tests._helpers import script_resamples, without
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    x = np.arange(1.0, 11.0)

    class Fit:
        def __init__(self, counts):
            self.counts = np.asarray(counts)

    def g(fit):
        mean = np.repeat(x, fit.counts).mean()
        return np.array([mean, mean if fit.counts[9] else np.nan])

    rs = Resampling(np.ones(10), lambda r: Fit(r.counts))
    script_resamples(monkeypatch, without(9, 10, n_with=3, n_without=4))
    with pytest.warns(BootstrapRefitWarning) as caught:
        out = interval(
            rs, g, Fit(np.ones(10, int)), 0.1, "two-sided", 7, 0, bca
        )
    refusal = [
        str(w.message) for w in caught if "refused (nan)" in str(w.message)
    ]
    assert len(refusal) == 1
    assert "index 1 (4 of 7)" in refusal[0] and "method='lr'" in refusal[0]
    assert np.isfinite(out[0]).all() and np.isnan(out[1]).all()

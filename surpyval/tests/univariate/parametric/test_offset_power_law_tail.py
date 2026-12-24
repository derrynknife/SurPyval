"""Likelihood-ratio bounds of an offset model on left-truncated data whose
region runs on to a power law.

Past the entry a LogNormal with a large sigma, or a Weibull with a small
beta, is a power law, and that with a low offset an exponential decay. Where
the data allow it the region has no end there. The search read a crossing on
the way, with no warning.
"""

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

import surpyval as surv
from surpyval._likelihood_ratio.search import critical_value
from surpyval.tests._helpers import quietly
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    ExtendedLikelihoodRatio,
)

# 51 lives, some of them still running at 23.703
RUNNING = (
    "20.2133 22.4227 19.4469 20.8234 23.703 19.6703 22.521 22.3087 21.8178 "
    "21.5127 21.8882 20.802 20.7593 20.9995 23.703 23.703 20.5199 21.0355 "
    "20.6918 23.703 21.2849 23.703 20.7661 23.703 19.2841 20.2805 19.3857 "
    "20.2552 21.6188 23.6007 23.703 22.097 20.5659 23.703 22.1971 19.9919 "
    "23.1765 19.3959 23.3083 21.4558 23.703 23.703 23.703 23.703 21.8195 "
    "21.6809 23.0204 21.7313 23.703 23.703 20.9019"
)
# 60 failures
FAILED = (
    "10.173 8.953 5.837 15.191 6.7 9.507 9.3 10.626 12.779 12.977 10.199 "
    "7.249 8.764 8.416 7.96 9.121 6.004 6.427 11.898 5.931 9.587 8.529 "
    "8.265 7.669 12.481 19.715 7.517 10.01 7.353 12.106 8.564 9.003 11.293 "
    "6.669 9.922 7.698 6.958 6.029 8.163 16.277 5.803 8.619 10.144 20.148 "
    "8.375 6.494 11.14 6.171 10.382 9.465 9.803 10.543 8.462 15.098 6.502 "
    "11.773 5.878 7.05 7.822 9.241"
)

# 37 failures; 35 more units were still running at 41.4491
IMMUNE = (
    "16.8479 13.457 13.731 25.061 19.9267 13.3859 11.6952 11.0726 "
    "19.018 14.6247 17.3524 10.9925 13.0085 13.3649 16.2404 12.6248 "
    "11.3818 18.6979 28.1523 12.926 17.4287 12.1309 15.6572 24.0141 "
    "17.0201 28.969 20.8717 26.6831 13.4949 12.4877 21.3336 15.0968 "
    "13.518 12.5934 14.1553 14.1378 12.0452"
)


def _data(times, entry, end=np.inf):
    x = np.array(times.split(), dtype=float)
    return x, (x == end).astype(int), entry


RUNNING_DATA = _data(RUNNING, 19.19, 23.703)
FAILED_DATA = _data(FAILED, 5.697)
IMMUNE_DATA = _data(IMMUNE + " 41.4491" * 35, 10.81, 41.4491)


def _fit(dist, data, **options):
    x, c, entry = data
    return quietly(dist.fit, x, c=c, tl=entry, offset=True, **options)


def _of_the_limit(model, data):
    """The deviance of the best power law past the entry, over its offset:
    ``((t - g) / (entry - g)) ** -a``, with ``a`` in closed form."""
    x, c, entry = data
    failed = c == 0
    d = failed.sum()

    def neg_ll(log_gap):
        g = entry - np.exp(log_gap)
        logs = np.log1p((x - entry) / (entry - g))
        a = d / logs.sum()
        return d - d * np.log(a) + np.log((x - g)[failed]).sum()

    found = minimize_scalar(neg_ll, bounds=(-3.0, 14.0), method="bounded")
    return 2.0 * (found.fun - model.neg_ll())


def test_no_end_of_sigma_where_a_power_law_fits(monkeypatch):
    model = _fit(surv.LogNormal, FAILED_DATA)
    assert (
        _of_the_limit(model, FAILED_DATA)
        < critical_value(0.05, "two-sided") - 0.1
    )
    with pytest.warns(RuntimeWarning, match="has no upper end"):
        end = model.param_cb("sigma", alpha_ci=0.05, method="lr")[1]
    assert end == np.inf  # it was 404

    # and it is kept: asked again, it is not walked again
    def walked_again(*_):
        raise AssertionError("the side was walked again")

    monkeypatch.setattr(
        ExtendedLikelihoodRatio, "_lr_lower_side", walked_again
    )
    with pytest.warns(RuntimeWarning, match="has no upper end"):
        again = model.param_cb("sigma", alpha_ci=0.05, method="lr")[1]
    assert again == np.inf


@pytest.mark.parametrize("alpha_ci", [0.05, 0.01])
def test_no_end_of_sigma_with_lives_still_running(alpha_ci):
    model = _fit(surv.LogNormal, RUNNING_DATA)
    assert _of_the_limit(model, RUNNING_DATA) == pytest.approx(2.909, abs=2e-3)
    with pytest.warns(RuntimeWarning, match="has no upper end"):
        end = model.param_cb("sigma", alpha_ci=alpha_ci, method="lr")[1]
    assert end == np.inf


def test_an_end_before_the_power_law_is_kept():
    model = _fit(surv.LogNormal, RUNNING_DATA)
    end = quietly(model.param_cb, "sigma", alpha_ci=0.2, method="lr")[1]
    assert (
        _of_the_limit(model, RUNNING_DATA)
        > critical_value(0.2, "two-sided") + 1.0
    )
    assert end == pytest.approx(0.95338, abs=1e-5)


@pytest.mark.parametrize(
    "dist, side",
    [
        (surv.LogNormal, (2, 1.0, (30.0, 300.0), np.inf)),
        (surv.LogNormal, (1, -1.0, (-1e4, -1e6), -np.inf)),
        (surv.Weibull, (2, -1.0, (0.1, 0.03), 0.0)),
        (surv.Weibull, (1, -1.0, (1e-6, 1e-60), 0.0)),
    ],
    ids=["LogNormal-sigma", "LogNormal-mu", "Weibull-beta", "Weibull-alpha"],
)
def test_a_crossing_on_that_way_is_solved_again(dist, side):
    """Whatever the walk read out there: the profile is the power law's."""
    idx, direction, values, edge = side
    model = _fit(dist, RUNNING_DATA)
    searches = ExtendedLikelihoodRatio(model)
    limit = _of_the_limit(model, RUNNING_DATA)
    least = searches._lr_on_tail(idx, direction)
    for value in values:
        assert least(value) == pytest.approx(limit, abs=0.05)
    crit = limit + 0.5
    key = searches._lr_key(idx, crit, direction)
    assert searches._tail_side(idx, crit, direction, values[0]) == edge
    assert searches._lr_open[key][1] < crit
    # (and a crossing above the limit's deviance stays)
    crit = limit - 0.5
    assert searches._tail_side(idx, crit, direction, values[0]) == values[0]


def test_a_crossing_too_far_out_to_be_solved_is_no_end_either():
    """There the likelihood has no digits left: the profile levelled off,
    well below the critical value, before it."""
    searches = ExtendedLikelihoodRatio(_fit(surv.LogNormal, RUNNING_DATA))
    crit = critical_value(0.05, "two-sided")
    assert not searches._lr_on_tail(2, 1.0)(1e6) < crit
    assert searches._tail_side(2, crit, 1.0, 1e6) == np.inf
    at, deviance = searches._lr_open[searches._lr_key(2, crit, 1.0)]
    assert 1.0 < at < 1e6
    assert deviance == pytest.approx(2.909, abs=0.05)


def test_an_interrupted_call_leaves_no_false_end(monkeypatch):
    """The walk reads a crossing at 404: a call stopped while that is being
    checked is not to leave it for the next one as settled."""
    searches = ExtendedLikelihoodRatio(_fit(surv.LogNormal, FAILED_DATA))
    crit = critical_value(0.05, "two-sided")

    def stopped(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(ExtendedLikelihoodRatio, "_tail_side", stopped)
        with pytest.raises(KeyboardInterrupt):
            quietly(searches._lr_param_side, 2, crit, 1.0)
    assert quietly(searches._lr_param_side, 2, crit, 1.0) == np.inf
    assert searches._lr_key(2, crit, 1.0) in searches._lr_open


def test_a_check_stopped_anywhere_has_not_opened_the_side(monkeypatch):
    model = _fit(surv.LogNormal, RUNNING_DATA)
    crit = critical_value(0.05, "two-sided")
    solve = ExtendedLikelihoodRatio._lr_on_tail
    calls = []

    def stopping_at(last):
        def on_tail(self, idx, direction):
            least = solve(self, idx, direction)

            def counted(*args):
                calls.append(args)
                if len(calls) == last:
                    raise KeyboardInterrupt
                return least(*args)

            return counted

        return on_tail

    def check():
        calls.clear()
        searches = ExtendedLikelihoodRatio(model)
        try:
            return searches, searches._tail_side(2, crit, 1.0, 3000.0)
        except KeyboardInterrupt:
            return searches, None

    monkeypatch.setattr(ExtendedLikelihoodRatio, "_lr_on_tail", stopping_at(0))
    assert check()[1] == np.inf
    for last in range(1, len(calls) + 1):
        monkeypatch.setattr(
            ExtendedLikelihoodRatio, "_lr_on_tail", stopping_at(last)
        )
        searches, end = check()
        assert end is None
        assert not searches.__dict__.get("_lr_sides")
        assert not searches.__dict__.get("_lr_open")


def test_the_end_past_a_crossing_read_short_of_it():
    """20 lives, each with its own entry: the deviance goes on up to the
    power law's, 0.323, and is 0.242 at a shape of 0.1."""
    x = np.array(
        (
            "31.748 31.748 22.722 22.039 21.363 23.449 26.755 21.796 "
            "31.748 25.804 31.69 31.748 23.62 31.748 25.504 29.891 "
            "31.748 30.839 25.224 25.614 "
        ).split(),
        dtype=float,
    )
    entry = np.array(
        (
            "23.673 21.154 22.579 21.171 20.961 21.157 23.714 21.298 "
            "22.779 23.719 21.794 23.737 23.585 21.322 23.41 21.769 "
            "23.534 21.745 21.859 22.533 "
        ).split(),
        dtype=float,
    )
    model = _fit(surv.Weibull, (x, (x == 31.748).astype(int), entry))
    searches = ExtendedLikelihoodRatio(model)
    least = searches._lr_on_tail(2, -1.0)
    assert least(0.1) < 0.25 and least(0.025) > 0.3
    end = searches._tail_side(2, 0.28, -1.0, 0.1)
    assert 0.025 < end < 0.1
    assert least(end) == pytest.approx(0.28, abs=1e-5)
    assert searches._lr_key(2, 0.28, -1.0) not in searches.__dict__.get(
        "_lr_open", {}
    )


def test_a_weibull_that_a_power_law_fits_has_no_lower_end():
    model = _fit(surv.Weibull, RUNNING_DATA)
    assert _of_the_limit(model, RUNNING_DATA) < critical_value(
        0.05, "two-sided"
    )
    lower = quietly(model.param_cb, "beta", alpha_ci=0.05, method="lr")[0]
    assert lower == 0.0


def _of_the_limit_with_a_share(model, data):
    """That of the best power law with a share of immune units: past the
    entry the survival is ``(q + r ** -a) / (q + 1)``, with ``r`` the ratio
    of the times past the offset and ``q`` the odds of an immune unit
    against the survival at the entry."""
    x, c, entry = data
    failed = c == 0

    def neg_ll(v):
        gap = np.exp(v[0])
        a, q = gap * np.exp(v[1]), np.exp(v[2])
        logs = np.log1p((x - entry) / gap)
        ll = (v[1] - logs - a * logs)[failed].sum()
        ll += np.log(q + np.exp(-a * logs[~failed])).sum()
        return x.size * np.log1p(q) - ll

    rate = np.log(failed.sum() / (x - entry).sum())
    best = min(
        minimize(
            neg_ll,
            [gap, rate, odds],
            method="Nelder-Mead",
            options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-9},
        ).fun
        for gap in (-1.0, 1.0, 4.0)
        for odds in (-2.0, 1.0)
    )
    return 2.0 * (best - model.neg_ll())


@pytest.mark.parametrize("alpha_ci", [0.2, 0.01])
def test_no_end_of_sigma_with_a_limited_share(alpha_ci):
    model = _fit(surv.LogNormal, IMMUNE_DATA, lfp=True)
    limit = _of_the_limit_with_a_share(model, IMMUNE_DATA)
    assert limit == pytest.approx(0.6358, abs=1e-3)
    with pytest.warns(RuntimeWarning, match="has no upper end"):
        end = model.param_cb("sigma", alpha_ci=alpha_ci, method="lr")[1]
    # (it was 1.2639 at 80%, and at 99% the root finder's ValueError)
    assert end == np.inf


@pytest.mark.parametrize("value", [1.2639, 30.0, 1e4, 1e6])
def test_a_crossing_with_a_limited_share_is_solved_again(value):
    model = _fit(surv.LogNormal, IMMUNE_DATA, lfp=True)
    crit = critical_value(0.2, "two-sided")
    searches = ExtendedLikelihoodRatio(model)
    assert searches._tail_side(2, crit, 1.0, value) == np.inf
    deviance = searches._lr_open[searches._lr_key(2, crit, 1.0)][1]
    assert 0.63 < deviance < 0.75
    # (one below the limit's own deviance is left alone)
    assert searches._tail_side(2, 0.6, 1.0, value) == value

"""The ExpoWeibull's power-law limit, where it fits better than the fit
(#2083).

As ``beta`` grows with ``beta mu`` held, an ExpoWeibull's ``F`` tends to
``(x / b)**c`` up to ``b``. On some samples that limit is more likely than
any member near the fit: the search stops at a maximum on the near side of
the ridge between the two, which passes every local test. About one in ten
of the fits to 10 to 80 random units that said "verified" was such a one.

The likelihood-ratio bounds are measured from the limit. Where the fit is
outside the region (a level whose critical value is below the fit's own
deviance from the limit) a bound on a function took the value at the fit for
an end, or for both, in silence. It is searched for from inside the region
there now, with a warning (a parameter's is ``nan``, with one, as before).
Where the fit is inside, the search from it can miss a part of the region:
every bound says so. So does every bound of a fit that ran off to the limit,
where the search starts on the other side.

``bound_check`` measured from the fit and refitted members only: it called
right bounds "short", and "past".

The limit's likelihood is worked out here from its own formula.
"""

import re
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval import prior
from surpyval._likelihood_ratio.check import UNSETTLED
from surpyval.tests._helpers import searches_alone
from surpyval.univariate.parametric._function_check import (
    _Surface,
    coordinate,
)
from surpyval.utils.no_maximum import estimates_only, fit_anyway

#: 23 units, 7 of them censored: the limit is 0.4167 better
X = [6.53, 8.09, 11.62, 12.42, 4.04, 3.22, 6.46, 7.04, 15.44, 5.13, 9.69]
X += [10.66, 5.91, 20.42, 14.32, 20.62, 1.88, 2.96, 2.08, 7.42, 15.41]
X += [13.61, 8.67]
C = [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0]
#: 12 failures the limit fits 0.9477 better: a deviance of 1.8954, past the
#: critical value of an 80% bound (1.6424) and inside a 90% one's (2.7055)
OUTSIDE = [0.65, 1.33, 2.23, 3.78, 5.12, 6.78, 8.08, 8.91, 13.2, 17.49]
OUTSIDE += [24.67, 27.01]
#: 12 units, 3 of them censored: a deviance of 2.1846, and a fitted mean of
#: 38.87 where the limit's is 11.4
FAR_X = [30.46, 0.65, 18.54, 1.88, 11.47, 12.44, 3.11, 10.44, 1.33, 0.28]
FAR_X += [25.46, 3.31]
FAR_C = [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0]
#: 8 failures, a deviance of 1.1671: a search from the fit stops short
EIGHT = [20.86, 17.32, 11.2, 3.46, 4.8, 18.86, 10.16, 28.33]
#: 35 failures, a deviance of 1.8367: past the last one ``sf`` is 0 at the
#: limit, and not at the members next to it
PAST_THE_LAST = [15.91, 8.2, 14.97, 12.31, 17.07, 9.26, 6.74, 13.6, 18.96]
PAST_THE_LAST += [15.99, 10.73, 1.23, 8.44, 5.37, 3.93, 9.24, 2.92, 10.68]
PAST_THE_LAST += [7.58, 1.9, 16.27, 9.87, 10.74, 14.84, 8.8, 13.72, 3.8]
PAST_THE_LAST += [19.16, 1.39, 3.02, 15.48, 16.56, 15.44, 14.31, 6.28]
#: 12 failures close below their largest: the region of the 10% life ends
#: at the limit, on its upper side
AT_THE_LIMIT = [3.84, 5.96, 6.99, 8.48, 8.57, 9.24, 9.52, 9.97, 10.12]
AT_THE_LIMIT += [10.2, 10.24, 11.58]
#: 8 failures whose fit runs off to the limit
RAN_OFF = [14.58, 9.25, 6.87, 9.03, 8.61, 12.1, 13.78, 4.29]

INF = np.inf
#: Every kind of data the likelihood takes, and each on which the fit is
#: below the limit
KINDS = {
    "complete": dict(
        x=[16.3, 10.4, 5.8, 1.2, 7.8, 8.3, 1.0, 1.1, 20.1, 13.1, 4.8, 8.8]
    ),
    "right-censored": dict(x=X, c=C),
    "left-censored": dict(
        x=[11.2, 10.5, 10.7, 8.6, 15.5, 9.7, 8.8, 8.6, 15.6, 8.6, 10.9, 8.6],
        c=[0, 0, 0, -1, 0, 0, 0, -1, 0, -1, 0, -1],
    ),
    "interval-censored": dict(
        xl=[2.0, 6, 12, 4, 18, 12, 14, 4, 2, 18, 2, 6],
        xr=[4.0, 8, 14, 6, 20, 14, 16, 6, 4, 20, 4, 8],
    ),
    "counted": dict(
        x=[10.0, 16, 9.7, 17.9, 19.5, 4.1, 10.8, 14.2, 14.2, 17.1, 7, 10.5],
        n=[3, 1, 3, 3, 2, 1, 2, 2, 2, 1, 1, 2],
    ),
    "left-truncated": dict(
        x=[13.7, 14.8, 8.4, 9.5, 6, 7.1, 7.5, 12.7, 12.7, 7.7, 5.1, 7.5],
        tl=[2.7, 5.5, 1.1, 6, 2.2, 2.6, 3.4, 1.6, 2.7, 0.6, 1.1, 1.4],
    ),
    "right-truncated": dict(
        x=[3.5, 8.0, 12.0, 19.8, 13.7, 8.3, 14.5, 1.7, 17.5, 8.8, 8.9, 14.4],
        tr=[5.0, 12.3, 25.1, 50.8, 29.8, 11.6, 40.0, 2.5, 34.8, 19.9]
        + [15.8, 28.1],
    ),
    "with failures at 0": dict(
        x=[8.8, 18.1, 11.3, 13.3, 0, 8.5, 10.3, 11.6, 15.9, 18.6, 5.8, 14.3],
        zi=True,
    ),
}


def _fit(*args, **kwargs):
    """The fit and the warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.ExpoWeibull.fit(*args, **kwargs)
    return model, caught


def _quietly(*args, **kwargs):
    # (data whose fit runs off are proven to have no maximum and refused:
    # this is the fit that a bootstrap, say, makes all the same)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        return sp.ExpoWeibull.fit(*args, **kwargs)


def _limit_ll(c, b, rows, f0=0.0):
    """The log-likelihood of ``F(x) = (x / b)**c`` up to ``b``, with a share
    ``f0`` failed at 0, from its formula."""
    x = np.asarray(rows.get("x", rows.get("xl")), dtype=float)
    high = np.asarray(rows.get("xr", x), dtype=float)
    kind = np.asarray(rows.get("c", np.where(high > x, 2, 0)))
    n = np.asarray(rows.get("n", np.ones(x.size)))

    def F(t):
        inside = np.minimum(np.maximum(t, 0.0) / b, 1.0) ** c
        return np.where(t >= 0, f0 + (1 - f0) * inside, 0.0)

    with np.errstate(all="ignore"):
        density = np.log((1 - f0) * c / x) + c * np.log(x / b)
        each = np.select(
            [(kind == 0) & (x == 0), kind == 0, kind == 1, kind == -1],
            [
                np.log(f0),
                np.where(x <= b, density, -INF),
                np.log(1 - F(x)),
                np.log(F(x)),
            ],
            np.log(F(high) - F(x)),
        )
        if "tl" in rows:
            each = each - np.log(1 - F(np.asarray(rows["tl"], dtype=float)))
        if "tr" in rows:
            each = each - np.log(F(np.asarray(rows["tr"], dtype=float)))
    out = float(np.sum(n * each))
    return out if np.isfinite(out) else -INF


def _best_limit_ll(rows, f0=0.0):
    """Its best: with ``b`` at the longest time a unit is known to have
    lived, and past it."""
    x = np.asarray(rows.get("x", rows.get("xl")), dtype=float)
    lived = np.asarray(rows.get("c", np.zeros(x.size))) != -1
    last = float(x[lived].max())
    fits = [
        minimize(
            lambda v: -_limit_ll(np.exp(v[0]), last, rows, f0),
            [start],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11},
        )
        for start in (-0.5, 0.5, 1.5)
    ]
    fits += [
        minimize(
            lambda v: -_limit_ll(
                np.exp(v[0]), last * (1 + np.exp(v[1])), rows, f0
            ),
            [start, past],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 2000},
        )
        for start in (0.0, 1.0)
        for past in (-5.0, -2.0, 0.0)
    ]
    return -min(float(fit.fun) for fit in fits)


def _named(message):
    """``b``, ``c`` and the two log-likelihoods the warning gives."""
    found = re.search(
        r"\(b = (\S+), c = (\S+); log-likelihood (\S+) against (\S+)\)",
        message,
    )
    return [float(v) for v in found.groups()]


# -- the fit ------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_below_the_power_law_says_so(kind):
    rows = KINDS[kind]
    model, caught = _fit(**rows)
    assert model.maximum == "local maximum"
    assert len(caught) == 1 and caught[0].filename == __file__
    message = str(caught[0].message)
    assert message.startswith(
        "A local maximum: the ExpoWeibull likelihood is higher in its "
        "limit as beta grows and mu falls to 0, the power law"
    )
    f0 = float(model.f0) if rows.get("zi") else 0.0
    b, c, limit, fit = _named(message)
    best = _best_limit_ll(rows, f0)
    assert limit == pytest.approx(best, abs=2e-5)
    assert _limit_ll(c, b, rows, f0) == pytest.approx(best, abs=1e-4)
    assert fit == pytest.approx(-model.neg_ll(), abs=1e-5)
    assert best > fit + 1e-3


def test_the_estimates_are_those_of_the_search():
    # A maximum of the likelihood around it, 0.4167 below the limit
    model = _quietly(X, c=C)
    assert model.params == pytest.approx(
        [8.19036751, 1.27438457, 2.31133872], rel=1e-5
    )
    assert model.neg_ll() == pytest.approx(52.372511193, abs=1e-8)
    assert _best_limit_ll(KINDS["right-censored"]) == pytest.approx(
        -51.955810818, abs=1e-8
    )


def test_the_limits_end_is_past_the_last_time_where_units_are_running():
    # 5 of 16 units still running at 12: the end the limit is best at is
    # past them, and the likelihood is less there than the fit's by 0.13
    x = [1.4, 2.6, 4.3, 5.2, 6.4, 7.7, 8.3, 9.1, 9.9, 10.8, 11.6] + 5 * [12.0]
    c = 11 * [0] + 5 * [1]
    model, caught = _fit(x, c=c)
    limit = _best_limit_ll({"x": x, "c": c})
    assert (model.maximum == "local maximum") == (
        limit > -model.neg_ll() + 1e-6
    )
    at_the_last = max(
        _limit_ll(power, 12.0, {"x": x, "c": c})
        for power in np.linspace(0.5, 4, 50)
    )
    assert at_the_last == -INF and limit > -INF
    if caught:
        assert _named(str(caught[0].message))[0] > 12.0


@pytest.mark.parametrize("seed, size", [(1, 100), (2, 60), (3, 40)])
def test_a_true_maximum_is_silent_and_verified(seed, size):
    x = sp.ExpoWeibull.random(size, 10, 2, 3, random_state=seed)
    model, caught = _fit(x)
    assert _best_limit_ll({"x": x}) < -model.neg_ll() - 0.1
    assert model.maximum == "not proven"
    assert caught == []


@pytest.mark.parametrize("hr", [1.5, 2.0, 3.0])
def test_the_limit_is_compared_under_the_fits_hazard_ratio(hr):
    # Under a known hazard ratio of 2 the fit (-33.18695) is above the
    # limit (-33.34839), whose own is 1 - (1 - (x / b)**c)**2: it is not
    # compared with the limit without the ratio, which is above it
    # (-32.69871)
    x = [1.2, 6.7, 5.6, 14.2, 3.9, 2.1, 6.8, 2.3, 13.5, 15.4, 3.0, 3.8]
    model, caught = _fit(x, hr=hr)
    x = np.array(x)

    def nll(v):
        c, b = np.exp(v[0]), x.max() * (1 + np.exp(v[1]))
        F = (x / b) ** c
        return -float(np.sum(np.log(hr * (1 - F) ** (hr - 1) * c / x * F)))

    limit = -min(
        minimize(nll, [c, past], method="Nelder-Mead").fun
        for c in (0.0, 1.0)
        for past in (-4.0, -2.0, 0.0)
    )
    without = _best_limit_ll({"x": x})
    assert limit < -model.neg_ll() - 0.03 < without - 0.4
    assert model.maximum == "not proven" and caught == []


def test_a_hazard_ratio_below_one_is_left_alone():
    # The limit's density is infinite at its end there, so its likelihood
    # has no bound on any complete data
    model, caught = _fit(KINDS["complete"]["x"], hr=0.5)
    assert model.maximum == "not proven" and caught == []


def test_bootstrap_refits_skip_the_comparison(monkeypatch):
    # It changes only the warning and ``maximum``, which they do not use
    calls = []
    original = type(sp.ExpoWeibull)._power_law_limit

    def counting(self, *args):
        calls.append(1)
        return original(self, *args)

    monkeypatch.setattr(type(sp.ExpoWeibull), "_power_law_limit", counting)
    with estimates_only():
        refit = _quietly(X, c=C)
    assert calls == [] and refit.maximum == "not proven"
    model = _quietly(X, c=C)
    assert calls == [1] and model.maximum == "local maximum"
    np.testing.assert_array_equal(refit.params, model.params)


@pytest.mark.parametrize("censored, most", [(False, 20), (True, 80)])
def test_the_comparison_costs_a_few_evaluations(monkeypatch, censored, most):
    # On complete data the limit's best end is the largest life, which one
    # more evaluation confirms; and a limit well short of the fit is not
    # searched to the last digit. It took 226 and 124, more than the fit
    calls = []
    original = type(sp.ExpoWeibull)._power_law_limit

    def counting(self, neg_ll, *args):
        def counted(theta):
            calls.append(1)
            return neg_ll(theta)

        return original(self, counted, *args)

    monkeypatch.setattr(type(sp.ExpoWeibull), "_power_law_limit", counting)
    x = sp.Weibull.random(2000, 10, 1.5, random_state=3)
    end = 9.4 if censored else np.inf
    model, caught = _fit(np.minimum(x, end), c=(x > end).astype(int))
    assert model.maximum == "not proven" and caught == []
    assert 0 < len(calls) <= most


def test_nothing_that_a_verified_fit_allows_is_refused():
    # "No finite maximum", the state it had at first, refuses a diagnosis
    # and a prior, and a bootstrap bound says the estimate is meaningless
    model = _quietly(EIGHT)
    assert "local -- a simpler model that the family tends to" in repr(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.diagnose(n_boot=5, random_state=1)
        prior.from_model(model)
        model.quantile_cb(0.5)
        model.param_cb("beta")
    assert [str(w.message) for w in caught if "fit" in str(w.message)] == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.quantile_cb(0.5, method="bootstrap", n_boot=5, random_state=1)
    assert not any("meaningless" in str(w.message) for w in caught)
    assert sp.from_dict(model.to_dict()).maximum == "local maximum"


def test_a_fit_with_a_parameter_held_is_left_alone():
    # The limit cannot follow it
    model, caught = _fit(X, c=C, fixed={"mu": 2.3})
    assert model.maximum == "not proven" and caught == []


def test_fit_best_sets_it_aside():
    include = ["ExpoWeibull", "Weibull", "Gamma"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, table = sp.fit_best(X, c=C, include=include, return_table=True)
    row = table[table["model"] == "ExpoWeibull"].iloc[0]
    assert row["status"] == "set aside"
    assert model.dist.name != "ExpoWeibull"
    said = [str(w.message) for w in caught]
    assert any(
        "ExpoWeibull (its fit is a local maximum: a limit of it fits better"
        in m
        for m in said
    )


# -- the bounds ---------------------------------------------------------------


def _power_law_range(f, x, crit):
    """The least and the most of ``f(c, b)`` over the power laws whose
    likelihood on the complete ``x`` is within ``crit / 2`` of the best."""
    x = np.array(x, dtype=float)
    n, logs, last = x.size, np.log(x), x.max()

    def ll(c, b):
        return n * np.log(c) - n * c * np.log(b) + (c - 1) * logs.sum()

    best = n / np.sum(np.log(last / x))
    floor = ll(best, last) - crit / 2
    out = []
    for b in last * np.exp(np.r_[0.0, np.geomspace(1e-7, 1.0, 400)]):
        top = n / np.sum(np.log(b / x))
        if ll(top, b) < floor:
            break
        out += [
            f(brentq(lambda c: ll(c, b) - floor, *ends, xtol=1e-14), b)
            for ends in ((top / 50, top), (top, 50 * top))
        ]
    return [min(out), max(out)]


@pytest.mark.parametrize(
    "bound, function",
    [
        (
            lambda m, **a: m.cb(7.43, on="sf", **a),
            lambda c, b: 1 - (7.43 / b) ** c,
        ),
        (
            lambda m, **a: m.quantile_cb(0.1, **a),
            lambda c, b: b * 0.1 ** (1 / c),
        ),
        (lambda m, **a: m.mean_cb(**a), lambda c, b: b * c / (c + 1)),
    ],
    ids=["sf", "quantile", "mean"],
)
def test_a_level_that_leaves_the_fit_out_is_bounded_by_the_limit(
    bound, function
):
    # At 80% the bounds took the function at the fit for an end, with no
    # warning: 9.99309 to 9.99309 on the mean, for 8.43986 to 13.19533
    model = _quietly(OUTSIDE)
    want = _power_law_range(function, OUTSIDE, chi2.isf(0.2, 1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        both = bound(model, alpha_ci=0.2, method="lr")
        lower = bound(model, alpha_ci=0.1, bound="lower", method="lr")
        upper = bound(model, alpha_ci=0.1, bound="upper", method="lr")
    assert np.ravel(both) == pytest.approx(want, rel=1e-4)
    assert np.ravel(lower) == pytest.approx(want[:1], rel=1e-4)
    assert np.ravel(upper) == pytest.approx(want[1:], rel=1e-4)
    said = [str(w.message) for w in caught]
    assert len(said) == 3 and {w.filename for w in caught} == {__file__}
    for message in said:
        assert "is at a level that rejects the fit itself" in message
        assert "1.895, is above the critical value 1.642" in message


def _said(call):
    """The bound and the messages of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = call()
    return found, [str(w.message) for w in caught]


def test_a_level_that_leaves_the_fit_out_is_searched_from_inside():
    # The limit's own reliability just past the last failure is 0, and was
    # the upper bound: that of the members next to it (beta = 349 at the
    # most extreme) is 0.000291382, the extreme over a grid of the region
    model = _quietly(PAST_THE_LAST)
    ask = dict(alpha_ci=0.2, method="lr")
    sf, said = _said(lambda: model.cb(19.352, on="sf", bound="upper", **ask))
    assert float(sf) == pytest.approx(0.000291382, rel=1e-4)
    assert len(said) == 1 and "rejects the fit itself" in said[0]
    assert "can be short" not in said[0]
    Hf, _ = _said(lambda: model.cb(19.352, on="Hf", bound="lower", **ask))
    assert float(Hf) == pytest.approx(-np.log(0.000291382), rel=1e-4)


def test_an_infinite_end_there_is_kept():
    # Not taken for one that was not found
    model = _quietly(PAST_THE_LAST)
    ask = dict(alpha_ci=0.2, method="lr")
    ends, _ = _said(lambda: model.cb([19.352, 1000.0], on="Hf", **ask))
    assert ends[0, 0] < 9 and ends[0, 1] == INF
    assert ends[1].tolist() == [INF, INF]


def test_a_bound_need_not_hold_the_estimate_there():
    # The estimate of the mean is 38.87, and every model the level allows
    # has a mean below 15.2: ``bound_check`` said "wrong side"
    model = _quietly(FAR_X, c=FAR_C)
    with pytest.warns(RuntimeWarning, match="need not hold the value at"):
        check = model.bound_check(on="mean", alpha_ci=0.2)
    assert model.mean() > 38 and check.held[1] < 15.2
    assert check.status == ["agrees", "agrees"]


def test_a_level_that_holds_the_fit_is_bounded_from_the_limit():
    # The 95% bounds on the 10% life: the drop from the limit's
    # log-likelihood to the best with the life held there is 3.84146, over
    # a grid of every ExpoWeibull (a calculation of its own)
    model = _quietly(OUTSIDE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = model.quantile_cb(0.1, method="lr")
    assert found == pytest.approx([0.045849, 3.524078], rel=1e-4)
    # (shown to be the furthest: ``_shape_bounds``)
    assert not caught


def test_a_search_for_such_a_bound_says_it_can_be_short(monkeypatch):
    # The same bounds where they are searched for
    searches_alone(monkeypatch)
    model = _quietly(OUTSIDE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = model.quantile_cb(0.1, method="lr")
    assert found == pytest.approx([0.045849, 3.524078], rel=1e-4)
    assert len(caught) == 1 and caught[0].filename == __file__
    assert "can be short of the region's extreme" in str(caught[0].message)


@pytest.mark.parametrize(
    "bound, check",
    [
        (
            lambda m: m.quantile_cb(0.8, method="lr"),
            "bound_check(0.8, on='quantile', alpha_ci=0.05)",
        ),
        (
            lambda m: m.mean_cb(method="lr"),
            "bound_check(on='mean', alpha_ci=0.05)",
        ),
        (
            lambda m: m.cb(25.0, on="sf", method="lr"),
            "bound_check(25.0, on='sf', alpha_ci=0.05)",
        ),
        (
            lambda m: m.param_cb("beta", method="lr"),
            "bound_check('beta', alpha_ci=0.05)",
        ),
    ],
    ids=["quantile", "mean", "sf", "parameter"],
)
def test_a_bound_of_such_a_fit_says_how_to_check_it(bound, check, monkeypatch):
    searches_alone(monkeypatch)
    found, said = _said(lambda: bound(_quietly(EIGHT)))
    assert len(said) == 1 and np.isfinite(np.ravel(found)[0])
    assert "can be short of the region's extreme: a limit of the" in said[0]
    assert f"Check it with {check}" in said[0]


def test_the_check_finds_one_that_is_short(monkeypatch):
    # The 95% upper bound on the time by which 80% fail was 28.759 with no
    # warning. The region reaches 29.8758 (a grid of every ExpoWeibull),
    # and the bound does now, with nothing to say: it is shown to be the
    # furthest
    model = _quietly(EIGHT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        right = model.bound_check(0.8, on="quantile", values=[29.8, 29.9])
    assert right.status == ["agrees", "agrees", "inside", "outside"]
    bounds = _quietly(EIGHT).quantile_cb(0.8, method="lr")
    assert np.ravel(bounds)[1] == pytest.approx(29.8758, rel=1e-5)
    monkeypatch.setattr(
        type(model),
        "quantile_cb",
        lambda *a, **k: np.array([np.ravel(bounds)[0], 28.759]),
    )
    check = model.bound_check(0.8, on="quantile", values=[29.8, 29.9])
    assert check.status[:2] == ["agrees", "short"]
    assert check.status[2:] == ["inside, past the bound", "outside"]


@pytest.mark.parametrize(
    "rows",
    [KINDS["with failures at 0"], dict(x=X, c=C, hr=1.2)],
    ids=["failures at 0", "hazard ratio"],
)
def test_a_bound_measured_from_the_fit_says_so(rows):
    # These models' regions are measured from the fit, below the limit
    model = _quietly(**rows)
    assert model.maximum == "local maximum"
    for bound in (
        lambda: model.param_cb("alpha", method="lr"),
        lambda: model.cb(10.0, on="sf", method="lr"),
        lambda: model.quantile_cb(0.5, method="lr"),
    ):
        _, said = _said(bound)
        # Without AVX-512, on Python 3.11, the quantile's lower end stops at
        # 7.436 (7.33 to 7.36 elsewhere), and the check after says so as well
        others = [w for w in said if UNSETTLED not in w]
        assert len(others) == 1
        assert "can be too wide, or short of the region's" in others[0]


def test_another_familys_bound_there_says_it_can_be_short(monkeypatch):
    # A family with no start inside the region: without its own, a
    # GeneralizedF's lower bound is 0.299756, and the region reaches 0.295907
    monkeypatch.delattr(type(sp.GeneralizedF), "_lr_inside")
    rng = np.random.default_rng(5)
    x = np.round(np.exp(rng.laplace(1, 0.5, 25)), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GeneralizedF.fit(x)
    ask = dict(on="sf", alpha_ci=0.2, bound="lower", method="lr")
    _, said = _said(lambda: model.cb(3.3912, **ask))
    assert len(said) == 1 and "rejects the fit itself" in said[0]
    assert "starts at the fit, outside them, so it can be short" in said[0]


def test_a_limit_is_the_fits_to_name_only_where_it_does(monkeypatch):
    # An unverified fit's own warning does not name the limit
    searches_alone(monkeypatch)
    model = _quietly(EIGHT)
    model.maximum = "unverified"
    _, said = _said(lambda: model.quantile_cb(0.8, method="lr"))
    assert len(said) == 1
    assert "a limit of the family fits better, and the search" in said[0]


# -- a fit that ran off to the limit ------------------------------------------


@pytest.mark.parametrize(
    "bound, check",
    [
        (
            lambda m: m.quantile_cb(0.99, method="lr"),
            "bound_check(0.99, on='quantile', alpha_ci=0.05)",
        ),
        (
            lambda m: m.cb(16.554, on="sf", method="lr"),
            "bound_check(16.554, on='sf', alpha_ci=0.05)",
        ),
        (
            lambda m: m.cb(16.554, on="Hf", bound="lower", method="lr"),
            "bound_check(16.554, on='Hf', alpha_ci=0.05, bound='lower')",
        ),
        (
            lambda m: m.param_cb("alpha", method="lr"),
            "bound_check('alpha', alpha_ci=0.05)",
        ),
    ],
    ids=["quantile", "sf", "Hf", "parameter"],
)
def test_a_bound_of_a_fit_that_ran_off_says_it_can_be_short(
    bound, check, monkeypatch
):
    searches_alone(monkeypatch)
    model = _quietly(RAN_OFF)
    assert model.maximum == "no finite maximum"
    _, said = _said(lambda: bound(model))
    assert len(said) == 1
    assert "short of the region's extreme: the fit ran off to a" in said[0]
    assert f"Check it with {check}" in said[0]


def test_the_region_there_goes_far_past_the_limit():
    # The bounds on the 99% life were 14.43 and 16.42, and those on sf at
    # 16.554 both 0, in silence. This member is inside the 95% region.
    model = sp.ExpoWeibull.from_params([6.0, 1.3, 4.5])
    x = np.array(RAN_OFF)
    down = 2 * (_best_limit_ll({"x": x}) - np.sum(np.log(model.df(x))))
    assert down == pytest.approx(3.5957, abs=1e-3) and down < chi2.ppf(0.95, 1)
    assert model.qf(0.99) == pytest.approx(24.129, abs=1e-3)
    assert model.sf(16.554) == pytest.approx(0.1024, abs=1e-4)
    check = _quietly(RAN_OFF).bound_check(
        0.99, on="quantile", values=[24.129, 26.4, 26.6]
    )
    assert [s.split(",")[0] for s in check.status[2:]] == [
        "inside",
        "inside",
        "outside",
    ]


def test_the_check_of_an_upper_bound_of_0_says_how_to_look(monkeypatch):
    # Nothing can be held at sf = 0. The side was called open, "with nothing
    # past it to hold", which is so of a lower bound of 0 alone. (The bounds
    # are given: on some processors the search finds the end, 0.1175.)
    model = _quietly(RAN_OFF)
    ends = {"sf": [0.0, 0.0], "Hf": [np.inf, np.inf]}
    monkeypatch.setattr(
        model, "cb", lambda *a, on, **k: np.array(ends[on]), raising=False
    )
    check = model.bound_check(16.554, on="sf", values=[0.1, 0.12])
    assert list(check.held[:2]) == [0, 0]
    assert check.status == [
        "open",
        "not held",
        "inside, past the bound",
        "outside",
    ]
    assert check.agrees is False
    assert "hold values past it with values=" in check.verdicts[1]
    assert model.bound_check(16.554, on="Hf").status == ["not held", "open"]
    # Before the lives start it is 1 whatever the parameters are
    monkeypatch.undo()
    assert model.bound_check(0.0, on="sf").status == ["open", "open"]


@pytest.mark.parametrize("rows", [EIGHT, RAN_OFF], ids=["local", "ran off"])
def test_a_function_at_time_0_is_known(rows, monkeypatch):
    model = _quietly(rows)
    for on, value in (("sf", 1.0), ("ff", 0.0), ("Hf", 0.0)):
        found, said = _said(lambda: model.cb(0.0, on=on, method="lr"))
        assert list(np.ravel(found)) == [value, value] and said == []
    # (nor is there anything to say of a bound shown to be the furthest)
    _, said = _said(lambda: model.cb([0.0, 8.0], on="sf", method="lr"))
    assert said == []
    # A search says it once
    searches_alone(monkeypatch)
    _, said = _said(lambda: model.cb([0.0, 8.0], on="sf", method="lr"))
    assert len(said) == 1


def test_an_upper_bound_of_1_on_ff_cannot_be_short():
    # It is the most ff can be, as 0 is the least sf can be
    model = _quietly(RAN_OFF)
    for on in ("ff", "F"):
        found, said = _said(
            lambda: model.cb(20.0, on=on, bound="upper", method="lr")
        )
        assert float(found) == 1 and said == [], on
    # A lower bound of 1 is at the wrong end, and can be
    found, said = _said(lambda: model.cb(20.0, on="ff", method="lr"))
    assert found[1] == 1 and len(said) == 1


def test_only_the_power_law_is_named_so():
    # Towards the family's other limit (as ``mu`` grows, a Frechet) the
    # bounds are right, or a little short (#2084)
    assert sp.ExpoWeibull._lr_ran_off([1.0, 0.1, 1e6]) is None


# -- the check of a bound -----------------------------------------------------


def test_the_check_measures_from_the_limit():
    # Both were "short" (a function's) or "model not at a maximum" (a
    # parameter's): the drop from the fit is 3.008 where 3.841 is expected
    model = _quietly(X, c=C)
    check = model.bound_check("beta")
    assert check.status == ["agrees", "open"]
    check = model.bound_check(10.0, on="sf")
    assert check.status == ["agrees", "agrees"]
    assert check.drop == pytest.approx([3.841459, 3.841459], abs=1e-4)


def test_the_check_refits_the_limit_too():
    # The upper bound is where the limit has its own. A refit of members
    # stopped on the way to it, at a drop of 1.64935 for 1.64237: "past"
    model = _quietly(AT_THE_LIMIT)
    check = model.bound_check(0.1, on="quantile", alpha_ci=0.2)
    assert check.status == ["agrees", "agrees"]
    assert check.held == pytest.approx([3.8806, 6.88313], rel=1e-4)


def test_the_check_says_a_bound_short_of_the_limits_is(monkeypatch):
    # At 80% the bounds ended on the piece of the region round the fit,
    # 3.466 to 5.352, until they went on over the limit's, which overlaps
    # it (#2091): it alone allows 2.103 to 5.563
    model = _quietly(X, c=C)
    ask = dict(on="quantile", alpha_ci=0.2)
    right = model.bound_check(0.1, **ask)
    assert right.held == pytest.approx([2.10298, 5.56285], rel=1e-5)
    assert right.status == ["agrees", "agrees"]
    monkeypatch.setattr(
        type(model), "quantile_cb", lambda *a, **k: np.array([3.466, 5.352])
    )
    check = model.bound_check(0.1, values=[2.2, 5.5], **ask)
    assert check.status[:2] == ["short", "short"]
    assert check.status[2:] == 2 * ["inside, past the bound"]


def test_a_curvature_that_cannot_be_taken_gives_no_more_starts():
    # The check of a function stopped with numpy's "Eigenvalues did not
    # converge" where the likelihood ends at the fit
    surface = _Surface(
        lambda theta: float(theta[0] ** 2) if theta[0] <= 1.0 else np.nan,
        np.array([1.0, 2.0]),
        [coordinate(0, -INF, INF), coordinate(1, 0.0, INF)],
    )
    surface.curvature = lambda f, z: np.full((z.size, z.size), np.nan)
    assert list(surface.around((1.0, 4.0))) == []


def test_the_law_is_not_fitted_with_its_end_on_a_censored_life(monkeypatch):
    # A life censored at the end of the power law has a probability of 0
    # there, whatever the exponent: the fit went through every search the
    # fitter has, 3 to 7 s, and was never of use
    ends = []
    fitted = type(sp.Beta4)._fit_from_surpyval_data

    def fit(self, data, *args, **kwargs):
        ends.append("b" in kwargs["fixed"])
        return fitted(self, data, *args, **kwargs)

    x = [2.1, 3.4, 4.0, 5.2, 6.1, 7.7, 9.0]
    seen = sp.ExpoWeibull.fit(x)._lr_searches()
    censored = sp.ExpoWeibull.fit(x, c=[0] * 6 + [1])._lr_searches()
    monkeypatch.setattr(type(sp.Beta4), "_fit_from_surpyval_data", fit)
    seen._lr_limit_fits()
    assert ends == [True, False]
    ends.clear()
    censored._lr_limit_fits()
    assert ends == [False]

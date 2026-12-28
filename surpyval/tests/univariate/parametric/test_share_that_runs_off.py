"""A fit with a limited share, and a cure regression that starts from one, on
units found failed or still running, seen through windows. A search on which a
parameter ran off that is more likely than an answer that passed its checks is
told of, and where one time explains every failure a fit is given only above
the best share that fails at one time; else it is refused, as it was."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._edge_laws import one_step
from surpyval.univariate.parametric._fit_inputs import best_step
from surpyval.univariate.parametric._maximum_exists import failure_ranges
from surpyval.univariate.parametric.fitters.ordinary_peak import (
    is_ordinary_peak,
)
from surpyval.univariate.parametric.optimised_fit import _kept_below
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: Every fourth unit is still running, the others were found failed
INF = np.inf
STATE = [1, -1, -1, -1] * 6

#: ``x``, ``Z``, the entry ages and the log-likelihood that is reached from
#: the start in the latency's own fit
# fmt: off
CURES = {
    "LogNormal, left one": (
        sp.LogNormal,
        [13.0, 9.1, 8.3, 8.4, 6.0, 3.8, 6.9, 5.9, 6.9, 7.8, 4.3,
            6.5, 8.4, 3.1, 16.7, 12.0, 8.6, 5.7, 6.3, 10.2, 3.7,
            15.5, 7.3, 21.5],
        [-0.3, -1.2, -0.5, 0.6, 0.4, -0.5, -0.1, 0.3, 0.6, -0.7,
            -0.4, 0.3, -1.0, 0.7, -0.9, 0.8, -1.2, -0.5, 0.2, 0.1,
            1.3, -1.3, 0.7, 0.9],
        0.4,
        -11.39583,
    ),
    "LogNormal, left own": (
        sp.LogNormal,
        [13.0, 9.1, 8.3, 8.4, 6.0, 3.8, 6.9, 5.9, 6.9, 7.8, 4.3,
            6.5, 8.4, 3.1, 16.7, 12.0, 8.6, 5.7, 6.3, 10.2, 3.7,
            15.5, 7.3, 21.5],
        [-0.3, -1.2, -0.5, 0.6, 0.4, -0.5, -0.1, 0.3, 0.6, -0.7,
            -0.4, 0.3, -1.0, 0.7, -0.9, 0.8, -1.2, -0.5, 0.2, 0.1,
            1.3, -1.3, 0.7, 0.9],
        [1.1, 0.8, 0.7, 0.7, 0.5, 0.2, 0.5, 0.4, 0.5, 0.6, 0.3,
            0.5, 0.7, 0.2, 1.5, 1.0, 0.7, 0.4, 0.5, 0.9, 0.2, 1.4,
            0.6, 2.0],
        -12.86974,
    ),
    "Gamma, left some": (
        sp.Gamma,
        [1.9, 7.4, 5.1, 14.6, 7.0, 13.0, 11.6, 7.8, 7.4, 8.7, 14.3,
            12.7, 8.6, 11.0, 6.0, 6.2, 4.9, 5.7, 19.5, 3.2, 9.7,
            13.3, 16.1, 11.0],
        [0.9, 0.5, 0.7, -0.3, -0.8, 1.5, 1.2, 0.0, 0.4, -0.0, -1.0,
            2.3, 0.6, 0.5, 1.5, 0.1, 0.4, 0.3, -0.7, -2.2, 0.9,
            -0.5, 1.5, -0.6],
        [-INF, 0.6, 0.4, 1.3, -INF, 1.1, 1.0, 0.6, -INF, 0.7, 1.3,
            1.1, -INF, 0.9, 0.4, 0.5, -INF, 0.4, 1.8, 0.2, -INF,
            1.2, 1.5, 1.0],
        -11.48269,
    ),
    "LogLogistic, left own": (
        sp.LogLogistic,
        [3.6, 4.8, 12.8, 6.5, 4.4, 19.9, 4.0, 4.6, 16.5, 9.3, 8.2,
            7.1, 14.8, 18.6, 23.5, 4.4, 9.7, 10.7, 15.1, 14.6,
            10.0, 10.3, 2.6, 5.4],
        [0.5, 1.1, 0.5, 0.6, -0.6, -1.1, -0.2, 0.8, 2.9, 0.2, 0.3,
            -1.1, -0.8, -2.2, 0.0, -1.8, -0.2, -0.8, -0.5, -0.1,
            -0.1, 2.8, 1.1, 0.9],
        [0.2, 0.3, 1.1, 0.5, 0.3, 1.8, 0.3, 0.3, 1.5, 0.8, 0.7,
            0.6, 1.3, 1.7, 2.2, 0.3, 0.8, 0.9, 1.4, 1.3, 0.9, 0.9,
            0.1, 0.4],
        -11.91159,
    ),
    "Weibull, left own": (
        sp.Weibull,
        [5.6, 15.4, 4.9, 9.0, 4.1, 2.5, 6.3, 17.0, 8.2, 9.6, 9.3,
            10.1, 3.7, 3.7, 16.4, 4.0, 4.1, 3.4, 6.6, 1.9, 9.9,
            7.7, 3.8, 5.2],
        [1.0, -0.3, 1.0, 0.7, 1.1, -1.2, -0.2, 1.8, 1.1, -0.8,
            -1.1, 0.0, 0.2, 0.1, 0.1, 0.7, -0.5, -0.9, 1.0, -0.6,
            -0.7, 0.2, 1.4, 2.0],
        [0.4, 1.4, 0.3, 0.8, 0.3, 0.1, 0.5, 1.6, 0.7, 0.8, 0.8,
            0.9, 0.2, 0.2, 1.5, 0.3, 0.3, 0.2, 0.5, 0.0, 0.8, 0.6,
            0.2, 0.4],
        -12.96439,
    ),
}
GOMPERTZ = [
    4.4, 7.5, 26.3, 3.1, 7.1, 3.2, 11.0, 7.7, 13.2, 7.9, 4.8, 27.3, 10.3,
    13.0, 6.4, 14.7, 7.8, 2.6, 8.3, 4.1, 0.6, 15.9, 13.8, 17.1,
]
ENTRY = [
    -INF, 0.6, 2.5, 0.2, -INF, 0.2, 1.0, 0.6, -INF, 0.6, 0.3, 2.6, -INF,
    1.1, 0.5, 1.3, -INF, 0.1, 0.7, 0.3, -INF, 1.4, 1.2, 1.6,
]
# fmt: on


def quietly(fit, *args, **kwargs):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        return fit(*args, **kwargs), [str(w.message) for w in said]


@pytest.mark.parametrize("name", CURES)
def test_a_cure_fit_does_not_start_where_the_share_ran_off(name):
    """These were lower by 0.46 to 0.76: the start was a law with a limited
    share that one time explains."""
    latency, x, z, entry, reached = CURES[name]
    model, _ = quietly(
        sp.MixtureCure(latency).fit, x, np.c_[z], c=STATE, tl=entry
    )
    assert -model.neg_ll() > reached - 1e-3


def test_a_peak_below_a_search_that_ran_off_says_so():
    """It was "not proven", without a word, below the other search."""
    model, said = quietly(
        sp.Gompertz.fit, GOMPERTZ, c=STATE, tl=ENTRY, lfp=True
    )
    assert model.maximum == "local maximum"
    assert len(said) == 1 and said[0].startswith("A local maximum: ")
    assert "is higher where shape runs off" in said[0]
    assert "against -14.04451), with no maximum found there" in said[0]
    # (an ordinary peak: the fit without a share, which it is as good as)
    whole, _ = quietly(sp.Gompertz.fit, GOMPERTZ, c=STATE, tl=ENTRY)
    assert model.neg_ll() == pytest.approx(whole.neg_ll(), abs=1e-6)


def test_only_an_ordinary_peak_is_kept_below_one():
    model, _ = quietly(sp.Gompertz.fit, GOMPERTZ, c=STATE, tl=ENTRY, lfp=True)
    found = {
        "params": np.array(model.params),
        "lfp_p": model.lfp_p,
        "_neg_ll": model._neg_ll,
    }
    higher = {"_neg_ll": model._neg_ll - 2, "_runaway": ["shape"]}
    assert _kept_below(model, found, higher)
    assert found["_ran_off_above"] == (2 - model._neg_ll, ["shape"])
    # beside the peak the likelihood is no peak's: the more likely is kept
    beside = {**found, "params": found["params"] * [1.0, 1.2]}
    beside.pop("_ran_off_above")
    assert not _kept_below(model, beside, higher)
    # nor is a search that ran off and is less likely heard
    lower = {"_neg_ll": model._neg_ll + 1, "_runaway": ["shape"]}
    assert _kept_below(model, beside, lower) and "_ran_off_above" not in beside


# -- a share that fails at one time -------------------------------------------


def _steps(x, c, tl, tr):
    """The best of the steps, by trying: a share ``w`` from one of the ages
    on, a part of it by the age itself, of rows whose windows have no upper
    end."""
    w = np.linspace(0.0025, 0.9975, 399)[:, None, None]
    part = np.linspace(0.0, 1.0, 401)[:, None]
    low, high = np.where(c == 1, x, tl), np.where(c == 1, tr, x)
    best = -INF
    for age in np.unique(np.r_[x, tl[np.isfinite(tl)]]):

        def failed(t):
            by = np.where(t > age, w, np.where(t == age, w * part, 0.0))
            return np.where(t == INF, 1.0, by)

        chance = failed(high) - failed(low)
        seen = failed(tr) - failed(tl)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.log(chance / seen).sum(axis=-1)
        best = max(best, np.nanmax(value))
    return best


@pytest.mark.parametrize("seed", range(6))
def test_the_best_step(seed):
    r = np.random.default_rng([20261227, 5, seed])
    x, c = r.integers(3, 9, 9) * 1.0, r.choice([-1, 1], 9)
    c[x == x.min()] = 1
    entry = np.where(r.random(9) < 0.4, x.min() - 1, -INF)
    data = sp.SurpyvalData(x, c=c, tl=entry)
    by_hand = _steps(x, c, entry, np.full(9, INF))
    assert best_step(data) == pytest.approx(by_hand, abs=1e-3)


def test_a_window_with_an_end_can_make_every_row_certain():
    """A law gathered before the entry is next to the entry in a window that
    ends, whatever the share: with a small share every row here is certain."""
    data = sp.SurpyvalData(
        [4, 5, 7], c=[-1, -1, 1], tl=[2, 3, -INF], tr=[9, 9, INF]
    )
    assert best_step(data) == 0
    assert best_step(sp.SurpyvalData([4, 5, 7], c=[-1, -1, 1])) == (
        pytest.approx(np.log(4 / 27))
    )


REFUSED = r"a single failure time \(any time .* is consistent with every"


def test_no_silent_fit_below_a_share_that_fails_at_one_time():
    """-13.52, "not proven", where a share of 0.78 that fails at one time has
    -12.04. It was refused, and is again."""
    latency, x, _, entry, _ = CURES["LogLogistic, left own"]
    ask = dict(c=STATE, tl=entry, lfp=True)
    with pytest.raises(NoFiniteMaximumError, match=REFUSED):
        latency.fit(x, **ask)


def test_what_no_fit_can_beat_is_refused_before_the_search(monkeypatch):
    """A Beta took 150 seconds, and ended at parameters of 0."""

    def never(*args, **kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr(type(sp.Beta), "_fit_numerically", never)
    with pytest.raises(NoFiniteMaximumError, match=REFUSED):
        sp.Beta.fit(
            [0.4, 0.5, 0.45, 0.7],
            c=[-1, -1, -1, 1],
            tl=[0.02, 0.03, 0.01, -INF],
            tr=[0.9, 0.8, 0.9, INF],
            lfp=True,
        )


def test_a_fit_above_every_share_that_fails_at_one_time_is_given():
    """Units still running at first and found failed later on: a law that
    tells them apart is better than one time, and was refused."""
    x, c = [5, 7, 9, 12, 15, 20, 30], [1, -1, 1, -1, -1, 1, 1]
    n = [9, 1, 8, 4, 6, 3, 2]
    model, said = quietly(sp.Weibull.fit, x, c=c, n=n, tl=0.5, lfp=True)
    step = best_step(sp.SurpyvalData(x, c=c, n=n, tl=0.5))
    assert -model.neg_ll() > step + 0.5 and said == []


@pytest.mark.parametrize("entry", [None, 0.4])
def test_a_fit_below_a_share_that_fails_at_one_age_says_so(entry):
    """An InverseGaussian gathers at an age too, but was never refused: it was
    "not proven", more than 1 below."""
    x = [
        5.9,
        6.3,
        7.9,
        32.6,
        2.3,
        7.7,
        8.5,
        4.5,
        11.3,
        11.9,
        4.8,
        17.1,
        4.3,
        7.3,
        5.4,
        10.3,
        5.9,
        7.6,
        5.5,
        7.2,
        12.3,
        10.6,
        20.2,
        7.8,
    ]
    ask = dict(c=STATE) if entry is None else dict(c=STATE, tl=entry)
    model, said = quietly(sp.InverseGaussian.fit, x, lfp=True, **ask)
    data = sp.SurpyvalData(x, **ask)
    step = best_step(data)
    assert -model.neg_ll() < step - 1 and model.maximum == "local maximum"
    assert len(said) == 1
    assert "a share of the units fails at one age" in said[0]
    # members come as near to it as one likes
    age = min(a for a, state in zip(x, STATE) if state == -1) - 0.01
    near = max(
        -sp.InverseGaussian._neg_ll_func(data, age, 1e9, 0.0, 0.0, share)
        for share in np.linspace(0.5, 0.99, 491)
    )
    assert near == pytest.approx(step, abs=1e-3)


#: Units found failed and others running at one and the same age, with the
#: log-likelihood of the best law that is split there
SPLIT = {
    "Weibull": (
        dict(
            x=[4, 4, 5, 6, 7, 13, 13],
            c=[-1, 1, -1, 1, 1, -1, 1],
            n=[1, 5, 5, 10, 5, 5, 1],
            tl=[2, 0, 2.5, 0, 0, 0, 6.5],
        ),
        -19.5287,
    ),
    "Logistic": (
        dict(
            x=[10, 11, 11, 12, 12, 14, 14],
            c=[1, -1, 1, -1, 1, -1, 1],
            n=[5, 1, 20, 5, 20, 1, 1],
            tl=[-INF, 5.5, 5.5, -INF, -INF, -INF, 7],
        ),
        -18.3224,
    ),
    "InverseGaussian": (
        dict(x=[5, 5, 6, 9], c=[-1, 1, -1, -1], n=[10, 5, 20, 5], tl=1),
        -9.5477,
    ),
}


@pytest.mark.parametrize("name", SPLIT)
def test_a_law_can_be_split_at_an_age_of_the_data(name):
    """A step on an age has a part of its share before it. The first two fits
    were given 0.6 and 0.9 below such a law, the third 5.5, without a word."""
    rows, split = SPLIT[name]
    assert best_step(sp.SurpyvalData(**rows)) == pytest.approx(split, abs=1e-4)
    if name == "InverseGaussian":
        model, said = quietly(sp.InverseGaussian.fit, lfp=True, **rows)
        assert model.maximum == "local maximum" and len(said) == 1
        return
    with pytest.raises(NoFiniteMaximumError, match=REFUSED):
        getattr(sp, name).fit(lfp=True, **rows)


def test_a_member_comes_near_to_the_split_law():
    rows, split = SPLIT["Weibull"]
    data, beta = sp.SurpyvalData(**rows), 1e4
    near = max(
        -sp.Weibull._neg_ll_func(
            data, 4 / (-np.log1p(-part)) ** (1 / beta), beta, 0.0, 0.0, share
        )
        for part in np.linspace(0.02, 0.98, 49)
        for share in np.linspace(0.02, 0.98, 49)
    )
    assert near == pytest.approx(split, abs=1e-4)


def test_rows_at_the_age_of_the_step_by_counting():
    """12 looked at by 5, 3 of them failed; 8 by 9, 6 of them failed: of a
    law gathered at 5 a quarter fails by it, and three quarters in the end."""
    data = sp.SurpyvalData([5, 5, 9, 9], c=[-1, 1, -1, 1], n=[3, 9, 6, 2])
    by_hand = 3 * np.log(1 / 4) + 9 * np.log(3 / 4)
    by_hand += 6 * np.log(3 / 4) + 2 * np.log(1 / 4)
    assert best_step(data) == pytest.approx(by_hand, abs=1e-6)


def test_the_best_step_without_windows_is_the_one_in_closed_form():
    r = np.random.default_rng([20261227, 8])
    seen = 0
    for _ in range(150):
        size = int(r.integers(2, 7))
        x, c = r.integers(3, 8, size) * 1.0, r.choice([-1, 1], size)
        if np.all(c == c[0]):
            continue
        data = sp.SurpyvalData(x, c=c, n=r.integers(1, 9, size))
        step = one_step(failure_ranges(sp.Gamma, data), 1e-12)
        by_ages = -INF if step is None else step.log_likelihood
        assert best_step(data) == pytest.approx(by_ages, abs=1e-7)
        seen += np.isfinite(by_ages)
    assert seen > 50


def test_the_best_step_counts_the_weights():
    """As the likelihood does: scaled to sum to the units."""
    rows = dict(x=[5, 7, 9, 12, 15, 20, 30], c=[1, -1, 1, -1, -1, 1, 1])
    counts = [9, 1, 8, 4, 6, 3, 2]
    by_count = best_step(sp.SurpyvalData(**rows, n=counts, tl=0.5))
    weighted = best_step(sp.SurpyvalData(**rows, w=counts, tl=0.5))
    assert weighted == pytest.approx(by_count * 7 / 33, abs=1e-9)
    assert weighted == pytest.approx(-3.511, abs=1e-3)


#: Weights, and entries of their own: the Gamma gathers, just above -8.2307
WEIGHTED = dict(
    x=[16.6, 14.6, 21, 15.7, 20.1, 12, 19.1, 5.9, 20.8, 13, 8.2, 5.4]
    + [19.8, 1.6, 15.3, 23.6, 16, 27.4, 15.2, 20.8, 10.9, 4.8, 14.1, 11.4],
    c=[1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1]
    + [1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1],
    tl=[4.98, -INF, -INF, -INF, -INF, 3.6, -INF, -INF, -INF, -INF, -INF, 1.62]
    + [5.94, 0.48, 4.59, 7.08, -INF, 8.22, -INF, 6.24, -INF, 1.44, -INF, 3.42],
    w=[1.98, 2.98, 0.66, 0.95, 1.27, 0.67, 1.7, 0.89, 2.57, 1.87, 1.47, 1.6]
    + [0.96, 2.89, 0.94, 1.49, 1.78, 1.9, 0.24, 1.55, 2.32, 2.14, 2.8, 2.22],
)
#: The ExpoWeibull runs to a power law that stops at an age, above every step
TO_A_POWER_LAW = dict(
    x=[13.7, 18.5, 27.9, 11.5, 26.6, 10.8, 22.2, 2.8, 19.3, 12.9, 4.9, 34.5]
    + [4.3, 11.4, 16, 17.7, 15.7, 6.8, 18.3, 17.2, 3.4, 7.1, 4.7, 10.3],
    c=[-1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1]
    + [1, 1, 1, -1, -1, 1, -1, -1, 1, -1, 1, -1],
    tl=0.04,
)


@pytest.mark.parametrize(
    "dist, rows", [(sp.Gamma, WEIGHTED), (sp.ExpoWeibull, TO_A_POWER_LAW)]
)
def test_a_fit_on_its_way_to_a_limit_is_not_given(dist, rows):
    """Both were "not proven", without a word."""
    with pytest.raises(NoFiniteMaximumError, match=REFUSED):
        dist.fit(lfp=True, **rows)


#: Units found failed between two looks, some still running
LOOKED_AT = dict(
    x=[[15, 18], [11, 14], [11, 14], [13, 16], [12, 15], [23, 23]]
    + [[18.4, 18.4], [15, 18], [5, 8], [14, 17], [7, 10], [6, 9]],
    c=[2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2],
    tl=[-INF, 3.3, 3.3, -INF, -INF, 6.9, 5.52, -INF, -INF, -INF, 2.1, 1.8],
    tr=[INF, 25.9, 33.2, 24.1, INF, INF, INF, 32.5, INF, 42.1, 16.5, 21.3],
)


def test_no_search_from_a_share_of_1_where_none_is_near(monkeypatch):
    """It took 23 seconds, to the peak that the first two had found in a
    tenth of one."""
    gompertz, starts = type(sp.Gompertz), []
    search = gompertz._fit_numerically

    def kept(self, *args, **kwargs):
        # (a start of the shape, the rate and the share)
        starts.extend(
            a[-1] for a in args if type(a) is np.ndarray and a.shape == (3,)
        )
        return search(self, *args, **kwargs)

    monkeypatch.setattr(gompertz, "_fit_numerically", kept)
    model, _ = quietly(sp.Gompertz.fit, lfp=True, **LOOKED_AT)
    assert starts and max(starts) < 0.9 and 0.5 < model.lfp_p < 0.7
    whole = sp.Gompertz._lfp_whole_start(sp.SurpyvalData(**LOOKED_AT))
    peak = {
        "params": model.params,
        "lfp_p": model.lfp_p,
        "_verified": True,
    }
    asked = sp.Gompertz._leads_back, model.surv_data, whole
    assert asked[0](*asked[1:], peak)
    # but from a search that ran off, or that did not arrive, it is made
    assert not asked[0](*asked[1:], {**peak, "_runaway": ["rate"]})
    assert not asked[0](*asked[1:], {**peak, "_verified": False})
    off = {**peak, "params": model.params * [1.0, 1.5]}
    assert not asked[0](*asked[1:], off)


#: The Gamma's shape runs to 0 as the share goes to 1
SHAPE_TO_0 = dict(
    x=[16.6, 14.6, 21, 15.7, 20.1, 12, 19.1, 5.9, 20.8, 13, 8.2, 5.4]
    + [19.8, 1.6, 15.3, 23.6, 16, 27.4, 15.2, 20.8, 10.9, 4.8, 14.1, 11.4],
    c=[1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1]
    + [1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1],
    tl=[4.98, 4.38, 6.3, 4.71, 6.03, 3.6, 5.73, 1.77, 6.24, 3.9, 2.46, 1.62]
    + [5.94, 0.48, 4.59, 7.08, 4.8, 8.22, 4.56, 6.24, 3.27, 1.44, 4.23, 3.42],
)


def test_a_shape_that_runs_to_0_as_the_share_goes_to_1_is_not_given():
    """It was "not proven", without a word: with the share held, the shape
    alone looks like a peak."""
    with pytest.raises(NoFiniteMaximumError, match=REFUSED):
        sp.Gamma.fit(lfp=True, **SHAPE_TO_0)
    # a tenth of the shape, and of the share that never fails, is as likely
    data = sp.SurpyvalData(**SHAPE_TO_0)
    params, never = np.array([9.54138177e-07, 0.254187093]), 2.189456392e-07
    at, further = (
        sp.Gamma._neg_ll_func(
            data, params[0] * k, params[1], 0, 0, 1 - k * never
        )
        for k in (1.0, 0.1)
    )
    assert further < at
    assert not is_ordinary_peak(sp.Gamma, data, params, 0.0, 1 - never, 1.0)


#: Every unit in a window that ends: at 6.1, 9.1 and 12.1, how many were
#: found failed, and how many still running
SEEN = {(6.1, -1): 3, (6.1, 1): 8, (9.1, -1): 18, (12.1, 1): 11}


def test_the_warning_of_a_rate_that_falls_to_0_is_kept():
    """The search from a share next to 1 ended closer to the limit, and with
    nothing left between them the warning was lost."""
    x, c = np.array([row for row, n in SEEN.items() for _ in range(n)]).T
    model, told = quietly(
        sp.Gompertz.fit, x, c=c.astype(int), tl=0.04, tr=14.52, lfp=True
    )
    assert model.maximum == "local maximum"
    assert any("in its limit as the rate falls to 0" in str(w) for w in told)


def test_a_law_of_the_users_own_takes_a_limited_share():
    # (its own answer to where its mass can gather took no ``chances``)
    own = sp.CustomDistribution(
        "ShareOfMyOwn",
        lambda x, a, b: (x / a) ** b,
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    rows = {"x": [3, 4, 5, 6, 7, 20, 20, 20], "c": [0] * 5 + [1] * 3}
    model, _ = quietly(own.fit, lfp=True, **rows)
    ours, _ = quietly(sp.Weibull.fit, lfp=True, **rows)
    np.testing.assert_allclose(model.neg_ll(), ours.neg_ll(), rtol=1e-8)

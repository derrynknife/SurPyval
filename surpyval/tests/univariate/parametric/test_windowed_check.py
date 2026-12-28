"""What a model fitted to truncated data says of its best answer: the quick
answer, the slower proof, and a limited share that cancels."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult

import surpyval as sp
from surpyval.tests.utils.test_maximum_check import Halved
from surpyval.univariate.parametric._maximum_exists import (
    limit_to_beat,
    read_data,
)
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from surpyval.univariate.parametric.fitters import mle
from surpyval.univariate.parametric.fitters import windowed_check as wc
from surpyval.univariate.parametric.fitters import windowed_natural as wn
from surpyval.univariate.parametric.fitters import windowed_proof as wp
from surpyval.univariate.parametric.fitters.share_proof import (
    split_zeros,
    zero_share,
)
from surpyval.univariate.parametric.fitters.windowed_gompertz import on_its_way
from surpyval.univariate.parametric.fitters.windowed_proof import (
    check_fit_with_zeros,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

INF = np.inf
LATE = {"x": [4, 7, 9, 12, 15], "tl": [0, 2, 2, 3, 5]}


def quietly(dist, **data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(**data)


@pytest.mark.parametrize(
    "name",
    [
        *("Weibull", "LogNormal", "LogLogistic", "Normal", "Logistic"),
        *("Gumbel", "GumbelLEV", "Gamma", "InverseGaussian"),
        *("BirnbaumSaunders", "Gompertz"),
    ],
)
def test_a_fit_is_shown_to_be_the_best_on_request(name):
    model = quietly(getattr(sp, name), **LATE, c=[0, 0, 1, 0, 1])
    check = model.maximum_check()
    assert check.status == "proven" and check.gap <= 1e-6
    assert check.maximum_exists is True


def test_what_a_fit_with_late_entry_rests_on():
    """That there is a best answer is one theorem, and that a Weibull's fit is
    it are others: those of the equation that it is solved by."""
    model = quietly(sp.Weibull, x=LATE["x"], tl=1)
    assert model.maximum == "verified"
    check = model.maximum_check()
    assert check.exists_theorem == "proofs/truncated: Theorem 7"
    assert check.theorem == "proofs/weibull_direct_late: Theorems 1 and 2"


def test_a_beta_too():
    x = np.array(LATE["x"]) / 20.0
    model = quietly(sp.Beta, x=x, tl=np.array(LATE["tl"]) / 20.0)
    assert model.maximum_exists is True
    assert model.maximum_check().status == "proven"


def test_the_gap_is_in_the_units_of_the_weights():
    plain = quietly(sp.Gamma, **LATE)
    heavy = quietly(sp.Gamma, **LATE, w=[10.0] * 5)
    gaps = [m.maximum_check().gap for m in (plain, heavy)]
    assert_allclose(gaps[1], 10 * gaps[0])


def test_the_lower_of_two_peaks_is_beaten():
    data = {"x": [2, 9, 10], "n": [1, 1, 20], "tl": [0, 8, 8]}
    model = quietly(sp.Logistic, **data)
    assert model.maximum_check().status == "proven"
    lower = quietly(sp.Logistic, **data)
    lower.params = np.array([1.4074, 1.8982])
    check = wc.check_in_windows(lower)
    assert check.status == "beaten" and check.by > 0


def test_a_fit_on_its_way_out_has_no_best_answer():
    model = quietly(sp.Logistic, x=[1, 2, 3, 9], tl=[0, 1, 2, 3])
    assert model.maximum == "no finite maximum"
    check = model.maximum_check()
    assert check.status == "none" and check.maximum_exists is False


def test_nothing_is_said_with_a_known_hazard_ratio():
    """The proof does not cover one."""
    model = quietly(sp.Logistic, x=[1, 2, 3, 9], tl=[0, 1, 2, 3], hr=2.0)
    check = model.maximum_check()
    assert check.status == "not known" and check.maximum_exists is None


# Limits of the Gompertz that a fit is held to
# --------------------------------------------


def test_a_gompertz_with_one_failure_in_windows_that_end():
    """Of its two rows one is a failure and one, still running in a window
    that ends, a range: there is a maximum."""
    model = quietly(sp.Gompertz, x=[5, 7], c=[0, 1], tl=0, tr=9)
    assert model.maximum_exists is True
    assert model.maximum_check().status == "proven"


def test_a_gompertz_below_its_limits_says_so():
    data = {"x": [5, 7, 2], "c": [0, 1, -1], "n": [4, 3, 2], "tl": 0}
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Gompertz.fit(**data, tr=[9, 9, 6])
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is not True


@pytest.mark.parametrize(
    "x, c, n, tl, tr, status",
    [
        # the rows show that there is a maximum; the search ends at a peak
        ([5, 9, 5, 2], [0, 1, 0, 1], [1, 7, 1, 5], [1, 7, 3, 0], 11, "proven"),
        ([5, 7, 5], [0, 1, 0], [5, 2, 6], [2, 0, 1], [10, INF, 8], "proven"),
        # and at one that is not above every limit
        ([5, 5, 6], [0, 1, 1], [7, 2, 1], [4, 1, 3], [9, INF, INF], None),
    ],
)
def test_a_gompertz_with_one_distinct_failure_and_a_peak(
    x, c, n, tl, tr, status
):
    tr = [tr, INF, INF, INF] if tr == 11 else tr
    model = quietly(sp.Gompertz, x=x, c=c, n=n, tl=tl, tr=tr)
    assert model.maximum not in ("no finite maximum", "unverified")
    if status:
        assert model.maximum_check().status == status
    else:
        assert model.maximum == "local maximum"


@pytest.mark.parametrize(
    "x, c, tl, tr",
    [
        ([5, 7, 8], [0, 1, 1], 0, [9, INF, INF]),
        ([5, 6], [0, 1], [2, 3], [9, INF]),
        ([5, 7], [0, 1], [0, 1], [9, INF]),
        ([5, 8, 9, 5, 9], [0, 1, 1, 1, 1], [0, 3, 1, 2, 0], [7, *[INF] * 4]),
    ],
)
def test_a_gompertz_with_one_distinct_failure_and_no_peak(x, c, tl, tr):
    """Nothing is proven of them, and the search runs off: too few
    failures, as where no unit has a window, and no warning before it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="1 distinct non-right-censored"):
            sp.Gompertz.fit(x, c=c, tl=tl, tr=tr)


def test_a_gompertz_that_a_law_of_entry_explains_is_refused():
    """Its search ends at no peak."""
    data = {"x": [2, 3, 5], "c": [-1, -1, 1], "tl": 0, "tr": [6, 6, INF]}
    with pytest.raises(NoFiniteMaximumError, match="falls ever faster"):
        sp.Gompertz.fit(**data)
    # a caller that asks for one all the same gets it
    with fit_anyway():
        model = quietly(sp.Gompertz, **data)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is False


def test_a_gompertz_at_a_peak_that_is_not_the_best_says_so():
    """The same law explains every row, but the search ends at a peak: it is
    kept, told as a lower one, and its bounds say so too."""
    entry = [4.4, -INF, -INF, 0.3, -INF, 0.8, 0.6, 0.7]
    x = [6.4, 8.3, 4.4, 4.4, 7.1, 1.1, 4.9, 1.9]
    with pytest.warns(UserWarning) as said:
        model = sp.Gompertz.fit(x, [1, -1, -1, 1, -1, 1, 1, 1], tl=entry)
    (told,) = [str(one.message) for one in said]
    assert told.startswith("A local maximum: the likelihood has no maximum")
    assert "fails at its entry or never" in told
    assert model.maximum == "local maximum"
    assert model.maximum_exists is False
    assert model.maximum_check().status == "none"
    assert_allclose(model.params, [0.4615, 0.0254], atol=1e-3)
    with pytest.warns(RuntimeWarning, match="rose above the fitted maximum"):
        model.param_cb("shape", method="lr")


@pytest.mark.parametrize(
    "data",
    [
        # towards a rate of 0
        dict(
            x=[0.16, 3.24, 0.95, 4.91, 14.01, 5.35, 0.28, 1.13],
            c=[0, 1, 1, 1, 1, 1, 1, 1],
            n=[3, 2, 2, 1, 2, 3, 1, 3],
            tl=[0.1514, 2.8829, 0, 0, 0, 2.6627, 0, 0],
            tr=[1.16, *[INF] * 7],
        ),
        # the same, and read 1e-5 above it, as its digits are lost
        dict(
            x=[3.9, 6.8, 7.5, 5.7],
            c=[0, 1, 1, 1],
            n=[4, 1, 4, 1],
            tl=[3.7422, 6.5252, 4.2938, 3.2127],
            tr=[5.8063, INF, INF, INF],
        ),
        # towards failures at the entry or never
        dict(
            x=[4.05, 4.05, 5.22, 5.45, 18.94],
            c=[-1, -1, 1, 1, 1],
            n=[1, 4, 5, 4, 2],
            tl=[0, 0, 0, 3.4035, 0],
            tr=[INF, 4.4178, INF, INF, INF],
        ),
    ],
)
def test_a_search_level_with_a_limit_is_no_peak(data):
    """With one distinct failure only a peak is an estimate: these have none,
    by the best rate at each of a row of shapes in 40 digits."""
    with pytest.raises(ValueError, match="distinct non-right-censored"):
        quietly(sp.Gompertz, **data)


def test_a_search_on_its_way_to_the_limit_is_no_peak():
    """Of the same data: at the peak, and at a shape far below it with the
    best rate there."""
    entry = [4.4, -INF, -INF, 0.3, -INF, 0.8, 0.6, 0.7]
    x = [6.4, 8.3, 4.4, 4.4, 7.1, 1.1, 4.9, 1.9]
    data = sp.SurpyvalData(x, c=[1, -1, -1, 1, -1, 1, 1, 1], tl=entry)
    assert not on_its_way(sp.Gompertz, data, [0.4615, 0.0254])

    def lost(q):
        return sp.Gompertz._neg_ll_func(data, -9.0, np.exp(q), 0.0, 0.0, 1.0)

    with np.errstate(all="ignore"):
        tried = np.linspace(-5, 60, 2001)
        rate = np.exp(tried[np.nanargmin([lost(q) for q in tried])])
    assert on_its_way(sp.Gompertz, data, [-9.0, rate])


def test_a_gompertz_proven_to_have_none_is_not_searched_on(monkeypatch):
    """The first search runs off: the others would follow it, for a minute."""
    asked = []
    real = mle._run_rung

    def counted(fun, method, *others):
        asked.append(method)
        return real(fun, method, *others)

    monkeypatch.setattr(mle, "_run_rung", counted)
    entry = [2.2116, 2.4322, 2.6078]
    with pytest.raises(NoFiniteMaximumError, match="falls ever faster"):
        sp.Gompertz.fit([2.9, 5.7, 8.5], [-1, 1, 1], [1, 1, 3], tl=entry)
    assert set(asked) == {"BFGS"}


def test_a_law_of_the_users_own_is_not_held_to_the_limits_of_a_gompertz():
    data = sp.SurpyvalData([5, 7, 2], c=[0, 1, -1], tl=0, tr=[9, 9, 6])
    kind = type(sp.Gompertz)
    mine = type("Gompertz_", (kind,), {"__module__": "mine"})("Gompertz")
    assert tm.limit_to_beat(sp.Gompertz, data) is not None
    assert tm.limit_to_beat(mine, data) is None


def _own(name):
    law = type(getattr(sp, name))
    return type("Mine", (law,), {"__module__": "mine"})(name)


@pytest.mark.parametrize("tl", [None, [0, 1, 1]])
@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Logistic"])
def test_a_law_of_the_users_own_that_stops_at_the_spike_is_told(name, tl):
    """The ranges only touch at 5, and the search ran up to that limit."""
    ranges = {"x": [[1, 5], [5, 8], [2, 5]], "c": [2, 2, 2], "tl": tl}
    with pytest.warns(UserWarning, match="intervals that abut there"):
        model = _own(name).fit(**ranges)
    assert model.maximum == "no finite maximum"


def test_a_law_of_the_users_own_that_cannot_gather_is_not_told_that_it_does():
    ranges = {"x": [[1, 5], [5, 8], [2, 5]], "c": [2, 2, 2]}
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        Halved("Weibull").fit(**ranges)
    assert not any("abut" in str(one.message) for one in said)


# A limited share where every unit has a tr
# -----------------------------------------


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Exponential"])
def test_a_share_that_the_data_say_nothing_of_is_said_to_be_so(name):
    dist = getattr(sp, name)
    data = {"x": [1, 2, 2.5, 3, 5], "tr": 9.0}
    with pytest.warns(UserWarning, match="every lfp_p is equally likely"):
        model = dist.fit(**data, lfp=True)
    plain = quietly(dist, **data)
    assert_allclose(model.neg_ll(), plain.neg_ll(), atol=1e-6)
    if name != "Exponential":
        assert model.maximum_exists is True
        check = model.maximum_check()
        assert check.status == "proven" and "every share" in check.why


@pytest.mark.parametrize(
    "more",
    [
        {"tr": [9, 9, 9, 9, INF], "lfp": True},
        {"tr": 9.0, "lfp": True, "fixed": {"lfp_p": 0.7}},
        {"tr": 9.0},
    ],
)
def test_nothing_is_said_of_a_share_elsewhere(more):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*equally likely")
        warnings.filterwarnings("ignore", message="(?!.*equally likely)")
        sp.Weibull.fit([1, 2, 2.5, 3, 5], **more)


# Rules that nothing else holds
# -----------------------------


@pytest.mark.parametrize("gain, moves", [(1e-5, True), (1e-8, False)])
def test_a_truncated_fit_short_of_the_top_is_taken_there(
    monkeypatch, gain, moves
):
    """By a gain that is worth it only, from a verified answer set as far
    from the top as gives it."""
    given = []
    real = mle._to_the_top

    def seen(*asked):
        given.append(asked)
        return real(*asked)

    monkeypatch.setattr(mle, "_to_the_top", seen)
    # (windows that end: no proof is made at the fit)
    sp.Weibull.fit([4, 7, 9, 12, 15, 8], tr=[9, 12, 15, 16, 17, 12])
    model, fun, derivatives, args, search = given[-1]
    top = real(model, fun, derivatives, args, search).res
    H = np.asarray(derivatives[1](top.x, *args), dtype=float)
    way = np.array([1.0, 0.5])
    off = top.x + way * np.sqrt(2 * gain / (way @ H @ way))
    res = OptimizeResult(top)
    res.x, res.fun = off, float(fun(off, *args))
    assert res.fun - top.fun == pytest.approx(gain, rel=0.05)
    short = search._replace(res=res, verified=True)
    found = real(model, fun, derivatives, args, short).res
    if moves:
        assert found.fun == pytest.approx(top.fun, abs=1e-11)
        np.testing.assert_allclose(found.x, top.x, rtol=1e-5)
    else:
        assert found.x is off


def test_a_level_likelihood_is_no_limit_to_beat():
    """Every sigma has the same chance at mu: the best value is reached."""
    data, held = sp.SurpyvalData([5, 5], c=[-1, 1]), {"mu": 5.0}
    answer = read_data(sp.Normal, data, False, False, False, held, 1.0)
    assert answer.level and answer.limit is not None
    assert limit_to_beat(sp.Normal, data, fixed=held) is None
    # beside mu it is not level, and no Normal reaches the limit
    data = sp.SurpyvalData([5, 5], c=[-1, 1])
    assert limit_to_beat(sp.Normal, data, fixed={"mu": 4.0}) is not None


def test_a_share_of_zeros_a_little_off_is_not_proven():
    """By more than 1e-6 in the log-likelihood and less than 1e-3."""
    data = sp.SurpyvalData(
        [0, 3, 5, 6, 9, 8], c=[0, 0, 0, 0, 1, 0], n=[2, 1, 2, 1, 1, 1],
        tl=[-INF, 0, 2, 3, 0, 1], tr=[INF, INF, 9, INF, INF, 12],
    )  # fmt: skip
    model = sp.LogLogistic.fit(data, zi=True)
    for off in (0.001, 0.003):
        f0 = 0.5 + off
        assert 1e-5 < zero_share(split_zeros(data), f0)[1] < 2e-4
        found = check_fit_with_zeros(sp.LogLogistic, data, model.params, f0)
        assert found.gap is None and "share of zeros" in found.why


@pytest.mark.parametrize("name", ["LogNormal", "Normal"])
def test_a_fit_far_out_does_not_show_that_there_is_a_maximum(name):
    """It ran out to a spread of 9e7, where it is 8e-7 below the law that the
    family tends to and by its own likelihood 9e-7 above it: that said that
    there is a best answer, and the slower proof that there is none."""
    ages, starts, ends = [18, 18], [0, 7], [INF, 190]
    if name == "Normal":
        with np.errstate(divide="ignore"):
            ages, starts, ends = (np.log(v) for v in (ages, starts, ends))
    model = quietly(
        getattr(sp, name),
        x=ages,
        c=[-1, 1],
        n=[20, 20],
        tl=starts,
        tr=ends,
    )
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None
    assert model.maximum_check().status == "none"


@pytest.mark.parametrize("name", ["Gamma", "InverseGaussian", "Weibull"])
def test_ranges_that_only_touch_are_fitted_on_request(name):
    """Refused, and with ``fit_anyway()`` a fit runs to the law of failures
    gathering where they touch: 2 of 6 units before it and 4 after."""
    dist = getattr(sp, name)
    data = dict(xl=[1, 3], xr=[3, 5], n=[2, 4], tl=[0.001, -INF])
    with pytest.raises(NoFiniteMaximumError, match="only touch"):
        dist.fit(**data)
    with fit_anyway():
        model = quietly(dist, **data)
    best = 2 * np.log(2 / 6) + 4 * np.log(4 / 6)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is False
    assert best - 1e-3 < -model.neg_ll() < best + 1e-9


def test_the_highest_limit_of_a_gompertz_is_the_one_that_is_told():
    """Of two limits above a fit the one as the rate falls to 0 was told, also
    where the data are proven to have no maximum, and where the other is
    higher."""
    none = dict(x=[3.65, 2.8, 8.83], c=[1, -1, -1], n=[2, 2, 5])
    none["tr"] = [INF, 4.41, 20.93]
    higher = dict(x=[[0.84, 1.7], [16.99, 26.48], [5.28, 5.28]], c=[2, 2, 1])
    higher.update(n=[4, 2, 3], tl=[0.83, 16.99, 1.44], tr=[4.11, 65.05, INF])
    for data, exists, words in (
        (none, False, "has no maximum on this data: it is higher towards"),
        (higher, None, "the likelihood is higher towards"),
    ):
        with pytest.warns(UserWarning, match="local maximum") as said:
            model = sp.Gompertz.fit(**data)
        assert len(said) == 1 and words in str(said[0].message)
        assert model.maximum == "local maximum"
        assert model.maximum_exists is exists
    assert "(log-likelihood -0.25395" in str(said[0].message)
    # where the two are one, it is told in the words of its own
    same = dict(x=[[5.08, 6.06], [7.98, 7.98], [14.44, 14.44], [12.25, 12.25]])
    same.update(c=[2, 1, 0, 1], n=[4, 1, 4, 2], tr=[17.51, INF, 25.38, INF])
    with pytest.warns(UserWarning, match="as the rate falls to 0") as said:
        sp.Gompertz.fit(**same)
    assert len(said) == 1


@pytest.mark.parametrize("name", ["Gamma", "InverseGaussian"])
def test_a_proof_stops_at_its_count_of_work(name, monkeypatch):
    # (its boxes had a budget and its rows none: 20,000 of them took above a
    # quarter of an hour)
    x = np.array([4.0, 7.0, 9.0, 12.0, 15.0, 11.0])
    model = getattr(sp, name).fit(x, tl=[0, 2, 2, 3, 5, 6])
    data, spent = model.surv_data, []
    before = wc.check_in_windows(model)
    spend = wp.spend

    def counted(entries):
        spent.append(entries)
        spend(entries)

    for module in (wp, wn):
        monkeypatch.setattr(module, "spend", counted)
    after = wc.check_in_windows(model)
    assert (after.status, after.gap) == (before.status, before.gap)
    assert after.status == "proven"
    most = sum(spent)
    monkeypatch.setattr(wc, "_WORK", most / 2)
    spent.clear()
    short = wc.check_in_windows(model)
    assert short.status in ("exists", "not known") and short.gap is None
    assert sum(spent[:-1]) <= most / 2 < sum(spent)
    # (outside that check a proof has no such end)
    assert wp.check_fit(model.dist, data, model.params).gap


def test_a_large_birnbaum_saunders_still_has_its_proof(monkeypatch):
    # (3,000 units that came late take 40.4 million boxes times rows, each
    # less long than a Gamma's: the next test. 1,500 of a Beta can take 44)
    given = []
    at_most = wc.at_most

    def seen(entries):
        given.append(entries)
        return at_most(entries)

    monkeypatch.setattr(wc, "at_most", seen)
    for name in ("Gamma", "BirnbaumSaunders", "Beta"):
        x = np.array([4.0, 7.0, 9.0, 12.0, 15.0, 11.0]) / 20
        model = getattr(sp, name).fit(x, tl=x / 3)
        assert wc.check_in_windows(model).status == "proven"
    gamma, birnbaum_saunders, beta = given
    assert birnbaum_saunders > 2 * 40.4e6 and beta > 44e6 > gamma


@pytest.mark.slow
def test_three_thousand_late_units_of_a_birnbaum_saunders_are_proven():
    rng = np.random.default_rng([107, 3000])
    x = rng.gamma(2.5, 1, 3000) * 3
    model = sp.BirnbaumSaunders.fit(x, tl=x * rng.uniform(0, 0.8, 3000))
    assert model.maximum_check().status == "proven"

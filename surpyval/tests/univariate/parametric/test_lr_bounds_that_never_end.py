"""A likelihood-ratio bound on a parameter has no end where, on data that are
all truncated on one side, the law runs off towards an exponential one that the
level allows (``_lr_tails``). The walk used to stop at a number on the way, a
different one from release to release, with no warning."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate.parametric._lr_tails import tail_limit_nlls

LIVES = [0.00805, 0.00611, 0.012, 0.0129, 0.00683, 0.00949]
ENTRY = 0.0050915


def _limits(model):
    return tail_limit_nlls(
        lambda p: model.dist._neg_ll_func(model.surv_data, *p, 0.0, 0.0, 1.0),
        model.params,
        model.surv_data,
        model.dist,
    )


def test_a_normal_after_an_entry_time_has_no_upper_sigma():
    """It ended at 446.1 in 0.36 and at 1015.6 later; twice the fall of the
    log-likelihood stays below 1.898 as sigma grows, where 3.84 is needed."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    low, high = model.param_cb("sigma", method="lr")
    assert high == np.inf
    np.testing.assert_allclose(low, 0.0016466754, rtol=1e-6)
    low, high = model.param_cb("mu", method="lr")
    assert low == -np.inf
    np.testing.assert_allclose(high, 0.0113818915, rtol=1e-6)
    # The limit in closed form: the exponential law of the time since entry
    since = np.asarray(LIVES) - ENTRY
    closed = 6 + 6 * np.log(since.mean())
    limits = _limits(model)
    assert set(limits) == {(0, -1.0), (1, 1.0)}
    np.testing.assert_allclose(list(limits.values()), closed, rtol=1e-10)
    # ... and members come as near to it as one likes
    k = 1 / since.mean()
    near = [
        2 * (-model.log_likelihood_at([-k * s * s, s]) - closed)
        for s in (0.1, 1.0)
    ]
    assert abs(near[1]) < 0.1 * abs(near[0]) < 0.01


@pytest.mark.parametrize("censored", [False, True])
def test_a_level_that_the_limit_is_outside_of_still_has_an_end(censored):
    c = [0, 0, 1, 0, 0, 0] if censored else None
    model = sp.Normal.fit(LIVES, c=c, tl=ENTRY)
    fall = 2 * (_limits(model)[(1, 1.0)] + model.log_likelihood)
    assert 0.5 < fall < 2.7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        high = [
            model.param_cb("sigma", alpha_ci=a, method="lr")[1]
            for a in (0.5, 0.05)
        ]
    assert high[1] == np.inf
    assert np.isfinite(high[0])
    at = model.params.copy()

    def fall_at(sigma):
        best = minimize_scalar(
            lambda mu: -model.log_likelihood_at([mu, sigma]),
            bounds=(at[0] - 60 * sigma**2 / at[1], at[0] + 5 * at[1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return 2 * (best.fun + model.log_likelihood)

    np.testing.assert_allclose(fall_at(high[0]), 0.45493642, rtol=1e-4)


@pytest.mark.parametrize(
    "name, first, second",
    [
        ("LogNormal", (-np.inf, None), (None, np.inf)),
        ("Gumbel", (-np.inf, None), (None, np.inf)),
        ("GumbelLEV", (-np.inf, None), (None, None)),
        ("Logistic", (-np.inf, None), (None, None)),
        ("LogLogistic", (0.0, None), (None, None)),
    ],
)
def test_the_sides_that_run_off(name, first, second):
    model = getattr(sp, name).fit(LIVES, tl=ENTRY)
    for parameter, ends in zip(model.dist.param_map, (first, second)):
        bound = model.param_cb(parameter, method="lr")
        for value, end in zip(bound, ends):
            if end is None:
                assert np.isfinite(value) and value != 0
            else:
                assert value == end


@pytest.mark.parametrize("name", ["Normal", "GumbelLEV", "Gumbel", "Logistic"])
def test_exit_times_are_entry_times_the_other_way_round(name):
    """The law of ``-x``: a Gumbel's is the GumbelLEV."""
    mirror = {"GumbelLEV": "Gumbel", "Gumbel": "GumbelLEV"}.get(name, name)
    x = np.asarray(LIVES)
    c = [0, 0, 1, 0, 0, 2]
    pairs = [[a, a] if k != 2 else [a, a + 0.002] for a, k in zip(x, c)]
    left = getattr(sp, name).fit(x=pairs, c=c, tl=ENTRY)
    turned = [[-b, -a] for a, b in pairs]
    right = getattr(sp, mirror).fit(x=turned, c=[0, 0, -1, 0, 0, 2], tr=-ENTRY)
    a, b = _limits(left), _limits(right)
    assert {(i, d if i else -d) for i, d in a} == set(b)
    np.testing.assert_allclose(
        sorted(a.values()), sorted(b.values()), rtol=1e-9
    )


FAMILIES = (
    "Normal",
    "LogNormal",
    "Gumbel",
    "GumbelLEV",
    "Logistic",
    "LogLogistic",
    "Weibull",
)


OF_LOG = ("LogNormal", "LogLogistic", "Weibull")


def _far_member(name, k, size):
    """A member whose tail falls at the rate ``k`` (of the time, or of its
    log), ``size`` of its scales from the times (Theorem 1's sequences)."""
    log = name in ("LogNormal", "LogLogistic", "Weibull")
    if name in ("Normal", "LogNormal"):
        scale = size / k
        place = -k * scale**2
    elif name in ("Logistic", "GumbelLEV", "LogLogistic"):
        scale = 1 / k
        place = -size * scale
    else:
        scale = np.exp(size) / k
        place = -scale * size
    if name in ("LogLogistic", "Weibull"):
        return [np.exp(place), 1 / scale]
    return [place, scale], log


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("name", FAMILIES)
def test_members_reach_the_limit_through_different_entries(name, unit):
    """Entries of the units' own, counts, a unit still running, a range, and
    two found failed, one of them with no entry time: the log-likelihood of
    members on the way of Theorem 1 of docs/proofs/truncated.rst tends to the
    limit's."""
    x = unit * np.array([[3, 3], [4, 4], [5, 5], [6, 7.5], [9, 9], [4, 4],
                         [3.5, 3.5], [7, 7.0]])  # fmt: skip
    c = np.array([0, 0, 0, 2, 0, -1, -1, 1])
    start = (
        -np.inf if name not in ("LogNormal", "Weibull", "LogLogistic") else 0
    )
    tl = np.array([1, 2, 4, 5, 2.5, 1.5, start / unit, 1]) * unit
    n = [2, 1, 1, 3, 1, 1, 2, 2]
    model = getattr(sp, name).fit(x=x.tolist(), c=c, n=n, tl=tl)
    limits = _limits(model)
    down = [v for (i, d), v in limits.items() if i == 0]
    assert len(down) == 1
    log = name in ("LogNormal", "LogLogistic", "Weibull")
    if name == "Weibull":
        # (its scale would be exp(-1e4) on the way: the law of the log of the
        # time is the LogNormal's, whose members are looked at)
        other = _limits(sp.LogNormal.fit(x=x.tolist(), c=c, n=n, tl=tl))
        np.testing.assert_allclose(down[0], other[(0, -1.0)], rtol=1e-12)
        return

    def member(u, size):
        out = _far_member(name, np.exp(u) / (1 if log else unit), size)
        return out[0] if isinstance(out, tuple) else out

    # (a Gumbel's scale grows as exp(size); each to where digits last)
    size = 9.0 if name == "Gumbel" else 25.0
    size = 2000.0 if name in ("Normal", "LogNormal") else size
    best = minimize_scalar(
        lambda u: -model.log_likelihood_at(member(u, size)),
        bounds=(-6, 4),
        method="bounded",
        options={"xatol": 1e-9},
    )
    np.testing.assert_allclose(best.fun, down[0], atol=3e-3)


def test_a_hair_to_each_side_of_the_level():
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    fall = 2 * (_limits(model)[(1, 1.0)] + model.log_likelihood)
    for share, open_side in ((1 + 1e-6, True), (1 - 1e-4, False)):
        level = float(chi2.sf(fall * share, 1))
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            high = model.param_cb("sigma", alpha_ci=level, method="lr")[1]
        if open_side:
            assert high == np.inf and not said
        else:
            # (it ends, a hundred spreads out: a number, or a word about it)
            assert said or np.isfinite(high)
            assert high > 0.1


ONE = [
    [6.968397, 2.630201, 3.541294, 3.963755, 4.463419, 8.310441, 4.625001,
     3.665611, 18.947817, 2.227905, 4.246365, 8.080382, 4.50224, 3.843736,
     1.066645],
    [0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1],
    [1, 2, 1, 2, 3, 1, 2, 2, 3, 2, 2, 1, 2, 2, 1],
]  # fmt: skip


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize(
    "level, low", [(0.3, 3.2563657), (0.300003, None), (0.05, 2.1324341)]
)
def test_the_other_side_of_a_fit_that_ran_off(level, low, turned):
    """The profile of sigma was searched by the standard errors of a mu many
    ranges of the data away, and stopped short of its least (1.12 for 0.32 at
    a sigma of 4.3): the lower end was 0 or a number by the last digits of
    the level."""
    x, c, t = np.array(ONE)
    window = {"tr": -t} if turned else {"tl": t}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Logistic.fit(
            -x if turned else x, c=-c if turned else c, **window
        )
    assert model.maximum == "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("sigma", alpha_ci=level, method="lr")[0]
    if low is not None:
        np.testing.assert_allclose(got, low, rtol=1e-6)
    side = -1 if turned else 1
    best = minimize_scalar(
        lambda q: -model.log_likelihood_at([side * np.sinh(q), got]),
        bounds=(-6, 6),
        method="bounded",
        options={"xatol": 1e-10},
    )
    lowest = min(_limits(model).values())
    np.testing.assert_allclose(
        2 * (best.fun - lowest), chi2.isf(level, 1), rtol=1e-4
    )


def test_no_limit_without_a_window_for_every_unit():
    entry = [ENTRY] * 5 + [-np.inf]
    assert _limits(sp.Normal.fit(LIVES, tl=entry)) == {}
    assert _limits(sp.Normal.fit(LIVES)) == {}


def test_the_fit_is_as_it_was():
    """The limit is asked for the bounds alone, not by the fit."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    assert model.maximum == "verified"
    assert not hasattr(model.dist, "_lr_limit_nlls")


SHORT = [-0.489269728416561, 1.9752753817874247, 1.347684427782886,
         3.2987221142555474, 3.8944924981021, 3.9746243784114528]  # fmt: skip


@pytest.mark.parametrize(
    "name, unit",
    [(name, 1.0) for name in FAMILIES]
    + [("Normal", 1e-6), ("Gumbel", 1e-6), ("LogNormal", 1e6)],
)
def test_no_quantile_has_an_end_where_the_location_has_none(name, unit):
    """The search went out along the way to the limit and gave where it
    stopped (8.8e14), at times with no warning. The distance of a quantile
    from the location grows less than the location's own does."""
    x = unit * (np.array(SHORT) + (1.0 if name not in OF_LOG else 5.0))
    line = name not in OF_LOG
    for window in ({"tl": min(x) - 0.3 * unit}, {"tr": max(x) + 0.05 * unit}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = getattr(sp, name).fit(x, **window)
        location = list(model.dist.param_map)[0]
        for level in (0.05, 0.5):
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                own = model.param_cb(location, alpha_ci=level, method="lr")
                bands = model.quantile_cb(
                    [0.1, 0.95], alpha_ci=level, method="lr"
                )
                mean = model.mean_cb(alpha_ci=level, method="lr")
            if "tl" in window:
                open_, end = own[0] == (-np.inf if line else 0.0), 0
            else:
                open_, end = own[1] == np.inf, 1
            ends = np.array(bands)[:, end]
            if open_:
                gone = np.isinf(ends) if line or end else ends < 1e-300
                assert np.all(gone)
                assert np.isinf(np.ravel(mean)[end]) or not line
                assert not said
            else:
                assert np.all(np.isfinite(ends) & (np.abs(ends) > 1e-300))
            other = np.array(bands)[:, 1 - end]
            assert np.all(np.isfinite(other))


def test_what_tends_to_a_number_has_an_end():
    """The hazard past the entry times tends to the exponential law's, and the
    mean residual life to its mean; the density and the survival do not."""
    model = sp.Normal.fit(LIVES, tl=ENTRY)
    t = float(np.median(LIVES))
    low, high = np.ravel(model.cb([t], on="hf", method="lr"))
    assert 0 < low < high < 1e4
    assert np.ravel(model.cb([t], on="sf", method="lr"))[0] < 1e-300
    assert np.ravel(model.cb([t], on="df", method="lr"))[0] < 1e-300


@pytest.mark.parametrize("name", ["Logistic", "GumbelLEV", "Normal", "Gumbel"])
def test_groups_thousands_of_windows_apart(name):
    """A quantile's open side was -2.2e15 and its other one 672, in silence:
    members far out were taken to be allowed, and were not."""
    v = [0.3, 0.5, 0.8, 1.1, 1.6, 2.4]
    x, tl = v + [2000 + a for a in v], [0] * 6 + [2000] * 6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x, tl=tl)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mu = model.param_cb("mu", method="lr")
        mean = np.ravel(model.mean_cb(method="lr"))
        bands = model.quantile_cb([0.1, 0.3], method="lr")
        sf = np.ravel(model.cb([1.0], method="lr"))
    assert mu[0] == mean[0] == -np.inf
    assert np.all(bands[:, 0] == -np.inf) and sf[0] == 0.0
    known = {"Logistic": 1.66518731, "GumbelLEV": 1.45348351}
    if name in known:
        np.testing.assert_allclose(mu[1], known[name], rtol=1e-6)
    if name in ("Logistic", "Normal"):
        np.testing.assert_allclose(mean[1], mu[1], rtol=1e-6)
    # The value given is one that a member the level allows has, and a hair
    # further out no member has it that is
    top = min(_limits(model).values())
    best = min(top, -model.log_likelihood)
    crit = chi2.isf(0.05, 1)
    law = model.dist
    z = float(law.qf(0.3, 0.0, 1.0))

    def least(q):
        near = np.sinh(np.linspace(-6, 6, 241))
        spreads = [np.geomspace(1e-2, 1e7, 1500)]
        for t in (0.3, 2.4, 2000.3, 2002.4):
            with np.errstate(all="ignore"):
                spreads.append((q - t) / (z + near))
        s = np.concatenate(spreads)
        s = np.unique(s[np.isfinite(s) & (s > 1e-2) & (s < 1e7)])

        def nll(v):
            out = -model.log_likelihood_at([q - np.exp(v) * z, np.exp(v)])
            return out if np.isfinite(out) and out > best - 1e-6 else np.inf

        u = np.log(s)
        with np.errstate(all="ignore"):
            values = np.array([nll(v) for v in u])
            j = int(np.argmin(values))
            found = minimize_scalar(
                nll,
                bounds=(u[max(j - 1, 0)], u[min(j + 1, u.size - 1)]),
                method="bounded",
                options={"xatol": 1e-10},
            )
        return 2 * (min(found.fun, values[j]) - best)

    end = bands[1, 1]
    np.testing.assert_allclose(least(end), crit, atol=1e-4)
    assert least(end + 0.01 * abs(end)) > crit


def _by_group(x, cut, high, low):
    return np.where(np.array(x) > cut, high, low)


FAR_APART = [3.5624888e-05, 1.154587e-06, 1.230694e-06, 3.6644438e-05,
             1.237725e-06, 1.349816e-06, 3.7683456e-05,
             1.308003e-06]  # fmt: skip
NEARER = [1.50165e-06, 1.187189e-06, 4.581338e-06, 1.353624e-06, 5.347639e-06,
          1.476767e-06, 1.056182e-06, 5.739311e-06]  # fmt: skip
FOUR = [30585028.0, 30325595.0, 1549747.0, 30420409.0]


@pytest.mark.parametrize(
    "name, x, window, parameter, level, ends",
    [
        (
            "GumbelLEV",
            FAR_APART,
            {"tl": _by_group(FAR_APART, 3e-5, 3e-5, 1e-6)},
            "mu",
            0.3,
            (-np.inf, -2.40497e-06),
        ),
        (
            "GumbelLEV",
            FAR_APART,
            {"tl": _by_group(FAR_APART, 3e-5, 3e-5, 1e-6)},
            "mu",
            0.05,
            (-np.inf, 6.50596e-07),
        ),
        (
            "GumbelLEV",
            NEARER,
            {
                "tl": _by_group(NEARER, 4e-6, 4e-6, 1e-6),
                "tr": _by_group(NEARER, 4e-6, 7.5e-6, 2.1e-6),
            },
            "mu",
            0.3,
            (-np.inf, 1.248364e-06),
        ),
        (
            "LogLogistic",
            FOUR,
            {"tr": _by_group(FOUR, 1e7, 31.1e6, 2.1e6)},
            "beta",
            0.05,
            (3.375808, 25.2609),
        ),
    ],
)
def test_a_crossing_that_is_there_is_given(
    name, x, window, parameter, level, ends
):
    """The walk found it by steps of a fit that ran off, thousands of the
    data's ranges, did not trust it, and gave the edge with a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x, **window)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(parameter, alpha_ci=level, method="lr")
    np.testing.assert_allclose(got, ends, rtol=3e-5)


EXITS = {
    "LogLogistic": [6549206.0] * 2 + [7549206.0] * 4,
    "LogNormal": [6620912.0, 6620912.0, 5620912.0, 7620912.0, 7620912.0,
                  6620912.0],
}  # fmt: skip


@pytest.mark.parametrize(
    "name, x, c, parameter, level, ends",
    [
        (
            "LogLogistic",
            [2500000.0, 4018289.0, 4188243.0, 5894201.0, 6295553.0, 6397755.0],
            [-1, 1, 1, 0, -1, -1],
            "beta",
            0.3,
            (0.7557816, 3.7405120),
        ),
        (
            "LogNormal",
            [2500000.0, 3289726.0, 3884985.0, 4778264.0, 5386000.0, 5710203.0],
            [-1, -1, 1, 1, -1, 0],
            "sigma",
            0.05,
            (0.3372491, np.inf),
        ),
    ],
)
def test_one_known_failure_is_enough(name, x, c, parameter, level, ends):
    """The data's range was that of the failures at known ages."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x, c=c, tr=EXITS[name])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(parameter, alpha_ci=level, method="lr")
    np.testing.assert_allclose(got, ends, rtol=1e-5)


GROUPS_GUMBEL = (
    [4.517148, 1.339643, 4.407513, 4.573787, 1.259214, 1.277903, 4.203442,
     1.138061],
    {
        "c": [1, 1, 0, -1, -1, 0, -1, 0],
        "tl": [4, 1, 4, 4, 1, 1, 4, 1],
        "tr": [5.1, 2.1, 5.1, 5.1, 2.1, 2.1, 5.1, 2.1],
    },
)  # fmt: skip
SMALL = [1.0367124e-05, 1.0079399e-05, 1.0412589e-05, 1.347616e-06, 1.3421e-06,
         1.167438e-06, 1.111407e-06, 1.0447966e-05]  # fmt: skip
GROUPS_NORMAL = (
    SMALL,
    {
        "tl": _by_group(SMALL, 5e-6, 1e-5, 1e-6),
        "tr": _by_group(SMALL, 5e-6, 1.11e-5, 2.1e-6),
    },
)
APART = [30.550992, 1.19049, 30.449896, 1.463833, 1.152228, 1.032552, 1.184595,
         1.484063]  # fmt: skip
GROUPS_LOGISTIC = (
    APART,
    {"tl": _by_group(APART, 9, 30, 1.0), "tr": _by_group(APART, 9, 31.1, 2.1)},
)


@pytest.mark.parametrize(
    "name, data, level, t, ends",
    [
        (
            "Gumbel",
            GROUPS_GUMBEL,
            0.3,
            4.2442562,
            {
                "mu": (-np.inf, -4.40881037),
                "sigma": (3.66698794, np.inf),
                "sf": (0.0, 7.59716438e-05),
                "Hf": (9.48515043, np.inf),
                0.1: (-np.inf, -12.7251073),
                0.9: (-np.inf, -1.29434094),
            },
        ),
        (
            "Normal",
            GROUPS_NORMAL,
            0.05,
            1.0136944e-05,
            {
                "mu": (-np.inf, 1.435936e-06),
                "sf": (0.0, 1.67538e-04),
                0.9: (-np.inf, 4.00441e-06),
            },
        ),
        (
            "Logistic",
            GROUPS_LOGISTIC,
            0.3,
            10.0,
            {
                "mu": (-np.inf, 1.05169430),
                "sigma": (0.218147737, 0.748283243),
                "sf": (0.0, 1.46928063e-07),
                0.1: (-np.inf, 0.527987147),
                0.9: (-np.inf, 1.71845684),
            },
        ),
    ],
)
@pytest.mark.parametrize("sided", [False, True])
def test_two_groups_far_apart_each_in_its_window(
    name, data, level, t, ends, sided
):
    """The region has no end on one side, and the searches for the other went
    out along it to spreads where the windows' chances have lost their digits:
    a survival of 1/e or 1/2, with no word. (The ends are those of a likelihood
    and a search of another hand.)"""
    x, given = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x, **given)
    for what, (low, high) in ends.items():
        for bound in ("upper", "lower") if sided else ("two-sided",):
            asked = {
                "alpha_ci": level / 2 if sided else level,
                "bound": bound,
                "method": "lr",
            }
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                if what in ("sf", "Hf"):
                    got = model.cb([t], on=what, **asked)
                elif isinstance(what, str):
                    got = model.param_cb(what, **asked)
                else:
                    got = model.quantile_cb([what], **asked)
            right = {"upper": [high], "lower": [low]}.get(bound, [low, high])
            np.testing.assert_allclose(np.ravel(got), right, rtol=2e-5)


def test_an_edge_that_no_law_leads_to_is_an_end():
    """A verified fit, and a level that allows no exponential law: sigma's
    lower end was 0, with no word, where twice the fall of the log-likelihood
    is 12 at 20000."""
    x = [30103409.0, 30134735.0, 1606645.0, 30071341.0]
    model = sp.GumbelLEV.fit(
        x, tl=[3e7, 3e7, 1e6, 3e7], tr=[3.11e7, 3.11e7, 2.1e6, 3.11e7]
    )
    assert model.maximum == "verified"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("sigma", method="lr")
    np.testing.assert_allclose(got, [33316.38, 270046.465], rtol=1e-6)


def test_an_end_reached_as_the_other_parameter_runs_off():
    """``beta``'s profile turns up on the way to the law that the level
    allows, and there it is lowest as ``alpha`` runs off: the lower end was 0,
    with a warning. The likelihood is that of a density ``x ** (beta - 1)`` in
    the windows by then, and its least over all of the region is by a scan."""
    x = np.array([2.0, 1.027, 2.0, 1.479, 2.0, 2.0, 2.0])
    late = np.array([3001.0, 3000.76, 3001.0, 3001.0])
    model = sp.LogLogistic.fit(
        np.r_[x, late, 3000.69],
        c=[0] * 11 + [1],
        tl=[1.0] * 7 + [3000.0] * 5,
        tr=[2.1] * 7 + [3001.1] * 5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.param_cb("beta", method="lr", alpha_ci=0.25)

    def nll(m, b):
        # (the law of the log of the time, from its own middle)
        def ff(t):
            return expit(b * (np.log(t) - m))

        def sf(t):
            return expit(-b * (np.log(t) - m))

        def ln_mass(low, high):
            # ff(high) - ff(low), with nothing cancelled
            gap = -np.expm1(-b * np.log(high / low))
            return np.log(ff(high)) + np.log(sf(low)) + np.log(gap)

        dead = np.r_[x, late]
        value = np.log(b) - np.log(dead) + np.log(ff(dead)) + np.log(sf(dead))
        value = np.sum(value) + ln_mass(3000.69, 3001.1)
        return -(value - 7 * ln_mass(1.0, 2.1) - 5 * ln_mass(3000.0, 3001.1))

    def profile(b):
        places = np.linspace(-60 / b, 8 + 60 / b, 400)
        j = int(np.argmin([nll(m, b) for m in places]))
        found = minimize_scalar(
            nll,
            args=(b,),
            bounds=(places[max(j - 1, 0)], places[min(j + 1, 399)]),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return found.fun

    best = min(profile(b) for b in np.linspace(0.5, 12, 400))
    inner = [2 * (profile(b) - best) for b in got]
    np.testing.assert_allclose(inner, chi2.isf(0.25, 1), atol=2e-4)
    assert 2 * (profile(got[0] * 0.99) - best) > chi2.isf(0.25, 1) + 1e-3


def test_a_scale_near_the_smallest_double():
    """The fit has run off to an ``alpha`` of 1e-305, at the edge of what is
    looked at: the bounds are those of an independent profile."""
    model = sp.Weibull.fit(
        [3.37958569e-06, 2.1629752e-06, 1.09979387e-06]
        + [4.33374394e-06, 3.49273665e-06, 1.23973255e-06],
        c=[0, 0, -1, 0, 0, 0],
        tl=[2e-6, 2e-6, 1e-6, 2e-6, 3e-6, 1e-6],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alpha = model.param_cb("alpha", method="lr", alpha_ci=0.3)
        time = model.quantile_cb([0.9], method="lr", alpha_ci=0.3)
    np.testing.assert_allclose(alpha, [0, 3.99669505e-07], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(time), [0, 1.19417421e-06], rtol=1e-6)


def test_a_quantile_is_not_short_where_the_level_allows_no_law():
    """A verified fit in two windows far apart: the lower end was 0.4% short
    (-6.6243e-06), with no word. The right one is by an independent
    profile."""
    x = [3.0015015112936354e-05, 3.055641040522053e-05, 3.0040294447582e-05]
    x += [3.0036363576678802e-05, 3.0338716699799768e-05, 2e-06]
    model = sp.Normal.fit(
        x,
        c=[0, -1, -1, 0, 1, 0],
        tl=[3e-05] * 5 + [1e-06],
        tr=[3.11e-05] * 5 + [2.1e-06],
    )
    assert model.maximum == "verified"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.quantile_cb([0.1], method="lr", alpha_ci=0.05)
    np.testing.assert_allclose(np.ravel(got)[0], -6.64966e-06, rtol=1e-5)


LATE = np.array([0.3, 0.5, 0.8, 1.1, 1.6, 2.4, 0.2, 0.9])


def test_a_hazard_and_a_mean_that_no_line_gives():
    """Their search starts from the walks to the parameters' sides, and got
    ends that were found without one: the first two hazards' upper end was 0
    and 0.7% short, the mean's lower one infinite, with no word. The right
    ones are the extremes over a scan of the region, apart from the
    package."""
    x = np.r_[-LATE, -LATE - 30]
    leaving = sp.GumbelLEV.fit(x, tr=np.r_[np.zeros(8), np.full(8, -30.0)])
    x = [1.0197, 7.2046, 1.2313, 3.123, 1.2967, 1.8631, 20.734, 1.0016]
    x += [5559.5, 1321.4, 164.64, 173.88, 224.4, 467.48, 245.93, 183.74]
    entering = sp.LogLogistic.fit(x, tl=[1.0] * 8 + [148.41] * 8)
    x = [0.90652, 0.012573, 0.5751, 0.89523, 0.51536, 0.65017, 0.28786]
    x += [0.35823, 0.38425, 0.51057, 0.55825, 0.18316, 0.55819, 0.87474]
    x += [0.011876, 0.052721]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = sp.LogNormal.fit(x, tr=np.ones(16)).mean_cb(
            method="lr", alpha_ci=0.01
        )
        hazards = [
            leaving.cb([-1.6], on="hf", method="lr"),
            entering.cb([173.9], on="hf", method="lr", alpha_ci=0.01),
        ]
    got = [float(np.log(np.ravel(h)[1])) for h in hazards]
    np.testing.assert_allclose(got, [-15.6833987, -4.5452757], atol=1e-5)
    np.testing.assert_allclose(np.log(np.ravel(mean)[0]), 0.1482, atol=1e-5)


def test_a_bound_is_the_same_whatever_was_asked_before():
    """A hazard's search walks to the parameters' sides, and a parameter's
    bound does not: neither one changes the other."""
    x = np.r_[-LATE, -LATE - 30]
    asked = {
        "hf": lambda m: m.cb([-1.6], on="hf", method="lr"),
        "mu": lambda m: m.param_cb("mu", method="lr"),
        "sigma": lambda m: m.param_cb("sigma", method="lr"),
        "sf": lambda m: m.cb([-1.6], on="sf", method="lr"),
    }
    found = []
    for order in (list(asked), list(asked)[::-1]):
        model = sp.GumbelLEV.fit(x, tr=np.r_[np.zeros(8), np.full(8, -30.0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found.append({k: np.ravel(asked[k](model)) for k in order})
    for k in asked:
        np.testing.assert_array_equal(found[0][k], found[1][k])


@pytest.mark.parametrize("far", [30.0, 500.0])
def test_a_spread_is_not_looked_for_where_the_digits_are_gone(far):
    """A Logistic after entry times: the best location at a spread runs off,
    and past 1e13 spreads its deviance is rounding alone, which was taken for
    a crossing. How far apart the groups are is nothing to it."""
    x = np.r_[LATE, LATE + far]
    model = sp.Logistic.fit(x, tl=np.r_[np.zeros(8), np.full(8, far)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("sigma", method="lr")
    np.testing.assert_allclose(got, [0.49600018, 1.6117176], rtol=1e-6)


def test_a_mean_that_goes_to_0_in_a_far_corner():
    """The walks do not reach the corner of the region where a LogNormal's
    mean dies away (its log is -1e10 there, in 50 digits, at a deviance that
    the level allows): the lower end was 7e-5."""
    first = [1.48144799, 1.46821504, 1.04408474, 1.59474274, 1.11341918]
    first += [1.47239162, 1.79226624, 2.0, 2.0, 1.37499644, 1.48374881]
    second = [10.2202995, 10.257216, 10.868722, 10.5801017, 10.8017946]
    second += [10.7373678, 11.0, 10.1030284, 10.288637]
    model = sp.LogNormal.fit(
        first + second,
        c=[1, 0, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, -1, 0, 0, 0, 1, 0, 1, -1],
        tl=[1.0] * 11 + [10.0] * 9,
        tr=[2.1] * 11 + [11.1] * 9,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = np.ravel(model.mean_cb(method="lr", alpha_ci=0.3))
    assert low < 1e-300
    assert high == np.inf


@pytest.mark.parametrize(
    "where, out",
    [
        ("on hf", [[0.0, 0.0]]),
        ("on hf", [[2.0, 3.0]]),
        ("on qf", [[0.1, 0.5]]),
        ("on mean", [[np.inf, np.inf]]),
    ],
)
def test_a_bound_that_cannot_be_one_says_so(where, out):
    """Whatever way it came: the net below the searches."""
    model = sp.GumbelLEV.fit(LATE)
    with pytest.warns(RuntimeWarning, match="cannot be right"):
        model._warn_no_bound(out, np.array([1.0]), where, 0.05, "two-sided")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model._warn_no_bound(
            [[0.5, 2.0]], np.array([1.0]), where, 0.05, "two-sided"
        )


def test_an_estimate_that_has_run_off_past_the_digits():
    """The windows are narrow for how far apart the groups are, and the fit
    stopped 1e7 windows away, where the likelihood has no digits: the ends are
    looked for from the best member short of there. The same ends for the lives
    in another unit."""
    second = [3.1e2 + 0.1 * v for v in (0.2, 0.7, 0.4, 0.9, 0.1)]
    first = [1.0 + 0.1 * v for v in (0.3, 0.05, 0.6, 0.2, 0.35, 0.1)]
    found = []
    for unit in (1.0, 1e-6):
        model = sp.Normal.fit(
            np.array(first + second) * unit,
            tl=np.array([1.0] * 6 + [310.0] * 5) * unit,
            tr=np.array([1.1] * 6 + [310.1] * 5) * unit,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found.append(
                np.ravel(model.quantile_cb([0.5], method="lr", alpha_ci=0.3))
                / unit
            )
    np.testing.assert_allclose(found[0], found[1], rtol=1e-6)


def test_a_hazard_where_the_deviance_jumps_far_out():
    """The outline's search for a slice's end ran out of steps, and the bound
    raised scipy's error; 0.36 answered. (The numbers need all their digits:
    the run of steps hangs on them.) The right end is by a scan of the
    region in 50 digits."""
    first = [-0.18061611048107779, -1.1695658366897168]
    first += [-1.1491719770685462, -0.3752172571313922]
    second = [-30.113621198942585, -30.136508376504054]
    second += [-31.68049852156089, -30.22504384724089]
    third = [-330.0547551306804, -330.29831021259116]
    third += [-330.23317647456645, -338.0594315941911]
    model = sp.Gumbel.fit(
        first + second + third,
        c=[-1, 0, 0, 0, -1, 0, -1, 0, -1, 0, 0, 0],
        tr=np.repeat([0.0, -30.0, -330.0], 4),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cb(
            [-30.122776069967173], on="hf", method="lr", alpha_ci=0.01
        )
    np.testing.assert_allclose(np.ravel(got)[1], 1.56979e-4, rtol=1e-4)

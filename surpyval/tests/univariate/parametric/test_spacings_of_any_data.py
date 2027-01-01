"""Fits by spacings to any mix of exact failures, units still running, units
found failed and ranges, each unit seen in a window of its own
(``fitters.spacings_in_a_window``, Theorem 6 of
``docs/proofs/direct_moments_and_spacings.rst``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings
from surpyval.univariate.parametric.fitters.spacings_in_a_window import (
    made_up_rows,
    measured,
)
from surpyval.univariate.parametric.fitters.spacings_proof import spacings_of
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = float("inf")
SEVEN = (
    "Weibull",
    "LogLogistic",
    "LogNormal",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
)
CENSORING = ("exact", "running", "found failed", "ranges", "all", "only")
WINDOWS = ("none", "entry", "end", "both")


def _data(kind, window, seed=1, size=24):
    """Ages from a Weibull, some of them seen only as ``kind`` says, each unit
    in a window of its own."""
    rng = np.random.default_rng(seed)
    x = np.round(10 * rng.weibull(2, size), 1) + 0.1
    i = np.arange(size)
    c = {
        "exact": 0 * i,
        "running": np.where(i % 3 == 1, 1, 0),
        "found failed": np.where(i % 3 == 1, -1, 0),
        "ranges": np.where(i % 3 == 1, 2, 0),
        "all": np.choose(i % 6, [0, 1, 0, -1, 2, 0]),
        "only": 0 * i + 2,
    }[kind]
    low = np.where(c == 2, 4 * np.floor(x / 4), x)
    high = np.where(c == 2, low + 4, x)
    tl, tr = np.full(size, -INF), np.full(size, INF)
    if window in ("entry", "both"):
        tl = np.where((i % 2 == 0) & (low > 0), 0.4 * low, tl)
    if window in ("end", "both"):
        tr = np.where(i % 4 < 2, 1.5 * high + 1, tr)
    ends = np.column_stack([low, high])
    return {"x": ends, "c": c, "t": np.column_stack([tl, tr])}


def _by_definition(data, chance, density):
    """The logs of the factors of the product, a unit at a time, from the logs
    of the ``chance`` of failure between two ages (minus infinity and infinity
    are the ends) and of the ``density``: of the gaps and the censored units,
    and of the ties."""
    x, c, t = np.asarray(data["x"], dtype=float), data["c"], data["t"]
    chances, densities = [], []
    before = -INF
    ages = np.unique(x[c == 0, 0])
    for age in ages:
        there = [i for i in range(len(c)) if c[i] == 0 and x[i, 0] == age]
        there.sort(key=lambda i: (t[i, 0], -t[i, 1]))
        first, *tied = there
        low, high = t[first]
        whole = chance(low, high)
        chances.append(chance(max(before, low), age) - whole)
        if age == ages[-1] and age < high:
            chances.append(chance(age, high) - whole)
        densities += [density(age) - chance(*t[i]) for i in tied]
        before = age
    for i in np.flatnonzero(c != 0):
        low, high = t[i]
        a = max(low, x[i, 0]) if c[i] != -1 else low
        b = min(high, x[i, 1]) if c[i] != 1 else high
        chances.append(chance(a, b) - chance(low, high))
    return np.array(chances), np.array(densities)


def _chances(dist, params, gamma=0.0):
    """The logs of the chance of failure between two ages, and of the
    density. A Weibull's to the last digit, far out in a tail as well."""
    params = [float(p) for p in params]

    def hazard(a):
        if a == INF:
            return INF
        return np.float64(max(a - gamma, 0.0) / params[0]) ** params[1]

    def chance(a, b):
        if dist is sp.Weibull:
            low, high = hazard(a), hazard(b)
            return -low + np.log(-np.expm1(low - high))
        low, high = (
            (
                0.0
                if e == -INF
                else 1.0 if e == INF else dist.ff(e - gamma, *params)
            )
            for e in (a, b)
        )
        return np.log(np.nan_to_num(high) - np.nan_to_num(low))

    return chance, lambda a: np.log(dist.df(a - gamma, *params))


def _log_product(dist, data, params, gamma=0.0):
    with np.errstate(all="ignore"):
        both = _by_definition(data, *_chances(dist, params, gamma))
    return sum(part.sum() for part in both)


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("kind", CENSORING)
def test_the_measure_is_its_definition(kind, window):
    """At any parameters, and every factor that is no density is a chance."""
    data = _data(kind, window)
    surv = sp.SurpyvalData(data["x"], data["c"], t=data["t"])
    given = {"x": surv.x, "c": surv.c, "n": surv.n, "t": surv.t}
    spaced = measured(sp.Weibull, given)
    for params in [(10.0, 2.0), (3.0, 0.4), (14.0, 5.0)]:
        chances, _ = _by_definition(data, *_chances(sp.Weibull, params))
        assert np.all(np.isfinite(chances) & (chances <= 1e-12))
        np.testing.assert_allclose(
            -spaced.total * spaced.objective(sp.Weibull, params),
            _log_product(sp.Weibull, data, params),
            rtol=1e-9,
        )


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("kind", CENSORING)
def test_every_mix_has_a_proven_weibull(kind, window):
    """And no Weibull near by, or far from it, is better."""
    data = _data(kind, window)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(**data, how="MPS")
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    check = model.maximum_check()
    assert (check.status, check.measure) == ("proven", "MPS")
    best = _log_product(sp.Weibull, data, model.params)
    np.testing.assert_allclose(
        -len(data["c"]) * model.res.fun, best, atol=1e-6
    )
    rng = np.random.default_rng(7)
    for spread in (1e-3, 0.1, 1.0):
        for step in np.exp(spread * rng.normal(size=(10, 2))):
            there = _log_product(sp.Weibull, data, model.params * step)
            assert there <= best + 1e-6


@pytest.mark.parametrize("law", SEVEN)
@pytest.mark.parametrize("window", ["none", "entry"])
def test_the_other_families(law, window):
    dist, data = getattr(sp, law), _data("all", window, seed=3)
    model = dist.fit(**data, how="MPS")
    assert model.maximum == "verified"
    assert model.optimizer == ("direct" if window == "none" else "every peak")


@pytest.mark.parametrize(
    "law, params",
    [("Gamma", 2), ("Exponential", 1), ("Rayleigh", 1), ("ExpoWeibull", 3)],
)
@pytest.mark.parametrize("window", ["none", "both"])
def test_the_families_that_are_searched(law, params, window):
    """A made up row's slopes are the likelihood's."""
    dist, data = getattr(sp, law), _data("all", window, seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = dist.fit(**data, how="MPS")
    assert len(model.params) == params
    best = _log_product(dist, data, model.params)
    np.testing.assert_allclose(-24 * model.res.fun, best, rtol=1e-8)
    rng = np.random.default_rng(5)
    for step in np.exp(0.02 * rng.normal(size=(10, params))):
        assert _log_product(dist, data, model.params * step) <= best + 1e-7


def test_a_custom_distribution_and_a_parameter_that_is_held():
    data = _data("all", "both")
    held = sp.Weibull.fit(**data, how="MPS", fixed={"beta": 1.5})
    assert held.beta == 1.5
    best = _log_product(sp.Weibull, data, held.params)
    for by in (0.99, 1.01):
        assert _log_product(sp.Weibull, data, [by * held.alpha, 1.5]) < best
    import autograd.numpy as anp

    own = sp.CustomDistribution(
        "own",
        lambda x, alpha, beta: (x / alpha) ** beta,
        ["alpha", "beta"],
        ((0, None), (0, None)),
        (0, anp.inf),
    )
    like = sp.Weibull.fit(**data, how="MPS")
    found = own.fit(**data, how="MPS", init=[9.0, 1.8])
    np.testing.assert_allclose(found.params, like.params, rtol=1e-4)


# -- the likelihood where there are no gaps ----------------------------------


@pytest.mark.parametrize("window", WINDOWS)
def test_ranges_alone_are_the_likelihood(window):
    data = _data("only", window)
    spaced = sp.Weibull.fit(**data, how="MPS")
    likely = sp.Weibull.fit(**data)
    np.testing.assert_allclose(spaced.params, likely.params, rtol=1e-4)
    np.testing.assert_allclose(24 * spaced.res.fun, likely._neg_ll, rtol=1e-9)


# -- what a gap is ------------------------------------------------------------


def test_a_gap_is_cut_at_the_entry_of_its_unit():
    """Whole, the last gap would be a "chance" with no upper limit in the
    window of the unit that entered at 29: the product ran off."""
    x, tl = [1.0, 2.0, 3.0, 30.0], [0, 0, 0, 29.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, tl=tl, how="MPS")
    assert model.maximum == "verified"
    alpha, beta = model.params

    def H(a):
        return (a / alpha) ** beta

    gaps = [(0, 1), (1, 2), (2, 3), (29, 30)]
    product = sum(-H(a) + np.log(-np.expm1(H(a) - H(b))) for a, b in gaps)
    product += H(29) - H(30) + H(29)
    np.testing.assert_allclose(-4 * model.res.fun, product, rtol=1e-9)


def test_the_first_in_has_the_gap_whatever_the_order_of_the_rows():
    """Of those the last out, and the others at the age are ties."""
    x = np.array([3.0, 7.0, 7.0, 7.0, 9.0, 9.0])
    t = np.array([[0, INF], [4, 20], [2, 15], [2, 30], [1, 9], [6, 12.0]])
    c, n = np.zeros(6, dtype=int), np.ones(6, dtype=int)
    wanted = None
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(6)
        rows = made_up_rows(x[order], c, n, t[order])
        have = sorted(
            (*map(float, x_), int(c_), *map(float, t_))
            for x_, c_, t_ in zip(rows.x, rows.c, rows.t)
        )
        wanted = wanted or have
        assert have == wanted
        model = sp.Weibull.fit(x[order], t=t[order], how="MPS")
        if seed == 0:
            first = model.params
        np.testing.assert_allclose(model.params, first, rtol=1e-9)
    assert (3.0, 7.0, 2, 2.0, 30.0) in wanted
    assert (7.0, 7.0, 0, 2.0, 15.0) in wanted
    assert (7.0, 7.0, 0, 4.0, 20.0) in wanted
    # (that at 9 with the window (1, 9] entered first; nothing is after it)
    assert (7.0, 9.0, 2, 1.0, 9.0) in wanted
    assert not [row for row in wanted if row[2] == 1]


def test_a_life_that_was_split_into_rows_is_one():
    """A gap is cut at the entry of a unit, and not at that of a row."""
    x = [4.0, 6.0, 9.0, 13.0]
    whole = sp.Weibull.fit(x, how="MPS")
    split = sp.Weibull.fit(
        [4, 5, 6, 5, 9, 11, 13],
        c=[0, 1, 0, 1, 0, 1, 0],
        tl=[0, 0, 5, 0, 5, 0, 11],
        how="MPS",
    )
    np.testing.assert_allclose(split.params, whole.params, rtol=1e-8)
    assert split.maximum == "verified"


def test_windows_that_cut_nothing_off_are_none():
    x = [4.0, 6.0, 9.0, 13.0]
    whole = sp.Weibull.fit(x, how="MPS")
    seen = sp.Weibull.fit(x, tl=[-1.0, 0, -5, -INF], how="MPS")
    assert seen.optimizer == "direct"
    np.testing.assert_allclose(seen.params, whole.params, rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-6, 1e5])
def test_the_unit_of_the_ages_is_no_matter(scale):
    data = _data("all", "both")
    near = sp.Weibull.fit(**data, how="MPS")
    x, t = data["x"] * scale, data["t"] * scale
    far = sp.Weibull.fit(x, c=data["c"], t=t, how="MPS")
    np.testing.assert_allclose(
        far.params, near.params * [scale, 1.0], rtol=1e-4
    )


NO_KNOWN_AGE = {
    "running, each until an end": {
        "x": [1, 2, 6],
        "c": [1, 1, 1],
        "tr": [4, 9, 10],
    },
    "running": {"x": [1, 2, 3], "c": [1, 1, 1]},
    "found failed": {"x": [1, 2, 3], "c": [-1] * 3, "tl": [0, 0.5, 0]},
    "nothing but the windows": {
        "x": [[0, 4.5], [7, 7]],
        "c": [2, -1],
        "t": [[-INF, 4.5], [4.2, 7]],
    },
    "ranges with an age in common": {"x": [[1, 3], [2, 5]], "c": [2, 2]},
}


@pytest.mark.parametrize("name", NO_KNOWN_AGE)
def test_what_the_likelihood_cannot_fit_without_a_known_age(name):
    """The product is the likelihood then, and is refused in its words."""
    data = NO_KNOWN_AGE[name]
    with pytest.raises(NoFiniteMaximumError) as want:
        sp.Weibull.fit(**data)
    with pytest.raises(NoFiniteMaximumError) as got:
        sp.Weibull.fit(**data, how="MPS")
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("dist", [sp.Exponential, sp.Rayleigh])
def test_only_units_found_failed_have_no_best_rate(dist):
    with pytest.warns(UserWarning, match="every unit fails at once") as said:
        model = dist.fit([4, 6, 9], c=[-1] * 3, tl=[1, 5, 3], how="MPS")
    assert len(said) == 1
    assert model.maximum == "no finite maximum"


# -- with an offset -----------------------------------------------------------

#: Ranges before the first failure, across it, across others, and one in which
#: the offset can be
WITH_RANGES = {
    "beside": ([12.0, 14, 17, 21, 30, 13, 18], [15.0, 26]),
    "across the first": ([12.0, 14, 17, 21, 30, 11, 18], [13.0, 26]),
    "the offset inside": ([12.0, 14, 17, 21, 30, 3, 18], [13.0, 26]),
    "before the first": ([12.0, 14, 17, 21, 30, 8, 18], [11.0, 26]),
}


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "LogLogistic"])
@pytest.mark.parametrize("where", WITH_RANGES)
def test_an_offset_with_ranges(law, where):
    """The fit is the best over every offset, by the ceiling; and by a look
    along them."""
    dist = getattr(sp, law)
    low, ends = WITH_RANGES[where]
    x = np.column_stack([low, [*low[:5], *ends]])
    data = {
        "x": x,
        "c": np.r_[[0] * 5, 2, 2],
        "t": np.tile([-INF, INF], (7, 1)),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = dist.fit(x, c=data["c"], how="MPS", offset=True)
    check = model.maximum_check()
    rows = spacings_of(x, data["c"], np.ones(7), dist, True)
    found = offset_spacings.best_offset(dist, rows, None)
    assert found.exists is not None
    own = _log_product(dist, data, model.params, model.gamma)
    np.testing.assert_allclose(-7 * model.res.fun, own, rtol=1e-9)
    end = min(12.0, ends[0])
    looked = []
    for gamma in end - np.geomspace(1e-3, 100, 9):
        rest = {"gamma": float(gamma)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = dist.fit(x, c=data["c"], how="MPS", offset=True, fixed=rest)
        looked.append(-7 * fit.res.fun)
    if found.exists:
        assert check.status == "proven" and check.gap < 1e-5
        assert max(looked) <= own + 1e-6
    else:
        assert model.maximum == "no finite maximum"


def test_the_best_offset_can_be_where_a_range_starts():
    """The product has a corner there: the search stopped just before it, and
    said that it had reached no verified optimum."""
    low, ends = WITH_RANGES["across the first"]
    x = np.column_stack([low, [*low[:5], *ends]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, c=[0] * 5 + [2, 2], how="MPS", offset=True)
    assert model.gamma == 11.0
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    # So can the age of a unit still running
    x, c = [2.0, 6, 8, 11, 12, 20], [1, 0, 0, 0, 0, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, c=c, how="MPS", offset=True)
    assert model.maximum == "verified"


@np.errstate(all="ignore")
def test_the_ceiling_is_above_every_member_with_ranges():
    """Of each piece, for offsets and parameters in it."""
    low, ends = WITH_RANGES["the offset inside"]
    x = np.column_stack([low, [*low[:5], *ends]])
    c = np.r_[[0] * 5, 2, 2]
    data = {"x": x, "c": c, "t": np.tile([-INF, INF], (7, 1))}
    over = offset_spacings._Offsets(
        sp.Weibull, spacings_of(x, c, np.ones(7), sp.Weibull, True)
    )
    rng = np.random.default_rng(3)
    nodes = [1.0, 0.8, 0.5, 0.2, 0.05, 1e-3, 1e-6]
    for e, f in zip(nodes, nodes[1:]):
        piece = over.piece(e, f)
        for part in rng.uniform(size=8):
            at = e + part * (f - e)
            s, gamma = over.s(at), over.offset(at)
            share = (s - over.s(e)) / over.length(e, f)
            for a, b in zip(rng.normal(size=4), np.exp(rng.normal(size=4))):
                b = b / 5.0
                params = over.params(at, np.array([a, b]))[1:]
                own = _log_product(sp.Weibull, data, params, gamma)
                top = over.above(piece, np.array([a, b, b * share]))[0]
                assert own <= top + 1e-7


# -- what a fit is used for ---------------------------------------------------


def test_bounds_and_a_saved_model():
    data = _data("all", "both", size=30)
    model = sp.Weibull.fit(**data, how="MPS")
    low, high = model.cb(8.0, method="bootstrap", n_boot=40, random_state=1)
    assert 0 < low < model.sf(8.0) < high < 1
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "verified"
    assert again.maximum_check().status == model.maximum_check().status


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal])
def test_the_true_law_is_found(dist):
    """5000 units, a third seen from an entry of their own and a third found
    failed at inspections."""
    rng = np.random.default_rng(11)
    truth = (10.0, 2.0) if dist is sp.Weibull else (2.2, 0.5)
    x = dist.random(9000, *truth, random_state=rng)
    entry = np.where(np.arange(9000) % 3 == 0, rng.uniform(0, 8, 9000), 0.0)
    kept = x > entry
    x, entry = x[kept][:5000], entry[kept][:5000]
    seen = (np.arange(5000) % 3 == 1) & (entry == 0)
    low = np.where(seen, 2.0 * np.floor(x / 2.0), x)
    ends = np.column_stack([low, np.where(seen, low + 2.0, x)])
    model = dist.fit(ends, c=np.where(seen, 2, 0), tl=entry, how="MPS")
    np.testing.assert_allclose(model.params, truth, rtol=0.04)


# -- what a reader of the pages found ----------------------------------------


OFFSETS = [sp.Weibull, sp.LogNormal, sp.LogLogistic, sp.Exponential, sp.Gamma]


@pytest.mark.parametrize("dist", OFFSETS, ids=lambda d: d.name)
def test_an_offset_without_a_failure_at_a_known_age(dist):
    # (it raised numpy's "zero-size array to reduction operation maximum")
    x, c = [3, 8, 10, 1, 6, 2], [-1, -1, -1, 1, 1, 1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(x, c, how="MPS", offset=True)
    assert np.all(np.isfinite(model.params))
    if dist is not sp.Exponential:
        # The offset closes on an age, and the search stops on the way
        assert caught
        return
    # An Exponential has one best answer, that of the likelihood
    likely = dist.fit(x, c, offset=True)
    assert not caught
    assert model.neg_ll() == pytest.approx(likely.neg_ll(), rel=1e-9)
    assert model.maximum == "verified"


@pytest.mark.parametrize(
    "dist", [sp.Weibull, sp.LogNormal], ids=lambda d: d.name
)
def test_ranges_that_all_meet_at_one_age_have_no_best_answer(dist):
    x = {
        "xl": [10, 10, 6, -np.inf, 11, 7],
        "xr": [14, 14, 11, 12, np.inf, np.inf],
    }
    with pytest.warns(UserWarning, match="No finite maximum.*at 11"):
        model = dist.fit(**x, how="MPS", offset=True)
    assert model.maximum == "no finite maximum"


def test_an_offset_that_the_data_do_not_settle_is_always_told():
    # The search ends at a peak, and holding the offset at 3.21 spaces the
    # data better
    x = {
        "xl": [3.31, 1.4, 1.4, 0.12, -np.inf, 3.21, 3.21, 3.21, 9.2, 9.2],
        "xr": [3.31, 9.2, 9.2, 60.97, 16.49] + [np.inf] * 5,
    }
    with pytest.warns(UserWarning, match="do not settle an offset"):
        model = sp.LogLogistic.fit(**x, how="MPS", offset=True)
    why = str(model.maximum_check())
    assert "no unit is known to have failed between two ages" in why


def test_one_failure_at_the_end_of_its_window_says_nothing():
    with pytest.raises(NoFiniteMaximumError, match="say nothing about"):
        sp.Exponential.fit([13], tr=13, how="MPS")


def test_lives_in_several_rows_are_joined_where_every_entry_is_an_end():
    whole = sp.Weibull.fit([1, 8, 10, 12], how="MPS").params
    split = sp.Weibull.fit(
        [1, 4, 8, 10, 12],
        c=[0, 1, 0, 0, 0],
        tl=[0, 0, 4, 0, 0],
        how="MPS",
    ).params
    assert np.allclose(whole, split, rtol=1e-8)


#: Data with failures told apart by two ages alone, and where the best offset
#: then is (Theorems 34 and 34a of ``docs/proofs/other_measures.rst``)
FEW = {
    "a tie at the later age": ([4, 9, 9], [0, 0, 0], "farther"),
    "one running between": ([4, 6, 9], [0, 1, 0], "farther"),
    "one found failed after": ([4, 9, 12], [0, 0, -1], "farther"),
    "a range to after": ([4, 9, [4, 12]], [0, 0, 2], "farther"),
    "one running after": ([4, 9, 12], [0, 0, 1], "nearer"),
    "one found failed between": ([4, 9, [3, 6]], [0, 0, 2], "nearer"),
    "and one running before": ([2, 4, 9, 12], [1, 0, 0, 1], "nearer"),
    "two failures": ([4, 9], [0, 0], "equally well"),
    "and one that ran to the first": ([4, 4, 9], [0, 1, 0], "equally well"),
    "both ways": ([4, 9, 9, 12], [0, 0, 0, 1], "others for a nearer"),
    "a range around both": ([4, 9, [3, 12]], [0, 0, 2], "others"),
    "and one running before the first": (
        [2, 4, 9, 9],
        [1, 0, 0, 0],
        "others",
    ),
    "one age": ([4, 9], [0, 1], "two ages later than the first"),
    "a tie at the first age": ([4, 4, 9], [0, 0, 0], "no upper limit"),
    "ties at both": ([4, 4, 9, 9], [0, 0, 0, 0], "no upper limit"),
}


@pytest.mark.parametrize("dist", OFFSETS[:3], ids=lambda d: d.name)
@pytest.mark.parametrize("what", FEW)
def test_what_two_ages_say_of_the_offset(dist, what):
    x, c, says = FEW[what]
    if len({str(age) for age, k in zip(x, c) if k != 1}) < 3:
        # (fewer ages of failure than parameters are refused)
        with pytest.raises(NoFiniteMaximumError, match=says) as refused:
            dist.fit(x, c, how="MPS", offset=True)
        assert "fixed={'gamma': value}" in str(refused.value)
        # (another age does not help where the first is tied)
        advice = "three different ages" in str(refused.value)
        assert advice == (says != "no upper limit")
        return
    with pytest.warns(UserWarning, match=says):
        model = dist.fit(x, c, how="MPS", offset=True)
    check = model.maximum_check()
    none = says in ("farther", "nearer")
    assert check.status == ("none" if none else "not known")
    assert (model.maximum_exists is False) == none
    by = "Theorem 34" + "a" * (dist.name != "Weibull")
    assert check.theorem.endswith(by) if none else not check.theorem
    assert says in str(check)


@pytest.mark.parametrize("dist", OFFSETS[:3], ids=lambda d: d.name)
@pytest.mark.parametrize(
    "what", ["a tie at the later age", "one running after"]
)
def test_the_measure_rises_as_the_offset_moves_that_way(dist, what):
    # With the chances to fail by the two ages held at 1/3 and 0.6
    x, c, says = FEW[what]
    data = sp.SurpyvalData(x, c)
    data = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    spaced = measured(dist, data, True)
    z = {
        "Weibull": lambda p: np.log(-np.log1p(-p)),
        "LogLogistic": lambda p: np.log(p / (1 - p)),
        "LogNormal": lambda p: sp.Normal.qf(p, 0, 1),
    }[dist.name]
    low, high = z(np.array([1 / 3, 0.6]))
    values = []
    for gamma in (3.9, 3.0, 0.0, -20.0):
        near, far = np.log(4 - gamma), np.log(9 - gamma)
        slope = (high - low) / (far - near)
        middle = near - low / slope
        params = {
            "LogNormal": (middle, 1 / slope),
        }.get(dist.name, (np.exp(middle), slope))
        values.append(-spaced.objective(dist, params, gamma))
    up = np.diff(values) > 0
    assert np.all(up) if says == "farther" else not np.any(up)

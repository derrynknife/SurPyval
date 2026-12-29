"""Likelihood-ratio bounds of a model with an offset without a search
(``_offset_bounds.py`` and ``_offset_floor.py`` of
``surpyval/univariate/parametric/fitters``,
``docs/proofs/offset_bounds.rst``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate.parametric.fitters import _offset_bounds as own
from surpyval.univariate.parametric.fitters import _offset_floor as shown
from surpyval.univariate.parametric.fitters import _offset_twos as twos
from surpyval.univariate.parametric.fitters.offset_cells import _Far, _Near
from surpyval.utils.enclosures import Iv

CRIT = critical_value(0.05, "two-sided")
CORES = {
    "Weibull": (20.0, 2.5),
    "LogNormal": (3.0, 0.5),
    "LogLogistic": (20.0, 4.0),
}


def data(name, n=80, seed=3, run=None, left=False, looks=None):
    rng = np.random.default_rng([2521, seed])
    dist = getattr(sp, name)
    x = 10.0 + dist.qf(rng.uniform(size=n), *CORES[name])
    c = np.zeros(n, dtype=int)
    if run is not None:
        c, x = (x > run).astype(int), np.minimum(x, run)
    if left:
        # (found failed at a look, for some)
        late = np.argsort(x)[n // 2 :: 4]
        late = late[c[late] == 0]
        c[late], x[late] = -1, x[late] + 1.0
    if looks is not None:
        # (every other one is only known to have failed between two looks)
        low = 10.0 + looks * np.floor((x - 10.0) / looks)
        two = (np.arange(n) % 2 == 0) & (c == 0) & (low > x[c == 0].min())
        x = np.column_stack([np.where(two, low, x), x])
        x[two, 1] = low[two] + looks
        c = np.where(two, 2, c)
    return x, c


def fit(name, *args, **kwargs):
    x, c = data(name, *args, **kwargs)
    return getattr(sp, name).fit(x, c=c, offset=True)


ASKS = {
    "gamma": lambda m, **k: m.param_cb("gamma", method="lr", **k),
    "first": lambda m, **k: m.param_cb(
        m.dist.parameter_names[0], method="lr", **k
    ),
    "second": lambda m, **k: m.param_cb(
        m.dist.parameter_names[1], method="lr", **k
    ),
    "sf": lambda m, **k: m.cb([25.0], on="sf", method="lr", **k),
    "Hf": lambda m, **k: m.cb([25.0], on="Hf", method="lr", **k),
    "ff": lambda m, **k: m.cb([25.0], on="ff", method="lr", **k),
    "qf": lambda m, **k: m.quantile_cb([0.4], method="lr", **k),
}


@pytest.fixture
def no_searches(monkeypatch):
    def refuse(*args, **more):
        raise AssertionError("searched for")

    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_param_side", refuse)
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_region", refuse)


@pytest.mark.parametrize("name", CORES)
@pytest.mark.parametrize(
    "rows",
    [
        {},
        {"run": 35.0, "left": True},
        {"run": 35.0, "looks": 4.0},
        {"looks": 0.5},
    ],
)
def test_every_kind_is_shown_without_a_search(name, rows, no_searches):
    model = fit(name, **rows)
    for what, ask in ASKS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            low, high = np.ravel(ask(model))
        assert np.isfinite([low, high]).all() and low < high, what


@pytest.mark.parametrize(
    "name, what, looks",
    [
        ("Weibull", "gamma", None),
        ("Weibull", "sf", None),
        ("LogNormal", "second", None),
        ("LogLogistic", "qf", None),
        ("Weibull", "second", 4.0),
        ("LogNormal", "sf", 4.0),
        ("LogLogistic", "gamma", 4.0),
    ],
)
def test_it_is_the_searches_bound(name, what, looks, monkeypatch):
    rows = {"run": 35.0, "left": True, "looks": looks}
    found = np.ravel(ASKS[what](fit(name, **rows)))
    monkeypatch.setattr(own, "offset_bounds", lambda model: None)
    searched = np.ravel(ASKS[what](fit(name, **rows)))
    np.testing.assert_allclose(
        found, searched, atol=1e-6 * np.ptp(searched), rtol=0
    )


#: Regions that run on to an offset of minus infinity
OPEN = {
    "LogNormal": {"n": 40, "seed": 8},
    "LogLogistic": {"n": 40, "seed": 5},
    "Weibull": {"n": 40, "seed": 8},
}


@pytest.mark.parametrize("looks", [None, 4.0])
@pytest.mark.parametrize("name", OPEN)
def test_a_region_that_runs_on_is_shown_too(name, looks, no_searches):
    model = fit(name, looks=looks, **OPEN[name])
    assert proven(model).open
    gamma = ASKS["gamma"](model)
    assert gamma[0] == -np.inf and np.isfinite(gamma[1])
    assert ASKS["first"](model)[1] == np.inf
    second = ASKS["second"](model)
    if name == "LogNormal":
        assert second[0] == 0.0 and np.isfinite(second[1])
    else:
        assert second[0] > 0.0 and second[1] == np.inf


@pytest.mark.parametrize(
    "name, what, at",
    [
        ("LogNormal", "sf", 60.0),
        ("LogLogistic", "sf", 50.0),
        ("LogLogistic", "qf", 0.97),
        ("Weibull", "ff", 50.0),
        ("Weibull", "Hf", 40.0),
        ("Weibull", "qf", 0.1),
    ],
)
def test_an_end_at_the_limit_is_the_searches(name, what, at, monkeypatch):
    limits, end = [], own._Proven.limit_end

    def counted(self, *args):
        limits.append(end(self, *args))
        return limits[-1]

    monkeypatch.setattr(own._Proven, "limit_end", counted)

    def ask():
        model = fit(name, **OPEN[name])
        if what == "qf":
            return np.ravel(model.quantile_cb([at], method="lr"))
        return np.ravel(model.cb([at], on=what, method="lr"))

    found = ask()
    assert limits
    monkeypatch.setattr(own, "offset_bounds", lambda model: None)
    searched = ask()
    np.testing.assert_allclose(
        found, searched, atol=1e-6 * np.ptp(searched), rtol=0
    )


def test_the_three_functions_are_one_band():
    model = fit("Weibull")
    sf = np.ravel(ASKS["sf"](model))
    np.testing.assert_allclose(
        np.ravel(ASKS["ff"](model)), 1 - sf[::-1], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.ravel(ASKS["Hf"](model)), -np.log(sf[::-1]), rtol=1e-12
    )


@pytest.mark.parametrize("what", ["gamma", "second", "sf", "qf"])
def test_a_one_sided_bound_is_an_end_of_the_two_sided(what, no_searches):
    model = fit("LogNormal")
    both = np.ravel(ASKS[what](model, alpha_ci=0.1))
    sides = [
        float(np.ravel(ASKS[what](model, alpha_ci=0.05, bound=side))[0])
        for side in ("lower", "upper")
    ]
    np.testing.assert_allclose(sides, both, rtol=1e-9)


# -- nothing is claimed that is not so ----------------------------------------


def proven(model, crit=CRIT):
    return own._Proven(model._lr_extended(), crit)


@pytest.mark.parametrize("name", CORES)
@pytest.mark.parametrize("way", [-1.0, 1.0])
@pytest.mark.parametrize("what", ["place", "shape", "time"])
@pytest.mark.parametrize("looks", [None, 4.0])
def test_an_end_that_is_short_is_not_shown(name, way, what, looks):
    """By a millionth of its distance from the estimate."""
    region = proven(fit(name, run=35.0, looks=looks))
    j = {"place": 0, "shape": 1}.get(what)

    def value(theta):
        if j is None:
            return region._z(theta, 25.0)
        return region.place(theta)[j]

    theta = region._found(
        lambda many: np.array([value(one) for one in many]), way
    )
    end, hat = value(theta), value(region.hat)

    def at(part):
        v = end + part * (end - hat)
        if what == "time":
            return shown.AtTime(v, region.data.after_first(25.0))
        if what == "shape":
            return shown.AtShape(v)
        return shown.AtPlace(Iv(v - np.log(region.rows.range)))

    region.beyond(at(1e-6))
    with pytest.raises(own._Left):
        region.beyond(at(-1e-6))


def test_another_place_on_the_edge_is_left_to_the_searches(monkeypatch):
    model = fit("Weibull")
    region = proven(model)
    right = own._highest

    def beside(region, P):
        theta = right(region, P)
        along, ray, mesh = region.mesh()
        near = mesh.reshape(-1, 3)
        k = np.argsort(np.abs(P(near) - P(theta[None])[0]))[1]
        return near[k]

    monkeypatch.setattr(own, "_highest", beside)
    for asked in (
        lambda: region.survival(25.0, "sf", 1.0),
        lambda: region.quantile(0.4, 1.0),
        lambda: region.param(1, 1.0),
    ):
        with pytest.raises(own._Left, match="not shown to end"):
            asked()


@pytest.mark.parametrize("looks", [None, 4.0])
@pytest.mark.parametrize("name", CORES)
def test_the_free_number_is_found_from_far_off(name, looks):
    """Else the cells are looked at in places of no use, and a proof that
    could be had is given up after 10 seconds."""
    region = proven(fit(name, run=35.0, looks=looks))
    data_, q = region.data, np.linspace(-1.0, 1.5, 6)
    place, b = region.place(region.hat)
    for held in (
        shown.AtPlace(Iv(place - np.log(region.rows.range))),
        shown.AtShape(b),
        shown.AtTime(-3.0, data_.after_first(15.0)),
    ):
        x = region._free(held, q)
        best = shown._best(data_, _Near, held, q, x)
        for far in (0.01, 0.3, 30.0, 100.0):
            # (the constant is beside its best by as many standard values)
            start = x * far if held.shape else x - far
            found = shown._best(data_, _Near, held, q, start)
            np.testing.assert_allclose(found, best, rtol=1e-9, atol=1e-9)


def test_a_proof_that_does_not_close_is_given_up(monkeypatch):
    region = proven(fit("Weibull"))
    looks = []

    def none(data, chart, held, low, high, x):
        looks.append(len(low))
        return np.full(len(low), -np.inf), np.full(len(low), np.inf)

    monkeypatch.setattr(shown, "_floor", none)
    with pytest.raises(own._Left, match="not shown to end"):
        region.beyond(shown.AtTime(0.0, region.data.after_first(25.0)))
    assert sum(looks) <= shown._CELLS


def minus_log_lik(model, region, q, A, b):
    """Of the model, at the coordinates of ``_offset_floor``."""
    gap = region.rows.range * np.exp(-q)
    core = region.core(q, np.array([A, b]))
    theta = np.empty(3)
    e = region.e
    theta[e._gamma_idx], theta[e._core_idx] = region.rows.first - gap, core
    return float(e._lr_neg_ll(theta)) - region.off


@pytest.mark.parametrize("name", CORES)
@pytest.mark.parametrize("looks", [None, 4.0])
def test_a_floor_and_a_ceiling_hold(name, looks):
    x, c = data(name, run=35.0, left=True, looks=looks)
    # (and one that stopped before the first failure, which offsets pass)
    x, c = np.concatenate([x, x[c == 0].min(axis=0)[None] - 0.4]), np.r_[c, 1]
    model = getattr(sp, name).fit(x, c=c, offset=True)
    region, rng = proven(model), np.random.default_rng(8)
    lows = np.sort(region.q_of(np.array([region.high, region.low])))
    for _ in range(40):
        q = rng.uniform(*lows)
        at = region.best(np.array([q]))[0]
        floor = shown.wall(region.data, q, at)
        tops = [
            minus_log_lik(model, region, q, *(at * (1 + 0.1 * u)))
            for u in rng.normal(size=(20, 2)) * [[0.0, 0.0], *[[1, 1]] * 19]
        ]
        assert floor <= min(tops) + 1e-9 and floor > min(tops) - 1e-6
        # A ceiling on the way over a cell
        low, high = np.array([q]), np.array([q + 0.05])
        ends = region.best(np.r_[low, high])
        most = shown._ceiling(region.data, _Near, low, high, ends[:, None, :])[
            0
        ]
        on = [
            minus_log_lik(
                model, region, q + 0.05 * s, *(ends[0] * (1 - s) + ends[1] * s)
            )
            for s in np.linspace(0, 1, 21)
        ]
        assert max(on) <= most + 1e-9 and most < max(on) + 1.0


@pytest.mark.parametrize("chart", [_Near, _Far])
@pytest.mark.parametrize("name", CORES)
@pytest.mark.parametrize("looks", [None, 4.0])
def test_the_floor_of_a_cell_holds(name, chart, looks):
    model = fit(name, run=35.0, looks=looks)
    region = proven(model)
    data_, hat = region.data, region._z(region.hat, 25.0)
    held = shown.AtTime(hat, data_.after_first(25.0))
    law = shown._NUMBERS[data_.rows.name]
    x, c = data(name, run=35.0, looks=looks)
    first, unit = region.rows.first, region.rows.range
    x, end = (x, x) if x.ndim == 1 else x.T

    def value(gap, b):
        """Minus the log-likelihood with ``z`` held at the time 25."""
        ages = x - first + gap
        there = 25.0 - first + gap
        z = hat + b * np.log(ages / there)
        known = np.log(b) + law.log_g(z) - np.log(ages)
        # (the two chances, as they are: their difference has digits enough)
        two = hat + b * np.log((end - first + gap) / there)
        P = np.exp(law.log_sf(z)) - np.exp(law.log_sf(two))
        P = np.log(np.where(c == 2, P, 1.0))
        return -np.sum(np.select([c == 0, c == 2], [known, P], law.log_sf(z)))

    edges = np.linspace(-1.0, 1.0, 33) if chart is _Near else [0.0, 0.1, 0.2]
    low, high = np.array(edges[:-1]), np.array(edges[1:])
    start = region._free(held, np.zeros(1))[0]
    middle = 0.5 * (low + high)
    starts = np.full(len(low), start) * (middle if chart is _Far else 1.0)
    starts = shown._best(data_, chart, held, middle, starts)
    floors, _ = shown._floor(data_, chart, held, low, high, starts)
    # (a cell for which none is shown claims nothing)
    assert np.mean(np.isfinite(floors)) > (0.9 if looks is None else 0.4)
    for a, b, floor in zip(low, high, floors):
        for s in np.linspace(max(a, 1e-3) if chart is _Far else a, b, 9):
            gap = unit * (np.exp(-s) if chart is _Near else 1.0 / s)
            least = minimize_scalar(
                lambda v: value(gap, np.exp(v)),
                bounds=(-3.0, 9.0),
                method="bounded",
                options={"xatol": 1e-10},
            ).fun
            assert floor <= least + 1e-9


def laws(mp):
    """The chances to be below and above, the density and the slope of its
    log."""
    return {
        "smallest": (
            lambda z: -mp.expm1(-mp.exp(z)),
            lambda z: mp.exp(-mp.exp(z)),
            lambda z: mp.exp(z - mp.exp(z)),
            lambda z: 1 - mp.exp(z),
        ),
        "logistic": (
            lambda z: 1 / (1 + mp.exp(-z)),
            lambda z: 1 / (1 + mp.exp(z)),
            lambda z: mp.exp(z) / (1 + mp.exp(z)) ** 2,
            lambda z: (1 - mp.exp(z)) / (1 + mp.exp(z)),
        ),
        "normal": (mp.ncdf, lambda z: mp.ncdf(-z), mp.npdf, lambda z: -z),
    }


@pytest.mark.parametrize("name", ["smallest", "logistic", "normal"])
def test_the_ranges_of_a_failure_between_two_ages_hold(name):
    """Beside 40 digits, over ranges from next to nothing to a third."""
    mp = pytest.importorskip("mpmath")
    below, above, density, score = laws(mp)[name]

    def exact(z, D):
        z, end = mp.mpf(z), mp.mpf(z) + mp.mpf(D)
        P = above(z) - above(end) if z > 0 else below(end) - below(z)
        one, two = density(z) / P, density(end) / P
        s_1, s_2, e = score(z), score(end), two - one
        zz = e * e - (two * s_2 - one * s_1)
        return mp.log(P), (e, two, zz, two * (e - s_2), two * (two - s_2))

    rng = np.random.default_rng(12)
    with mp.workdps(40):
        for _ in range(60):
            z, D = rng.uniform(-8.0, 3.0), 10 ** rng.uniform(-4.0, 1.0)
            off = 10 ** rng.uniform(-9.0, -0.5, size=2) * [1.0, D]
            at = twos.log_p(name, Iv(np.array([z])), Iv(np.array([D])))
            log = exact(z, D)[0]
            assert float(at.lo[0]) <= log <= float(at.hi[0])
            ranges = twos.terms(
                name,
                *(
                    Iv(np.array([v - o]), np.array([v + o]))
                    for v, o in zip((z, D), off)
                ),
            )
            for u in ((0, 0), (-1, -1), (1, 1), *rng.uniform(-1, 1, (3, 2))):
                # (within, by a rounding of the two ends)
                there = np.array([z, D]) + np.multiply(u, off) * (1 - 1e-6)
                for held, v in zip(ranges, exact(*there)[1]):
                    assert float(held.lo[0]) <= v <= float(held.hi[0])


@pytest.mark.parametrize("name", CORES)
def test_no_far_offset_has_a_member_with_a_parameter_held(name):
    region = proven(fit(name))
    place, b = region.place(region.hat)
    for held in (
        shown.AtPlace(Iv(place - np.log(region.rows.range))),
        shown.AtShape(b),
    ):
        far = held.furthest(region.data, region.level)
        for log_gap in far + np.array([0.0, 0.5, 2.0]):
            q = -log_gap
            gap = region.rows.range * np.exp(log_gap)

            def value(v, held=held, q=q, gap=gap):
                if isinstance(held, shown.AtShape):
                    return minus_log_lik(None, region, q, v, b)
                there = np.exp(v)
                A = there * (np.log(gap) - place)
                return minus_log_lik(None, region, q, A, there)

            many = [value(v) for v in np.linspace(-12, 4, 400)]
            assert np.nanmin(many) > region.level


# -- what is left to the searches ---------------------------------------------


def test_what_is_left_to_the_searches():
    x, c = data("Weibull")
    assert own.offset_bounds(sp.Weibull.fit(x, c=c)) is None
    assert own.offset_bounds(sp.Gamma.fit(x, offset=True)) is None
    model = sp.Weibull.fit(x, offset=True, fixed={"beta": 2.0})
    assert own.offset_bounds(model) is None


def test_a_first_look_that_an_offset_can_be_past_is_left():
    x, c = data("Weibull")
    first = x.min()
    pairs = np.column_stack([x, x])
    pairs = np.concatenate([pairs, [[first - 1.0, first + 2.0]]])
    model = sp.Weibull.fit(pairs, c=np.r_[c, 2], offset=True)
    found = own.offset_bounds(model).parameter("beta", CRIT, (True, True))
    assert found is None or np.isnan(found).any()


@pytest.mark.parametrize("name", CORES)
def test_a_time_that_an_offset_of_the_region_is_past(name, monkeypatch):
    """The survival there is 1 for some members; a quantile there has a member
    before it only."""
    rows = {"run": 35.0}
    region = proven(fit(name, **rows))
    ends = region.rows.first, region.hat[region.e._gamma_idx]
    time = sum(ends) / 2

    def ask():
        model = fit(name, **rows)
        return np.concatenate(
            [
                np.ravel(model.cb([time], on="sf", method="lr")),
                np.ravel(model.quantile_cb([0.005], method="lr")),
            ]
        )

    with monkeypatch.context() as m:
        m.setattr(LikelihoodRatioSearches, "_lr_region", None)
        found = ask()
    assert found[1] == 1.0 and found[2] < ends[0]
    monkeypatch.setattr(own, "offset_bounds", lambda model: None)
    searched = ask()
    np.testing.assert_allclose(found[:2], searched[:2], rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        found[2:], searched[2:], atol=1e-6 * np.ptp(searched[2:]), rtol=0
    )


@pytest.mark.parametrize("name", CORES)
@pytest.mark.parametrize("z", [-4.0, -1.0, 0.5])
def test_the_floor_next_to_a_time_holds(name, z):
    x, c = data(name, run=35.0)
    region = proven(fit(name, run=35.0))
    law = shown._NUMBERS[region.data.rows.name]
    first, unit = region.rows.first, region.rows.range
    time = first - 0.1 * unit
    held = shown.AtTime(z, region.data.after_first(time))
    floors = []
    for gap in (1e-2, 1e-4, 1e-8):
        floors.append(shown.next_to(region.data, held, gap))
        for part in (1.0, 0.3, 1e-3):
            left = part * gap * unit

            def value(log_b):
                ages = x - time + left
                b = np.exp(log_b)
                at = z + b * np.log(ages / left)
                known = log_b + law.log_g(at) - np.log(ages)
                return -np.sum(np.where(c == 0, known, law.log_sf(at)))

            many = [value(v) for v in np.linspace(-9.0, 3.0, 2000)]
            assert floors[-1] <= np.nanmin(many) + 1e-9
    assert floors[0] < floors[1] < floors[2]


def test_one_that_is_left_is_as_if_not_asked(monkeypatch):
    """To the last bit, for a region that reaches the first failure."""
    rows = {"n": 40, "seed": 6, "run": 35.0, "left": True}
    with pytest.raises(own._Left, match=own.CORNER):
        proven(fit("LogLogistic", **rows))

    def heard():
        model = fit("LogLogistic", **rows)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = model.param_cb("beta", method="lr")
        return out, [str(w.message) for w in caught]

    found, said = heard()
    monkeypatch.setattr(own, "offset_bounds", lambda model: None)
    before, then = heard()
    np.testing.assert_array_equal(found, before)
    assert said == then

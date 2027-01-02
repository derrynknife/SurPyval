"""Likelihood-ratio bounds of a Weibull on truncated data without a search
(``_truncated_bounds.py`` and ``_truncated_floor.py`` of
``surpyval/univariate/parametric/fitters``,
``docs/proofs/truncated_bounds.rst``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate.parametric.fitters import _truncated_bounds as own
from surpyval.univariate.parametric.fitters import _truncated_floor as shown
from surpyval.univariate.parametric.fitters._truncated_whole import (
    whole_region,
)
from surpyval.utils.enclosures import Iv
from surpyval.utils.theorems import READ

inf = np.inf
CRIT = critical_value(0.05, "two-sided")

KINDS = [
    "one entry",
    "entries",
    "few",
    "entry next to the first failure",
    "two groups",
    "ties and counts",
    "right truncation",
    "windows",
    "found failed",
    "ranges",
]


def data(kind, seed=0, unit=1.0):
    """Random rows of a Weibull of 10 and 2 seen through windows."""
    rng = np.random.default_rng([2702, KINDS.index(kind), seed])
    x = 10.0 * rng.weibull(2.0, 2000)
    tl, tr = np.zeros(2000), np.full(2000, inf)
    size = 6 if kind == "few" else 40
    if kind in ("one entry", "few", "ties and counts"):
        tl[:] = 4.0
    elif kind == "two groups":
        tl = rng.choice([2.0, 11.0], 2000)
    elif kind != "entry next to the first failure":
        tl = rng.uniform(0.0, 7.0, 2000)
    if kind == "right truncation":
        tl, tr = 0.0 * tl, rng.uniform(8.0, 25.0, 2000)
    if kind == "windows" or kind == "ranges" and seed % 2:
        tr = tl + rng.uniform(8.0, 20.0, 2000)
    seen = (x > tl) & (x <= tr)
    x, tl, tr = (v[seen][:size] for v in (x, tl, tr))
    c, n = np.zeros(size, dtype=int), np.ones(size, dtype=int)
    if kind == "entry next to the first failure":
        tl[:] = x.min() * (1.0 - 1e-4)
    if kind == "ties and counts":
        x, n = np.ceil(x), rng.integers(1, 5, size)
    if kind in ("entries", "two groups", "found failed", "ranges"):
        stop = tl + rng.uniform(3.0, 15.0, size)
        runs = (stop < x) & (stop < tr)
        x, c = np.where(runs, stop, x), runs.astype(int)
    if kind == "found failed":
        found = (c == 0) & (np.arange(size) % 3 == 0)
        x, c = np.where(found, x + 2.0, x), np.where(found, -1, c)
    if kind == "ranges":
        two = (c == 0) & (np.arange(size) % 2 == 0)
        low = np.where(two, 0.5 * (tl + x), x)
        high = np.where(two, np.minimum(x + 2.0, tr), x)
        x, c = np.column_stack([low, high]), np.where(two, 2, c)
    window = np.column_stack([tl, tr]) * unit
    return {"x": x * unit, "c": c, "n": n, "t": window}


def fit(*args, **kwargs):
    return sp.Weibull.fit(**data(*args, **kwargs))


ASKS = {
    "alpha": lambda m, **k: m.param_cb("alpha", method="lr", **k),
    "beta": lambda m, **k: m.param_cb("beta", method="lr", **k),
    "sf": lambda m, **k: m.cb([5.0, 12.0], on="sf", method="lr", **k),
    "ff": lambda m, **k: m.cb([5.0, 12.0], on="ff", method="lr", **k),
    "Hf": lambda m, **k: m.cb([5.0, 12.0], on="Hf", method="lr", **k),
    "qf": lambda m, **k: m.quantile_cb([0.1, 0.7], method="lr", **k),
}


@pytest.fixture
def no_searches(monkeypatch):
    def refuse(*args, **more):
        raise AssertionError("searched for")

    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_param_side", refuse)
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_region", refuse)


@pytest.fixture
def searched(monkeypatch):
    """Asks with the direct way switched off."""

    def ask(model, what, **more):
        with monkeypatch.context() as patch:
            patch.setattr(own, "truncated_bounds", lambda *args: None)
            return ASKS[what](model, **more)

    return ask


def bounds_of(model):
    """What the module gives for a model."""
    return own.truncated_bounds(model, model._lr_searches()._lr_full_neg_ll)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_is_shown_without_a_search(kind, seed, no_searches):
    model = fit(kind, seed)
    for what, ask in ASKS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            low, high = np.reshape(ask(model), (-1, 2)).T
        assert np.all(low < high), what


@pytest.mark.parametrize(
    "kind, what",
    [
        ("one entry", "sf"),
        ("entries", "alpha"),
        ("few", "qf"),
        ("entry next to the first failure", "beta"),
        ("two groups", "qf"),
        ("ties and counts", "Hf"),
        ("windows", "sf"),
        ("found failed", "beta"),
        ("ranges", "qf"),
    ],
)
def test_it_is_the_searches_bound(kind, what, searched, monkeypatch):
    with monkeypatch.context() as patch:
        # (one age or share of the two: a search takes its time)
        patch.setitem(ASKS, "sf", lambda m: m.cb([5.0], method="lr"))
        patch.setitem(ASKS, "Hf", lambda m: m.cb([12.0], "Hf", method="lr"))
        patch.setitem(ASKS, "qf", lambda m: m.quantile_cb([0.1], method="lr"))
        found = ASKS[what](fit(kind))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            other = searched(fit(kind), what)
    np.testing.assert_allclose(found, other, rtol=1e-6)


# -- against the likelihood written anew --------------------------------------


def log_likelihood(rows, b, phi):
    """At arrays ``b`` and ``phi``, from the chances of each row."""
    x, c = np.asarray(rows["x"], dtype=float), rows["c"]
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    tl, tr = rows["t"].T
    low, high = np.where(c == -1, tl, low), np.where(c == 1, tr, high)
    b, phi = b[:, None], phi[:, None]

    def H(x):
        return np.where(x > 0, np.exp(phi + b * np.log(x)), 0.0)

    def chance(p, q):
        """The log of the chance to fail between, less ``-H(tl)``."""
        return H(tl) - H(p) + np.log(-np.expm1(H(p) - H(q)))

    known = np.log(b) + phi + b * np.log(low) + H(tl) - H(low)
    each = np.where(c == 0, known, chance(low, np.where(c == 0, inf, high)))
    return np.sum(rows["n"] * (each - chance(tl, tr)), axis=1)


@pytest.mark.parametrize("kind", KINDS)
def test_the_end_is_the_first_value_rejected(kind):
    """At every value between the estimate and the end some member is in the
    region, and just past it none is, on a grid of the whole line."""
    rows, model = data(kind, seed=2), fit(kind, seed=2)
    found, unit = bounds_of(model), 1.0
    hat = model.params[1], -model.params[1] * np.log(model.params[0])
    with np.errstate(all="ignore"):
        level = log_likelihood(rows, *np.array(hat)[:, None])[0] - CRIT / 2
    shapes = hat[0] * np.geomspace(1e-4, 30.0, 1500)
    places = hat[1] + np.linspace(-40.0, 15.0, 3000)
    lines = {
        "beta": (hat[0], lambda v: (np.full(3000, v), places)),
        "sf": (
            hat[1] + hat[0] * np.log(5.0),
            lambda v: (shapes, v - shapes * np.log(5.0)),
        ),
        "alpha": (-hat[1] / hat[0], lambda T: (shapes, -shapes * T)),
    }

    def most(line, value):
        b, phi = line(value)
        for _ in range(5):
            at = log_likelihood(rows, b, phi)
            k = int(np.nanargmax(at))
            ends = [max(k - 1, 0), min(k + 1, len(b) - 1)]
            b, phi = (np.linspace(*v[ends], 200) for v in (b, phi))
        return np.nanmax(log_likelihood(rows, b, phi)) - level

    both = (True, True)
    time = np.array([5.0 * unit])
    ends = {
        "beta": found.parameter("beta", CRIT, both),
        "sf": np.log(np.ravel(found.band(time, None, "Hf", CRIT, both))),
        "alpha": np.log(found.parameter("alpha", CRIT, both)),
    }
    checked = 0
    with np.errstate(all="ignore"):
        for name, (start, line) in lines.items():
            for end in ends[name]:
                if not np.isfinite(end) or end == 0:
                    continue
                for share in (0.2, 0.5, 0.8, 0.95, 1 - 1e-5):
                    value = start + share * (end - start)
                    assert most(line, value) > 0, (name, share)
                assert most(line, start + (1 + 1e-5) * (end - start)) < 0
                checked += 1
    assert checked >= 1


# -- what is shown ------------------------------------------------------------


@pytest.mark.parametrize("name, sign", [("j", 0), ("j_slope", 1)])
def test_the_function_of_a_window_is_held(name, sign):
    mpmath = pytest.importorskip("mpmath")
    v = np.r_[0.0, np.geomspace(1e-12, 600.0, 60), 0.0625, 1.0]
    found = getattr(shown, name)(Iv(v))
    with mpmath.workdps(60):
        for k, each in enumerate(v):
            u = mpmath.mpf(float(each))
            exact = mpmath.mpf(0)
            if u and sign:
                exact = u / mpmath.expm1(u) - 1
            elif u:
                exact = mpmath.log(-mpmath.expm1(-u) / u)
            assert found.lo[k] <= exact <= found.hi[k]
            assert found.hi[k] - found.lo[k] < 1e-12 * (1 + abs(exact))


def test_the_bend_of_a_window_is_held():
    mpmath = pytest.importorskip("mpmath")
    v = np.r_[np.geomspace(1e-9, 600.0, 60), 0.0625, 1.0]
    found = shown.j_bend(Iv(v))
    with mpmath.workdps(60):
        for k, each in enumerate(v):
            u = mpmath.mpf(float(each))
            exact = 1 - (u / 2 / mpmath.sinh(u / 2)) ** 2
            assert found.lo[k] <= exact <= found.hi[k]


def exact_line(mp, rows, line, x):
    """The log-likelihood at ``x`` of a line given by its five numbers, less
    the logs of the known ages."""
    origin, b_0, b_1, phi_0, phi_1 = (mp.mpf(float(v)) for v in line)
    b, phi = b_0 + x * b_1, phi_0 + x * phi_1
    ages = np.asarray(rows["x"], dtype=float)
    low, high = (ages[:, 0], ages[:, 1]) if ages.ndim == 2 else (ages, ages)

    def S(age):
        if age == inf:
            return mp.mpf(0)
        if age == 0:
            return mp.mpf(1)
        return mp.exp(-mp.exp(phi + b * (mp.log(mp.mpf(age)) - origin)))

    total = mp.mpf(0)
    for p, q, c, n, (tl, tr) in zip(
        low.tolist(), high.tolist(), rows["c"], rows["n"], rows["t"].tolist()
    ):
        window = mp.log(S(tl) - S(tr))
        if c == 0:
            z = phi + b * (mp.log(mp.mpf(p)) - origin)
            each = mp.log(b) + z - mp.exp(z)
        else:
            p, q = tl if c == -1 else p, tr if c == 1 else q
            each = mp.log(S(p) - S(q))
        total += int(n) * (each - window)
    return total


@pytest.mark.parametrize("kind", KINDS)
def test_a_line_is_held(kind):
    """The value, the slope and the second slope, against 60 digits."""
    mpmath = pytest.importorskip("mpmath")
    rows = data(kind, seed=3)
    of = shown.data_of(sp.SurpyvalData(**rows))
    shift = float(np.log(of.unit))
    lines = [
        ((1.3, 0.0, 1.0, -0.4, 0.0), 1.7),
        ((0.0, 1.8, 0.0, 0.0, 1.0), -4.0),
        ((0.0, 1.5, 0.8, -3.0, -1.5), 0.4),
    ]
    for line, x in lines:
        held = shown.Line(of, Iv([line[0]]), *line[1:])
        # (its ages are over the unit)
        there = (line[0] + shift, *line[1:])
        with mpmath.workdps(60):

            def f(x):
                return exact_line(mpmath, rows, there, x)

            middle = mpmath.mpf(x)
            h = mpmath.mpf(10) ** -15
            value = f(middle)
            slope = (f(middle + h) - f(middle - h)) / (2 * h)
            bends = [
                (f(at + h) - 2 * f(at) + f(at - h)) / h**2
                for at in (middle - 0.05, middle, middle + 0.05)
            ]
        at = Iv(np.array([[x]]))
        seen = held.value(at)
        size = 1e-10 * (1 + abs(float(value)))
        # (the unit was rounded to a double above)
        assert seen.lo[0] - size <= value <= seen.hi[0] + size
        assert seen.hi[0] - seen.lo[0] < size
        seen = held.slope(at)
        size = 1e-10 * (1 + abs(float(slope)))
        assert seen.lo[0] - size <= slope <= seen.hi[0] + size
        cell = Iv(np.array([[x - 0.05]]), np.array([[x + 0.05]]))
        assert held.bend(cell)[0] >= max(bends)
        assert held.bend(at)[0] == pytest.approx(float(bends[1]), rel=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_past_the_last_cells_it_only_falls(kind):
    """Theorems 2 and 3, against the slopes themselves further out."""
    of = shown.data_of(sp.SurpyvalData(**data(kind, seed=4)))
    for origin in (-1.0, 0.0, 1.5):
        line = shown.Line(of, origin, 0.0, 1.0, 0.3, 0.0)
        for b in (0.5, 2.0, 5.0):
            if shown._falls_on(line, b):
                x = Iv(b * np.geomspace(1.0, 5.0, 30)[:, None])
                slopes = line.slope(x)
                assert np.all(slopes.lo < 0)
    line = shown.Line(of, 0.0, 2.0, 0.0, 0.0, 1.0)
    at = own._Likelihood(of)
    with np.errstate(all="ignore"):
        best = max(np.linspace(-20, 5, 300), key=lambda v: at.at(2.0, v).value)
        top = at.at(2.0, best).value
        ends = shown._by_phi(line, best, 1.0, top - 3.0)
        if ends is not None:
            for x in np.r_[
                ends[0] - np.geomspace(0.1, 30, 20),
                ends[1] + np.geomspace(0.1, 3, 20),
            ]:
                assert at.at(2.0, x).value < top - 3.0


def test_a_line_with_a_member_is_not_below():
    of = bounds_of(fit("windows"))
    line = own._shape(of.data).line(of.b)
    with np.errstate(all="ignore"):
        top = of.look.at(of.b, of.phi).value
        assert not shown.below(line, of.phi, 0.2, top - 1e-3)
        assert shown.below(line, of.phi, 0.2, top + 1e-3)
        # (also from a place that is not the best)
        assert not shown.below(line, of.phi + 1.0, 0.2, top - 1e-3)


def test_a_path_that_leaves_the_region_is_not_one():
    of = bounds_of(fit("one entry"))
    line = shown.Line(of.data, 0.0, of.b, 0.0, of.phi - 2.0, 4.0)
    with np.errstate(all="ignore"):
        top = of.look.at(of.b, of.phi).value
        ends = [of.look.at(of.b, of.phi + v).value for v in (-2.0, 2.0)]
        # (the best is between the two)
        assert shown.joined(line, min(ends) - 1e-6)
        assert not shown.joined(line, 0.5 * (min(ends) + top))


def test_a_ceiling_over_a_cell():
    d = np.linspace(-0.3, 0.3, 401)
    for slope in (-2.0, 0.0, 0.1, 3.0):
        for bend in (-40.0, -1.0, 0.0, 5.0):
            f = 1.0 + slope * d + bend * d * d / 2
            top = shown.top_of(
                np.array([1.0]),
                np.array([abs(slope)]),
                np.array([0.3]),
                np.array([bend]),
            )
            assert np.max(f) <= top[0] <= np.max(f) + 1e-3


# -- what the bounds are ------------------------------------------------------

#: The likelihood has three peaks, one at a shape of 0.13
SEVERAL = {
    "x": [[v, v] for v in (5, 10, 10, 150)]
    + [[5, 250], [5, 250], [5, 5], [10, 10]],
    "c": [-1, -1, -1, -1, 2, 2, 1, 1],
    "n": [2, 20, 4, 60, 12, 7, 65, 30],
    "tl": [0, 0, 0, 0, 0, 2, 2, 2],
    "tr": [600, 30, 600, 600, 600, inf, inf, inf],
}


def test_another_piece_of_the_region_is_not_in_the_bound(no_searches):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = sp.Weibull.fit(**SEVERAL)
    other = model.other_peaks[0]
    assert other.below < CRIT / 2
    with pytest.warns(UserWarning, match="another peak at alpha"):
        low, high = model.param_cb("beta", method="lr")
    # (a shape between the two that no member has)
    assert other.params[1] < low
    of = bounds_of(model)
    with np.errstate(all="ignore"):
        top = of.look.at(of.b, of.phi).value
        line = own._shape(of.data).line(0.5)
        assert shown.below(line, -2.0, 0.2, top - CRIT / 2)
    # The values of alpha of the two are one range: the bound is its end
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = model.param_cb("alpha", method="lr")
    assert low < other.params[0] < high


def test_a_side_without_an_end(no_searches):
    # To a power law: failures that are known by their windows' ends
    rng = np.random.default_rng([2702, 77])
    x = 10.0 * rng.uniform(size=25) ** (1 / 1.5)
    model = sp.Weibull.fit(x, tr=10.0)
    assert ASKS["alpha"](model)[1] == inf
    assert np.all(ASKS["sf"](model)[:, 1] == 1.0)
    assert np.all(ASKS["Hf"](model)[:, 0] == 0.0)
    assert np.all(ASKS["qf"](model)[:, 1] == inf)
    assert np.all(np.isfinite(ASKS["beta"](model)))
    # To a Pareto law: six lives past one entry
    model = sp.Weibull.fit([35.1, 29.7, 28.0, 31.6, 26.2, 30.3], tl=25.0)
    low, high = ASKS["beta"](model)
    assert low == 0.0 and np.isfinite(high)
    assert ASKS["alpha"](model)[0] == 0.0
    assert np.all(ASKS["sf"](model)[:, 0] == 0.0)
    assert np.all(ASKS["ff"](model)[:, 1] == 1.0)
    assert np.all(ASKS["qf"](model)[:, 0] == 0.0)


def test_examples_that_the_searches_once_had_wrong(no_searches):
    """Those of ``test_truncated_lr_bounds.py`` (#2100)."""
    x = [14.35938, 5.29379, 11.15654, 14.90296, 9.88154, 21.47183]
    model = sp.Weibull.fit(x, tr=28.95773)
    found = np.ravel(model.quantile_cb(0.1, method="lr"))
    np.testing.assert_allclose(found, [2.009751, 10.945355], rtol=1e-6)
    x = [67.2741, 67.2741, 67.2741, 66.71703, 62.71986, 67.2741, 59.69459]
    x += [67.2741, 67.2741]
    model = sp.Weibull.fit(x, c=[1, 1, 1, 0, 0, 1, 0, 1, 1], tl=52.60166)
    low, high = model.param_cb("beta", method="lr")
    assert low == 0.0 and high == pytest.approx(40.686736, rel=1e-6)


def test_the_three_functions_are_one_band():
    model = fit("windows")
    sf = ASKS["sf"](model)
    np.testing.assert_allclose(ASKS["ff"](model), 1 - sf[:, ::-1], rtol=1e-12)
    np.testing.assert_allclose(
        ASKS["Hf"](model), -np.log(sf[:, ::-1]), rtol=1e-12
    )


@pytest.mark.parametrize("what", ASKS)
def test_a_one_sided_bound_is_an_end_of_the_two_sided(what, no_searches):
    model = fit("found failed")
    both = np.reshape(ASKS[what](model, alpha_ci=0.1), (-1, 2))
    for k, side in enumerate(("lower", "upper")):
        one = np.ravel(ASKS[what](model, alpha_ci=0.05, bound=side))
        np.testing.assert_allclose(one, both[:, k], rtol=1e-9)


@pytest.mark.parametrize("kind", ["one entry", "ranges"])
@pytest.mark.parametrize("unit", [1e-9, 3.7e5, 1e120])
def test_the_unit_of_the_ages_does_not_matter(kind, unit, no_searches):
    plain, other = fit(kind), fit(kind, unit=unit)
    np.testing.assert_allclose(ASKS["beta"](other), ASKS["beta"](plain), 1e-7)
    for what in ("alpha", "qf"):
        found = ASKS[what](other) / unit
        np.testing.assert_allclose(found, ASKS[what](plain), 1e-7)
    found = other.cb([5.0 * unit, 12.0 * unit], on="sf", method="lr")
    np.testing.assert_allclose(found, ASKS["sf"](plain), 1e-7)


def test_ages_at_which_the_functions_are_known():
    model = fit("entries")
    found = model.cb([0.0, 5.0, inf], on="sf", method="lr")
    assert found[0].tolist() == [1.0, 1.0] and found[2].tolist() == [0.0, 0.0]


# -- what is left to the searches ---------------------------------------------


@pytest.mark.parametrize("name", ["below", "joined"])
def test_what_is_not_shown_is_left_to_the_searches(name, monkeypatch):
    plain = fit("one entry")
    monkeypatch.setattr(shown, name, lambda *args: False)
    model = fit("one entry")
    low, high = bounds_of(model).parameter("beta", CRIT, (True, True))
    assert np.isnan(low) and np.isnan(high)
    asked, side = [], LikelihoodRatioSearches._lr_param_side

    def counted(self, *args):
        asked.append(args)
        return side(self, *args)

    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_param_side", counted)
    found = ASKS["beta"](model)
    assert asked
    monkeypatch.undo()
    np.testing.assert_allclose(found, ASKS["beta"](plain), rtol=1e-6)


def test_what_it_is_not_asked_of():
    rows = data("one entry")
    x = rows["x"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert bounds_of(sp.Weibull.fit(x)) is None
        assert bounds_of(sp.LogNormal.fit(**rows)) is None
        weighted = sp.Weibull.fit(x, tl=4.0, w=np.linspace(1, 2, len(x)))
        assert weighted.surv_data.w is not None
        assert shown.data_of(weighted.surv_data) is None
        # (another likelihood than the model's)
        model = sp.Weibull.fit(**rows)
        assert own.truncated_bounds(model, lambda p: float(p[0])) is None
        # A parameter that is held, and an offset
        held = sp.Weibull.fit(x, tl=4.0, fixed={"beta": 2.0})
        low, high = held.param_cb("alpha", method="lr")
        assert held.__dict__["_lr_direct"][1] is None
        assert low < held.params[0] < high


def test_the_density_and_the_hazard_are_searched_for(monkeypatch):
    def refuse(*args):
        raise AssertionError("asked")

    model = fit("one entry")
    monkeypatch.setattr(own, "truncated_bounds", refuse)
    for on in ("hf", "df"):
        low, high = np.ravel(model.cb([8.0], on=on, method="lr"))
        assert low < high


# -- the whole region ---------------------------------------------------------


def members(rows, params, cut, widest=1e3):
    """The members on a grid of the plane, by the likelihood written anew:
    their shapes and ``phi``."""
    beta, phi = params[1], -params[1] * np.log(params[0])
    top = log_likelihood(rows, np.array([beta]), np.array([phi]))[0]
    b = beta * np.geomspace(1e-2, widest**0.5, 400)
    ages = np.asarray(rows["x"], dtype=float)
    middle = np.log(np.median(ages))
    z = np.linspace(-12.0, 8.0, 300)
    b, z = (v.ravel() for v in np.meshgrid(b, z))
    at = z - b * middle
    value = np.concatenate(
        [
            log_likelihood(rows, *part)
            for part in zip(np.array_split(b, 20), np.array_split(at, 20))
        ]
    )
    inside = 2.0 * (top - value) <= cut
    return b[inside], at[inside]


@pytest.mark.parametrize("cut", [CRIT, 15.0])
@pytest.mark.parametrize("kind", KINDS)
def test_no_member_is_past_the_whole_regions_ends(kind, cut):
    rows, model = data(kind, seed=5), fit(kind, seed=5)
    whole = whole_region(model, cut)
    with np.errstate(all="ignore"):
        b, phi = members(rows, model.params, cut)
        q = np.log(-np.log1p(-0.1))
        values = {
            ("beta", None): b,
            ("alpha", None): np.exp(-phi / b),
            ("sf", 5.0): np.exp(-np.exp(phi + b * np.log(5.0))),
            ("Hf", 12.0): np.exp(phi + b * np.log(12.0)),
            ("qf", 0.1): np.exp((q - phi) / b),
        }
    assert len(b) > 50
    for (on, at), found in values.items():
        low, high = whole.ends(on, at)
        assert low.outer <= found.min() and found.max() <= high.outer, on
        assert low.outer <= low.inner and not high.inner > high.outer
        # (the distance that is not known, on the scale it is found on)
        for end in (low, high):
            if 0 < end.outer < (1.0 if on == "sf" else inf):
                assert end.inner == pytest.approx(end.outer, rel=1e-3), on


def test_it_holds_every_piece():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = sp.Weibull.fit(**SEVERAL)
        low, high = model.param_cb("beta", method="lr")
    other = model.other_peaks[0].params[1]
    whole = whole_region(model, CRIT)
    assert [piece.member for piece in whole.pieces] == [True, True]
    near, far = whole.pieces
    assert near.low < other < near.high < low and high <= far.high
    ends = whole.ends("beta")
    assert ends.low.outer == near.low < other
    assert far.low == pytest.approx(low, rel=1e-6)
    assert ends.high.outer == pytest.approx(high, rel=1e-6)


def test_with_one_piece_it_is_the_bound():
    model = fit("entries")
    whole = whole_region(model, CRIT)
    assert len(whole.pieces) == 1
    for on, at in (("beta", None), ("alpha", None), ("sf", 5.0), ("qf", 0.1)):
        ask = {"sf": lambda: model.cb([at], method="lr")}.get(
            on,
            (
                (lambda: model.quantile_cb([at], method="lr"))
                if on == "qf"
                else (lambda: model.param_cb(on, method="lr"))
            ),
        )
        low, high = whole.ends(on, at)
        np.testing.assert_allclose(
            [low.outer, high.outer], np.ravel(ask()), rtol=1e-5
        )


def test_what_is_not_shown_is_taken_to_have_members(monkeypatch):
    model = fit("one entry")
    from surpyval.univariate.parametric.fitters import _truncated_whole as of

    monkeypatch.setattr(of.Whole, "_none", lambda *args: False)
    monkeypatch.setattr(of.Whole, "_none_above", lambda *args: False)
    whole = whole_region(model, CRIT)
    ends = whole.ends("beta")
    assert ends.high.outer == inf and np.isfinite(ends.high.inner)
    low, high = whole.ends("sf", 5.0)
    assert (low.outer, high.outer) == (0.0, 1.0)
    assert 0 < low.inner < high.inner < 1


def test_the_whole_region_is_not_asked_of_other_models():
    rows = data("one entry")
    assert whole_region(sp.LogNormal.fit(**rows), 15.0) is None
    held = sp.Weibull.fit(**rows, fixed={"beta": 2.0})
    assert whole_region(held, 15.0) is None
    with pytest.raises(ValueError, match="cut"):
        whole_region(sp.Weibull.fit(**rows), 0.0)


def test_the_page_is_not_called_read():
    """Lean has nothing of it, so nothing rests on it as proven."""
    assert not [name for name in READ if "truncated_bounds" in name]

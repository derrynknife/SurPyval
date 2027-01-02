"""The likelihood-ratio bounds that are solved directly
(``surpyval.univariate._direct_lr``, docs/proofs/direct_lr_bounds): against
the searches, against 60 digits, and each line of the page by itself."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval import AcceleratedLife, life_models
from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate import _direct_lr as direct
from surpyval.univariate.parametric.fitters._truncated_bounds import (
    TruncatedBounds,
)
from surpyval.univariate.regression._likelihood_ratio import lr_search

mp = pytest.importorskip("mpmath")

LAWS = {
    "Weibull": (10.0, 2.0),
    "Gumbel": (2.0, 1.5),
    "GumbelLEV": (2.0, 1.5),
    "Normal": (2.0, 1.5),
    "LogNormal": (2.0, 0.5),
    "Logistic": (2.0, 1.5),
    "LogLogistic": (10.0, 3.0),
}
LOGGED = ("Weibull", "LogNormal", "LogLogistic")
CRIT = critical_value(0.05, "two-sided")
BOTH = (True, True)


def _units(name, n=30, seed=1):
    """Failures, running units, units found failed, and failures between two
    looks, with counts."""
    dist = getattr(surv, name)
    np.random.seed(seed)
    x = np.asarray(dist.random(n, *LAWS[name]), dtype=float)
    c = np.zeros(n, dtype=int)
    c[::4], c[1::7], c[2::5] = 1, -1, 2
    both = np.column_stack([x, x])
    size = np.abs(x) + 0.1
    both[c == 1] -= 0.2 * size[c == 1, None]
    both[c == -1] += 0.2 * size[c == -1, None]
    both[c == 2, 0] -= 0.1 * size[c == 2]
    both[c == 2, 1] += 0.1 * size[c == 2]
    return dist, both, c, 1 + np.arange(n) % 3


def _fit(name, **more):
    dist, x, c, n = _units(name, **more)
    return dist.fit(x, c=c, n=n)


def _solved(model):
    return direct.for_model(
        model, lambda p: model._lr_searches()._lr_full_neg_ll(p)
    )


@pytest.fixture
def searched(monkeypatch):
    """What a model gives by the searches alone."""

    def ask(make, asked):
        with monkeypatch.context() as patch:
            patch.setattr(direct, "_LEAST_CRIT", np.inf)
            return asked(make())

    return ask


def _asks(names, at, Z=()):
    return {
        "sf": lambda m: m.cb(at, *Z, on="sf", method="lr"),
        "ff": lambda m: m.cb(at, *Z, on="ff", method="lr", alpha_ci=0.2),
        "Hf": lambda m: m.cb(at, *Z, on="Hf", method="lr", bound="upper"),
        "quantile": lambda m: m.quantile_cb([0.1, 0.8], *Z, method="lr"),
        **{
            name: lambda m, name=name: m.param_cb(name, method="lr")
            for name in names
        },
    }


@pytest.mark.parametrize("name", LAWS)
def test_the_searches_give_the_same(name, searched):
    model = _fit(name)
    assert _solved(model) is not None
    at = np.asarray(model.qf([0.1, 0.6]))
    for what, ask in _asks(model.dist.parameter_names, at).items():
        theirs = searched(lambda: _fit(name), ask)
        np.testing.assert_allclose(ask(model), theirs, rtol=2e-6, err_msg=what)


REGRESSIONS = {
    "WeibullPH": (surv.WeibullPH, 2),
    "WeibullAFT": (surv.WeibullAFT, 2),
    "GumbelPH": (surv.GumbelPH, 2),
    "LogLogisticPO": (surv.PO(surv.LogLogistic), 2),
    "LogisticPO": (surv.LogisticPO, 1),
    "LogNormalAFT": (surv.LogNormalAFT, 1),
    "LogLogisticAFT": (surv.AFT(surv.LogLogistic), 1),
    "Weibull Power": (AcceleratedLife(surv.Weibull, life_models.Power), 1),
    "LogNormal Eyring": (
        AcceleratedLife(surv.LogNormal, life_models.Eyring),
        1,
    ),
    "Normal Linear": (AcceleratedLife(surv.Normal, life_models.Linear), 1),
    "Weibull GeneralLogLinear": (
        AcceleratedLife(surv.Weibull, life_models.GeneralLogLinear),
        2,
    ),
}


def _fit_regression(name):
    fitter, k = REGRESSIONS[name]
    rng = np.random.default_rng(3)
    Z = rng.choice([1.0, 1.5, 2.5], (40, k))
    x = 20 * rng.weibull(3, 40) / Z[:, 0]
    c = (np.arange(40) % 4 == 0).astype(int)
    return fitter.fit(x, Z=Z, c=c)


@pytest.mark.parametrize("name", REGRESSIONS)
def test_the_searches_give_the_same_of_a_regression(name, searched):
    model = _fit_regression(name)
    assert lr_search(model, True).solved() is not None
    names = [v for v in model.parameter_names if v != model.life_parameter]
    Z = [[2.0] * REGRESSIONS[name][1]]
    for what, ask in _asks(names, [4.0, 12.0], (Z,)).items():
        theirs = searched(lambda: _fit_regression(name), ask)
        np.testing.assert_allclose(ask(model), theirs, rtol=2e-6, err_msg=what)


@pytest.mark.parametrize("name", ["GumbelPH", "LogLogisticPO", "LogisticPO"])
def test_every_kind_of_unit_and_covariates_far_from_0(name, searched):
    """And units found failed, or between two times, with counts."""
    fitter, k = REGRESSIONS[name]
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(40, k))
    x = 20 * rng.weibull(3, 40) * np.exp(-0.2 * Z[:, 0])
    x = np.column_stack([x, x])
    c = np.arange(40) % 4 - 1
    x[c == 2] += [-2.0, 3.0]
    x[c == 1] *= 0.7
    x[c == -1] += 4.0
    n = rng.integers(1, 4, 40)

    def fit(far):
        return fitter.fit(x, Z=Z + far, c=c, n=n)

    model, moved = fit(0.0), fit(30.0)
    for at in (model, moved):
        assert lr_search(at, True).solved() is not None
    names = [v for v in model.parameter_names if v != model.life_parameter]
    asks = _asks(names, [9.0, 18.0], ([[0.5] * k],))
    for what, ask in asks.items():
        theirs = searched(lambda: fit(0.0), ask)
        np.testing.assert_allclose(ask(model), theirs, rtol=2e-6, err_msg=what)
    for ask in (
        lambda m, z: m.cb([9.0], [[z] * k], on="sf", method="lr"),
        lambda m, z: m.quantile_cb([0.2], [[z] * k], method="lr"),
        lambda m, z: m.param_cb("coef_0", method="lr"),
    ):
        np.testing.assert_allclose(ask(moved, 30.5), ask(model, 0.5), 1e-7)


# -- against 60 digits ----------------------------------------------------

_EXACT = {
    "sev": (
        lambda z: z - mp.exp(z),
        lambda z: -mp.exp(z),
        lambda z: mp.log(-mp.expm1(-mp.exp(z))),
    ),
    "normal": (
        lambda z: -z * z / 2 - mp.log(2 * mp.pi) / 2,
        lambda z: mp.log(mp.erfc(z / mp.sqrt(2)) / 2),
        lambda z: mp.log(mp.erfc(-z / mp.sqrt(2)) / 2),
    ),
    "logistic": (
        lambda z: z - 2 * mp.log1p(mp.exp(z)),
        lambda z: -mp.log1p(mp.exp(z)),
        lambda z: -mp.log1p(mp.exp(-z)),
    ),
}
_EXACT["lev"] = (
    lambda z: _EXACT["sev"][0](-z),
    lambda z: _EXACT["sev"][2](-z),
    lambda z: _EXACT["sev"][1](-z),
)
_CLASS = {
    "sev": direct._SEV,
    "lev": direct._LEV,
    "normal": direct._NORMAL,
    "logistic": direct._LOGISTIC,
}


@pytest.mark.parametrize("name", _EXACT)
def test_each_law_in_250_digits(name):
    """The log, its slope and its second slope, and the same of a chance
    between two places, near and far."""
    with mp.workdps(250):
        for z in (-30.0, -3.0, -0.4, 0.0, 0.7, 2.0, 5.0):
            for exact, ours in zip(_EXACT[name], _CLASS[name][:3]):
                found = [float(v[0]) for v in ours(np.array([z]))]
                at = mp.mpf(z)
                true = [exact(at), mp.diff(exact, at), -mp.diff(exact, at, 2)]
                assert found == pytest.approx(
                    [float(v) for v in true], rel=1e-11, abs=1e-250
                )
        above = _EXACT[name][1]

        def chance(at, by):
            return mp.log(mp.exp(above(at)) - mp.exp(above(at + by)))

        for z in (-4.0, -0.5, 0.3, 1.5):
            for width in (1e-9, 1e-3, 0.4, 2.0, 30.0):
                found = direct._between(
                    _CLASS[name], np.array([z]), np.array([width])
                )
                at = (mp.mpf(z), mp.mpf(width))
                h = mp.mpf(10) ** -18 * at[1]
                true = [
                    chance(*at),
                    (chance(at[0] + h, at[1]) - chance(at[0] - h, at[1]))
                    / (2 * h),
                    (chance(at[0], at[1] + h) - chance(at[0], at[1] - h))
                    / (2 * h),
                ]
                assert [float(v[0]) for v in found[:3]] == pytest.approx(
                    [float(v) for v in true], rel=1e-10, abs=1e-12
                )


SMALL = {
    "one failure": ([3.0, 1.0, 2.0, 8.0, 5.0], [0, 1, 1, -1, 1]),
    "two failures": ([1.0, 2.5], [0, 0]),
    "one of 21": ([5.0] + [6.0] * 3 + [4.0] * 17, [0] + [1] * 20),
}


@pytest.mark.parametrize("alpha_ci", [0.5, 0.05, 1e-6, 1e-10])
@pytest.mark.parametrize("data", SMALL)
@pytest.mark.parametrize("name", ["Weibull", "GumbelLEV", "Normal"])
def test_an_end_in_60_digits(name, data, alpha_ci):
    """At the end of the standard value the log-likelihood is as low as the
    level allows and at its highest for that value: both to 60 digits, solved
    again from there, move it by nothing."""
    x, c = SMALL[data]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(surv, name).fit(x, c=c)
    solved = _solved(model)
    crit = critical_value(alpha_ci, "two-sided")
    t = 2.2
    u = np.log(t) if name in LOGGED else t
    ends = solved._straight(np.array([u]), np.ones((1, 1)), crit, BOTH)
    law = _EXACT[
        {"Weibull": "sev", "GumbelLEV": "lev", "Normal": "normal"}[name]
    ]
    with mp.workdps(60):
        y = [mp.log(v) if name in LOGGED else mp.mpf(v) for v in x]
        at = mp.log(mp.mpf(t)) if name in LOGGED else mp.mpf(t)

        def level(b, a):
            total = sum(d == 0 for d in c) * mp.log(b)
            return total + sum(
                law[(0, 1, 2)[d]](b * v + a) for v, d in zip(y, c)
            )

        def slopes(b, a):
            return (
                mp.diff(lambda v: level(v, a), b),
                mp.diff(lambda v: level(b, v), a),
            )

        start = solved.region.theta_of(np.zeros(2))
        top = mp.findroot(slopes, tuple(map(float, start)), tol=1e-50)
        lowest = level(*top) - mp.mpf(crit) / 2
        middle = top[0] * at + top[1]
        for way, end in zip((-1, 1), (float(v[0]) for v in ends)):

            def best(b, end=end):
                return mp.diff(lambda v: level(v, end - v * at), b)

            low, high = mp.log(top[0]) - 12, mp.log(top[0]) + 12
            for _ in range(45):
                mid = (low + high) / 2
                low, high = (
                    (mid, high) if best(mp.exp(mid)) > 0 else (low, mid)
                )
            found = mp.findroot(
                lambda b, z: (
                    b * mp.diff(lambda v: level(v, z - v * at), b),
                    level(b, z - b * at) - lowest,
                ),
                (mp.exp(low), mp.mpf(end)),
                tol=1e-40,
            )
            assert way * (found[1] - middle) > 0
            assert abs(found[1] - end) < 1e-9 * abs(found[1] - middle)


# -- the lines of the page, each by itself ---------------------------------


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("depth", [0.1, 2.0, 15.0])
def test_no_member_is_beyond_what_the_page_allows(name, depth):
    """Lemma 2 and Theorem 2, at places and in directions that are nowhere
    near an end, and Theorem 3 from them."""
    region = _solved(_fit(name)).region
    rng = np.random.default_rng(7)
    ways = rng.normal(size=(300, 2))
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    members = ways * rng.uniform(0, 3 * np.sqrt(2 * depth), 300)[:, None]
    members = members[region.look(members)[0] >= -depth]
    assert len(members) > 30
    about = region.within(depth)
    assert np.all(members @ about.slopes.T <= about.ends + 1e-9)
    assert np.max(np.linalg.norm(members, axis=1)) <= about.radius
    # (each is a tangent: it touches at its place, and is above beside it)
    far = np.linalg.norm(about.places, axis=1)
    for k in range(len(far)):
        near = about.places[k] + 0.1 * far[k] * ways
        near = np.vstack([about.places[k], near])
        above = far[k] * (about.ends[k] - near @ about.slopes[k])
        height = region.look(near)[0] + depth
        assert np.all(height <= above + 1e-9)
        assert height[0] == pytest.approx(above[0], abs=1e-9)
    ages = region.b + members @ region.in_b
    least = region._least_b(depth)
    assert 0 < least <= np.min(ages)
    for _ in range(40):
        w = rng.normal(size=(1, 2)) * 10 ** rng.uniform(-3, 1)
        most = region._most(about, w)[0]
        assert np.max(members @ w[0]) <= most + 1e-9
        x = rng.normal(size=(1, 2)) * np.sqrt(depth) * 0.7
        (value,), slope, _ = region.look(x)
        if not np.isfinite(value):
            continue
        inside = x[0] * min(1.0, depth / max(-value, 1e-300))
        assert region.look(inside[None])[0][0] >= -depth - 1e-9
        v, by = rng.normal(size=2), 10 ** rng.uniform(-1, 1)
        rest = slope + by * v
        gap = value + depth + region._most(about, rest)[0] - rest[0] @ x[0]
        assert np.max(members @ v) <= v @ x[0] + gap / by + 1e-9
        # (as the steps ask it, in the direction they would look in)
        v = -slope + 0.3 * rng.normal(size=(1, 2))
        gap, by = region._beyond(
            about, v, x, inside[None], np.array([value]), slope
        )
        # (Theorem 2 written out once more)
        rest = slope + by * v
        said = value + depth + region._most(about, rest)[0] - rest[0] @ x[0]
        said = said / by[0] + v[0] @ (x[0] - inside)
        # (which is of a multiplier above 0: nothing is said without)
        said = max(said, 0.0) if by[0] > 0 else np.inf
        assert gap[0] == pytest.approx(said, rel=1e-9, abs=1e-9)
        assert np.max((members - inside) @ v[0]) <= gap[0] + 1e-9
        v = v[0]
        # The time (q - m . x) / b, from the member inside
        q = rng.normal()
        time = (q - v @ inside) / (region.b + region.in_b @ inside)
        along = -(time * region.in_b + v)
        G = max(np.max((members - inside) @ along), 0.0)
        assert np.max((q - members @ v) / ages) <= time + G / least + 1e-9


def test_nothing_is_open_where_one_unit_is_known_to_have_failed():
    """Theorem 1, for one failure and a level of 99.99%."""
    model = surv.Weibull.fit([3, 1, 2, 8, 5], c=[0, 1, 1, -1, 1])
    solved = _solved(model)
    crit = critical_value(1e-4, "two-sided")
    none = np.zeros((1, 0))
    ff = solved.band(np.array([3.0]), none, "ff", crit, BOTH)
    assert 0 < ff[0][0] < ff[1][0] < 1
    low, high = solved.quantiles(np.array([0.1]), none, crit, BOTH)
    assert 0 < low[0] < 1e-200 and 1e7 < high[0] < 1e10


def test_an_end_that_was_not_shown_is_not_given():
    """It is left to the searches, alone among the others."""
    ends = direct._Ends(
        value=np.array([2.0, 2.0, np.inf]),
        beyond=np.array([1e-9, 1e-3, 0.0]),
        at_top=np.zeros(3),
    )
    shown = direct._shown(ends)
    assert shown[0] == 2.0 and np.all(np.isnan(shown[1:]))
    solved = _solved(surv.Weibull.fit(X))
    lower, _, left = direct.filled(
        lambda: solved, CRIT, (True, False), 3, lambda _: (shown, shown)
    )
    assert left.tolist() == [False, True, True] and lower[0] == 2.0


# -- what is not solved ----------------------------------------------------


class _Mine(type(surv.Weibull)):  # type: ignore[misc]
    __module__ = "mine"


X = [3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 11.0]
#: Ages whose likelihood has a peak with an offset (X has none, and is refused)
PEAKED = [13.0, 14.0, 15.0, 15.5, 16.0, 16.5, 17.0, 18.0, 19.0, 21.0]


@pytest.mark.parametrize(
    "fit",
    [
        lambda: surv.Weibull.fit(PEAKED, offset=True, tl=1.0),
        lambda: surv.Weibull.fit(
            X + [30.0] * 3, c=[0] * 7 + [1] * 3, lfp=True
        ),
        lambda: surv.Weibull.fit([0.0, *X], zi=True),
        lambda: surv.Weibull.fit(X, fixed={"beta": 2.0}),
        lambda: surv.LogNormal.fit(X, tl=1.0),
        lambda: surv.Weibull.fit([3, 5, 4, 6, 9], c=[-1, 1, 1, -1, -1]),
        lambda: surv.Weibull.fit(X, how="MPS"),
        lambda: surv.Gamma.fit(X),
        lambda: _Mine("Weibull").fit(X),
    ],
    ids=[
        "offset and late entry",
        "limited share",
        "zeros",
        "held",
        "late entry",
        "nobody known to have failed at a time",
        "another method",
        "another law",
        "a law of the user's own",
    ],
)
def test_other_fits_are_left_to_the_searches(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit()
    assert _solved(model) is None


def test_each_reason_is_asked_for_by_itself():
    """A parameter held at its best value, and a window that changes next to
    nothing, are fits at the top of the page's own likelihood."""
    best = surv.Weibull.fit(X)
    held = surv.Weibull.fit(X, fixed={"beta": float(best.params[1])})
    assert _solved(best) is not None and _solved(held) is None
    ends = held.param_cb("alpha", method="lr")
    assert np.ptp(ends) < 0.98 * np.ptp(best.param_cb("alpha", method="lr"))
    seen = surv.Weibull.fit(X, tl=1e-9)
    # (another page's: ``test_truncated_bounds.py``)
    assert isinstance(_solved(seen), TruncatedBounds)

    rng = np.random.default_rng(2)
    Z, x = rng.normal(size=(30, 1)), 10 * rng.weibull(2, 30)
    free = surv.WeibullPH.fit(x, Z=Z)
    held = surv.WeibullPH.fit(x, Z=Z, fixed={"beta": float(free.params[1])})
    assert lr_search(free, True).solved() is not None
    ends = held.param_cb("alpha", method="lr")
    assert np.ptp(ends) < 0.99999 * np.ptp(free.param_cb("alpha", method="lr"))


def test_another_likelihood_is_left_to_the_searches():
    """A fit that is not at the top, and one whose own likelihood is not the
    page's."""
    model = surv.Weibull.fit(X)

    def neg_ll(p):
        return model._lr_searches()._lr_full_neg_ll(p)

    assert direct.for_model(model, neg_ll) is not None
    assert (
        direct.for_model(model, lambda p: neg_ll(p) + 0.01 * p[1] ** 2) is None
    )
    model.params = model.params * 1.01
    assert direct.for_model(model, neg_ll) is None


def test_other_regressions_are_left_to_the_searches():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 1))
    x = 10 * rng.weibull(2, 30)
    for fitter, more in (
        (surv.WeibullPH, {"tl": 0.5 * np.min(x)}),
        (surv.LogNormalPH, {}),
        (surv.WeibullPO, {}),
        (surv.PH(surv.LogLogistic), {}),
        # (these multiply the age itself)
        (surv.LogisticAFT, {}),
        (surv.GumbelAFT, {}),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(x, Z=Z, **more)
            assert lr_search(model, True).solved() is None


def test_times_of_every_kind_together():
    """The start, no time and a missing one beside others, as the searches
    have them, with their warning of the one missing."""
    model = surv.Weibull.fit(X)
    with pytest.warns(RuntimeWarning, match="could not be found at t = .nan"):
        found = model.cb([0.0, 5.0, np.nan, np.inf], method="lr")
    assert found[0].tolist() == [1, 1] and found[3].tolist() == [0, 0]
    assert np.all(np.isnan(found[2]))
    alone = model.cb(5.0, method="lr")
    np.testing.assert_allclose(found[1], alone, rtol=1e-12)


@pytest.mark.parametrize("unit", [1e-9, 1e6, 1e9])
@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Logistic"])
def test_the_unit_of_the_times_makes_no_difference(name, unit):
    """A quantile and a location are found in as many looks, and as well."""
    dist, x, c, n = _units(name)
    asked = np.array([0.01, 0.3, 0.95]), np.zeros((3, 0)), CRIT, BOTH
    found, looks = [], []
    for by in (1.0, unit):
        solved = _solved(dist.fit(by * x, c=c, n=n))
        assert solved.region.within(0.5 * CRIT + solved.below_top)
        before = solved.region.looks
        found.append(np.array(solved.quantiles(*asked)) / by)
        looks.append(solved.region.looks - before)
        found.append(np.array(solved.parameter("mu", CRIT, BOTH)) / by)
    np.testing.assert_allclose(found[2], found[0], rtol=1e-7)
    np.testing.assert_allclose(found[3], found[1], rtol=1e-7)
    assert max(looks) <= 20


@pytest.mark.parametrize("stress", [0.0, -1.0])
def test_a_stress_with_no_log_says_nothing_of_its_own(stress, searched):
    fitter = AcceleratedLife(surv.Weibull, life_models.Power)

    def make():
        return fitter.fit(X * 3, Z=[[1.0]] * 7 + [[1.5]] * 7 + [[2.0]] * 7)

    def said(model):
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            model.cb([3.0], [[stress]], method="lr")
            model.quantile_cb([0.3], [[stress]], method="lr")
        return sorted({str(w.message) for w in told})

    assert said(make()) == searched(make, said)


def test_a_saved_model_keeps_none_of_it():
    model = surv.Weibull.fit(X)
    model.param_cb("beta", method="lr")
    assert "_lr_direct" in model.__dict__
    assert "_lr_direct" not in model.__getstate__()


# -- many units: the steps are led by sums --------------------------------


def _of_many(law, size, seed=912820):
    """Units that failed, still ran, or were found failed, and their region."""
    rng = np.random.default_rng(seed)
    x = 100 * rng.weibull(1.6, size)
    if law not in LOGGED:
        x = 100 + 20 * rng.gumbel(size=size)
    end = np.quantile(x, 0.7)
    c = np.where(x > end, 1, np.where(rng.random(size) < 0.2, -1, 0))
    return getattr(surv, law).fit(np.minimum(x, end), c)


def _ends_of(model, monkeypatch, many):
    """Its bounds with the sums from ``many`` rows on, and the rows looked at
    for them, in places."""
    monkeypatch.setattr(direct, "_MANY", many)
    solved, asked = _solved(model), []
    real = direct.Region._look
    monkeypatch.setattr(
        direct.Region,
        "_look",
        lambda self, X, bends: asked.append(len(X)) or real(self, X, bends),
    )
    t = np.quantile(model.data["x"], np.linspace(0.01, 0.99, 20))
    none = np.zeros((len(t), 0))
    found = [solved.band(t, none, "Hf", CRIT, BOTH)]
    found.append(solved.quantiles(np.array([0.1]), none[:1], CRIT, BOTH))
    for name in model.dist.parameter_names:
        found.append(np.array(solved.parameter(name, CRIT, BOTH))[:, None])
    monkeypatch.setattr(direct.Region, "_look", real)
    ends = np.concatenate([np.asarray(each) for each in found], axis=1)
    at = [model.Hf(t), model.qf([0.1]), np.asarray(model.params)]
    return ends, np.concatenate(at), sum(asked), solved


@pytest.mark.parametrize("law", list(LAWS))
def test_the_sums_say_what_every_row_does_near_the_top(law):
    region = _solved(_of_many(law, 5_000)).region
    turn = np.linspace(0, 2 * np.pi, 24)
    X = 2.0 * np.column_stack([np.cos(turn), np.sin(turn)])
    near, rows = direct._NearTop(region).look(X), region.look(X)
    for ours, known in zip(near, rows):
        np.testing.assert_allclose(ours, known, rtol=0, atol=1e-8)


@pytest.mark.parametrize("law", list(LAWS))
def test_bounds_led_by_the_sums_are_the_same(law, monkeypatch):
    model = _of_many(law, 3_000)
    plain, at, looks, _ = _ends_of(model, monkeypatch, 10**9)
    ours, _, fewer, solved = _ends_of(model, monkeypatch, 0)
    assert solved.region.near_top() is not None
    assert np.all(np.isfinite(ours))
    assert np.max(np.abs(ours - plain) / np.abs(plain - at)) < 1e-9
    assert fewer < 0.5 * looks
    # (each the same to the last bit whatever is asked for beside it)
    t = np.quantile(model.data["x"], np.linspace(0.01, 0.99, 20))
    for k in (0, 7, 19):
        alone = solved.band(t[[k]], np.zeros((1, 0)), "Hf", CRIT, BOTH)
        assert np.ravel(alone).tolist() == ours[:, k].tolist()


@pytest.mark.parametrize("wrong", ["far off", "not a number", "elsewhere"])
def test_nothing_rests_on_the_sums(wrong, monkeypatch):
    """What is said of an end is from every row: sums that lead to a wrong
    place cost steps."""
    model = _of_many("Weibull", 2_000)
    plain, at, _, _ = _ends_of(model, monkeypatch, 10**9)
    real = direct._NearTop.look

    def off(self, X, bends=True):
        value, slope, second = real(self, X, bends)
        if wrong == "not a number":
            return value * np.nan, slope, second
        if wrong == "far off":
            return 0.2 * value, 0.2 * slope, 0.2 * second
        return value, slope[:, ::-1], second

    monkeypatch.setattr(direct._NearTop, "look", off)
    ours, _, _, _ = _ends_of(model, monkeypatch, 0)
    assert np.all(np.isfinite(ours))
    assert np.max(np.abs(ours - plain) / np.abs(plain - at)) < 1e-7


def test_where_there_are_no_sums(monkeypatch):
    """Few rows, a failure between two times, or covariates."""
    assert _solved(_of_many("Weibull", 500)).region.near_top() is None
    monkeypatch.setattr(direct, "_MANY", 0)
    assert _solved(_of_many("Weibull", 500)).region.near_top() is not None
    x = [3.0, 4, 5, [6, 7], 8, 9]
    assert _solved(surv.Weibull.fit(x)).region.near_top() is None
    rng = np.random.default_rng(4)
    model = surv.WeibullAFT.fit(rng.weibull(2, 40), rng.normal(size=(40, 1)))
    assert lr_search(model, True).solved().region.near_top() is None

"""The likelihood-ratio bounds of an Exponential with an offset on truncated
lives (#2043).

Below every entry time the likelihood does not depend on the offset: where
the level allows one there it allows them all, and a quantile, the mean and
``sf`` have no lower end. The search stopped on the way, often in silence:
the median of 15 lives past 20 had the lower end 25.46. With different entry
times the likelihood has a kink at each, where the search could stop too.

The region is worked out again here, one offset at a time, by a likelihood
and root searches of the test's own.
"""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

import surpyval as sp

ONE = np.round(20 + 9 * np.random.default_rng(0).exponential(1, 15), 3)
#: Each life's own entry time; and lives seen in a window, some censored
ENTRIES = dict(
    x=[37.88, 26.752, 31.712, 24.765, 20.271, 23.905, 25.779, 21.037]
    + [20.52, 29.006, 29.81, 30.493, 22.049, 39.639, 32.888],
    tl=[16.52, 19.773, 16.889, 16.511, 19.926, 20.0, 19.99, 18.459]
    + [16.507, 21.663, 19.675, 13.55, 20.736, 20.0, 20.1],
)
WINDOW = dict(
    x=[20.39, 21.2, 21.9, 22.4, 23.0, 23.1, 24.9, 25.0, 27.7, 29.5, 31.2],
    c=[0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    tl=[20.0] * 11,
    tr=[33.79] * 11,
)
CASES = {
    "one entry time": dict(x=ONE.tolist(), tl=[20.0] * 15),
    "entry times": ENTRIES,
    "a window, censored": WINDOW,
}
INF = np.inf


def _fit(case):
    asked = {**case}
    for name in ("tl", "tr"):
        if name in asked and len(set(asked[name])) == 1:
            asked[name] = asked[name][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Exponential.fit(offset=True, **asked)


def _log_lik(case, g, rate):
    x, tl = np.array(case["x"]), np.array(case["tl"])
    c = np.array(case.get("c", np.zeros(x.size)))
    tr = np.array(case.get("tr", np.full(x.size, INF)))
    a = np.maximum(tl, g)
    if np.any((c == 0) & (x < g)):
        return -INF
    past = np.exp(-rate * (tr - a))
    log_f = np.log(rate) - rate * (x - a)
    with np.errstate(divide="ignore"):
        log_s = np.log(np.exp(-rate * np.maximum(x - a, 0.0)) - past)
    return np.where(c == 0, log_f, log_s).sum() - np.log1p(-past).sum()


def _region(case, alpha_ci, also=()):
    """Offsets of the region, with the least and greatest rate at each, and
    whether it goes on below them for good."""
    x = np.array(case["x"])
    top = x[np.array(case.get("c", np.zeros(x.size))) == 0].min()
    kinks = [t for t in [*case["tl"], *also] if t < top]
    grid = np.unique([*np.linspace(min(kinks) - 3, top, 800), *kinks, top])

    def best(g):
        found = minimize_scalar(
            lambda u: -_log_lik(case, g, np.exp(u)),
            bounds=(-9, 2),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return found.x, -found.fun

    at = [best(g) for g in grid]
    least = max(height for _, height in at) - chi2.ppf(1 - alpha_ci, 1) / 2
    rows = []
    for g, (u, height) in zip(grid, at):
        if height >= least:

            def over(v, g=g):
                return _log_lik(case, g, np.exp(v)) - least

            # (a window can allow every rate down to 0)
            low = 0.0
            if over(-16) < 0:
                low = np.exp(brentq(over, -16, u))
            rows.append((g, low, np.exp(brentq(over, u, 4))))
    return np.array(rows), at[0][1] >= least


def _of(kind, at):
    """The function of the offset and the rate, and where it goes as the
    offset falls for good."""
    if kind == "gamma":
        return lambda g, r: g, [-INF]
    if kind == "failure_rate":
        return lambda g, r: r, []
    if kind == "quantile":
        return lambda g, r: g - np.log1p(-at) / r, [-INF]
    if kind == "mean":
        return lambda g, r: g + 1 / r, [-INF]
    if kind == "mrl":
        return lambda g, r: np.maximum(g - at, 0) + 1 / r, []

    def H(g, r):
        return r * np.maximum(at - g, 0)

    return {
        "sf": (lambda g, r: np.exp(-H(g, r)), [0.0]),
        "ff": (lambda g, r: -np.expm1(-H(g, r)), [1.0]),
        "Hf": (H, [INF]),
        "hf": (lambda g, r: np.where(at >= g, r, 0.0), []),
        "df": (lambda g, r: np.where(at >= g, r, 0) * np.exp(-H(g, r)), [0.0]),
    }[kind]


def _ask(model, kind, at, **ask):
    if kind in ("gamma", "failure_rate"):
        return np.ravel(model.param_cb(kind, method="lr", **ask))
    if kind == "quantile":
        return np.ravel(model.quantile_cb(at, method="lr", **ask))
    if kind == "mean":
        return np.ravel(model.mean_cb(method="lr", **ask))
    if kind == "mrl":
        return np.ravel(model.mrl_cb(at, method="lr", **ask))
    return np.ravel(model.cb(at, on=kind, method="lr", **ask))


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05])
@pytest.mark.parametrize("name", list(CASES))
def test_every_bound_is_an_end_of_the_region(name, alpha_ci):
    case = CASES[name]
    model = _fit(case)
    early, late = 20.2, float(np.median(case["x"]))
    region, for_good = _region(case, alpha_ci, also=(early,))
    g, low, high = region.T
    asked = [("gamma", None), ("failure_rate", None), ("mean", None)]
    asked += [("quantile", p) for p in (0.1, 0.5, 0.9)]
    kinds = ("sf", "ff", "Hf", "hf", "df", "mrl")
    asked += [(kind, at) for kind in kinds for at in (early, late)]
    for kind, at in asked:
        f, limits = _of(kind, at)
        with np.errstate(divide="ignore"):
            values = [f(g, low), f(g, high)]
        if kind == "df":
            peak = np.clip(1 / np.maximum(at - g, 1e-9), low, high)
            values.append(f(g, peak))
        values = np.append(values, limits if for_good else [])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = _ask(model, kind, at, alpha_ci=alpha_ci)
        ends = np.array([values.min(), values.max()])
        # (the grid here stops short of an end between its offsets)
        size = np.ptp(case["x"]) if kind in ("mean", "quantile") else 1.0
        np.testing.assert_allclose(
            found, ends, rtol=2e-3, atol=2e-3 * size, err_msg=f"{kind} {at}"
        )


def test_the_bounds_that_were_wrong_in_silence():
    model = _fit(CASES["one entry time"])
    low, high = model.quantile_cb(0.5, method="lr")
    assert low == -INF and high == pytest.approx(35.105018, rel=1e-6)
    assert np.ravel(model.mean_cb(method="lr"))[0] == -INF
    assert model.param_cb("gamma", method="lr").tolist() == [-INF, 20.012]
    np.testing.assert_allclose(
        model.cb([25.0], on="sf", method="lr"), [[0.0, 0.79526967]], atol=1e-8
    )
    # A kink, with the offsets below the entry times outside the level: the
    # median's lower end was 23.475, and an offset of 18.829 allows 23.232
    model = _fit(ENTRIES)
    low, _ = model.quantile_cb(0.5, method="lr")
    assert low == pytest.approx(23.231212, rel=1e-6)


def test_one_side_several_values_and_a_saved_model():
    model = _fit(ENTRIES)
    both = model.quantile_cb([0.1, 0.5], alpha_ci=0.1, method="lr")
    for k, bound in enumerate(("lower", "upper")):
        one = model.quantile_cb(
            [0.1, 0.5], alpha_ci=0.05, method="lr", bound=bound
        )
        np.testing.assert_allclose(one, both[:, k], rtol=1e-12)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.quantile_cb([0.1, 0.5], alpha_ci=0.1, method="lr"), both
    )
    # Past every life, and before every offset
    far = model.cb([INF, -INF], on="sf", method="lr")
    assert far.tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_a_known_hazard_ratio_and_a_held_rate():
    case = CASES["one entry time"]
    x, plain = case["x"], _fit(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twice = sp.Exponential.fit(x, tl=20.0, offset=True, hr=2.0)
        held = {"failure_rate": 0.1}
        held = sp.Exponential.fit(x, tl=20.0, offset=True, fixed=held)
    # The lives' own rate is the same, twice the model's
    for kind, at in (("quantile", 0.5), ("sf", 25.0), ("gamma", None)):
        np.testing.assert_allclose(
            _ask(twice, kind, at), _ask(plain, kind, at), rtol=1e-6
        )
    np.testing.assert_allclose(
        2 * _ask(twice, "failure_rate", None),
        _ask(plain, "failure_rate", None),
        rtol=1e-6,
    )
    # With the rate held the drop from the first life's offset down is that
    # of the 15 lives' time since, up to the entry
    first = min(x)
    assert 2 * 15 * 0.1 * (first - 20.0) < 3.84
    assert _ask(held, "gamma", None).tolist() == [-INF, first]
    assert _ask(held, "failure_rate", None) == pytest.approx([0.1, 0.1])
    low, high = _ask(held, "quantile", 0.5)
    assert low == -INF
    assert high == pytest.approx(first + 10 * np.log(2), rel=1e-9)


def test_other_models_keep_the_searches():
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    x, tl = ENTRIES["x"], ENTRIES["tl"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in (
            sp.Exponential.fit(x, offset=True),
            sp.Exponential.fit(x, tl=tl, offset=True, fixed={"gamma": 18.0}),
            sp.Exponential.fit(x, tl=tl),
        ):
            assert own.offset_region(model) is None
    assert own.offset_region(_fit(ENTRIES)) is not None


def test_a_level_that_leaves_the_fit_out_says_so():
    # A fit that stopped short of the greatest likelihood: the bounds are
    # measured from there all the same
    from surpyval.univariate.parametric.distributions import (
        _exponential_region as own,
    )

    model = _fit(ENTRIES)
    right = model.quantile_cb(0.5, method="lr")
    region = own.offset_region(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        own.warn_left_out(region, model, 1.92)
    model._neg_ll = model._neg_ll + 3.0
    with pytest.warns(RuntimeWarning, match="stopped short of the greatest"):
        own.warn_left_out(region, model, 1.92)
    assert np.isfinite(right).all()

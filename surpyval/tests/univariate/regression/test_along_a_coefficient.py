"""Every peak of a regression whose hazard has its shape held, on units that
are in the data only because they failed by some age
(``regression/_along_a_coefficient``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

import surpyval as sp
from surpyval.univariate.regression import Power
from surpyval.univariate.regression import _along_a_coefficient as al
from surpyval.univariate.regression import _every_peak as ep

inf = np.inf

#: Two peaks, the one that the search ends at 31.48 lower
ISSUE = {
    "x": np.array([0.047, 0.015, 0.113, 1.645, 3.281, 0.01, 0.121]),
    "Z": np.array([3.0, -1, 1, 0, 1, 0, -1]),
    "n": np.array([20, 20, 2, 20, 2, 20, 2]),
    "tr": np.array([1.38, inf, 4.598, inf, 3.396, inf, inf]),
}
#: The same with two covariates, a unit still running and one found failed
TWO = {
    "x": [7.0, 0.011, 0.022, 0.032, 0.51, 4.1],
    "Z": [[0, 1], [-1, 0], [-1, 1], [1, 0], [1, 1], [3, -1]],
    "c": [0, 0, -1, 0, 0, 0],
    "n": [2, 20, 20, 20, 2, 1],
    "tr": [29, 0.36, inf, 1.8, 16, inf],
}
RAYLEIGH_PH = sp.PH(sp.Rayleigh)


def _quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _held(data, shape=1.0):
    """The rows of failures watched from the start, and running units."""
    x, Z = np.asarray(data["x"], float), np.asarray(data["Z"], float)
    c = np.asarray(data.get("c", np.zeros(len(x))))
    rows = al.Rows(
        np.where(c == -1, -inf, x),
        np.where(c == 1, inf, x),
        np.asarray(data.get("tl", np.full(len(x), -inf)), dtype=float),
        np.asarray(data["tr"], dtype=float),
        np.asarray(data.get("n", np.ones(len(x)))),
        c == 0,
    )
    return al.held_rows(rows, np.column_stack([np.ones(len(x)), Z]), shape)


def _drawn(seed, N, p, truncated=0.6):
    """Ages over three factors of ten, some seen only as they failed in a
    window up to 300 times as long."""
    rng = np.random.default_rng([2421, seed])
    x = 10 ** rng.uniform(-2, 1, N)
    tr = np.where(
        rng.random(N) < truncated, x * 10 ** rng.uniform(0.01, 2.5, N), inf
    )
    Z = rng.integers(-1, 4, (N, p)).astype(float)
    return {"x": x, "Z": Z, "n": rng.choice([1, 2, 20], N), "tr": tr}


def test_the_profile_worked_out_by_hand_has_these_two_peaks():
    x, z, n, tr = (ISSUE[key] for key in ("x", "Z", "n", "tr"))

    def highest(g):
        def off(u):
            rate = np.exp(u + g * z)
            shut = -np.expm1(-rate * tr)
            return -np.sum(n * (u + g * z - rate * x - np.log(shut)))

        return -minimize_scalar(off, bounds=(-30, 30), method="bounded").fun

    at = np.arange(-6.0, 3.001, 0.05)
    value = np.array([highest(g) for g in at])
    inside = (value[1:-1] > value[:-2]) & (value[1:-1] > value[2:])
    np.testing.assert_allclose(at[1:-1][inside], [-3.5, 0.5], atol=0.03)
    np.testing.assert_allclose(value[1:-1][inside], [15.15, -16.33], atol=0.02)


@pytest.mark.parametrize(
    "name", ["PH", "AFT", "AL", "Rayleigh", "RayleighAFT"]
)
def test_the_fit_goes_to_the_higher_peak_and_lists_the_other(name):
    data, z = dict(ISSUE), ISSUE["Z"]
    fitter, by = sp.ExponentialPH, 1.0
    if name == "AFT":
        fitter = sp.ExponentialAFT
    elif name == "AL":
        # life = a S^n is one over the rate
        fitter, by = sp.AcceleratedLife(sp.Exponential, Power), -1.0
        data["Z"] = np.exp(z)
    elif name.startswith("Rayleigh"):
        # the root of an exponential age
        data["x"], data["tr"] = np.sqrt(data["x"]), np.sqrt(data["tr"])
        fitter = RAYLEIGH_PH
        if name == "RayleighAFT":
            fitter, by = sp.AFT(sp.Rayleigh), 0.5
    model = _quietly(fitter.fit, **data)
    assert model.params[-1] == pytest.approx(-3.5106033 * by, abs=1e-5)
    (other,) = model.other_peaks
    assert other.params[-1] == pytest.approx(0.5089199 * by, abs=1e-5)
    assert other.below == pytest.approx(31.4798033, abs=1e-5)
    rates = np.array([model.params[-2], other.params[-2]])
    if name == "AL":
        rates = 1 / rates
    elif name.startswith("Rayleigh"):
        rates = 0.5 / np.array([model.params[0], other.params[0]]) ** 2
    if name != "AL":
        np.testing.assert_allclose(rates, [1.210715, 1.753417], rtol=1e-5)
    # (from the lower peak itself too)
    if name != "AL":
        again = _quietly(fitter.fit, **data, init=other.params)
        np.testing.assert_allclose(again.params, model.params, rtol=1e-5)


def test_with_two_covariates():
    model = _quietly(sp.ExponentialPH.fit, **TWO)
    assert -model.neg_ll() == pytest.approx(29.627528, abs=1e-5)
    wanted = [22.09327, -1.817498, -2.512475]
    np.testing.assert_allclose(model.params, wanted, rtol=1e-5)
    # (0.36 ended there)
    lower = [p for p in model.other_peaks if abs(p.below - 4.002964) < 1e-4]
    assert len(lower) == 1
    np.testing.assert_allclose(
        lower[0].params, [0.416275, -5.482942, 0.047944], rtol=1e-4
    )


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("seed", range(6))
def test_no_plain_search_ends_higher(p, seed):
    data = _drawn(seed, 8 + p, p)
    model = _quietly(sp.ExponentialPH.fit, **data)
    rows = _held(data)
    rng = np.random.default_rng(seed)

    def off(k):
        value, slope, _ = al._slopes(rows, k[None])
        return -value[0], -(slope[0] * rows.n) @ rows.X

    best = -inf
    with np.errstate(all="ignore"):
        for _ in range(40):
            k = np.append(0.0, 6 * rng.normal(size=p))
            k[0] = -np.median(rows.X @ k + rows.before)
            best = max(best, -minimize(off, k, jac=True).fun)
    if model.maximum == "no finite maximum":
        return
    assert -model.neg_ll() >= best - 1e-6 * (1 + abs(best))


def test_two_peaks_as_high():
    """``ph_one_curve``, Theorem 5: the likelihood is the same for a
    coefficient and minus it."""
    data = {"x": [np.exp(-4)] * 2 + [1.0], "Z": [-1, 1, 0], "tr": [1, 1, inf]}
    with pytest.warns(UserWarning, match="nearly as well") as said:
        model = sp.ExponentialPH.fit(**data)
    assert len(said) == 1
    (other,) = model.other_peaks
    assert other.below == pytest.approx(0.0, abs=1e-8)
    assert other.params[1] == pytest.approx(-model.params[1], rel=1e-5)
    assert abs(model.params[1]) > 3.9


@pytest.mark.parametrize("shape", [1.0, 2.0])
def test_where_one_peak_is_promised_the_likelihood_is_concave(shape):
    rng = np.random.default_rng(5)
    found = {"levels": 0, "groups": 0, None: 0}
    for seed in range(60):
        data = _drawn(seed, 12, 1 + seed % 2, truncated=0.3)
        if seed % 3 == 0:
            # (windows that end soon after the failures)
            data["tr"] = data["x"] * rng.uniform(1.01, 1.9 ** (1 / shape), 12)
        elif seed % 3 == 1:
            data["Z"] = np.eye(3)[rng.integers(0, 3, 12)][:, 1:]
        rows = _held(data, shape)
        why = al.one_peak_by(rows)
        found[why] += 1
        X, middle = rows.X, np.median(rows.before)
        for _ in range(20):
            s = rng.normal(scale=4, size=X.shape[1])
            s[0] -= middle
            _, slope, bend = al._slopes(rows, s[None])
            if why == "levels":
                H = (X.T * (rows.n * bend[0])) @ X
                assert np.linalg.eigvalsh(H)[0] >= -1e-9 * np.trace(H)
            elif why == "groups":
                # in the rate itself: minus the second derivative, times its
                # square
                group = al.groups_of(X)[1]
                each = rows.n * (bend[0] + slope[0])
                assert np.all(np.bincount(group, weights=each) >= -1e-9)
    assert all(count >= 5 for count in found.values())


@pytest.mark.parametrize("name", ["PH", "AFT", "Rayleigh", "RayleighAFT"])
def test_one_peak_at_most_is_proven(name):
    fitter = {
        "PH": sp.ExponentialPH,
        "AFT": sp.ExponentialAFT,
        "Rayleigh": RAYLEIGH_PH,
        "RayleighAFT": sp.AFT(sp.Rayleigh),
    }[name]
    rng = np.random.default_rng(8)
    Z = np.eye(3)[np.arange(60) % 3][:, 1:]
    x = rng.exponential(size=60) * np.exp(-0.5 * Z[:, 0])
    tr = np.where(np.arange(60) % 4 == 0, x + rng.uniform(1, 4, 60), inf)
    # Groups, whatever the windows
    model = fitter.fit(x, Z=Z, tr=tr)
    assert model.maximum == "verified" and model.other_peaks == []
    assert 0 <= model.maximum_gap < 1e-6
    # A number, each failure late in its window or enough beside it
    late = np.where(np.isfinite(tr), x * 1.3, inf)
    model = fitter.fit(x, Z=x[:, None] + Z, tr=late)
    assert model.maximum == "verified"
    # ... and with the first parameter held
    first = model.parameter_names[0]
    held = fitter.fit(
        x, Z=x[:, None] + Z, tr=late, fixed={first: 1.01 * model.params[0]}
    )
    assert held.maximum == "verified" and held.neg_ll() > model.neg_ll()
    # Units found failed that entered late
    c = np.where(np.arange(60) % 5 == 0, -1, 0)
    model = fitter.fit(x + 1, Z=x[:, None] + Z, c=c, tl=0.9)
    assert model.maximum == "verified"


def test_a_group_whose_rate_has_no_best_is_not_called_the_best():
    # (every failure of the group is early in its window)
    data = {
        "x": [1.0, 2, 3, 6.0, 7, 9],
        "Z": [0, 0, 0, 1, 1, 1],
        "tr": [inf, inf, inf, 10, 10, 10],
    }
    model = _quietly(sp.ExponentialPH.fit, **data)
    assert model.maximum in ("no finite maximum", "unverified")


def test_no_peak_of_rounding_where_the_rate_goes_to_0():
    # Where every failure is in a shut window the likelihood is level at a
    # rate of 0, for any coefficient
    data = _drawn(3, 12, 1, truncated=1.0)
    rows = _held(data)
    start = np.column_stack([np.full(9, -45.0), np.linspace(-3, 3, 9)])
    with np.errstate(all="ignore"):
        ends, _, peak = al._climb(rows, start, 1e-10)
    level = np.max(ends @ rows.X.T + rows.window, axis=1)
    assert not np.any(peak & (level < -20))


@pytest.mark.parametrize("p", [1, 2])
def test_many_rows(p):
    # (the rows of two peaks, 100 times, each at an age of its own)
    data = dict(ISSUE) if p == 1 else dict(TWO)
    size, rng = len(data["x"]), np.random.default_rng(1)
    at = np.tile(np.arange(size), 100)
    off = np.exp(1e-4 * rng.normal(size=len(at)))
    many = {key: np.asarray(v)[at] for key, v in data.items()}
    many["x"], many["tr"] = many["x"] * off, many["tr"] * off
    assert len(at) > al._MANY
    few = _quietly(sp.ExponentialPH.fit, **data)
    model = _quietly(sp.ExponentialPH.fit, **many)
    np.testing.assert_allclose(model.params, few.params, rtol=1e-2)
    assert len(model.other_peaks) == len(few.other_peaks)
    for a, b in zip(model.other_peaks, few.other_peaks):
        assert a.below == pytest.approx(100 * b.below, rel=1e-2)


def test_the_order_of_the_rows_says_nothing_of_the_peaks():
    model = _quietly(sp.ExponentialPH.fit, **TWO)
    back = {key: np.asarray(value)[::-1] for key, value in TWO.items()}
    again = _quietly(sp.ExponentialPH.fit, **back)
    np.testing.assert_allclose(again.params, model.params, rtol=1e-5)


def test_who_is_not_asked(monkeypatch):
    def never(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(ep, "peaks_along", never)
    z, tr = np.arange(12.0) % 5, ISSUE["tr"]
    x = np.arange(1.0, 13)
    for fit in (
        # no window that ends
        lambda: sp.ExponentialPH.fit(x, Z=z, tl=0.5),
        lambda: RAYLEIGH_PH.fit(x, Z=z),
        # a rate that is held
        lambda: sp.ExponentialPH.fit(**ISSUE, fixed={"failure_rate": 1.5}),
        # another law
        lambda: sp.PH(sp.Gamma).fit(x, Z=z, tr=20.0),
    ):
        assert _quietly(fit).other_peaks == []
    assert np.isfinite(tr).any()


def test_a_coefficient_that_the_data_cannot_determine():
    data = {**ISSUE, "Z": np.column_stack([ISSUE["Z"], ISSUE["Z"]])}
    model = _quietly(sp.ExponentialPH.fit, **data)
    assert np.isnan(model.params[2])
    assert model.params[1] == pytest.approx(-3.5106033, abs=1e-5)
    (other,) = model.other_peaks
    assert np.isnan(other.params[2])

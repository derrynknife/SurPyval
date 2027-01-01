"""``how="MOM"`` on units seen through windows (``tl``, ``tr``): each age is
held against the law given its own window (``fitters.moments_in_windows``, and
Theorems 37 to 39 of ``docs/proofs/other_measures.rst``)."""

import math
import warnings

import numpy as np
import pytest
from scipy import optimize
from scipy.integrate import quad

import surpyval as sp
from surpyval.univariate.parametric.fitters import moments_in_windows as solved
from surpyval.univariate.parametric.fitters.moments_given_a_window import (
    moments_given,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

X = [3.0, 5.0, 8.0, 13.0, 6.0]
OWN = {"tl": [0, 1, 2, 3, 1], "tr": [9, 20, 30, 40, 12]}
NESTED = {"tl": [0, 1, 2, 3, 1], "tr": [90, 20, 30, 40, 12]}
WINDOWS = {
    "late": {"tl": 2},
    "late, each its own": {"tl": [1, 2, 3, 4, 5]},
    "an end": {"tr": 20},
    "both": {"tl": 2, "tr": 30},
    "each its own": OWN,
    "one inside another": NESTED,
}


def _given(law, low, high, power):
    """The mean power of an age of ``law`` inside a window, by quadrature."""
    top = high if np.isfinite(high) else float(law.qf(1 - 1e-13))
    low = max(low, float(law.dist.support[0]), float(law.qf(1e-13)))
    parts = np.linspace(low, top, 9)
    mass, whole = (
        sum(
            quad(
                lambda x: float(law.df(x)) * x**k, a, b, epsabs=0, limit=200
            )[0]
            for a, b in zip(parts, parts[1:])
        )
        for k in (0, power)
    )
    return whole / mass


def _ends(**given):
    tl = np.broadcast_to(given.get("tl", -np.inf), len(X))
    tr = np.broadcast_to(given.get("tr", np.inf), len(X))
    return tl, tr


# -- the equations -----------------------------------------------------------

TWO = ["Weibull", "Gamma", "LogLogistic", "Normal", "Gumbel", "GumbelLEV"]
TWO += ["Logistic", "InverseGaussian", "BirnbaumSaunders"]


@pytest.mark.parametrize("where", WINDOWS)
@pytest.mark.parametrize("name", TWO)
def test_the_moments_inside_the_windows_are_those_of_the_ages(name, where):
    if name == "LogLogistic" and "tr" not in WINDOWS[where]:
        pytest.skip("its far tail is too heavy for this check")
    model = getattr(sp, name).fit(X, how="MOM", **WINDOWS[where])
    for power in (1, 2):
        got = [_given(model, *w, power) for w in zip(*_ends(**WINDOWS[where]))]
        want = np.mean(np.power(X, power))
        assert np.mean(got) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize("where", WINDOWS)
def test_one_parameter_has_the_mean(name, where):
    model = getattr(sp, name).fit(X, how="MOM", **WINDOWS[where])
    got = [_given(model, *w, 1) for w in zip(*_ends(**WINDOWS[where]))]
    assert np.mean(got) == pytest.approx(np.mean(X), rel=1e-8)
    assert model.maximum_exists is True


def test_a_shape_held():
    model = sp.Weibull.fit(X, how="MOM", fixed={"beta": 2}, **OWN)
    got = [_given(model, *w, 1) for w in zip(*_ends(**OWN))]
    assert model.params[1] == 2
    assert np.mean(got) == pytest.approx(np.mean(X), rel=1e-8)
    assert model.maximum_exists is True


def test_a_scale_held():
    model = sp.Weibull.fit(X, how="MOM", fixed={"alpha": 7.5}, tl=2)
    assert model.params[0] == 7.5
    assert _given(model, 2, np.inf, 1) == pytest.approx(np.mean(X), rel=1e-5)


def test_counts_are_units():
    x, n = [3.0, 5.0, 8.0], [2, 3, 4]
    one = sp.Weibull.fit(x, n=n, tl=1, how="MOM")
    other = sp.Weibull.fit(np.repeat(x, n), tl=1, how="MOM")
    np.testing.assert_allclose(one.params, other.params, rtol=1e-12)


@pytest.mark.parametrize("where", WINDOWS)
@pytest.mark.parametrize("name", ["Normal", "LogNormal", "Exponential"])
def test_the_equations_of_the_likelihood(name, where):
    """Of these families the score is the ages (the logs of them) less their
    mean in the window, and the same of their squares."""
    family = getattr(sp, name)
    model = family.fit(X, how="MOM", **WINDOWS[where])
    best = family.fit(X, **WINDOWS[where])
    np.testing.assert_allclose(model.params, best.params, rtol=1e-6)
    assert model.maximum_exists is True
    assert model.maximum_check().status == "proven"


@pytest.mark.parametrize("given", [{"tl": 0}, {"tl": -3}, {"tr": np.inf}])
def test_a_window_that_cuts_nothing_off_is_none(given):
    plain = sp.Weibull.fit(X, how="MOM")
    model = sp.Weibull.fit(X, how="MOM", **given)
    np.testing.assert_array_equal(model.params, plain.params)


def test_ages_in_another_unit():
    model = sp.Weibull.fit(X, how="MOM", **OWN)
    for unit in (1e-6, 1e9):
        other = sp.Weibull.fit(
            np.multiply(X, unit),
            tl=np.multiply(OWN["tl"], unit),
            tr=np.multiply(OWN["tr"], unit),
            how="MOM",
        )
        want = model.params * [unit, 1]
        np.testing.assert_allclose(other.params, want, rtol=1e-9)


# -- whether there is an answer ----------------------------------------------


def _late(a, x):
    return solved.windows_of(x, np.ones(len(x)), [[a, np.inf]] * len(x))


def _ended(b, x):
    return solved.windows_of(x, np.ones(len(x)), [[0, b]] * len(x))


@pytest.mark.parametrize("seed", range(20))
def test_the_two_plain_rules(seed):
    """One late entry, or one end, for all units: the spread that no Weibull
    reaches is a formula of the mean (Theorem 38)."""
    rng = np.random.default_rng(seed)
    a, b = 5.0, 20.0
    x = a + rng.gamma(0.4, 6.0, 5)
    m, m2 = np.mean(x), np.mean(x**2)
    there = m >= 2 * a or m2 < a**2 * m / (2 * a - m)
    assert solved.weibull_settled(_late(a, x)).exists is bool(there)
    x = b * rng.beta(0.5, 0.5, 5)
    m, m2 = np.mean(x), np.mean(x**2)
    there = m2 < b**2 * m / (2 * b - m)
    assert solved.weibull_settled(_ended(b, x)).exists is bool(there)


@pytest.mark.parametrize("seed", range(40))
def test_it_is_fitted_exactly_where_there_is_one(seed):
    """Ages of made up windows, close together and spread wide."""
    rng = np.random.default_rng(1000 + seed)
    k = int(rng.integers(3, 8))
    tl = np.sort(rng.exponential(4.0, k)) * (rng.random() < 0.7)
    tr = np.sort(rng.exponential(20.0, k)) + tl.max() + 1.0
    tr = tr if rng.random() < 0.7 else np.full(k, np.inf)
    top = np.where(np.isfinite(tr), tr, tl + 30.0)
    x = tl + (top - tl) * rng.beta(0.3, rng.choice([0.3, 1.5]), k)
    x = np.clip(x, tl + 1e-3, top)
    t = np.column_stack([tl, tr])
    seen = solved.windows_of(x, np.ones(k), t)
    if seen is None:
        pytest.skip("no window")
    known = solved.weibull_settled(seen)
    assert known.one and known.exists is not None
    if known.exists:
        model = sp.Weibull.fit(x, t=t, how="MOM")
        assert model.res.fun < 1e-12
        assert model.maximum_exists is True
    else:
        with pytest.raises(NoFiniteMaximumError, match="inside their windows"):
            sp.Weibull.fit(x, t=t, how="MOM")


@pytest.mark.parametrize("seed", range(10))
def test_the_mean_square_falls_as_the_shape_rises(seed):
    """Theorem 37, for windows that have an order."""
    rng = np.random.default_rng(seed)
    k = 4
    tl = np.sort(rng.exponential(1.0, k)) * (rng.random(k) < 0.8).cumprod()
    tl = np.sort(tl)
    tr = np.sort(tl.max() + rng.exponential(5.0, k))
    x = tl + (tr - tl) * rng.random(k)
    seen = solved.windows_of(x, rng.integers(1, 9, k), np.c_[tl, tr])
    assert seen.ordered
    shapes = np.exp(np.linspace(np.log(0.05), np.log(20), 40))
    held = [solved._at_shape(seen, float(b), 0.0) for b in shapes]
    held = [one for one in held if one is not None]
    assert len(held) > 5
    assert all(one.slope < 0 for one in held)
    assert np.all(np.diff([one.spread for one in held]) < 0)


@pytest.mark.parametrize(
    "x, t",
    [
        # every unit failed at the last age, or at the end of its window
        ([7, 7, 7], [[2, 20]] * 3),
        ([4, 6, 9, 9], [[0, 4], [1, 6], [1, 12], [2, 15]]),
    ],
)
def test_ages_that_gather(x, t):
    seen = solved.windows_of(x, np.ones(len(x)), t)
    assert seen.gathered
    assert solved.weibull_settled(seen).exists is False


@pytest.mark.parametrize(
    "x", [[5.1, 5.3, 5.3, 5.6, 7.5], [5.1, 5.2, 5.4, 5.8, 8.0]]
)
def test_a_scale_past_the_numbers_of_the_computer_is_refused(x):
    """Just below the widest law the scale is about 1e-443 and 2e-315."""
    with pytest.raises(ValueError, match="beyond the numbers"):
        sp.Weibull.fit(x, tl=5, how="MOM")
    with pytest.raises(ValueError, match="scale is beyond the numbers"):
        sp.Weibull.fit(x, tl=5, how="MOM", fixed={"beta": 0.006})


@pytest.mark.parametrize("shape", [0.5, 0.05, 0.0118, 0.0115, 0.01])
def test_a_small_shape_held(shape):
    """The steps were once too short to get there, and it was not said."""
    mp = pytest.importorskip("mpmath")
    x = [5.1, 5.3, 5.3, 5.6, 7.5]
    model = sp.Weibull.fit(x, tl=5, how="MOM", fixed={"beta": shape})
    with mp.workdps(60):
        alpha, beta = mp.mpf(float(model.params[0])), mp.mpf(shape)
        at_start = (5 / alpha) ** beta
        mean = alpha * mp.exp(at_start) * mp.gammainc(1 + 1 / beta, at_start)
        assert float(mean) == pytest.approx(np.mean(x), rel=1e-9)


def _in_60_digits(alpha, beta, windows):
    """The mean and the mean square of a Weibull, each over the windows."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60):
        alpha, beta, out = mp.mpf(alpha), mp.mpf(float(beta)), []
        for k in (1, 2):
            total, p = mp.mpf(0), 1 + k / beta
            for start, end in windows:
                low = (mp.mpf(float(start)) / alpha) ** beta
                if np.isinf(end):
                    part, lost = mp.gammainc(p, low), mp.exp(-low)
                else:
                    high = (mp.mpf(float(end)) / alpha) ** beta
                    lost = mp.exp(-low) - mp.exp(-high)
                    # (from the nearer end: the whole can be 1e2567)
                    if low < p:
                        part = mp.gammainc(p, 0, high) - mp.gammainc(p, 0, low)
                    else:
                        part = mp.gammainc(p, low) - mp.gammainc(p, high)
                total += alpha**k * part / lost
            out.append(total / len(windows))
        return out


_BESIDE = {"tl": [0] + [1] * 6, "tr": [np.inf] + [10] * 6, "how": "MOM"}


def test_a_small_shape_held_with_a_unit_watched_from_new():
    """The mean was once 3.64, and called proven."""
    x, tl, tr = [2, 3, 5], [0, 1, 1], [np.inf, 10, 10]
    for shape in (0.03, 0.0135, 0.01):
        model = sp.Weibull.fit(
            x, tl=tl, tr=tr, how="MOM", fixed={"beta": shape}
        )
        mean, _ = _in_60_digits(*model.params, list(zip(tl, tr)))
        assert float(mean) == pytest.approx(np.mean(x), rel=1e-9)


@pytest.mark.parametrize(
    "x",
    [
        # (the variance was once off in the third digit)
        [1.17, 2.17, 1.17, 1.07, 1.01, 1.59, 8.98],
        # (once "two Weibulls", one of which was none)
        [1.2, 2.2, 1.2, 1.1, 1.01, 1.6, 9],
        # (once refused, for a scale beyond the numbers of the computer)
        [
            1.17052664,
            2.168307426,
            1.172702648,
            1.065408398,
            1.000003448,
            1.591423251,
            8.983773987,
        ],
    ],
)
def test_a_small_shape_with_a_unit_watched_from_new(x):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, **_BESIDE)
    assert model.maximum_exists is True
    windows = list(zip(_BESIDE["tl"], _BESIDE["tr"]))
    mean, square = _in_60_digits(*model.params, windows)
    assert float(mean) == pytest.approx(np.mean(x), rel=1e-9)
    assert float(square) == pytest.approx(np.mean(np.square(x)), rel=1e-9)


@pytest.mark.parametrize("beta", [0.001, 0.01, 0.0999, 0.1, 0.3, 0.999])
@pytest.mark.parametrize("ratio", [1.5, 1e3, 1e14, np.inf])
@pytest.mark.parametrize("start", [0.0, 0.5])
def test_the_integrals_at_small_shapes(start, ratio, beta):
    """The mean and the spread in a window, nearly all of which can come from
    ages past the last node of a rule over the chance of failure."""
    mp = pytest.importorskip("mpmath")
    end = max(start, 1.0) * ratio
    for hazard in (0.1, 8.0, 41.0, 200.0):
        # (the hazard over the window, or for one without an end at its start)
        with mp.workdps(60):
            low = mp.mpf(start) ** beta
            over = low if np.isinf(end) else mp.mpf(end) ** beta - low
            alpha = (mp.mpf(hazard) / (over or 1)) ** (-1 / mp.mpf(beta))
            mean, square = _in_60_digits(alpha, beta, [(start, end)])
            a, b = float(start / mean), float(end / mean)
            if not (b < 1e300 or np.isinf(b)) or (start > 0) and a < 1e-300:
                continue
            eta = float(beta * mp.log(mean / alpha))
            mean, square = _in_60_digits(
                mp.exp(-mp.mpf(eta) / mp.mpf(beta)), beta, [(a, b)]
            )
            spread = square - 2 * mean + 1
            off = float((mean - 1) / mp.sqrt(spread))
            spread = float(spread)
        one = np.ones(1)
        seen = solved.Windows(a * one, b * one, one, 1.0, 1.0, True, False)
        law = solved._inside(seen, beta, eta)
        got = float(law.off(1).sum()) / np.sqrt(spread)
        assert got == pytest.approx(off, abs=1e-11)
        assert float(law.off(2).sum()) == pytest.approx(spread, rel=1e-11)


@pytest.mark.parametrize(
    "name, x, held",
    [
        ("Weibull", [3.0, 3 + 3e-11, 3 + 6e-11], {"fixed": {"beta": 1.5}}),
        ("Rayleigh", [3.0, 3 + 3e-12, 3 + 6e-12], {}),
        ("Exponential", [3.0, 3 + 3e-13, 3 + 6e-13], {}),
    ],
)
def test_ages_that_are_all_but_the_same(name, x, held):
    """The rounding was once taken for a scale beyond the numbers."""
    model = getattr(sp, name).fit(x, tl=1, how="MOM", **held)
    assert _given(model, 1, np.inf, 1) == pytest.approx(3.0, rel=1e-8)


@pytest.mark.parametrize("end", [1e16, 1e20, 1e300])
def test_an_end_very_far_out_is_as_none(end):
    """It was once refused from 1e20 on."""
    x = [1, 2, 3, 4, 500]
    model, plain = (
        sp.Weibull.fit(x, how="MOM", **given) for given in ({"tr": end}, {})
    )
    np.testing.assert_allclose(model.params, plain.params, rtol=1e-6)
    assert model.maximum_exists is True


@pytest.mark.parametrize("entry", [1e6, 1e8, 1.7e9])
@pytest.mark.parametrize("since", [[1, 1, 8], [1, 2, 6]])
def test_ages_just_after_a_late_entry(entry, since):
    """Seconds since 1970, for one. They were once refused. So close together
    the law given the window is an Exponential of the time since entry, cut
    short by the curve of the power."""
    x = entry + np.array(since, dtype=float)
    model = sp.Weibull.fit(x, tl=entry, how="MOM")
    assert model.maximum_exists is True
    alpha, beta = model.params
    # (the hazard after a time t since entry is rate (exp(t / out) - 1) out)
    out, rate = entry / beta, beta / entry * (entry / alpha) ** beta
    t = np.linspace(0, 60 * np.max(since), 400_001)
    law = np.exp(t / out - rate * out * np.expm1(t / out))
    mean, square = (np.trapezoid(t**k * law) for k in (1, 2))
    whole = np.trapezoid(law)
    assert mean / whole == pytest.approx(np.mean(since), rel=1e-3)
    assert square / whole == pytest.approx(np.mean(np.square(since)), rel=1e-3)


@pytest.mark.parametrize("end", [1e6, 3e8, 1.7e9])
def test_ages_just_before_an_end(end):
    """So close together the widest law is an Exponential of the time to the
    end, whose deviation is its mean."""
    within, wider = np.array([1, 1, 8.0]), np.array([1, 1, 12.0])
    assert np.std(within) < np.mean(within) and np.std(wider) > np.mean(wider)
    model = sp.Weibull.fit(end - within, tr=end, how="MOM")
    assert model.maximum_exists is True
    with pytest.raises(NoFiniteMaximumError, match="spread wider"):
        sp.Weibull.fit(end - wider, tr=end, how="MOM")


@pytest.mark.parametrize("kind", ["late", "an end", "both", "mixed"])
def test_the_widest_law_to_ten_digits(kind):
    """The power law that the Weibulls tend to, against its plain moments."""
    mp = pytest.importorskip("mpmath")

    def moments(k, a, b):
        def over(p):
            if mp.isinf(b):
                return -(a**p) / p
            return (mp.mpf(b) ** p - (mp.mpf(a) ** p if a else 0)) / p

        if a == 0 and k <= 0:
            return mp.mpf(0), mp.mpf(0)
        return over(k + 1) / over(k), over(k + 2) / over(k)

    rng = np.random.default_rng(54)
    for _ in range(25):
        x = rng.uniform(2, 9, 3)
        t = np.column_stack([rng.uniform(0.5, 1.9, 3), 10 + 9 * rng.random(3)])
        if kind == "late":
            t[:] = t[0, 0], np.inf
        elif kind == "an end":
            t[:] = 0, 10 ** rng.uniform(1, 30)
        elif kind == "both":
            t[:] = t[0, 0], 10 ** rng.uniform(1, 9)
        seen = solved.windows_of(x, np.ones(3), t)
        found = solved.widest(seen)
        with mp.workdps(60):
            rows = [
                [mp.mpf(float(v)) for v in row]
                for row in zip(seen.start, seen.end, seen.share)
            ]

            def whole(k, i):
                return mp.fsum(w * moments(k, a, b)[i] for a, b, w in rows)

            start = mp.mpf(found.power)
            k = mp.findroot(
                lambda k: whole(k, 0) - 1,
                (start, start * (1 + 1e-12)),
                solver="secant",
                tol=1e-30,
            )
            # (without an end the mean square has no bound from -2 up)
            endless = kind == "late" and k >= -2
            most = np.inf if endless else float(whole(k, 1) - 1)
        assert found.spread == pytest.approx(most, rel=1e-9)


def test_no_weibull_found_is_said_in_words():
    """It was once a division by 0."""
    x = [6.5, 0.027, 0.292, 0.006, 0.006]
    with pytest.raises(NoFiniteMaximumError, match="No Weibull was found"):
        sp.Weibull.fit(x, tl=[0] + [0.005] * 4, tr=[14] + [9] * 4, how="MOM")


def test_an_exponential_whose_units_failed_late():
    with pytest.raises(NoFiniteMaximumError, match="No Exponential"):
        sp.Exponential.fit([8, 9], tr=10, how="MOM")
    # (the mean of an even spread is 5)
    assert sp.Exponential.fit([3, 6], tr=10, how="MOM").params[0] > 0


def test_a_normal_that_no_window_allows():
    with pytest.raises(NoFiniteMaximumError, match="No Normal"):
        sp.Normal.fit([2.1, 2.1, 9.9, 9.8], tl=2, tr=10, how="MOM")


def test_censored_units_are_refused():
    with pytest.raises(ValueError, match="doesn't support censoring"):
        sp.Weibull.fit(X, c=[0, 0, 1, 0, 0], tl=1, how="MOM")


# -- windows inside one another ----------------------------------------------


def test_two_weibulls_with_one_set_of_moments():
    x = [7.6, *[0.05] * 8, 1.2, 1.85]
    t = [[0, 89.15], *[[0.0122, 8.303]] * 10]
    with pytest.warns(UserWarning, match="2 Weibulls were found with") as told:
        model = sp.Weibull.fit(x, t=t, how="MOM")
    other = [
        float(part.split(" = ")[1].rstrip("."))
        for part in str(told[0].message)
        .split("the other found is ")[1]
        .split(", ")
        if " = " in part
        for part in [part.split(". ")[0]]
    ]
    of = [
        solved.log_likelihood(x, np.ones(11), t, *params)
        for params in (model.params, other)
    ]
    assert of[0] > of[1]
    for params in (model.params, other):
        law = sp.Weibull.from_params(list(params))
        for power in (1, 2):
            got = [
                float(
                    moments_given(
                        sp.Weibull,
                        np.asarray(params),
                        (np.array([a]), np.array([b])),
                        0.0,
                        np.full(2, np.nan),
                    )[power - 1, 0]
                )
                for a, b in t
            ]
            want = np.mean(np.power(x, power))
            assert np.mean(got) == pytest.approx(want, rel=1e-3), law


def test_one_of_two_weibulls_is_beyond_the_numbers(monkeypatch):
    """The other one is still the fit."""
    x = [7.6, *[0.05] * 8, 1.2, 1.85]
    t = [[0, 89.15], *[[0.0122, 8.303]] * 10]
    with pytest.warns(UserWarning, match="2 Weibulls were found with"):
        shape = sp.Weibull.fit(x, t=t, how="MOM").params[1]
    monkeypatch.setattr(
        solved, "within_reach", lambda one: abs(one.beta / shape - 1) > 1e-6
    )
    with pytest.warns(UserWarning, match="an alpha beyond the numbers"):
        other = sp.Weibull.fit(x, t=t, how="MOM")
    assert abs(other.params[1] / shape - 1) > 1e-6


def test_one_inside_another_with_one_answer_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X, how="MOM", **NESTED)
    assert model.maximum_exists is True


# -- an offset, other families, and the truth --------------------------------


def test_an_offset():
    # (a Weibull of 10 and 1.5 after 20, at the chances 0.05, 0.15, ..., cut
    # off at 22)
    chance = np.arange(0.05, 1, 0.1)
    x = 20 + np.asarray(sp.Weibull.qf(chance, 10.0, 1.5))
    x = x[x > 22]
    model = sp.Weibull.fit(x, tl=22, how="MOM", offset=True)
    off = [_given(model, 22, np.inf, k) for k in (1, 2, 3)]
    want = [np.mean(np.power(x, float(k))) for k in (1, 2, 3)]
    np.testing.assert_allclose(off, want, rtol=1e-4)


@pytest.mark.parametrize("name", ["Poisson", "Geometric", "NegativeBinomial"])
def test_counts_in_a_window(name):
    x = [3, 5, 8, 13, 6, 2, 3]
    model = getattr(sp, name).fit(x, tl=1, tr=20, how="MOM")
    at = np.arange(2, 21)
    p = np.asarray(model.df(at))
    assert p @ at / p.sum() == pytest.approx(np.mean(x), rel=1e-5)


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "Normal", "Gumbel"])
def test_the_truth_is_found_from_units_seen_late(name):
    """Seeds and bounds fixed before the results were seen."""
    family = getattr(sp, name)
    truth = family.from_params([5.0, 1.0] if name == "Gamma" else [10.0, 2.0])
    rng = np.random.default_rng(37)
    x = np.asarray(truth.random(20000, random_state=rng), dtype=float)
    start = float(truth.qf(0.05))
    tl = start + rng.random(x.size) * 0.5 * (float(truth.qf(0.9)) - start)
    tr = tl + float(truth.qf(0.9)) - start
    seen = (x > tl) & (x <= tr)
    model = family.fit(x[seen], tl=tl[seen], tr=tr[seen], how="MOM")
    np.testing.assert_allclose(model.params, truth.params, rtol=0.08)


def test_bounds_by_the_bootstrap():
    rng = np.random.default_rng(3)
    x = np.asarray(sp.Weibull.random(60, 10, 2, random_state=rng))
    x = x[x > 4]
    model = sp.Weibull.fit(x, tl=4, how="MOM")
    low, high = np.ravel(
        model.cb(10.0, on="sf", method="bootstrap", n_boot=50, random_state=1)
    )
    assert low < float(model.sf(10.0)) < high


def test_read_back_it_says_the_same_with_its_data():
    model = sp.Weibull.fit(X, how="MOM", **OWN)
    back = sp.Parametric.from_dict(model.to_dict(with_data=True))
    assert back.maximum_exists is True
    assert back.maximum_check().status == "proven"
    np.testing.assert_allclose(back.params, model.params)


@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Logistic"])
def test_windows_from_0_are_as_from_1(name):
    """A start of 0 once gave a step of 0 to the look for how far a law goes
    whose bulk is left out, and all of the mass was put at 0."""
    law, x = getattr(sp, name), np.array([1.0, 2.0, 3.0, 12.3])
    params = {"Normal": [-324.4585, 39.0605], "Logistic": [-80.0, 4.5]}
    params = np.array(params.get(name, [-70.0, 20.0]))
    start, end, whole = np.zeros(1), np.full(1, np.inf), np.ones(2)
    by_one = np.array([1.0, 0.0])
    here = moments_given(law, params, (start, end), 4.0, whole)
    there = moments_given(law, params + by_one, (start + 1, end), 5.0, whole)
    assert np.allclose(here, there, rtol=1e-9)
    assert not np.allclose(here[:, 0], [-4.0, 16.0], rtol=0.1)
    if name == "Normal":
        fits = [law.fit(x + s, tl=s, how="MOM") for s in (0.0, 1.0)]
        assert [m.maximum_check().status for m in fits] == ["proven"] * 2
        assert np.allclose(fits[1].params - by_one, fits[0].params, rtol=1e-6)


def test_ages_at_the_ends_but_for_their_last_digits():
    """The power of the widest law was given up, and its spread taken as 0:
    "No Weibull has" them was then said of ages that one has."""
    x, t = [1, 2 - 4e-12, 2], np.array([[-np.inf, 1], [-np.inf, 2]] + [[0, 2]])
    known = solved.weibull_settled(solved.windows_of(x, np.ones(3), t))
    assert known.exists is None and "last digits" in known.why
    with pytest.raises(NoFiniteMaximumError, match="No Weibull was found"):
        sp.Weibull.fit(x, tr=[1, 2, 2], how="MOM")


def test_a_mean_at_the_limit_of_every_exponential():
    """The ages add up to what the middles of the windows do: no Exponential
    has their mean, and the last digits once said that one has."""
    late = {"tl": [0.7, 2.2, 2.3], "tr": [6.2, 4.3, 9.0], "how": "MOM"}
    with pytest.raises(NoFiniteMaximumError, match="at the limit"):
        sp.Exponential.fit([5.35, 2.85, 4.15], **late)
    model = sp.Exponential.fit([5.35 - 1e-9, 2.85, 4.15], **late)
    assert model.maximum_exists and 0 < model.params[0] < 1e-8
    with pytest.raises(NoFiniteMaximumError, match="above that of every one"):
        sp.Exponential.fit([5.35 + 1e-9, 2.85, 4.15], **late)


@pytest.mark.parametrize("rows", [1500, 3500, 120_000])
def test_a_mean_at_the_limit_with_many_rows(rows):
    """The middles of ``rows`` equal stretches have the mean of a flat law.
    The units' shares were added up rounded, and an Exponential was said to
    have that mean at some counts, and to have none of a smaller at others."""
    x = np.arange(rows) + 0.5
    with pytest.raises(NoFiniteMaximumError, match="at the limit"):
        sp.Exponential.fit(x, tr=rows, how="MOM")
    x[0] -= rows * 2.0**-20
    seen = solved.windows_of(x, np.ones(rows), [[0, rows]] * rows)
    assert solved.scale_is_settled(seen, 1.0)
    assert sp.Exponential.fit(x, tr=rows, how="MOM").params[0] > 0


@pytest.mark.parametrize("more", [5e-8, 1e-8, -1e-8, -5e-8])
def test_a_spread_at_the_limit_with_many_rows(more):
    """A Weibull has every spread below that of the power law with the mean
    of the ages: here ``more`` than theirs, which are close together."""
    rows = 120_000
    x = 1 - 1e-5 * ((np.arange(rows) + 0.5) / rows) ** 3
    about = math.fsum(x) / rows
    spread = math.fsum((x / about - 1) ** 2) / rows * (1 + more)
    k = (1 + 1 / spread) ** 0.5 - 1
    end = about * (k + 1) / k
    assert end > x[0] == x.max()
    seen = solved.windows_of(x, np.ones(rows), [[0, end]] * rows)
    assert solved.weibull_settled(seen).exists is (more > 0)


def test_a_tie_whose_scale_goes_to_0_is_not_said_to_have_one():
    """The spread is that of the power law to ten digits, and more: no
    Weibull has it. One met far out was taken for a proof that one has."""
    a, b = 5.0, 8.0
    m = a + 0.35 * (b - a)
    shifts = np.array([-1.2, -0.3, 1.5])
    t = np.array([[a, b]] * 3)

    def over(s):
        seen = solved.windows_of(m + s * shifts, np.ones(3), t)
        return seen.spread / solved.widest(seen)[1] - 1 - 5e-10

    x = m + optimize.brentq(over, 0.1, 0.8, xtol=1e-16, rtol=1e-15) * shifts
    seen = solved.windows_of(x, np.ones(3), t)
    assert solved.weibull_settled(seen).exists is None
    with pytest.raises(NoFiniteMaximumError, match="No Weibull within the"):
        sp.Weibull.fit(x, tl=a, tr=b, how="MOM")


@pytest.mark.parametrize("dist", [sp.Exponential, sp.Weibull])
def test_ages_near_the_largest_number(dist):
    x = np.array([3, 5, 8, 13, 17]) / 17
    small = dist.fit(x, tl=2 / 17, how="MOM").params
    large = dist.fit(x * 1e308, tl=2 / 17 * 1e308, how="MOM").params
    unit = [1e-308] if dist is sp.Exponential else [1e308, 1]
    assert np.allclose(large, small * np.array(unit), rtol=1e-9)


def test_a_shape_past_those_that_are_looked_at():
    top, other = 2e9, 1.001
    x = [1 - 1 / top, other - 3 * other / top, other - other / top]
    with pytest.raises(ValueError, match="none of those that are looked at"):
        sp.Weibull.fit(x, tr=[1, other, other], how="MOM")


def test_a_normal_says_what_is_known():
    """A LogNormal's moments are those of the logs; that the two fits are one
    is on the page, and no theorem of Lean's."""
    with pytest.raises(NoFiniteMaximumError, match="of the logs of these"):
        sp.LogNormal.fit([5.01] * 9 + [3000], tl=5, how="MOM")
    for x, tr in ([3, 5, 8], [3, 5, 8]), ([5, 5, 4], [5, 9, 4]):
        with pytest.raises(NoFiniteMaximumError, match="every unit failed at"):
            sp.Normal.fit(x, tr=tr, how="MOM")
    check = sp.Normal.fit(X, tl=2, how="MOM").maximum_check()
    assert check.status == "proven" and check.exists_theorem == ""
    # (nothing nearer than the rounding can be seen)
    assert check.gap == 1e-20

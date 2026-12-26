"""Whether a destructive degradation model's likelihood has a highest point,
and the proof that a fit is it (``degradation/_destructive_proof.py``),
against searches of their own on small samples."""

import itertools
import warnings

import numpy as np
import pytest
import scipy.stats as st
from scipy.optimize import minimize

import surpyval as sp
from surpyval.degradation import DestructiveDegradation
from surpyval.degradation._destructive_proof import _LAWS, exists
from surpyval.utils.no_maximum import NoFiniteMaximumError

_SCIPY = {
    "Normal": st.norm,
    "LogNormal": st.norm,
    "Logistic": st.logistic,
    "Gumbel": st.gumbel_l,
    "GumbelLEV": st.gumbel_r,
}


def _log_likelihood(name, t, phi, y, c):
    """At ``t = (a0, a1, b)``, ``z = a0 + a1 phi + b y``, from scipy's laws
    (and per unit of the log of ``y`` for a LogNormal)."""
    law = _SCIPY[name]
    value = np.log(y) if name == "LogNormal" else y
    z = t[0] + t[1] * phi + t[2] * value
    each = np.where(
        c == 0,
        law.logpdf(z) + np.log(t[2]),
        np.where(c == 1, law.logsf(z), law.logcdf(z)),
    )
    if name == "LogNormal":
        each = each - np.where(c == 0, value, 0.0)
    return float(np.sum(each))


def _best_within(name, size, data, starts, least=1e-9):
    """The highest log-likelihood with ``t`` inside a box, ``b`` at ``least``
    or above."""
    out = -np.inf
    for start in starts:
        res = minimize(
            lambda t: -_log_likelihood(name, t, *data),
            start,
            method="L-BFGS-B",
            bounds=[(-size, size), (-size, size), (least, size)],
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000},
        )
        out = max(out, -float(res.fun))
    return out


def _small_samples(count, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        n = int(rng.integers(3, 6))
        x = rng.integers(1, 4, n).astype(float)
        y = rng.integers(1, 5, n).astype(float)
        yield x, y, rng.choice([-1, 0, 0, 1], n)


@pytest.mark.parametrize("name", list(_SCIPY))
def test_small_samples_against_a_search(name):
    dist = getattr(sp, name)
    seen = {}
    starts = ([0.0, 0.0, 1.0], [-1.0, 0.5, 0.3], [2.0, -1.0, 2.0])
    for x, y, c in _small_samples(60, 11):
        data = (x, y, c)
        found, why = exists(dist, "linear", x, x, y, c)
        seen[why or found] = 1
        if found is None:
            continue
        if why == "one time":
            assert found is True
            with pytest.raises(NoFiniteMaximumError, match="same time"):
                DestructiveDegradation.fit(x, y, 9.0, c=c, distribution=dist)
            continue
        if found and not why:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model = DestructiveDegradation.fit(
                    x, y, 9.0, c=c, distribution=dist
                )
            assert model.maximum == "verified", (x, y, c)
            assert 0 <= model.maximum_gap <= 1e-6
            b = 1 / model.sigma
            t = np.r_[-b * model.beta, b]
            here = _log_likelihood(name, t, *data)
            assert here == pytest.approx(-model.neg_ll(), abs=1e-8)
            best = _best_within(name, 200.0, data, [t, *starts])
            assert best <= here + 1e-6
        else:
            with pytest.raises(NoFiniteMaximumError):
                DestructiveDegradation.fit(x, y, 9.0, c=c, distribution=dist)
            near = _best_within(name, 1.0, data, starts)
            if why == "flat":
                # the best is at b = 0, which is no law
                away = _best_within(name, 1.0, data, starts, least=0.2)
                assert near > away + 1e-7
            elif why == "level":
                # every b does as well
                away = _best_within(name, 9.0, data, starts, least=0.2)
                assert near == pytest.approx(away, abs=1e-9)
            elif np.any(c == 0) or near < -1e-9:
                # the further out it may go, the better: a concave function
                # with its highest point inside the smaller box would not.
                # (With censored readings alone it can be next to 0, which
                # no law reaches.)
                far = _best_within(name, 12.0, data, starts)
                assert far > near + 1e-9, (x, y, c, why)
    assert {True, "law", "path"} <= set(seen)


@pytest.mark.parametrize("name", ["Weibull", "LogLogistic"])
def test_a_law_whose_alpha_follows_the_path(name):
    dist = getattr(sp, name)
    rng = np.random.default_rng(4)
    x = np.repeat([10.0, 40.0], 8)
    y = (60 - 0.6 * x) * np.exp(rng.normal(0, 0.1, 16))
    c = np.where(rng.random(16) < 0.2, 1, 0)
    model = DestructiveDegradation.fit(x, y, 20.0, c=c, distribution=dist)
    assert model.maximum == "verified"

    def neg_ll(v):
        alpha, beta = v[0] + v[1] * x, np.exp(v[2])
        if not np.all(alpha > 0):
            return np.inf
        with np.errstate(all="ignore"):
            each = np.where(
                c == 0,
                dist.log_df(y, alpha, beta),
                dist.log_sf(y, alpha, beta),
            )
        return -float(np.sum(each))

    at = np.r_[model.beta, np.log(model.sigma)]
    for start in (at, [30.0, 0.0, 0.0], [80.0, -1.5, 2.0]):
        found = minimize(neg_ll, start, method="Nelder-Mead")
        assert found.fun >= model.neg_ll() - 1e-6
    # at three times the likelihood is not known to have one peak
    x = np.repeat([10.0, 20.0, 40.0], 6)
    y = (60 - 0.6 * x) * np.exp(rng.normal(0, 0.1, 18))
    model = DestructiveDegradation.fit(x, y, 20.0, distribution=dist)
    assert model.maximum == "not proven"
    assert model._maximum_exists() == (True, "")
    # those at the last time known only to be below a level: the others
    # let the path stay above 0 there
    c = np.where(x == 40.0, -1, 0)
    assert exists(dist, "linear", x, x, y, c) == (True, "")
    # and on one path there is none
    with pytest.raises(NoFiniteMaximumError, match="noise-free"):
        DestructiveDegradation.fit(x, 60 - 0.5 * x, 20.0, distribution=dist)


@pytest.mark.parametrize("transform", ["linear", "sqrt", "reciprocal"])
def test_each_transform_has_its_own_noise_free_path(transform):
    x = np.array([1.0, 1.0, 4.0, 16.0])
    steps = {
        "linear": [0, 0, 3, 15],
        "sqrt": [0, 0, 1, 3],
        "reciprocal": [0, 0, 12, 15],
    }[transform]
    y = 40.0 - np.array(steps, dtype=float)
    given = {"distribution": "Normal", "transform": transform}
    with pytest.raises(NoFiniteMaximumError, match="noise-free"):
        DestructiveDegradation.fit(x, y, 20.0, **given)
    y[2] += 0.25
    model = DestructiveDegradation.fit(x, y, 20.0, **given)
    assert model.maximum == "verified"


def test_a_power_law_without_noise():
    # log y = log 64 - log(t) / 2, known in exact arithmetic
    x, y = np.array([1.0, 1.0, 4.0, 16.0]), np.array([64.0, 64.0, 32.0, 16.0])
    with pytest.raises(NoFiniteMaximumError, match="noise-free"):
        DestructiveDegradation.fit(x, y, 20.0, transform="log")
    # y = 40 - log(t) / log(4) is so too, but that its slope is no fraction
    # leaves the exact arithmetic without a proof: fitted, with the warning
    y = np.array([40.0, 40.0, 39.0, 38.0])
    with pytest.warns(UserWarning, match="No finite maximum"):
        DestructiveDegradation.fit(
            x, y, 20.0, transform="log", distribution="Normal"
        )


@pytest.mark.parametrize("name", list(_LAWS))
def test_the_derivatives_and_the_law_are_those_of_the_distribution(name):
    law = _LAWS[name]
    dist = getattr(sp, name.rstrip("_"))
    z = np.array([-30.0, -3.0, -0.5, 0.0, 0.7, 2.5])
    log_g, d1, d2, log_F, log_S = law.of(z)
    h = 1e-5
    up, down = law.of(z + h), law.of(z - h)
    np.testing.assert_allclose(d1, (up[0] - down[0]) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(d2, (up[1] - down[1]) / (2 * h), atol=1e-6)
    # sigma 2 about 5, or a shape of 1/2 and alpha of exp(5)
    y = 5.0 + (-2.0 if law.turned else 2.0) * z
    at = (np.exp(5.0), 0.5) if law.alpha else (5.0, 2.0)
    y = np.exp(y) if law.log else y
    F, S = (log_S, log_F) if law.turned else (log_F, log_S)
    np.testing.assert_allclose(dist.log_ff(y, *at), F, rtol=1e-9)
    np.testing.assert_allclose(dist.log_sf(y, *at), S, rtol=1e-9)
    more = np.log(2.0) + (np.log(y) if law.log else 0.0)
    np.testing.assert_allclose(dist.log_df(y, *at), log_g - more, rtol=1e-9)


def test_a_bootstrap_refits_what_a_fit_refuses():
    from surpyval.utils.no_maximum import fit_anyway

    x = np.array([10.0, 20.0, 30.0, 40.0])
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = DestructiveDegradation.fit(
            x, 60 - 0.5 * x, 20.0, distribution="Normal"
        )
    assert model.maximum == "no finite maximum" and model.maximum_gap is None


def test_all_the_ways_of_censoring_four_readings():
    # each of 81 ways: what is proven, and that the fit does as it says
    x = np.array([1.0, 1.0, 2.0, 2.0])
    y = np.array([2.0, 3.0, 2.5, 4.0])
    count = {True: 0, False: 0, None: 0}
    for c in itertools.product((-1, 0, 1), repeat=4):
        c = np.array(c)
        found, why = exists(sp.Normal, "linear", x, x, y, c)
        count[found] += 1
        if found is False or why:
            with pytest.raises(NoFiniteMaximumError):
                DestructiveDegradation.fit(
                    x, y, 9.0, c=c, distribution="Normal"
                )
        elif found:
            model = DestructiveDegradation.fit(
                x, y, 9.0, c=c, distribution="Normal"
            )
            assert model.maximum == "verified", c
    assert count[True] > 20 and count[False] > 20


@pytest.mark.parametrize("name", ["Normal", "Gumbel", "Weibull"])
def test_the_best_transform_is_not_passed_over_for_fitting_exactly(name):
    # on a line in the age: the root of the age, the next best, was returned
    # as the best, with a proof, and a mean life of 36 for one of 25
    x = np.repeat([1.0, 4.0, 9.0, 16.0], 3)
    with pytest.raises(NoFiniteMaximumError, match=r"beta1\*t \(noise-free"):
        DestructiveDegradation.fit(
            x, 60 - 2 * x, 10.0, distribution=name, transform="best"
        )


def test_one_time_has_a_line_of_best_paths_or_none():
    from surpyval.utils.no_maximum import fit_anyway

    x, none = np.ones(4), np.zeros(4, dtype=int)
    y = np.array([3.0, 5.0, 4.0, 7.0])
    for dist in (sp.Normal, sp.LogNormal, sp.Gumbel, sp.Weibull):
        assert exists(dist, "linear", x, x, y, none) == (True, "one time")
        assert exists(dist, "linear", x, x, 0 * y + 3, none)[0] is False
    # every path through the mean, 4.75, at that time
    neg_ll = [
        DestructiveDegradation._neg_ll(
            sp.Normal, x, y, none, np.array([4.75 - b, b, np.log(y.std())])
        )
        for b in (-3.0, 0.0, 2.0)
    ]
    np.testing.assert_allclose(neg_ll, neg_ll[0], rtol=1e-12)
    with pytest.raises(NoFiniteMaximumError, match="no single best answer"):
        DestructiveDegradation.fit(x, y, 9.0, distribution="Normal")
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DestructiveDegradation.fit(x, y, 9.0, distribution="Normal")
    assert model.maximum_exists is True


def test_survivors_at_one_time_are_refused_in_the_words_of_a_path():
    from surpyval import Normal
    from surpyval.degradation._destructive_proof import exists

    x, y, c = np.full(4, 10.0), np.full(4, 45.0), np.ones(4, dtype=int)
    assert exists(Normal, "linear", x, x, y, c) == (False, "path")


def test_a_response_of_the_users_own_is_not_judged():
    from surpyval import Normal
    from surpyval.degradation._destructive_proof import exists

    class Mine(type(Normal)):
        """A law with a hazard of its own, of which nothing is known."""

        def Hf(self, x, *params):
            return Normal.Hf(x, *params)

    mine = Mine.__new__(Mine)
    mine.__dict__.update(vars(Normal))
    x, y = np.array([1.0, 2.0, 3.0]), np.array([5.0, 4.0, 3.0])
    c = np.zeros(3, dtype=int)
    assert exists(Normal, "linear", x, x, y, c) == (False, "law")
    assert exists(mine, "linear", x, x, y, c)[0] is None


def test_times_that_a_double_cannot_hold_are_not_judged():
    from surpyval import Weibull
    from surpyval.degradation._destructive_proof import exists

    x, y = np.array([1.0, 2.0, 3.0]), np.array([9.0, 7.0, 8.0])
    phi, c = np.array([np.inf, 0.5, 1 / 3]), np.zeros(3, dtype=int)
    with np.errstate(all="ignore"):
        found, why = exists(Weibull, "reciprocal", phi, x, y, c)
    assert found is None and "too large" in why


# -- a Weibull or LogLogistic whose path may be at 0 at an end of the times ---
# (docs/proofs/degradation_joint.rst, Theorem 26)

_ALPHA = ["Weibull", "LogLogistic"]


def _of_alpha(name, x, y, c, transform="linear"):
    x, y, c = np.array(x, float), np.array(y, float), np.array(c)
    phi = {"linear": x, "log": np.log(x), "reciprocal": 1 / x}[transform]
    return exists(getattr(sp, name), transform, phi, x, y, c)


@pytest.mark.parametrize("transform", ["linear", "log", "reciprocal"])
@pytest.mark.parametrize("name", _ALPHA)
def test_exact_readings_at_one_time_let_the_path_turn(name, transform):
    x, y = [1, 1, 1, 2, 3], [10, 9, 11, 8, 7]
    for side in (-1, 1):
        c = [0, 0, 0, side, side]
        assert _of_alpha(name, x, y, c, transform) == (False, "turn")
        with pytest.raises(NoFiniteMaximumError, match="at a second time"):
            DestructiveDegradation.fit(
                x, y, 2, c=c, distribution=name, transform=transform
            )
    # the time of the exact ones in the middle
    middle = [2, 2, 2, 1, 3]
    for c in ([0, 0, 0, 1, -1], [0, 0, 0, -1, 1]):
        assert _of_alpha(name, middle, y, c, transform) == (False, "turn")
    # and one reading that speaks against every turn
    assert _of_alpha(name, x, y, [0, 0, 0, -1, 1], transform) == (True, "")
    assert _of_alpha(name, middle, y, [0, 0, 0, 1, 1], transform)[0]


@pytest.mark.parametrize("name", _ALPHA)
def test_a_path_that_is_at_0_where_nothing_is_above_a_level(name):
    # through 2 and 1 to 0 at time 3, where the one reading is below a level
    assert _of_alpha(name, [1, 2, 3], [2, 1, 0.5], [0, 0, -1]) == (
        False,
        "law",
    )
    # to less than 0: no path
    assert _of_alpha(name, [1, 2, 4], [2, 1, 0.5], [0, 0, -1])[1] != "law"
    # and to 0 where a reading is above a level
    assert _of_alpha(name, [1, 2, 3], [2, 1, 0.5], [0, 0, 1]) == (True, "")


def _best_above_the_end(name, x, y, c, end):
    """By a search: the highest log-likelihood of any path, less that of any
    path at 0 at ``end``."""
    law = {"Weibull": st.gumbel_l, "LogLogistic": st.logistic}[name]

    def total(alpha, b, rows):
        with np.errstate(all="ignore"):
            z = b * (np.log(y[rows]) - np.log(alpha[rows]))
        each = np.where(
            c[rows] == 0,
            law.logpdf(z) + np.log(b),
            np.where(c[rows] == 1, law.logsf(z), law.logcdf(z)),
        )
        value = float(np.sum(each))
        return -value if np.isfinite(value) else 1e10

    every, others = np.full(x.size, True), x != end
    part = (x - x.min()) / np.ptp(x)
    options = {"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000}

    def least(fun, starts):
        out = np.inf
        for start in starts:
            at = np.array(start, float)
            for _ in range(2):
                found = minimize(
                    fun, at, method="Nelder-Mead", options=options
                )
                at = found.x
            out = min(out, found.fun)
        return out

    def path(v):
        v = np.clip(v, -50, 50)
        alpha = np.exp(v[0]) * (1 - part) + np.exp(v[1]) * part
        return total(alpha, np.exp(v[2]), every)

    def at_zero(v):
        v = np.clip(v, -50, 50)
        return total(np.exp(v[0]) * abs(x - end), np.exp(v[1]), others)

    level = np.log(np.mean(y))
    starts = itertools.product((level, level - 1), (level, level - 4), (0, 2))
    near = np.log(np.mean(y[others] / abs(x - end)[others]))
    return least(at_zero, [(near, 0), (near, 2)]) - least(path, starts)


@pytest.mark.parametrize("name", _ALPHA)
def test_the_end_that_is_below_a_level_against_a_search(name):
    rng = np.random.default_rng(26)
    seen = {True: 0, False: 0}
    for _ in range(12):
        x = np.array([1.0, 1, 2, 2, 3])
        y = np.r_[10, 10, 5, 5, 3] * np.exp(rng.normal(0, 0.3, 5))
        c = np.array([0, 0, 0, 0, -1])
        found, why = _of_alpha(name, x, y, c)
        gain = _best_above_the_end(name, x, y, c, 3.0)
        assert found is not None and why == ("" if found else "below")
        assert (gain > 1e-7) == found
        seen[found] += 1
        if not found:
            with pytest.raises(NoFiniteMaximumError, match="at 0 there"):
                DestructiveDegradation.fit(x, y, 2, c=c, distribution=name)
    assert min(seen.values()) >= 3


@pytest.mark.parametrize("name", _ALPHA)
def test_too_near_the_edge_is_not_known(name):
    # the reading at which the best path of the others is at 0 at time 3
    x, c = [1, 1, 2, 2, 3], [0, 0, 0, 0, -1]

    def of(low):
        return _of_alpha(name, x, [10, 11, low, 5.5, 3], c)[0]

    none, some = 3.0, 9.0
    assert of(none) is False and of(some) is True
    for _ in range(60):
        middle = (none + some) / 2
        if of(middle) is None:
            break
        none, some = (middle, some) if of(middle) is False else (none, middle)
    else:
        pytest.fail("no reading was near enough to the edge")
    # and it is a narrow band
    assert of(middle * (1 - 1e-4)) is False
    assert of(middle * (1 + 1e-4)) is True


def test_four_times_are_settled_one_way_alone():
    x = np.array([1.0, 1, 1.5, 2, 2, 3])
    c = np.array([0, 0, 0, 0, 0, -1])
    falls = np.array([10, 9, 6, 4.2, 3.6, 1.0])
    stays = np.array([10, 9, 9, 7.0, 6.5, 4.0])
    assert _of_alpha("Weibull", x, falls, c)[0] is None
    assert _of_alpha("Weibull", x, stays, c) == (True, "")


@pytest.mark.parametrize("name", _ALPHA)
def test_both_ends_below_a_level_have_a_best_path(name):
    x, y = [1, 2, 2, 2, 3], [4, 5, 6, 9, 3]
    c = [-1, 0, 0, 0, -1]
    assert _of_alpha(name, x, y, c)[0] is True


@pytest.mark.parametrize("name", _ALPHA)
@pytest.mark.parametrize("units", [1e-7, 1e7])
def test_the_answer_does_not_hang_on_the_units(name, units):
    x, c = np.array([1.0, 1, 2, 2, 3]), [0, 0, 0, 0, -1]
    for y in ([10, 9, 4.2, 3.6, 1], [10, 9, 6, 7, 4], [2, 2, 1, 1, 0.5]):
        want = _of_alpha(name, x, y, c)
        assert _of_alpha(name, x * units, y, c) == want
        assert _of_alpha(name, x, np.multiply(y, units), c) == want


def test_what_the_model_says_where_the_path_is_at_0():
    from surpyval.utils.no_maximum import fit_anyway

    x, c = [1, 1, 2, 2, 3], [0, 0, 0, 0, -1]
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DestructiveDegradation.fit(
            x, [10, 9, 4.2, 3.6, 1], 2, c=c, distribution="Weibull"
        )
    check = model.maximum_check()
    assert model.maximum_exists is False
    assert "Theorem 26" in check.theorem and "at 0 there" in check.why


@pytest.mark.parametrize(
    "x, y, c",
    [
        (
            [1, 2, 2, 2, 2, 3, 3, 3, 10, 10, 10],
            [1.25, 30.82, 2.61, 6.38, 2.18, 3.22, 3.06, 0.5, 0.01, 9.42, 0.01],
            [-1, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1],
        ),
        (
            [1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 10],
            [1.97, 0.37, 0.07, 18.34, 7.01, 2.75, 0.26, 4.21, 3.03]
            + [3.78, 0.27, 0.05, 0.09],
            [-1, -1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1, -1],
        ),
        (
            [3, 3, 3, 3, 4, 4, 9, 9, 11],
            [0.38, 2.62, 1.33, 0.35, 5.66, 2.31, 3.89, 5.4, 0.06],
            [-1, -1, -1, -1, 0, 0, -1, -1, -1],
        ),
    ],
)
def test_of_two_ends_the_better_one_decides(x, y, c):
    # the path rises off 0 at one end, whose best is the lower: a search
    # finds nothing above the best of the other
    from surpyval.degradation._destructive_proof import _LAWS, _lifted

    x, y, c = np.array(x, float), np.array(y), np.array(c)
    assert _of_alpha("Weibull", x, y, c)[0] is None
    law = _LAWS["Weibull_"]
    first, last = (_lifted(law, x, y, c, e) for e in (x[0], x[-1]))
    better, end = max((first, x[0]), (last, x[-1]))
    assert better[2] < 0 < min(first, last)[2]
    assert _best_above_the_end("Weibull", x, y, c, end) < 1e-7


def test_a_shape_next_to_1_is_not_known():
    # LogLogistic: two exact readings a side of a shape of 1. The reading at
    # the last time is lost as (level of the path) ** shape, the others gain
    # as the level: which wins is not seen by its sign alone below 1
    x, c = np.array([1.0, 1, 2, 2, 3]), np.array([0, 0, 0, 0, -1])
    middle = np.array([10.0, 10, 7, 7, 4])

    def of(width):
        spread = np.exp(width * np.array([-1, 1, -1, 1, 0]))
        return _of_alpha("LogLogistic", x, middle * spread, c)[0]

    assert of(0.5) is True and of(2.5) is None
    low, high = 0.5, 2.5
    for _ in range(50):
        width = (low + high) / 2
        low, high = (width, high) if of(width) else (low, width)
    from surpyval.degradation._destructive_proof import _LAWS, _lifted

    y = middle * np.exp(low * np.array([-1, 1, -1, 1, 0]))
    _, b, slope = _lifted(_LAWS["LogLogistic_"], x, y, c, 3.0)
    assert slope > 1e-3 and 1 < b < 1 + 1e-5


@pytest.mark.parametrize("units", [1.0, 1e16, 1e-16])
def test_a_path_is_seen_at_times_of_any_size(units):
    # (at 1e16 the line's own level was lost to rounding, and "there is a
    # best answer" said of readings on a line)
    x = units * np.array([1.0, 2, 3, 4])
    for name in _ALPHA:
        assert _of_alpha(name, x, [9, 8, 7, 6], [0] * 4) == (False, "law")
        assert _of_alpha(name, x, [9, 8, 7, 5], [0] * 4) == (True, "")


def test_one_exact_reading_is_not_called_noise_free():
    x, y, c = [1, 2, 3], [9, 5, 9], [0, 1, 1]
    with pytest.raises(NoFiniteMaximumError, match="the one exact") as err:
        DestructiveDegradation.fit(x, y, 2, c=c, distribution="Weibull")
    assert "noise-free" not in str(err.value)

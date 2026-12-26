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
    # one known only to be below a level, outside the times of the others
    c = np.where(x == 40.0, -1, 0)
    phi = x
    assert exists(dist, "linear", phi, x, y, c)[0] is None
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

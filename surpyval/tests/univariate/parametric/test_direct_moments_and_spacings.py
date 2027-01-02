"""The fits by moments and by spacings that are worked out without a search
(``fitters.direct_moments_and_spacings``), against arithmetic of many digits,
their theorems (``docs/proofs/direct_moments_and_spacings.rst``) and the
search."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._bootstrap import Resampling, bootstrap_draws
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.parametric.fitters import (
    direct_moments_and_spacings as direct,
)
from surpyval.univariate.parametric.fitters import mom as mom_module
from surpyval.univariate.parametric.fitters import mps as mps_module
from surpyval.univariate.parametric.fitters.spacings_proof import spacings_of

mp = pytest.importorskip("mpmath")

SEVEN = (
    "Weibull",
    "LogLogistic",
    "LogNormal",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
)
RATIOS = 10.0 ** np.array([-24, -12, -6, -3, -1.3, -1.2, -0.5, 0, 1, 2, 2.7])


def of_many_digits(law, m, ratio):
    """The parameters with the mean ``m`` and the variance ``ratio m^2``, by
    halving a range, in 60 digits."""
    with mp.workdps(60):
        ratio = mp.mpf(float(ratio))
        if law == "Weibull":

            def excess(t):
                return mp.loggamma(1 + 2 * t) - 2 * mp.loggamma(1 + t)

            target, low, high = mp.log(1 + ratio), mp.mpf(0), mp.mpf(50)
        else:

            def excess(t):
                return mp.tan(mp.pi * t) / (mp.pi * t)

            target, low, high = 1 + ratio, mp.mpf(10) ** -30, mp.mpf(1) / 2
        for _ in range(170):
            t = (low + high) / 2
            low, high = (t, high) if excess(t) < target else (low, t)
        by = (
            mp.gamma(1 + t)
            if law == "Weibull"
            else mp.pi * t / mp.sin(mp.pi * t)
        )
        return float(m / by), float(1 / t)


# -- moments -----------------------------------------------------------------


@pytest.mark.parametrize(
    "law, solve",
    [
        ("Weibull", direct.weibull_moments),
        ("LogLogistic", direct.loglogistic_moments),
    ],
)
def test_the_moments_of_all_data_in_a_fixed_number_of_steps(law, solve):
    """From ages that agree to 12 digits to ones that scatter by 20 times
    their mean, all in one call."""
    found = solve(np.full(RATIOS.size, 10.0), RATIOS)
    known = [of_many_digits(law, 10, ratio) for ratio in RATIOS]
    np.testing.assert_allclose(found, known, rtol=2e-14)


def test_the_steps_go_one_way_and_the_numbers_of_the_theorem_hold():
    c = np.log1p(RATIOS[RATIOS > 1e-3])
    known = np.array(
        [1 / of_many_digits("Weibull", 1, r)[1] for r in RATIOS if r > 1e-3]
    )
    t = np.maximum(np.sqrt(6 * c) / np.pi, c / (2 * np.log(2)))
    for bound in (1 / 2, 1 / 6, 1 / 66, 1 / 8646):
        assert np.all(t <= known * (1 + 1e-14))
        assert np.all(1 - t / known <= bound + 1e-14)
        G, slope = direct.weibull_ratio(t)
        t = t + 2 * np.sqrt(G) * (np.sqrt(c) - np.sqrt(G)) / slope


def test_the_two_ways_to_the_ratio_agree_where_they_meet():
    at = direct._SMALL
    below, above = np.array([np.nextafter(at, 0)]), np.array([at])
    for one, other in zip(
        direct.weibull_ratio(below), direct.weibull_ratio(above)
    ):
        np.testing.assert_allclose(one, other, rtol=1e-14)


@pytest.mark.parametrize("law", ["Weibull", "LogLogistic"])
def test_a_fit_by_moments_has_the_moments_and_says_how(law):
    dist = getattr(sp, law)
    x, n = [3.0, 5.0, 8.0, 40.0], [1, 3, 2, 1]
    model = dist.fit(x, n=n, how="MOM")
    ages = np.repeat(x, n)
    assert model.optimizer == model.res.optimizer == "direct"
    assert model.maximum == "not applicable"
    np.testing.assert_allclose(model.mean(), ages.mean(), rtol=1e-13)
    np.testing.assert_allclose(model.var(), ages.var(), rtol=1e-12)


@pytest.mark.parametrize("law", ["Weibull", "LogLogistic"])
@pytest.mark.parametrize("unit", [1e-200, 1e-9, 1e9, 1e150])
def test_the_moments_in_any_unit(law, unit):
    """The search saw a variance of 1e-400 as 0, and stayed where it
    began."""
    dist = getattr(sp, law)
    x = np.array([3.0, 5.0, 8.0, 40.0])
    one = dist.fit(x, how="MOM").params
    other = dist.fit(x * unit, how="MOM").params
    np.testing.assert_allclose(other, [one[0] * unit, one[1]], rtol=1e-13)


@pytest.mark.parametrize("law", ["Weibull", "LogLogistic"])
def test_other_fits_by_moments_are_searched(law, monkeypatch):
    dist, x = getattr(sp, law), np.array([13.0, 15.0, 18.0, 25.0, 31.0])
    assert dist.fit(x, how="MOM", offset=True).optimizer != "direct"
    held = dist.fit(x, how="MOM", fixed={"beta": 5.0})
    assert held.optimizer != "direct"
    # A family whose moments are not its own any longer
    mine = type(dist)._var
    monkeypatch.setattr(
        type(dist), "_var", lambda self, *p: 1.5 * mine(self, *p)
    )
    model = dist.fit(x, how="MOM")
    assert model.optimizer != "direct"
    np.testing.assert_allclose(model.var(), x.var(), rtol=1e-4)


def test_ages_that_are_all_one_say_what_they_did():
    """No Weibull has the variance 0: the search answers, or refuses."""
    assert direct.match_moments(sp.Weibull, np.full(4, 3.0)) is None
    assert direct.match_moments(sp.Gamma, np.array([1.0, 2.0])) is None


# -- spacings ----------------------------------------------------------------


def chance(law, low, high):
    """The log of the chance between two ends, in many digits."""
    laws = {
        "normal": lambda z: mp.erfc(-z / mp.sqrt(2)) / 2,
        "logistic": lambda z: 1 / (1 + mp.exp(-z)),
        "smallest": lambda z: -mp.expm1(-mp.exp(z)),
    }
    return mp.log(laws[law](high) - laws[law](low))


@pytest.mark.parametrize("law", ["normal", "logistic", "smallest"])
@pytest.mark.parametrize("p", [-20.0, -3.0, -0.1, 1.0, 3.0])
@pytest.mark.parametrize("w", [1e-9, 1e-3, 0.09, 0.4, 3.0])
def test_a_range_keeps_its_digits_and_so_do_its_slopes(law, p, w):
    at = {
        "normal": direct._NORMAL,
        "logistic": direct._LOGISTIC,
        "smallest": direct._SMALLEST,
    }[law]
    with np.errstate(divide="ignore"):
        found = at.between(np.array([p]), np.array([w]))
    with mp.workdps(120):
        P, W = mp.mpf(p), mp.mpf(w)
        h = W * mp.mpf(10) ** -20

        def g(a, b):
            return chance(law, P + a * h, P + a * h + W + b * h)

        here = g(0, 0)
        known = [
            here,
            (g(1, 0) - g(-1, 0)) / (2 * h),
            (g(0, 1) - g(0, -1)) / (2 * h),
            (g(1, 0) - 2 * here + g(-1, 0)) / h**2,
            (g(1, 1) - g(1, -1) - g(-1, 1) + g(-1, -1)) / (4 * h**2),
            (g(0, 1) - 2 * here + g(0, -1)) / h**2,
        ]
        known = [float(each) for each in known]
    # As they enter the slopes in a and b. In the normal's tail a slope is a
    # difference of numbers p^2 as large
    size = np.array([1.0, 1.0, w, 1.0, w, w * w])
    off = np.abs(np.ravel(found) - known) * size
    assert np.all(
        off <= 1e-13 * (1 + p * p) * np.maximum(1.0, np.abs(known) * size)
    )


def samples():
    rng = np.random.default_rng(20261227)
    for i in range(12):
        N = int(rng.integers(4, 30))
        x = 10 * rng.weibull(rng.uniform(0.5, 5.0), N) + 0.01
        c = rng.choice([0, 0, 0, 1, -1], N) if i % 2 else np.zeros(N, int)
        c[:2] = 0
        n = rng.integers(1, 5, N) if i % 3 == 0 else np.ones(N, int)
        yield (np.ceil(x) if i % 4 == 0 else x), c, n


@pytest.mark.parametrize("law", SEVEN)
def test_no_search_finds_better_spacings(law, monkeypatch):
    dist = getattr(sp, law)
    for x, c, n in samples():
        model = dist.fit(x, c, n, how="MPS")
        assert model.optimizer == model.res.optimizer == "direct"
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= 1e-6
        with monkeypatch.context() as patch, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            patch.setattr(mps_module, "_without_a_search", lambda m: None)
            searched = dist.fit(x, c, n, how="MPS")
        assert searched.optimizer != "direct"
        assert searched.maximum == "verified"
        assert model.res.fun <= searched.res.fun + 1e-12
        np.testing.assert_allclose(model.params, searched.params, rtol=1e-3)


@pytest.mark.parametrize("law", SEVEN)
@pytest.mark.parametrize(
    "c, n",
    [
        ([0, 0, 0, 0, 0, 0], [1, 4, 1, 3, 1, 2]),
        ([0, 1, 0, 0, 1, 1], [1, 1, 1, 1, 1, 5]),
        ([-1, 0, -1, 0, 0, 0], [3, 1, 1, 1, 1, 1]),
        ([-1, 0, 1, 0, -1, 1], [2, 3, 4, 1, 1, 2]),
    ],
    ids=["ties", "running", "found failed", "all of them"],
)
def test_every_kind_of_row_goes_directly(law, c, n):
    """And no other parameters near by are better, by the family's own
    measure."""
    dist, x = getattr(sp, law), np.array([2.0, 3.0, 3.5, 6.0, 7.0, 9.0])
    c, n = np.array(c), np.array(n)
    model = dist.fit(x, c, n, how="MPS")
    assert (model.optimizer, model.maximum) == ("direct", "verified")

    def own(params):
        return float(dist.neg_mean_D(x, c, n, -np.inf, np.inf, *params))

    best = own(model.params)
    np.testing.assert_allclose(model.res.fun, best, rtol=1e-12)
    for i in range(8):
        turn = np.array([np.cos(i * np.pi / 4), np.sin(i * np.pi / 4)])
        assert own(model.params + 1e-3 * turn * model.params[1]) > best


@pytest.mark.parametrize("law", SEVEN)
def test_the_slopes_are_those_of_the_measure(law):
    """At a point far from the best, by differences of the family's own."""
    dist = getattr(sp, law)
    x = np.array([2.0, 3.0, 3.5, 6.0, 7.0, 9.0])
    c, n = np.array([0, 1, 0, 0, -1, 0]), np.array([1, 2, 4, 1, 1, 2])
    family = type(dist).__name__
    rows = direct._rows(family, spacings_of(x, c, n))

    def own(t):
        params = direct._params(family, rows, t)
        return -n.sum() * dist.neg_mean_D(x, c, n, -np.inf, np.inf, *params)

    t, h = np.array([0.3, 0.7]), 1e-5
    value, slope, bend = rows.at(t)
    np.testing.assert_allclose(value, own(t), rtol=1e-12)
    step = h * np.eye(2)
    by = [(own(t + s) - own(t - s)) / (2 * h) for s in step]
    np.testing.assert_allclose(slope, by, rtol=1e-6)
    for i, s in enumerate(step):
        turned = (rows.at(t + s)[1] - rows.at(t - s)[1]) / (2 * h)
        np.testing.assert_allclose(bend[i], -turned, rtol=1e-6)


@pytest.mark.parametrize("law", SEVEN)
def test_spacings_from_a_start_far_away(law, monkeypatch):
    """Theorem 5 is of any start."""
    dist = getattr(sp, law)
    x = np.array([2.0, 3.0, 3.5, 6.0, 7.0, 9.0])
    c, n = np.zeros(6, dtype=int), np.ones(6)
    rows = direct._rows(type(dist).__name__, spacings_of(x, c, n))
    best = direct._climb(rows)[0]
    for t in np.array([[20.0, 30.0], [-5.0, 0.01], [100.0, 1.0]]):
        with np.errstate(all="ignore"):
            value = rows.at(t)[0]
            assert np.isfinite(value)
            with monkeypatch.context() as patch:
                patch.setattr(direct, "_start", lambda r: (t, r.at(t)))
                found = direct._climb(rows)[0]
        np.testing.assert_allclose(found, best, rtol=1e-9)


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "Normal"])
def test_ages_that_all_but_agree(law):
    """The same spread at 1000, a billion times smaller: the same answer."""
    dist = getattr(sp, law)
    away = np.array([-1.0, -0.4, 0.1, 0.5, 1.3])
    x = 1024.0 + away * 2.0**-20
    exact = (x - 1024.0) * 2.0**20
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = dist.fit(x, how="MPS")
    assert model.optimizer == "direct"
    if law == "Weibull":
        # (the log of the age: a Gumbel to first order)
        like = sp.Gumbel.fit(exact, how="MPS").params
        found = [2.0**20 / model.params[1] * 1024.0]
        np.testing.assert_allclose(found, like[1:], rtol=1e-5)
    elif law == "Normal":
        like = sp.Normal.fit(exact, how="MPS").params
        found = (model.params - [1024.0, 0.0]) * 2.0**20
        np.testing.assert_allclose(found, like, rtol=1e-6, atol=1e-6)
    else:
        like = sp.Normal.fit(exact, how="MPS").params
        found = [model.params[1] * 1024.0 * 2.0**20]
        np.testing.assert_allclose(found, like[1:], rtol=1e-5)


@pytest.mark.parametrize("law", SEVEN)
@pytest.mark.parametrize("apart", [1e-15, 1e-14, 1e-12, 1e-11])
def test_what_no_double_holds_is_not_called_the_best(law, apart):
    """Of ages that agree to 13 digits or more the parameters cannot hold
    the best answer: the next double can be higher by more than the gap. Such
    fits are searched as before."""
    x = 5.0 * (1.0 + apart * np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 5.0]))
    x, n = np.unique(x, return_counts=True)
    c = np.zeros(x.size, dtype=int)
    family = f"{law}_"
    found = direct.solve_spacings(getattr(sp, law), x, c, n)
    if apart <= 1e-14:
        assert found is None
        return
    assert found is not None
    rows = direct._rows(family, spacings_of(x, c, n))
    place, scale = found.params

    def product(place):
        logs = law in ("Weibull", "LogLogistic", "LogNormal")
        with mp.workdps(40):
            y = [mp.log(mp.mpf(v)) if logs else mp.mpf(v) for v in x]
            if law in ("Weibull", "LogLogistic"):
                z = [mp.mpf(scale) * (v - mp.log(mp.mpf(place))) for v in y]
            else:
                z = [(v - mp.mpf(place)) / mp.mpf(scale) for v in y]
            z = [-v for v in reversed(z)] if law == "GumbelLEV" else z
            kind = {"Normal": "normal", "LogNormal": "normal"}.get(law)
            if kind is None:
                kind = "logistic" if "Logistic" in law else "smallest"
            total = chance(kind, -mp.inf, z[0]) + chance(kind, z[-1], mp.inf)
            return total + sum(chance(kind, a, b) for a, b in zip(z, z[1:]))

    assert rows is not None and np.all(n == 1)
    here = product(place)
    for other in (np.nextafter(place, 0), np.nextafter(place, 9)):
        assert product(other) - here < 1e-6


@pytest.mark.parametrize("law", ["Normal", "Logistic", "GumbelLEV"])
def test_ages_far_above_the_others(law):
    """The chance after the last is 0 to the family's own arithmetic, and
    not to the fit's."""
    x = [1.0, 1.5, 2.0, 2.2, 2.9, 3.0, 3.6, 4.0, 4.4, 5.0, 900.0, 1e5]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, law).fit(x, how="MPS")
    assert model.optimizer == "direct" and model.maximum == "verified"


def test_one_age_of_failure_with_ties():
    """Enough where a unit was found failed before it or runs after it."""
    model = sp.Weibull.fit([3, 5, 5, 8], c=[-1, 0, 0, 1], how="MPS")
    assert model.optimizer == "direct" and model.maximum == "verified"
    for x, c in (([5, 5, 8], [0, 0, -1]), ([5, 8], [0, 1])):
        n = np.ones(len(x))
        found = direct.solve_spacings(sp.Weibull, x, c, n)
        assert found is None


@pytest.mark.parametrize("law", ["Weibull", "Normal"])
def test_other_fits_by_spacings_are_searched(law):
    dist = getattr(sp, law)
    x = np.array([13.0, 15.0, 18.0, 25.0, 31.0, 33.0])
    name = "beta" if law == "Weibull" else "sigma"
    held = dist.fit(x, how="MPS", fixed={name: 5.0})
    late = dist.fit(x, tl=10.0, how="MPS")
    ended = dist.fit(x, tr=60.0, how="MPS")
    # (``test_spacings_in_a_window`` has more of these two)
    for model in (held, late, ended):
        assert model.optimizer != "direct"
    # (it is proven of the search's answer with a parameter held)
    assert held.maximum == "verified"
    assert held.maximum_gap <= 1e-6
    if law == "Weibull":
        assert dist.fit(x, how="MPS", offset=True).optimizer != "direct"


@pytest.mark.parametrize("law", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize("options", [{}, {"offset": True}])
def test_a_search_that_is_proven_says_so(law, options):
    x = [13.0, 15.0, 18.0, 25.0, 31.0, 33.0]
    model = getattr(sp, law).fit(x, how="MPS", **options)
    assert model.optimizer != "direct"
    assert model.maximum == "verified"
    assert model.maximum_gap == model.maximum_check().gap <= 1e-6
    # the highest product of spacings: none near it is higher
    again = getattr(sp, law).from_params(
        list(model.params), **({"gamma": model.gamma} if options else {})
    )

    def log_product(factor):
        at = again.gamma if options else 0.0
        p = [float(model.params[0]) * factor]
        F = getattr(sp, law).ff(np.asarray(x) - at, *p)
        return float(np.sum(np.log(np.diff(np.r_[0.0, F, 1.0]))))

    assert max(map(log_product, (0.99, 1.01))) < log_product(1.0)
    # changed by hand it is another model, and nothing is known of it
    model.params = model.params * 1.01
    assert model.to_dict()["maximum"] != "verified"
    assert model.maximum_check().status != "proven"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_family_of_the_users_own_by_spacings_says_nothing():
    class Exponential_2(type(sp.Exponential)):
        """Its own formula need not be the package's."""

    x = [13.0, 15.0, 18.0, 25.0, 31.0, 33.0]
    model = Exponential_2("Exponential").fit(x, how="MPS")
    assert model.maximum == "not applicable"
    assert model.maximum_gap is None
    assert model.maximum_check().status == "not known"


def test_a_family_with_another_chance_is_searched(monkeypatch):
    x = np.array([13.0, 15.0, 18.0, 25.0, 31.0, 33.0])
    # (of the second the difference of two chances says nothing)
    alike = np.r_[np.nextafter(13.0, 0.0), x]
    for ages in (x, alike):
        assert sp.Weibull.fit(ages, how="MPS").optimizer == "direct"
    own = Weibull_.ff
    monkeypatch.setattr(Weibull_, "ff", lambda s, x, *p: own(s, x, *p) ** 2)
    for ages in (x, alike):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert sp.Weibull.fit(ages, how="MPS").optimizer != "direct"

    class Weibull_2(Weibull_):
        """A family of the user's own is not taken for the package's."""

    assert direct.match_moments(Weibull_2("Weibull"), x) is None


@pytest.mark.parametrize("how", ["MPS", "MOM"])
def test_a_bootstrap_of_a_direct_fit(how, monkeypatch):
    x = [3.0, 5.0, 8.0, 13.0, 14.0, 20.0, 21.0]
    model = sp.Weibull.fit(x, how=how)
    ends = model.cb(10.0, method="bootstrap", n_boot=40, random_state=3)
    module = mps_module if how == "MPS" else mom_module
    monkeypatch.setattr(module, "_without_a_search", lambda *a: None)
    model = sp.Weibull.fit(x, how=how)
    known = model.cb(10.0, method="bootstrap", n_boot=40, random_state=3)
    np.testing.assert_allclose(ends, known, rtol=1e-3)


def test_what_is_said_of_it_is_kept():
    model = sp.Weibull.fit([3.0, 5.0, 8.0, 13.0], how="MPS")
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("other", ["Weibull", "Gamma"])
def test_a_model_of_such_fits_says_nothing_of_its_likelihood(other):
    """Of two causes fitted by spacings one is proven to have the highest
    product, and the other not: the model said "verified"."""
    x, e = [1, 2, 3, 4, 6, 8], ["a", "b", "a", "b", "a", "b"]
    dist = {"a": sp.Weibull, "b": getattr(sp, other)}
    model = sp.ParametricCompetingRisks.fit(x, e, dist=dist, how="MPS")
    assert model.models["a"].maximum == "verified"
    assert (model.maximum, model.maximum_gap) == ("not applicable", None)


def test_such_a_fit_is_no_prior():
    model = sp.Weibull.fit([4.0, 7.0, 9.0, 12.0, 15.0], how="MPS")
    with pytest.raises(ValueError, match="maximum is 'not applicable'"):
        sp.prior.from_model(model)


def test_such_refits_are_not_counted_as_on_a_boundary():
    x = np.array([4.0, 7.0, 9.0, 12.0, 15.0])

    def refit(resample):
        kept = resample.counts > 0
        return sp.Weibull.fit(x[kept], n=resample.counts[kept], how="MPS")

    draws = bootstrap_draws(Resampling(np.ones(5), refit), None, 5, 1)
    assert [fit.maximum for fit in draws.fits] == ["verified"] * 5
    assert draws.held == 0

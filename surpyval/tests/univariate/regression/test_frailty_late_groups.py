"""Frailty fits whose groups all entered late: the likelihood can be highest
as the hazards grow without end, and the fit says so (#2362)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression.frailty import _late_groups as lg
from surpyval.univariate.regression.frailty import frailty_fitter as ff
from surpyval.univariate.regression.frailty._late_existence import (
    has_maximum as late_existence,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)

#: Ten groups of one, all running at the age 1. The best log-likelihood rises
#: with the rate, to -20.643648 as it grows without end
PAST = np.array([0.05, 0.1, 0.1, 0.2, 0.3, 0.5, 1, 3, 20, 60])
ROWS = {
    "x": 1 + PAST,
    "groups": np.arange(10),
    "tl": 1.0,
    "entry_selects": "groups",
}


def told(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    return model, [str(w.message) for w in caught]


def lomax(kappa):
    """The best log-likelihood of ``ROWS`` with an Exponential and a gamma
    at ``kappa = 1 + nu / rate``: the time past the entry is Lomax."""
    s = np.log1p(PAST / kappa).sum()
    n = PAST.size
    return n * np.log(n / s) - n * np.log(kappa) - s - n


def test_the_likelihood_of_the_example_rises_with_the_rate():
    at = 1 + np.geomspace(1e-9, 1e6, 400)
    assert np.all(np.diff([lomax(k) for k in at]) < 0)
    model, _ = told(lambda: sp.ExponentialFrailty.fit(**ROWS))
    np.testing.assert_allclose(-model._neg_ll, lomax(1.0), atol=1e-6)


@pytest.mark.parametrize(
    "dist, family",
    [
        (sp.Exponential, "gamma"),
        (sp.Exponential, "inverse_gaussian"),
        (sp.Weibull, "gamma"),
        (sp.LogNormal, "gamma"),
        (sp.LogNormal, "inverse_gaussian"),
    ],
)
def test_a_fit_that_ran_off_says_so(dist, family):
    """These said "not proven" and warned of nothing."""
    model, said = told(lambda: FrailtyFitter.create(dist, family).fit(**ROWS))
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is not True
    said = [m for m in said if m.startswith("No finite maximum: ")]
    assert len(said) == 1
    assert "every group entered late (tl)" in said[0]
    assert "as high far beyond" in said[0]
    assert "entry_selects='units'" in said[0]


def test_competing_risks_that_ran_off():
    fit = sp.CompetingRisksFrailty.fit
    rows = {**ROWS, "distribution": sp.Exponential}
    x = rows.pop("x")
    model, said = told(lambda: fit(x, None, ["a", "b"] * 5, **rows))
    assert model.maximum == "no finite maximum"
    assert sum("every group entered late" in m for m in said) == 1
    # one group followed from the start, and the hazards cannot grow so
    rows["tl"] = np.r_[0.0, np.ones(9)]
    model, said = told(lambda: fit(x, None, ["a", "b"] * 5, **rows))
    assert model.maximum == "not proven"
    assert not any("every group entered late" in m for m in said)


def _sample(seed, late):
    """Twelve groups of three, that all lived to the age ``late``."""
    rng = np.random.default_rng([2026122620, seed])
    x = []
    while len(x) < 36:
        ages = 10 * (rng.exponential(1, 3) / rng.gamma(2, 0.5)) ** 0.7
        if np.all(ages > late):
            x += ages.tolist()
    return {"x": np.array(x), "groups": np.repeat(np.arange(12), 3)}


@pytest.mark.parametrize("fitter", [sp.WeibullFrailty, sp.ExponentialFrailty])
def test_an_ordinary_fit_is_left_as_it_is(fitter):
    rows = _sample(0, 1.0)
    late = {"tl": 1.0, "entry_selects": "groups"}
    model, said = told(lambda: fitter.fit(**rows, **late))
    assert model.maximum == "not proven"
    assert not any("every group entered late" in m for m in said)
    # the same as from a search that does not look at the far end
    from surpyval.utils.no_maximum import estimates_only

    with estimates_only():
        plain, _ = told(lambda: fitter.fit(**rows, **late))
    np.testing.assert_allclose(model.dist_params, plain.dist_params)
    np.testing.assert_allclose(model.theta, plain.theta)


def climbed(name, neg_ll, off=False, maximum="not proven"):
    return lg.Climbed(name, maximum, neg_ll, np.ones(2) if off else None)


def settle(first, far=None, near=()):
    out, said = told(
        lambda: lg.settled(
            first, None if far is None else lambda: far, lambda: list(near)
        )
    )
    return (*out, [m.split(":")[0] for m in said])


def test_what_is_reported():
    """The rule, by itself: an ordinary peak is kept, below a higher far end
    as a local maximum."""
    usual, away = climbed("usual", 5.0), climbed("away", 4.0, True)
    lower = climbed("away", 6.0, True)
    local, none = "local maximum", "no finite maximum"
    assert settle(usual) == ("usual", "not proven", [])
    assert settle(usual, lower) == ("usual", "not proven", [])
    assert settle(usual, away) == ("usual", local, ["A local maximum"])
    # a far end no higher but for rounding is none
    level = climbed("away", 5.0 - 1e-8, True)
    assert settle(usual, level) == ("usual", "not proven", [])
    # what ran off, with and without a peak elsewhere
    assert settle(away) == ("away", none, ["No finite maximum"])
    assert settle(away, None, [away]) == ("away", none, ["No finite maximum"])
    assert settle(away, None, [away, usual])[:2] == ("usual", local)
    assert settle(lower, None, [usual]) == ("usual", "not proven", [])
    bad = climbed("bad", 3.0, maximum="unverified")
    assert settle(away, None, [bad]) == ("away", none, ["No finite maximum"])
    assert settle(bad, away) == ("bad", "unverified", [])


def test_the_hazard_is_raised():
    t = np.array([0.5, 3.0])
    for dist, params in ((sp.Weibull, [4.0, 1.7]), (sp.Exponential, [0.2])):
        up = lg.with_raised_hazard(dist.name, np.array(params))
        np.testing.assert_allclose(
            dist.Hf(t, *up), lg.FAR * dist.Hf(t, *params), rtol=1e-9
        )


@pytest.mark.parametrize("fitter", [sp.WeibullFrailty, sp.ExponentialFrailty])
def test_a_group_watched_from_the_start_gives_a_best_answer(fitter):
    """Theorem 21; and the groups that all entered late may have none."""
    x = [3, 2, 4, 1, 5, 6, 7, 8]
    groups = [0, 0, 1, 1, 2, 2, 3, 3]
    by = {"groups": groups, "entry_selects": "groups"}
    model, _ = told(lambda: fitter.fit(x, tl=[0.5, 0, 1, 0, 2, 0, 0, 0], **by))
    assert model.maximum_exists is True
    check = model.maximum_check()
    assert check.status == "exists"
    assert check.theorem == "proofs/frailty: Theorem 21"
    every, _ = told(lambda: fitter.fit(x, tl=[0.5, 0, 1, 0, 2, 0, 1, 0], **by))
    assert every.maximum_exists is None


def _asked(x, c, tl, groups, Z=None, shaped=True, family="gamma"):
    size = len(x)
    return late_existence(
        np.asarray(x, dtype=float),
        np.asarray(c),
        np.ones(size),
        np.asarray(tl, dtype=float),
        np.zeros((size, 0)) if Z is None else np.asarray(Z, dtype=float),
        np.asarray(groups),
        shaped,
        family,
    )


#: Three groups, one of them watched from the start
SOUND = {
    "x": [3, 2, 4, 1, 7, 8],
    "c": [0, 0, 0, 0, 0, 0],
    "tl": [0.5, 0, 1, 0, 0, 0],
    "groups": [0, 0, 1, 1, 2, 2],
}


@pytest.mark.parametrize(
    "change, why",
    [
        ({"family": "inverse_gaussian"}, "up to any variance"),
        ({"family": "lognormal"}, "no theorem for this law"),
        ({"c": [0, 0, 0, 0, -1, 0]}, "units inspected"),
        ({"tl": [3, 0, 1, 0, 0, 0]}, "left at the age it entered"),
        (
            {"tl": [0.5, 1, 1, 0.5, 0, 0], "c": [0, 0, 0, 0, 1, 1]},
            "no failure",
        ),
        ({"tl": [0.5, 0, 1, 0, 1, 0]}, "may grow without end"),
        # the failures of every group at its end: the shape gathers
        ({"x": [3, 3, 4, 4, 7, 7]}, "a variance without end"),
        # a covariate that raises the groups that entered late alone
        ({"Z": [[1], [1], [1], [1], [0], [0]]}, "may grow without end"),
        # and one that explains each failure
        (
            {"Z": [[1], [0], [1], [0], [0], [1]], "c": [1, 0, 1, 0, 0, 1]},
            "may grow without end",
        ),
    ],
)
def test_what_has_no_answer_from_the_data(change, why):
    assert _asked(**SOUND)[0] is True
    known, said, theorem = _asked(**{**SOUND, **change})
    assert known is None and theorem == 0
    assert why in said


def test_an_exponential_asks_for_less():
    """No failure from the start, and the failures at their groups' ends."""
    rows = {**SOUND, "x": [3, 3, 4, 4, 7, 7], "tl": [0.5, 0.5, 1, 1, 0, 0]}
    assert _asked(**rows, shaped=False)[0] is True
    assert _asked(**rows)[0] is None


def test_the_far_ends_are_lower_where_there_is_a_best_answer():
    """The hazards or the variance far out, the rest as good as it gets."""
    from scipy.optimize import minimize

    x, tl, inv = (np.asarray(SOUND[k], float) for k in ("x", "tl", "groups"))
    inv = inv.astype(int)

    def neg_ll(a, b, log_theta):
        nu = np.exp(-log_theta)
        H = np.bincount(inv, np.exp(a + b * np.log(x)))
        with np.errstate(divide="ignore"):
            A = np.bincount(inv, np.exp(a + b * np.log(tl)))
        D = np.bincount(inv)
        each = nu * np.log(nu + A) - (D + nu) * np.log(nu + H)
        each += D * np.log(nu) + np.log(np.where(D == 2, 1 + 1 / nu, 1))
        return -each.sum() - np.sum(np.log(b) + a + (b - 1) * np.log(x))

    model, _ = told(
        lambda: sp.WeibullFrailty.fit(
            x, groups=inv, tl=tl, entry_selects="groups"
        )
    )
    alpha, beta = model.dist_params
    theta = max(model.theta, 1e-9)
    best = neg_ll(-beta * np.log(alpha), beta, np.log(theta))
    np.testing.assert_allclose(best, model._neg_ll, atol=1e-5)
    for far in (5.0, 10.0, 20.0):
        up = minimize(
            lambda v: neg_ll(far, np.exp(v[0]), np.clip(v[1], -15, 30)),
            np.zeros(2),
            method="Nelder-Mead",
        )
        spread = minimize(
            lambda v: neg_ll(v[0], np.exp(v[1]), far),
            np.zeros(2),
            method="Nelder-Mead",
        )
        assert min(up.fun, spread.fun) > model._neg_ll + 0.1


def test_a_covariate_of_a_late_group_without_a_failure_can_run_off():
    """Nothing holds it: the group's hazards grow with it alone."""
    rows = {
        "x": [*SOUND["x"], 5],
        "c": [*SOUND["c"], 1],
        "tl": [*SOUND["tl"], 1],
        "groups": [*SOUND["groups"], 3],
    }
    assert _asked(**rows)[0] is True
    assert _asked(**rows, Z=[[0]] * 6 + [[1]])[0] is None


def _very_large_groups(seed, many, size):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(many), size)
    return 10 + rng.exponential(10, groups.size), groups


@pytest.mark.parametrize("many, seed", [(2, 0), (5, 2)])
def test_very_large_groups_are_not_left_below_no_frailty(many, seed):
    """The search stopped at a rate of 1.92 (#2368). (From the second
    sample's best fit without a frailty it also stops, if it starts from a
    variance of 0.001.)"""
    x, groups = _very_large_groups(seed, many, 16000)
    model, said = told(
        lambda: sp.ExponentialFrailty.fit(x, groups=groups, tl=10.0)
    )
    plain = sp.Exponential.fit(x, tl=10.0)
    # (to what a search that has settled leaves, of 264,098)
    assert model._neg_ll <= plain.neg_ll() + 1e-5
    np.testing.assert_allclose(model.dist_params, plain.params, rtol=1e-3)
    assert model.maximum == "not proven"
    assert not any("did not reach" in m for m in said)


def test_nor_are_competing_risks_or_a_penalised_fit():
    x, groups = _very_large_groups(0, 2, 16000)
    plain = sp.Exponential.fit(x, tl=10.0)
    causes = np.array(["a", "b"])[np.arange(x.size) % 2]
    by = {"groups": groups, "tl": 10.0}
    both, _ = told(
        lambda: sp.CompetingRisksFrailty.fit(
            x, None, causes, distribution=sp.Exponential, **by
        )
    )
    # (the causes are alike: each failure is of either)
    assert both._neg_ll <= plain.neg_ll() + x.size * np.log(2) + 1e-6
    assert both.maximum == "not proven"
    Z = (np.arange(x.size) % 3 == 0)[:, None].astype(float)
    held, _ = told(
        lambda: sp.ExponentialFrailty.fit(x, Z=Z, penalizer=0.1, **by)
    )
    assert held._neg_ll <= plain.neg_ll() + 1e-6


def test_a_search_from_no_frailty_that_fails_is_let_go():
    """It went to where the likelihood is not finite, and its error ended a
    fit whose first search had an answer."""
    fit = FrailtyFitter.create(sp.Weibull, "inverse_gaussian").fit
    model, said = told(
        lambda: fit(ROWS["x"], groups=ROWS["groups"], tl=ROWS["tl"])
    )
    assert np.isfinite(model._neg_ll)
    assert model.maximum in ("unverified", "no finite maximum")
    assert any("did not reach a verified" in m or "ran off" in m for m in said)


#: Six pairs, all alive at the age 1. A Weibull with an inverse Gaussian
#: frailty has an ordinary peak at a variance of 0, below the far end
PAIRS = {
    "x": [3.246, 1.661, 8.41, 4.747, 2.499, 8.774]
    + [6.721, 12.163, 1.188, 1.152, 2.39, 7.933],
    "groups": np.repeat(np.arange(6), 2),
    "tl": 1.0,
}


def test_what_a_peak_below_the_far_end_says():
    fit = FrailtyFitter.create(sp.Weibull, "inverse_gaussian").fit
    model, said = told(lambda: fit(**PAIRS))
    assert model.maximum == "local maximum" and model.theta == 0
    assert model.maximum_exists is None
    # that there is no highest point is not known, and is not said
    assert "is higher as the hazards grow without end" in repr(model)
    assert repr(sp.from_dict(model.to_dict())).count("grow without end") == 1
    with pytest.raises(ValueError, match="that is higher as the hazards"):
        model.param_cb("beta", method="lr")
    assert not any("no highest point" in m for m in [repr(model), *said])
    # nor is the way that is refused named
    assert not any("method='lr'" in m for m in said)
    assert not any("likelihood ratio" in m for m in said)


def test_an_end_of_the_law_is_no_ordinary_peak():
    """A Gamma whose alpha fell to 0 was kept as one, 3.3 lower."""
    fit = FrailtyFitter.create(sp.Gamma, "positive_stable").fit
    model, _ = told(lambda: fit(**ROWS))
    assert model.maximum == "no finite maximum"
    assert model._neg_ll < 20.7

    def one_way(u):
        return (u[0] - 1) ** 2 + np.exp(u[1])

    assert lg.at_an_end(one_way, np.array([1.0, -40.0]), [0, 1])
    assert not lg.at_an_end(one_way, np.array([1.0, -40.0]), [0])
    away = climbed("away", 4.0, True)
    usual = climbed("usual", 5.0)._replace(at_end=lambda: True)
    assert settle(away, None, [usual])[:2] == ("away", "no finite maximum")


def test_the_searches_from_no_frailty_do_not_take_the_long_way(monkeypatch):
    """An ExpoWeibull on intervals, which says "unverified": two more
    searches without a gradient took fifteen times as long as the fit."""
    rng = np.random.default_rng([9710, 1, 5])
    life = 10 * rng.weibull(1.8, 24) + 0.6
    Z = rng.normal(size=(24, 1))
    low, high = np.maximum(np.floor(life) - 1, 0.5), np.floor(life) + 2.0
    monkeypatch.setattr(ff, "minimize", None)
    model, _ = told(
        lambda: FrailtyFitter.create(sp.ExpoWeibull, "gamma").fit(
            np.column_stack([low, high]),
            Z=Z,
            c=np.full(24, 2),
            groups=np.arange(24) % 6,
            tl=0.1 * low,
        )
    )
    np.testing.assert_allclose(model._neg_ll, 48.7124, atol=1e-3)

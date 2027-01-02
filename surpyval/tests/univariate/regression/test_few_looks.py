"""Cure and zero-inflated regressions of units each looked at once, at so few
ages that a fit gives every look the share that failed by then. No law can do
better, so there is nothing to warn of where the fit is the only one that
does (as many parameters as looks), and no single best fit where the model
has parameters to spare."""

import warnings

import numpy as np
import pytest
from scipy import optimize, special

import surpyval as sp
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _looks(*looks):
    """``(x, c, Z, neg_ll)`` of looks ``(age, failed, running)``: with no
    covariates, and the highest likelihood there is."""
    x = np.concatenate([np.full(f + r, float(a)) for a, f, r in looks])
    c = np.concatenate([[-1] * f + [1] * r for _, f, r in looks])
    best = -sum(
        f * np.log(f / (f + r)) + r * np.log(r / (f + r)) for _, f, r in looks
    )
    return x, c.astype(int), np.zeros((x.size, 0)), best


@pytest.mark.parametrize(
    "fitter, looks",
    [
        # 0.5 (1 - exp(-0.2 x)) and 1 - 0.8 exp(-0.1 x), near enough
        (sp.ExponentialMixtureCure, [(3, 45, 155), (8, 80, 120)]),
        (sp.ExponentialPromotionTimeCure, [(3, 45, 155), (8, 80, 120)]),
        (sp.ExponentialZeroInflated, [(3, 81, 119), (8, 128, 72)]),
        (
            sp.WeibullMixtureCure,
            [(3, 16, 184), (6, 51, 149), (12, 104, 96)],
        ),
        (
            sp.LogNormalZeroInflated,
            [(3, 50, 150), (6, 80, 120), (12, 130, 70)],
        ),
    ],
    ids=lambda v: getattr(v, "name", ""),
)
def test_as_many_parameters_as_looks_is_the_maximum(fitter, looks):
    x, c, Z, best = _looks(*looks)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = fitter.fit(x, Z, c=c)
    assert m.maximum == "verified"
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN + 1e-9
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)
    for age, failed, running in looks:
        at = float(np.ravel(m.ff(float(age), np.zeros((1, 0))))[0])
        assert at == pytest.approx(failed / (failed + running), abs=1e-3)


@pytest.mark.parametrize(
    "fitter",
    [
        sp.WeibullMixtureCure,
        sp.LogNormalMixtureCure,
        sp.GammaPromotionTimeCure,
        sp.WeibullZeroInflated,
        sp.LogNormalZeroInflated,
    ],
    ids=lambda fitter: fitter.name,
)
def test_with_parameters_to_spare_no_fit_is_the_single_best(fitter):
    x, c, Z, best = _looks((5, 1, 2), (8, 2, 2))
    with pytest.raises(NoFiniteMaximumError) as refused:
        fitter.fit(x, Z, c=c)
    said = str(refused.value)
    assert said.startswith("No single best fit: ")
    assert "looked at 2 times" in said and "3 free parameters" in said
    with fit_anyway(), pytest.warns(UserWarning, match="equally well"):
        m = fitter.fit(x, Z, c=c)
    assert m.maximum == "unverified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)


def test_the_equal_fits_are_there():
    """Each value of the share has a Weibull that gives both looks theirs."""
    x, c, Z, best = _looks((5, 1, 2), (8, 2, 2))
    for share in (0.6, 0.8, 0.95):
        m = sp.WeibullMixtureCure.fit(x, Z, c=c, fixed={"lfp_p": share})
        assert m.maximum == "verified"
        assert m.neg_ll() == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize(
    "fitter",
    [sp.WeibullZeroInflated, sp.LogNormalZeroInflated],
    ids=lambda fitter: fitter.name,
)
def test_equal_shares_at_two_ages_are_only_a_limit(fitter):
    """A third had failed by 3, and by 5: no law gives both, and the ever
    steeper ones come as near as asked for."""
    x, c, Z, best = _looks((3, 1, 2), (5, 1, 2), (8, 3, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fitter.fit(x, Z, c=c)
    assert m.neg_ll() == pytest.approx(best, abs=1e-5)
    assert m.maximum == "no finite maximum"


def _grouped(*looks):
    """``(x, c, n, Z, neg_ll)`` of looks ``(Z, age, failed, all)``."""
    x = np.repeat([float(age) for _, age, _, _ in looks], 2)
    c = np.tile([-1, 1], len(looks))
    n = np.ravel([(f, every - f) for _, _, f, every in looks])
    Z = np.repeat([np.atleast_1d(z) for z, *_ in looks], 2, axis=0)
    best = -sum(
        f * np.log(f / every) + (every - f) * np.log(1 - f / every)
        for *_, f, every in looks
    )
    return x, c, n, Z, best


def test_a_search_that_ran_off_does_not_hide_the_fit():
    """The search ends at a scale of 3 million, 7 short of the shares; five
    parameters give the five looks theirs."""
    x, c, n, Z, best = _grouped(
        ((0, 0), 5.1, 1, 4),
        ((1, 0), 1.7, 26, 36),
        ((0, 1), 5.1, 4, 31),
        ((0, 1), 10.5, 6, 26),
        ((0, 1), 19.6, 14, 24),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.ZeroInflated(sp.LogNormal).fit(
            x, Z, c=c, n=n, covariates={"mu": [0, 1]}
        )
    assert m.maximum == "verified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)
    shares = [m.ff(5.1, [[0, 0]]), m.ff(1.7, [[1, 0]]), m.ff(10.5, [[0, 1]])]
    np.testing.assert_allclose(
        np.ravel(shares), [1 / 4, 26 / 36, 6 / 26], atol=1e-3
    )


def test_nor_that_there_are_many():
    x, c, n, _, _ = _grouped((0, 1.2, 1, 15), (0, 12.5, 4, 29))
    with pytest.raises(NoFiniteMaximumError, match="^No single best fit: "):
        sp.LogNormalMixtureCure.fit(
            x, np.zeros((4, 0)), c=c, n=n, tl=np.full(4, 0.21)
        )


def test_shares_in_proportion_are_reached_by_a_curve_of_fits():
    """Half as many failed in one group at both ages, so the share that can
    fail is any multiple: the likelihood does not keep increasing."""
    x, c, n, Z, best = _grouped(
        (0, 5, 20, 100), (0, 8, 40, 100), (1, 5, 10, 100), (1, 8, 20, 100)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.MixtureCure(sp.Weibull).fit(
            x, Z, c=c, n=n, covariates={"lfp_p": [0]}
        )
    assert m.maximum == "not proven"
    assert m.neg_ll() == pytest.approx(best, abs=1e-8)


def test_a_last_share_larger_by_a_hair():
    """40,000 of 100,000 by 5, and 40,001 by 8: a steep Weibull gives both."""
    x, c, n, _, best = _grouped(
        (0, 3, 20000, 100000), (0, 5, 40000, 100000), (0, 8, 40001, 100000)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.WeibullMixtureCure.fit(x, np.zeros((6, 0)), c=c, n=n)
    assert m.maximum == "verified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)
    # by hand: 1 - exp(-(5/a)^b) is 1 / 1.000025 of the same at 8 (nearly 1),
    # and 1 - exp(-(3/a)^b) half: (5/3)^b = log(40001) / log(2), near enough
    assert m.params[1] == pytest.approx(
        np.log(np.log(40001) / np.log(2)) / np.log(5 / 3), rel=0.01
    )


def _by_covariate(looks):
    """``(x, c, Z)`` of looks ``(covariate, age, failed, units)``."""
    x = np.concatenate([np.full(m, age) for _, age, _, m in looks])
    c = np.concatenate([[-1] * f + [1] * (m - f) for *_, f, m in looks])
    Z = np.concatenate([np.full((m, 1), z) for z, _, _, m in looks])
    return x, c, Z


@pytest.mark.parametrize(
    "held", [{"alpha": 5.95}, {"beta": 1.4}, {"lfp_p": 0.8}]
)
@pytest.mark.parametrize("at", [(1.18, 1.03), (11.8, 11.65)])
def test_a_held_parameter_and_a_covariate_far_from_0(held, at):
    """With a parameter held the covariates are not centred: coefficients of
    a size for their spread took every start tens away, and the fit said
    that there was no finite maximum."""
    looks = [(at[0], 2.6, 13, 37), (at[0], 14.1, 7, 9), (at[1], 14.7, 1, 15)]
    x, c, Z = _by_covariate(looks)
    fitter = sp.MixtureCure(sp.LogLogistic)
    covariates = {"lfp_p": [0], "alpha": [0], "beta": [0]}
    with pytest.raises(NoFiniteMaximumError, match="No single best fit"):
        fitter.fit(x, Z, c=c, covariates=covariates, fixed=held)


def test_the_one_best_fit_with_a_parameter_held_far_from_0():
    looks = [(60.0, 1.2, 7, 38), (60.0, 1.5, 6, 30), (60.0, 4.2, 4, 19)]
    looks += [(61.0, 1.5, 6, 16), (61.0, 4.2, 11, 28)]
    x, c, Z = _by_covariate(looks)
    w = np.repeat([1.86, 0.46, 2.83, 2.37, 2.39], [m for *_, m in looks])
    m = sp.MixtureCure(sp.Weibull).fit(
        x,
        Z,
        c=c,
        w=w,
        covariates={"lfp_p": [0], "alpha": [0], "beta": [0]},
        fixed={"beta": 0.64},
    )
    assert m.maximum == "verified"
    for z, age, failed, units in looks:
        at = float(np.ravel(m.ff(age, np.array([[z]])))[0])
        assert at == pytest.approx(failed / units, abs=1e-6)


# -- a parameter held, and covariates far from 0 ------------------------------

#: Each law's parameters, and its share failed by an age
_LAWS = {
    "Exponential": ({"failure_rate": 0.1}, lambda x, r: -np.expm1(-r * x)),
    "Weibull": (
        {"alpha": 10.0, "beta": 1.5},
        lambda x, a, b: -np.expm1(-((x / a) ** b)),
    ),
    "Gamma": (
        {"alpha": 2.0, "beta": 0.2},
        lambda x, a, b: special.gammainc(a, b * x),
    ),
    "LogNormal": (
        {"mu": 2.2, "sigma": 0.6},
        lambda x, m, s: special.ndtr((np.log(x) - m) / s),
    ),
    "LogLogistic": (
        {"alpha": 9.0, "beta": 2.2},
        lambda x, a, b: special.expit(b * np.log(x / a)),
    ),
}
_HELD = [(law, name) for law, (at, _) in _LAWS.items() for name in at]


#: Looks as ``(covariates, ages, units, failed)``: four that a fit with the
#: spread or shape held gives their shares, and four that none does
_REACHED = (
    [[1.18, -1.11], [-1.32, -0.79], [0.04, 0.36], [0.09, 1.55]],
    [5.5, 11.7, 6.6, 11.5],
    [20, 25, 30, 74],
    [4, 23, 25, 56],
)
_OUT_OF_REACH = (
    [[0.14, 1.25], [-0.4, -0.1], [0.23, 0.41], [0.02, -1.57]],
    [15.8, 9.8, 4.6, 7.5],
    [44, 50, 51, 44],
    [41, 6, 44, 27],
)


def _far_looks(law, held, offset, cure):
    """Looks at ages and covariates ``offset`` spreads from 0, at the shares
    of the law with ``held`` at its value where the covariates are 0: as many
    looks as parameters, so that a fit gives each its share (that of the law
    here, or one a rounding of the shares away). ``x, c, n, Z`` and the
    highest likelihood there is."""
    at, share_by = _LAWS[law]
    looks = len(at) + 2
    u = np.array([[-1.0, 0.4], [0.7, -1.1], [0.9, 0.8], [-0.6, -0.1]])
    u, age = u[:looks], np.array([9.0, 6.0, 14.0, 24.0])[:looks]
    Z = u + offset
    # the two coefficients, by what they do in the middle and along one way:
    # where the middle is far from 0 they all but cancel there
    along = np.array([0.35, -0.35])
    middle = 0.2 if offset else 0.0
    b = along + middle * np.ones(2) / (2 * max(offset, 1.0))
    eta = Z @ b
    values = {
        name: (
            (v + eta if name == "mu" else v * np.exp(eta))
            if name == held
            else v
        )
        for name, v in at.items()
    }
    F = share_by(age, *values.values())
    F = 0.65 * F if cure == "mixture" else -np.expm1(-1.3 * F)
    n = np.full(looks, 100_000)
    failed = np.round(n * F).astype(int)
    p = failed / n
    best = -np.sum(failed * np.log(p) + (n - failed) * np.log1p(-p))
    c = np.repeat([-1, 1], looks)
    return (
        np.r_[age, age],
        c,
        np.r_[failed, n - failed],
        np.r_[Z, Z],
        best,
    )


@pytest.mark.parametrize("offset", [0, 10, 100, 1000])
@pytest.mark.parametrize("cure", ["mixture", "promotion"])
@pytest.mark.parametrize("law, held", _HELD)
def test_a_held_parameter_with_covariates_far_from_0(law, held, cure, offset):
    x, c, n, Z, best = _far_looks(law, held, offset, cure)
    maker = sp.MixtureCure if cure == "mixture" else sp.PromotionTimeCure
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = maker(getattr(sp, law)).fit(
            x,
            Z,
            c=c,
            n=n,
            fixed={held: _LAWS[law][0][held]},
            covariates={held: [0, 1]},
        )
    assert m.maximum == "verified"
    assert m.neg_ll() == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize("offset", [10, 100, 1000])
@pytest.mark.parametrize("held", ["alpha", "beta"])
def test_a_search_that_ran_off_does_not_say_there_is_no_maximum(held, offset):
    # Shares that no fit gives, and a likelihood nearly level far away: that a
    # search ends there proves nothing
    u, age, n, failed = (np.array(part) for part in _OUT_OF_REACH)
    Z = u + offset * u.std(0)
    with pytest.warns(UserWarning, match="may have no maximum"):
        m = sp.WeibullMixtureCure.fit(
            np.r_[age, age],
            np.r_[Z, Z],
            c=np.repeat([-1, 1], 4),
            n=np.r_[failed, n - failed],
            fixed={held: _LAWS["Weibull"][0][held]},
            covariates={held: [0, 1]},
        )
    assert m.maximum == "unverified"
    p = failed / n
    level = -np.sum(failed * np.log(p) + (n - failed) * np.log1p(-p))
    # (the search used to stop 46 below the shares; one with the same share
    # in every look is 25 below)
    assert m.neg_ll() - level < 20


@pytest.mark.parametrize("cure", ["mixture", "promotion"])
def test_a_group_without_a_failure_where_the_scale_is_held(cure):
    maker = sp.MixtureCure if cure == "mixture" else sp.PromotionTimeCure
    rng = np.random.default_rng(12)
    u = np.repeat([0.0, 1.0], 40)
    life = 10 * rng.weibull(1.5, 80)
    life[(rng.random(80) < 0.3) | (u == 1)] = np.inf
    x, c = np.minimum(life, 30.0), (life > 30).astype(int)
    kw = {"c": c, "fixed": {"alpha": 10.0}, "covariates": {"alpha": [0]}}
    fitter = maker(sp.Weibull)
    # Measured from the group with failures: the other's lives grow without
    # end, and no life of the first changes
    with pytest.raises(NoFiniteMaximumError, match="alpha_coef_0"):
        fitter.fit(x, u[:, None], **kw)

    # Measured from far away, both groups' lives grow together: there is a
    # maximum, as a search over the three parameters finds
    def neg_ll(v, Z):
        shape, share = np.exp(v[0]), v[1]
        H = (x / (10 * np.exp(v[2] * Z / Z.mean()))) ** shape
        f = np.log(shape / x) + np.log(H) - H
        if cure == "mixture":
            p = special.expit(share)
            out = np.where(c == 0, np.log(p) + f, np.log1p(p * np.expm1(-H)))
        else:
            out = np.where(c == 0, share + f, 0) + np.exp(share) * np.expm1(-H)
        return -np.sum(out)

    for offset in (10, 100, 1000):
        Z = u + offset
        m = fitter.fit(x, Z[:, None], **kw)
        assert m.maximum == "not proven"
        # (from a larger share and longer lives too: at the offset 10 a second
        # peak, at a share of 1, is the higher)
        starts = [[0.3, 0.0, 0.0]]
        if cure == "mixture":
            starts.append([0.0, 2.0, 1.0])
        mine = min(
            (
                optimize.minimize(
                    neg_ll, start, args=(Z,), method="Nelder-Mead"
                )
                for start in starts
            ),
            key=lambda found: found.fun,
        )
        mine = optimize.minimize(
            neg_ll,
            mine.x,
            args=(Z,),
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-10},
        )
        assert m.neg_ll() == pytest.approx(mine.fun, abs=1e-6)


@pytest.mark.parametrize("offset", [100, 1000])
@pytest.mark.parametrize(
    "law, held", [("Weibull", "beta"), ("LogNormal", "sigma")]
)
def test_the_fit_at_the_shares_is_found_from_far_covariates(law, held, offset):
    # "No finite maximum" was said of these: the starts were drawn a spread of
    # a covariate apart, which moves the parameter held by the offset
    U, AGE, N, FAILED = _REACHED
    Z = np.array(U) + offset * np.std(U, axis=0)
    failed, n = np.array(FAILED), np.array(N)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.MixtureCure(getattr(sp, law)).fit(
            np.r_[AGE, AGE],
            np.r_[Z, Z],
            c=np.repeat([-1, 1], 4),
            n=np.r_[failed, n - failed],
            fixed={held: _LAWS[law][0][held]},
            covariates={held: [0, 1]},
        )
    assert m.maximum == "verified"
    p = failed / n
    level = -np.sum(failed * np.log(p) + (n - failed) * np.log1p(-p))
    assert m.neg_ll() == pytest.approx(level, abs=1e-9)
    seen = [float(np.ravel(m.ff(a, z))[0]) for a, z in zip(AGE, Z)]
    np.testing.assert_allclose(seen, p, atol=1e-6)


# -- a best fit that does not give the looks their shares ---------------------

#: The model, the parameter with the covariates and what is held, the looks
#: as above, and a fit that a second solver found (its likelihood is so far
#: below that of the shares)
_INSIDE = {
    "exponential": (
        (sp.PromotionTimeCure, "Exponential", "failure_rate", {}),
        [[1.22, -1.3], [0.82, 0.87], [0.45, 0.69], [-0.22, 0.77]],
        ([8.2, 3.2, 9.9, 15.7], [100, 85, 135, 194], [32, 77, 89, 70]),
        ([0.005, 2.6036, 3.1338, 1.9131], 5.252952),
    ),
    "weibull mixture": (
        (sp.MixtureCure, "Weibull", "beta", {"beta": 1.5}),
        [[1.22], [-1.3], [0.82]],
        ([12.7, 5.6, 6.7], [82, 44, 65], [41, 5, 38]),
        ([5.613, 1.5, 0.8482, -4.8626], 0.516876),
    ),
    "weibull": (
        (sp.PromotionTimeCure, "Weibull", "beta", {"beta": 1.5}),
        [[1.22, -1.3], [0.82, 0.87], [0.45, 0.69], [-0.22, 0.77]],
        ([8.2, 3.2, 9.9, 15.7], [100, 85, 135, 194], [32, 77, 89, 70]),
        ([195.6322, 1.5, 6.9882, -1.1988, -0.743], 3.708597),
    ),
    "gamma, far": (
        (sp.PromotionTimeCure, "Gamma", "alpha", {"alpha": 2.0}),
        [[1107.0028], [1104.4828], [1106.6028]],
        ([12.7, 5.6, 6.7], [82, 44, 65], [54, 24, 37]),
        ([2.0, 0.0066, 2.5732, 0.0015], 0.000286),
    ),
}


@pytest.mark.parametrize("case", _INSIDE)
def test_a_best_fit_short_of_the_shares_is_found(case):
    (maker, law, on, held), U, (age, n, failed), (_, below) = _INSIDE[case]
    n, failed, Z = np.array(n), np.array(failed), np.array(U)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = maker(getattr(sp, law)).fit(
            np.r_[age, age],
            np.r_[Z, Z],
            c=np.repeat([-1, 1], len(n)),
            n=np.r_[failed, n - failed],
            fixed=held,
            covariates={on: list(range(Z.shape[1]))},
        )
    assert m.maximum == "not proven"
    p = failed / n
    level = -np.sum(failed * np.log(p) + (n - failed) * np.log1p(-p))
    assert m.neg_ll() - level == pytest.approx(below, abs=2e-6)


def test_a_peak_inside_that_a_limit_passes_is_not_called_the_best():
    """A second solver found a peak 0.259352 below the shares, at a scale of
    22. Its profile along the scale falls from there until about 100 and then
    rises for good: 0.2413 below at a scale of 1e6, 0.2210 at 1e11 and 0.2131
    at 1e14. So a search may end at the peak or run off past it, and nothing
    is proven either way."""
    U = [
        [531.1905, 900.1814],
        [530.7905, 902.3514],
        [530.4205, 902.1714],
        [529.7505, 902.2514],
    ]
    age, Z = [8.2, 3.2, 9.9, 15.7], np.array(U)
    n, failed = np.array([100, 85, 135, 194]), np.array([50, 9, 63, 118])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.PromotionTimeCure(sp.LogLogistic).fit(
            np.r_[age, age],
            np.r_[Z, Z],
            c=np.repeat([-1, 1], 4),
            n=np.r_[failed, n - failed],
            fixed={"beta": 2.2},
            covariates={"beta": [0, 1]},
        )
    assert m.maximum not in ("verified", "no finite maximum")
    p = failed / n
    level = -np.sum(failed * np.log(p) + (n - failed) * np.log1p(-p))
    # (the search used to end 0.893739 below, and say "not proven")
    assert m.neg_ll() - level < 0.259352 + 2e-6


def test_what_is_proven_is_said_of_a_fit_asked_for_anyway():
    # a group of which none had failed, against one of which some had
    x, c, n, Z, _ = _grouped((0, 3, 9, 30), (0, 8, 14, 30), (1, 8, 0, 30))
    fitter = sp.WeibullMixtureCure
    kw = {"c": c, "n": n, "covariates": {"alpha": [0]}}
    kept = n > 0
    kw = {**kw, "c": c[kept], "n": n[kept]}
    with pytest.raises(NoFiniteMaximumError):
        fitter.fit(x[kept], Z[kept], **kw)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fitter.fit(x[kept], Z[kept], **kw)
    assert m.maximum == "no finite maximum"


@pytest.mark.parametrize("last, only", [(3, True), (1, False)])
def test_the_limit_of_equal_shares_is_proven(last, only):
    # the same share at every age but the last; and at the last as well,
    # which a life that has yet to begin gives in the limit too, unproven
    x, c, Z, _ = _looks((3, 1, 4), (5, 2, 8), (8, last, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.WeibullZeroInflated.fit(x, Z, c=c)
    assert (m.maximum == "no finite maximum") is only

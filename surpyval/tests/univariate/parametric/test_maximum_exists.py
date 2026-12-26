"""Data with no maximum are refused before the search, and data with one
are fitted (``_maximum_exists``).

The tests on the data are compared, on every small data set, with a rule
worked out in exact arithmetic and with a direct search of likelihoods
written by hand (``_direct_search``), and the fits with that search.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._maximum_exists import (
    LimitLaw,
    limit_to_beat,
    read_data,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    BootstrapRefitWarning,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)

from ._direct_search import as_fit_data, direct_search, small_cases

MAIN = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]
LOG_AGE = ["Weibull", "LogNormal", "LogLogistic", "Gamma", "DiscreteWeibull"]
#: Powers of 2, whose logs (to base 2) are whole numbers
AGES = [1.0, 2.0, 4.0]


def _answer(family, rows):
    """ "max", "none" or "open", as the data are read."""
    data = sp.SurpyvalData(**as_fit_data(rows))
    answer = read_data(getattr(sp, family), data)
    if answer.refusal is not None:
        return "none"
    return "max" if answer.limit is None else "open"


def _fit(dist, **data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(**data)
    return model, [str(w.message) for w in caught]


# -- the rule, in exact arithmetic -------------------------------------------


def _exact_answer(family, rows):
    """The rule of ``_maximum_exists`` worked out again, in fractions."""
    if family == "DiscreteWeibull":
        rows = [
            r if r[0] != "e" else ("l" if r[1] == 1 else "i", r[1] - 1, r[1])
            for r in rows
        ]
    starts = [Fraction(r[1]) for r in rows if r[0] != "l"]
    ends = [Fraction(r[-1]) for r in rows if r[0] != "r"]
    if not starts or not ends or max(starts) <= min(ends):
        return "none"
    if any(r[0] in "ei" for r in rows):
        return "max"

    def y(x):
        if family in LOG_AGE:
            return Fraction({1: 0, 2: 1, 4: 2}[x])
        return Fraction(x)

    def mean(values):
        return sum(values, Fraction(0)) / len(values)

    failed = [r[-1] for r in rows if r[0] == "l"]
    working = [r[-1] for r in rows if r[0] == "r"]
    if family != "Gompertz":
        rise = mean([y(x) for x in failed]) > mean([y(x) for x in working])
        return "max" if rise else "none"
    share = Fraction(len(failed), len(rows))
    first = min(failed + working)
    if Fraction(failed.count(first), (failed + working).count(first)) < share:
        return "max"
    flat = all(
        Fraction(sum(x <= at for x in failed), sum(r[-1] <= at for r in rows))
        >= share
        for at in failed + working
    )
    return "none" if flat else "open"


@pytest.mark.parametrize(
    "family", MAIN + ["Gamma", "Gompertz", "DiscreteWeibull"]
)
def test_every_small_case_follows_the_rule_in_exact_arithmetic(family):
    wrong = [
        rows
        for size in (1, 2, 3)
        for rows in small_cases(AGES, size)
        if _answer(family, rows) != _exact_answer(family, rows)
    ]
    assert wrong == []


# -- the rule and the fits, against a direct search --------------------------


#: (units all inspected at one age have a best value, but no single one)
_NONE = "has no (maximum|single best answer)"


def _check_against_search(family, cases):
    """The data's answer is the search's on each case, and the fit where
    there is a maximum is verified and at it (within 1e-6)."""
    dist = getattr(sp, family)
    counts = {"max": 0, "none": 0, "open": 0}
    for rows in cases:
        said = _answer(family, rows)
        counts[said] += 1
        exists, best = direct_search(family, rows)
        if said == "none":
            assert not exists, rows
            with pytest.raises(NoFiniteMaximumError, match=_NONE):
                dist.fit(**as_fit_data(rows))
            continue
        assert exists or said == "open", rows
        model, caught = _fit(dist, **as_fit_data(rows))
        if exists:
            assert model.maximum in PASSED_CHECKS, rows
            assert model.log_likelihood == pytest.approx(best, abs=1e-6), rows
            assert caught == [], rows
        else:
            assert model.maximum == "no finite maximum", rows
            assert len(caught) == 1 and "at every age" in caught[0]
    return counts


@pytest.mark.parametrize("family", MAIN + ["Gamma", "Gompertz"])
def test_every_pair_of_rows_agrees_with_a_direct_search(family):
    cases = small_cases(AGES, 1) + small_cases(AGES, 2)
    assert _check_against_search(family, cases) == {
        "max": 13,
        "none": 77,
        "open": 0,
    }


def test_every_pair_of_counts_agrees_with_a_direct_search():
    cases = small_cases(AGES, 1) + small_cases(AGES, 2)
    counts = _check_against_search("DiscreteWeibull", cases)
    assert counts["max"] > 0 and counts["open"] == 0


def test_every_pair_of_shares_agrees_with_a_direct_search():
    ages = [0.2, 0.45, 0.8]
    cases = small_cases(ages, 1) + small_cases(ages, 2)
    counts = _check_against_search("Beta", cases)
    assert counts == {"max": 13, "none": 77, "open": 0}


@pytest.mark.parametrize("family", MAIN[3:])
def test_ages_on_either_side_of_0_agree_with_a_direct_search(family):
    cases = small_cases([-1.5, 0.0, 2.0], 2)
    counts = _check_against_search(family, cases)
    assert counts["max"] == 13


@pytest.mark.parametrize(
    "family, counts",
    [
        ("Weibull", {"max": 4, "none": 122, "open": 0}),
        ("Gamma", {"max": 4, "none": 122, "open": 0}),
        ("Gompertz", {"max": 5, "none": 116, "open": 5}),
    ],
)
def test_every_four_inspections_agree_with_a_direct_search(family, counts):
    # Left and right censored rows only, where test 1 does not decide
    # alone, and the data may not settle it
    cases = [
        rows
        for rows in small_cases(AGES, 4)
        if all(row[0] in "lr" for row in rows)
    ]
    assert _check_against_search(family, cases) == counts


# -- known answers -----------------------------------------------------------

_ONE = dict(x=[100, 40, 150], c=[0, 1, 1])


@pytest.mark.parametrize(
    "dist, data, params",
    [
        # One failure below a unit still running: a count of distinct
        # failure times refused these
        (sp.Weibull, _ONE, [161.83, 3.2573]),
        (sp.Normal, _ONE, [141.87, 44.221]),
        (sp.Weibull, dict(x=[2, 2, 3, 4], c=[0, 0, 1, 1]), [3.9829, 2.1737]),
        # Left and right censored only, the failed ones older on average
        (sp.Weibull, dict(x=[15, 30, 20], c=[-1, -1, 1]), [18.167, 0.73540]),
    ],
)
def test_data_with_a_maximum_are_fitted(dist, data, params):
    model, caught = _fit(dist, **data)
    assert model.maximum == "verified"
    assert caught == []
    assert model.params == pytest.approx(params, rel=1e-3)


@pytest.mark.parametrize(
    "dist, data, says",
    [
        # One failure time explains every row, which is named
        (sp.Weibull, dict(x=[100, 100, 100]), r"time \(100\) is"),
        (sp.Weibull, dict(x=[100, 40, 90], c=[0, 1, 1]), r"time \(100\) is"),
        (
            sp.Gompertz,
            dict(xl=[-np.inf, 2.13], xr=[5.17, 5.13]),
            r"any time in \(2.13, 5.13\]",
        ),
        # Intervals that only touch
        (
            sp.Weibull,
            dict(xl=[80, 100], xr=[100, 120]),
            "ends at 100, starts there",
        ),
        (
            sp.DiscreteWeibull,
            dict(x=[1, 2], n=[4, 2]),
            "at 1 or at 2 is consistent.*0.667 of it at 1",
        ),
        (
            sp.Weibull,
            dict(x=[10, 10], c=[-1, 1], n=[3, 1]),
            "no single best answer.*failure of 0.75 by 10 fits equally well",
        ),
        # The chance of failure does not rise with age
        (
            sp.Weibull,
            dict(x=[10, 30, 20], c=[-1, -1, 1]),
            r"mean log age of 2.852, not above the 2.996 .* failure, 0.667",
        ),
        (
            sp.Normal,
            dict(x=[10, 30, 20], c=[-1, -1, 1]),
            "mean age of 20, not above the 20 of",
        ),
        (
            sp.Beta,
            dict(x=[0.07, 0.41], c=[-1, 1], n=[1, 3]),
            r"mean log\(x / \(1 - x\)\) of -2.587, not above .* failure, 0.25",
        ),
        (
            sp.Gompertz,
            dict(x=[10, 30, 40], c=[-1, -1, 1]),
            "never below the share over all ages.* failure, 0.667",
        ),
    ],
)
def test_data_with_no_maximum_are_refused_with_the_reason(dist, data, says):
    with pytest.raises(NoFiniteMaximumError, match=says) as raised:
        dist.fit(**data)
    # and what to do, naming the parameter to fix
    assert "fixed={'" in str(raised.value)


@pytest.mark.parametrize(
    "dist, data",
    [
        # 0.1 * 3 is 0.30000000000000004, and Normal came back
        # "verified" with sigma 0.014
        (sp.Normal, dict(xl=[0.2, 0.1 * 3], xr=[0.3, 0.4])),
        (sp.Weibull, dict(xl=[0.2, 0.1 * 3], xr=[0.3, 0.4])),
        (sp.Weibull, dict(x=[0.3, 0.1 * 3])),
        # An edge at 0 has no size of its own: 0.1 * 3 - 0.3 is 5.6e-17
        (sp.Normal, dict(xl=[-0.1, 0.1 * 3 - 0.3], xr=[0.0, 0.1])),
        (sp.Logistic, dict(xl=[-0.1, 0.0], xr=[0.1 * 3 - 0.3, 0.1])),
    ],
)
def test_ages_that_differ_only_by_rounding_are_the_same(dist, data):
    with pytest.raises(NoFiniteMaximumError, match="has no maximum"):
        dist.fit(**data)


def test_ages_that_differ_by_more_than_rounding_are_not():
    # A gap of 1e-6 of their size between the intervals
    model, caught = _fit(sp.Normal, xl=[80, 100.0001], xr=[100, 120])
    assert model.maximum in PASSED_CHECKS and caught == []


@pytest.mark.parametrize("unit", [1e-15, 1e-3, 1.0, 1e9])
def test_the_answer_does_not_depend_on_the_unit(unit):
    # The rounding allowed on a mean is a share of the ages, not a number
    model, _ = _fit(
        sp.Normal, x=np.array([10.0, 30.0, 15.0]) * unit, c=[-1, -1, 1]
    )
    assert model.params / unit == pytest.approx([8.8151, 19.312], rel=1e-3)
    with pytest.raises(NoFiniteMaximumError, match="does not rise"):
        sp.Normal.fit(x=np.array([10.0, 30.0, 20.0]) * unit, c=[-1, -1, 1])


#: About 2023, in nanoseconds since 1970, where doubles are 256 apart
_NOW = 1.7e18


def test_ages_far_from_0_and_near_each_other_have_a_maximum():
    # A Normal is placed freely along the ages: these lie within 1e-12 of
    # their size of each other, and 4000 spacings apart
    late = 256.0 * np.array([0.0, 900.0, 1500.0, 1700.0, 4000.0])
    model, _ = _fit(sp.Normal, x=_NOW + late)
    assert model.mu - _NOW == pytest.approx(late.mean(), abs=2 * 256)
    assert model.sigma == pytest.approx(late.std(), rel=1e-3)
    assert model.maximum == "verified"


@pytest.mark.parametrize(
    "dist", [sp.Normal, sp.Logistic, sp.Gumbel, sp.GumbelLEV]
)
def test_the_answer_does_not_depend_on_where_the_ages_lie(dist):
    # 10, 30 | 15 rises, and 10, 30 | 20 and 10, 30 | 25 do not
    for running, rises in [(15.0, True), (20.0, False), (25.0, False)]:
        for unit in (2560.0, 25600.0):
            x = _NOW + unit * np.array([10.0, 30.0, running])
            data = sp.SurpyvalData(x, [-1, -1, 1])
            answer = read_data(dist, data)
            assert (answer.refusal is None) == rises
    exact = sp.SurpyvalData(_NOW + 2560.0 * np.array([10.0, 30.0, 25.0]))
    assert read_data(dist, exact).refusal is None


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("dist", [sp.Normal, sp.Gumbel])
def test_a_tie_of_large_decimal_ages_is_not_known_to_rise(dist, sign):
    # 100002.6 + 100005.8 is twice 100004.2, but not in floating point:
    # the means differ by 1.5e-11. As numbers in the computer they rise with
    # one sign and fall with the other. Only the second is refused; the first
    # is held to the flat law, and does not beat it.
    x = sign * np.array([100002.6, 100005.8, 100004.2])
    c = [-1, -1, 1]
    a, b, running = (Fraction(float(v)) for v in x)
    if a + b <= 2 * running:
        with pytest.raises(NoFiniteMaximumError, match="does not rise"):
            dist.fit(x, c=c)
        return
    answer = read_data(dist, sp.SurpyvalData(x, c))
    assert answer.refusal is None and answer.limit is not None
    with pytest.warns(UserWarning, match="No finite maximum"):
        assert dist.fit(x, c=c).maximum == "no finite maximum"


@pytest.mark.parametrize(
    "family, x, scale",
    [
        ("Weibull", [1.0, 16.0, 2.0, 8.0], "log"),
        ("Normal", [1.0, 4.0, 2.0, 3.0], "age"),
        ("Gamma", [1.0, 16.0, 2.0, 8.0], "log"),
        ("Beta", [0.2, 0.8, 0.4, 0.6], "logit"),
    ],
)
def test_next_to_a_tie_only_what_is_exact_is_refused(family, x, scale):
    """The means of the failed and of the running are equal; one unit in the
    last digits more is a maximum far out, and is not refused."""
    dist, c = getattr(sp, family), [-1, -1, 1, 1]
    for step, refused in ((-1, True), (0, True), (1, False)):
        near = list(x)
        near[1] *= 1 + step * 2.0**-42
        answer = read_data(dist, sp.SurpyvalData(near, c))
        if scale == "logit" and step == 0:
            # (0.8 is not a fraction with a power of 2 below it)
            refused = answer.refusal is not None
        assert (answer.refusal is not None) == refused, (step, answer)
        assert refused or answer.limit is not None


@pytest.mark.parametrize(
    "dist, x, c",
    [
        # Running at age 0: a probability of 1 under every Weibull
        (sp.Weibull, [10, 30, 20, 0], [-1, -1, 1, 1]),
        # Failed by the age at which every Beta ends
        (sp.Beta, [0.2, 1.0, 0.5, 0.3], [-1, -1, 1, 1]),
    ],
)
def test_a_row_that_says_nothing_is_left_out(dist, x, c):
    # Its log age is infinite, and carried the mean with it
    with pytest.raises(NoFiniteMaximumError, match="does not rise"):
        dist.fit(x, c)


def test_a_weighted_fit_is_read_with_its_weights():
    # Unweighted, the failed units' mean log age is above the working
    # one's; with weight 9 on the early failure it is below, and the
    # weighted likelihood has no maximum
    data = dict(x=[15.0, 30.0, 20.0], c=[-1, -1, 1])
    assert _fit(sp.Weibull, **data)[0].maximum == "verified"
    with pytest.warns(UserWarning, match="effective sample size"):
        with pytest.raises(NoFiniteMaximumError, match="does not rise"):
            sp.Weibull.fit(**data, w=[9.0, 1.0, 1.0])


# -- data that do not settle it ----------------------------------------------


def test_a_fit_no_better_than_the_flat_law_is_not_a_maximum():
    # A lower peak at -3.470, which the search verified; the law with the
    # same chance of failure at every age has 3 log(3/5) + 2 log(2/5)
    data = dict(x=[30, 80, 58], c=[-1, -1, 1], n=[1, 2, 2])
    model, caught = _fit(sp.Gompertz, **data)
    assert model.maximum == "no finite maximum"
    assert len(caught) == 1
    assert "same chance of failure, 0.6, at every age" in caught[0]
    limit = limit_to_beat(sp.Gompertz, sp.SurpyvalData(**data))
    flat = 3 * np.log(3 / 5) + 2 * np.log(2 / 5)
    assert limit.log_likelihood == pytest.approx(flat, rel=1e-14)
    assert not limit.beaten_by(model.log_likelihood)


def test_a_fit_above_the_flat_law_is_verified():
    # No rise from the flat law at the youngest age, and a maximum all the
    # same: no rise is not a refusal
    data = dict(x=[1, 4, 2], c=[-1, -1, 1], n=[1, 2, 1])
    limit = limit_to_beat(sp.Gompertz, sp.SurpyvalData(**data))
    model, caught = _fit(sp.Gompertz, **data)
    assert limit.log_likelihood == pytest.approx(-2.249341, abs=1e-6)
    assert model.log_likelihood == pytest.approx(-2.172892, abs=1e-6)
    assert model.params[0] == pytest.approx(0.2134, abs=1e-4)
    assert limit.beaten_by(model.log_likelihood)
    assert model.maximum in PASSED_CHECKS and caught == []


def test_no_failure_at_the_youngest_age_proves_a_gompertz_maximum():
    # Failed by 2, working at 1 and at 4: a falling hazard fits
    data = dict(x=[2, 1, 4], c=[-1, 1, 1])
    assert limit_to_beat(sp.Gompertz, sp.SurpyvalData(**data)) is None
    model, caught = _fit(sp.Gompertz, **data)
    assert model.log_likelihood == pytest.approx(-1.850741, abs=1e-6)
    assert model.params[0] < 0
    assert model.maximum in PASSED_CHECKS and caught == []


def test_a_gamma_with_a_hazard_ratio_can_beat_the_flat_law_without_a_rise():
    # The mean log age of the failed is below that of the working, which
    # settles it for a Gamma, but not with a hazard ratio of 0.2
    data = dict(
        x=[0.1912, 14.2008, 1.0475, 3.5149],
        c=[-1, -1, 1, 1],
        n=[26, 26, 27, 18],
    )
    with pytest.raises(NoFiniteMaximumError, match="does not rise"):
        sp.Gamma.fit(**data)
    limit = limit_to_beat(sp.Gamma, sp.SurpyvalData(**data), hr=0.2)
    model, _ = _fit(sp.Gamma, **data, hr=0.2)
    assert model.log_likelihood > limit.log_likelihood + 2.4
    # The first families' answer does not depend on it
    with pytest.raises(NoFiniteMaximumError, match="does not rise"):
        sp.LogNormal.fit(**data, hr=0.2)


def test_beating_a_limit_law_takes_more_than_rounding():
    law = LimitLaw(-3.365, "a law")
    assert law.beaten_by(-3.36499)
    assert not law.beaten_by(-3.365) and not law.beaten_by(-3.365 + 1e-10)


# -- fits made on the user's behalf ------------------------------------------


@pytest.mark.parametrize(
    "dist, data",
    [
        (sp.Weibull, dict(x=[10.0, 30, 20], c=[-1, -1, 1])),
        (sp.Beta, dict(x=[0.07, 0.41], c=[-1, 1], n=[1, 3])),
        (sp.Normal, dict(xl=[80.0, 100], xr=[100, 120])),
        (sp.DiscreteWeibull, dict(x=[1, 2], n=[4, 2])),
    ],
)
def test_a_refit_that_runs_to_a_simpler_law_is_made(dist, data):
    # A caller that reads ``maximum`` gets the fit next to its limit, as
    # it did; the user's own fit is refused
    with pytest.raises(NoFiniteMaximumError):
        dist.fit(**data)
    with quiet_maximum_warnings():
        model = dist.fit(**data)
    assert model.maximum == "no finite maximum"
    limit = limit_to_beat(dist, sp.SurpyvalData(**data))
    assert model.log_likelihood == pytest.approx(
        limit.log_likelihood, abs=1e-2
    )
    assert model.log_likelihood <= limit.log_likelihood + 1e-9


def test_a_refit_that_one_failure_time_explains_is_not():
    with quiet_maximum_warnings():
        with pytest.raises(NoFiniteMaximumError):
            sp.Weibull.fit([100, 40, 90], c=[0, 1, 1])


def test_a_bootstrap_keeps_the_resamples_that_run_to_a_flat_law():
    # Inspections, 22 of 40 found failed: a few resamples show no rise in
    # the chance of failure, and reach the lower end of a B10 life. Left
    # out, they took it from 0.05 to 0.13
    rng = np.random.default_rng(20261227)
    for n in (20, 40):
        t = np.round(rng.uniform(5, 100, n))
        c = np.where(50 * rng.weibull(1.0, n) <= t, -1, 1)
    model = sp.Weibull.fit(t, c)
    with pytest.warns(BootstrapRefitWarning) as caught:
        low, _ = model.quantile_cb(
            [0.1], method="bootstrap", n_boot=300, random_state=1, alpha_ci=0.1
        )[0]
    warned = [
        w.message
        for w in caught
        if isinstance(w.message, BootstrapRefitWarning)
    ]
    assert (warned[0].no_maximum, warned[0].no_estimate) == (4, 0)
    assert low == pytest.approx(0.054, abs=0.01)


# -- what the tests do not cover ---------------------------------------------


@pytest.mark.parametrize("how", ["MPS", "MSE"])
def test_other_methods_keep_the_count(how):
    with pytest.raises(NoFiniteMaximumError, match="1 distinct non-right"):
        sp.Weibull.fit(**_ONE, how=how)


@pytest.mark.parametrize(
    "dist, options",
    [
        (sp.Weibull, dict(offset=True)),
        (sp.InverseGaussian, dict(lfp=True)),
        (sp.Weibull, dict(offset=True, lfp=True)),
        (sp.Weibull, dict(tl=[0, 10, 0])),
        (sp.ExpoWeibull, {}),
        (sp.GeneralizedGamma, {}),
        (sp.GeneralizedF, {}),
        (sp.Discretize(sp.Beta), {}),
        (sp.Discretize(sp.ExpoWeibull), {}),
    ],
)
def test_a_fit_the_tests_do_not_cover_is_not_read(dist, options):
    truncation = {k: v for k, v in options.items() if k == "tl"}
    data = sp.SurpyvalData(**_ONE, **truncation)
    given = {k: v for k, v in options.items() if k != "tl"}
    assert read_data(dist, data, **given) is None


def test_a_custom_distribution_is_not_read_by_its_name():
    # This Gompertz has a positive shape only, and cannot flatten
    from autograd import numpy as anp

    custom = sp.CustomDistribution(
        "Gompertz",
        lambda x, nu, b: nu * (anp.exp(b * x) - 1),
        ["nu", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    assert read_data(custom, sp.SurpyvalData(**_ONE)) is None


def test_values_outside_the_support_are_said_to_be_so():
    # Before anything is read from them
    with pytest.raises(ValueError, match="outside the support"):
        sp.Weibull.fit([0, 0, 0])
    with pytest.raises(ValueError, match="outside the support"):
        sp.Beta.fit([1.5, 1.5], c=[0, 1])

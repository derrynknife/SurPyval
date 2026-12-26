"""Data with no maximum, with one option: a limited failure population,
zero inflation, an offset or a fixed parameter (``_maximum_exists``).

As ``test_maximum_exists``: every small data set, against a direct search
of likelihoods written by hand (``_direct_search``).
"""

import itertools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._edge_laws import _two_shares, one_step
from surpyval.univariate.parametric._maximum_exists import (
    Answer,
    Ranges,
    limit_to_beat,
    read_data,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)

from ._direct_search import (
    LOG_AGE,
    as_fit_data,
    search_with_a_share,
    search_with_an_offset,
    search_with_one_fixed,
    small_cases,
)

POSITION_SPREAD = {
    "Weibull": ("alpha", "beta"),
    "LogNormal": ("mu", "sigma"),
    "LogLogistic": ("alpha", "beta"),
    "Normal": ("mu", "sigma"),
    "Logistic": ("mu", "sigma"),
    "Gumbel": ("mu", "sigma"),
    "GumbelLEV": ("mu", "sigma"),
}


def _fit(dist, **data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(**data)
    return model, [str(w.message) for w in caught]


def _check(family, cases, options, search):
    """How many of ``cases`` have a maximum, have none, are not settled
    and are not read, each as ``search`` finds, with the fits at it."""
    dist = getattr(sp, family)
    counts = [0, 0, 0, 0]
    for rows in cases:
        data = as_fit_data(rows)
        answer = read_data(dist, sp.SurpyvalData(**data), **options)
        if answer is None:
            counts[3] += 1
            continue
        with np.errstate(all="ignore"):
            exists, best = search(rows)
        if answer.refusal is not None:
            counts[1] += 1
            assert not exists, rows
            with pytest.raises(NoFiniteMaximumError):
                dist.fit(**data, **options)
            continue
        model, _ = _fit(dist, **data, **options)
        if answer.limit is not None:
            # (refused ones have been left behind)
            counts[2] += 1
            assert (model.maximum in PASSED_CHECKS) == exists, rows
        else:
            counts[0] += 1
            assert exists, rows
            assert model.maximum in PASSED_CHECKS, rows
        if exists:
            assert model.log_likelihood == pytest.approx(best, abs=1e-6)
    return tuple(counts)


def _pairs(ages):
    return small_cases(ages, 1) + small_cases(ages, 2)


@pytest.mark.parametrize("family", ["Weibull", "Normal", "GumbelLEV"])
def test_a_limited_share_agrees_with_a_direct_search(family):
    found = _check(
        family,
        _pairs([1.0, 2.0, 4.0]),
        dict(lfp=True),
        lambda rows: search_with_a_share("lfp", family, rows),
    )
    assert found == (9, 81, 0, 0)


def test_an_inspected_limited_share_agrees_with_a_direct_search():
    # Three units with no exact failure, touching intervals among them
    cases = [
        rows
        for rows in small_cases([1.0, 2.0, 4.0], 3)
        if all(row[0] != "e" for row in rows)
    ]
    found = _check(
        "Weibull",
        cases,
        dict(lfp=True),
        lambda rows: search_with_a_share("lfp", "Weibull", rows),
    )
    # The ones left open: failed by 1 and by 4 and running at 2; failed by
    # 1 and in (1, 4] and running at 2
    assert found == (9, 154, 2, 0)


@pytest.mark.parametrize("family", ["Weibull", "LogNormal", "LogLogistic"])
def test_zeros_agree_with_a_direct_search(family):
    found = _check(
        family,
        _pairs([0.0, 1.0, 3.0]),
        dict(zi=True),
        lambda rows: search_with_a_share("zi", family, rows),
    )
    # (the ones not read: units found failed by an age and no exact one,
    # or no row but zeros says anything)
    assert found == (2, 38, 0, 50)


@pytest.mark.parametrize(
    "family, counts",
    [
        ("Exponential", (33, 31, 0, 0)),
        ("Rayleigh", (33, 31, 0, 0)),
        ("Gompertz", (19, 45, 0, 0)),
    ],
)
def test_an_offset_agrees_with_a_direct_search(family, counts):
    cases = [
        rows
        for size in (1, 2, 3)
        for rows in small_cases([1.0, 2.0, 4.0], size)
        if {row[0] for row in rows} in ({"e"}, {"e", "r"})
    ]
    found = _check(
        family,
        cases,
        dict(offset=True),
        lambda rows: search_with_an_offset(family, rows),
    )
    assert found == counts


def test_an_inverse_gaussian_offset_agrees_with_a_direct_search():
    cases = [
        rows
        for size in (2, 3, 4)
        for rows in small_cases([1.0, 2.0, 4.0, 9.0], size)
        if all(row[0] == "e" for row in rows)
    ]
    found = _check(
        "InverseGaussian",
        cases,
        dict(offset=True),
        lambda rows: search_with_an_offset("InverseGaussian", rows),
    )
    assert sum(found) == len(cases) == 65
    # A maximum, none and not settled are all among them
    assert min(found[:3]) > 0 and found[3] == 0


@pytest.mark.parametrize("family", POSITION_SPREAD)
@pytest.mark.parametrize("age", [1.0, 1.5, 3.0])
def test_a_fixed_position_agrees_with_a_direct_search(family, age):
    name = POSITION_SPREAD[family][0]
    y = np.log(age) if family in LOG_AGE else age
    found = _check(
        family,
        _pairs([1.0, 2.0, 4.0]),
        dict(fixed={name: age if name == "alpha" else y}),
        lambda rows: search_with_one_fixed(family, rows, position=y),
    )
    assert sum(found[:3]) == 90
    assert min(found[:2]) > 20
    # Ties about a mu that is the log of an age are too close to say
    assert found[2] == (3 if family == "LogNormal" and age != 1 else 0)


@pytest.mark.parametrize("family", ["Exponential", "Rayleigh"])
def test_a_share_with_one_parameter_is_refused_only_exactly(family):
    """Found failed 1 in 2 at the first age, and next to that at the second:
    a fraction of a unit in 10**15 tells whether there is a maximum."""
    dist, k = getattr(sp, family), 10**7
    data = dict(x=[1, 1, 2, 2], c=[-1, 1, -1, 1])
    for n, refused in (
        ([1, 1, k, k - 1], False),  # (more failed at the second)
        ([k, k + 1, k + 1, k + 2], False),
        ([1, 1, k, k], True),
        ([1, 1, k - 1, k], True),
    ):
        rows = sp.SurpyvalData(**data, n=n)
        answer = read_data(dist, rows, lfp=True)
        assert (answer.refusal is not None) == refused, n
        assert refused or dist.fit(**data, n=n, lfp=True).maximum_exists
        # weights that are not whole are too close to say
        rows = sp.SurpyvalData(**data, w=np.array(n) / 3)
        answer = read_data(dist, rows, lfp=True)
        assert answer.refusal is None and answer.limit is not None


@pytest.mark.parametrize("family", POSITION_SPREAD)
def test_a_fixed_spread_agrees_with_a_direct_search(family):
    name = POSITION_SPREAD[family][1]
    value = 0.5
    found = _check(
        family,
        _pairs([1.0, 2.0, 4.0]),
        dict(fixed={name: value}),
        lambda rows: search_with_one_fixed(
            family, rows, slope=value if name == "beta" else 1 / value
        ),
    )
    assert found == (72, 18, 0, 0)


# -- a limited share, inspected -----------------------------------------------


def test_the_shares_of_one_step_are_the_most_likely():
    grid = np.linspace(0, 1, 201)
    v, w = (grid[k] for k in np.triu_indices(grid.size))
    with np.errstate(all="ignore"):
        logs = [np.log(q) for q in (v, w - v, w, 1 - v, 1 - w)]
    for units in itertools.product(
        [1, 3], [0, 1, 2], [0, 1, 4], [0, 2], [0, 1, 5]
    ):
        by, able = _two_shares(*units)
        assert 0 <= by <= able <= 1
        found = sum(
            n * np.log(q)
            for n, q in zip(
                units, (by, able - by, able, 1 - by, 1 - able), strict=True
            )
            if n
        )
        likelihood = sum(
            n * log for n, log in zip(units, logs, strict=True) if n
        )
        assert found >= np.nanmax(likelihood) - 1e-12, units


#: Units seen failed or running, and failed in (7, 10]
_SEEN = dict(
    x=[[8, 8], [2, 2], [7, 10], [4, 4]], c=[1, -1, 2, 1], n=[4, 1, 1, 1]
)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal, sp.LogLogistic])
def test_an_inspected_share_that_is_all_of_the_units(dist):
    # Refused for "3 free parameters but only 2 distinct values", though
    # no law with its failures at one age explains both failures
    data = sp.SurpyvalData(**_SEEN)
    assert read_data(dist, data, lfp=True) == Answer()
    model, caught = _fit(dist, **_SEEN, lfp=True)
    everyone, _ = _fit(dist, **_SEEN)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.lfp_p == pytest.approx(1, abs=1e-5)
    assert model.params == pytest.approx(everyone.params, rel=1e-3)
    assert model.log_likelihood == pytest.approx(
        everyone.log_likelihood, abs=1e-6
    )
    if dist is sp.Weibull:
        assert model.params == pytest.approx([27.031, 0.86667], rel=1e-3)
        assert model.log_likelihood == pytest.approx(-6.444088, abs=1e-6)


def test_an_inspected_share_below_one():
    ages, failed = [5, 9, 12, 20], [1, 4, 5, 5]
    data = dict(
        x=ages * 2, c=[-1] * 4 + [1] * 4, n=failed + [10 - k for k in failed]
    )
    model, caught = _fit(sp.Weibull, **data, lfp=True)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.lfp_p == pytest.approx(0.5, abs=0.02)
    limit = limit_to_beat(sp.Weibull, sp.SurpyvalData(**data), lfp=True)
    assert limit is not None and limit.beaten_by(model.log_likelihood)


def test_a_fit_does_not_run_past_a_share_of_one_to_the_flat_law():
    # From the other starts it stopped at the same chance at every age
    x, c = [3, 10, 5], [-1, -1, 1]
    model, caught = _fit(sp.LogNormal, x=x, c=c, lfp=True)
    everyone, _ = _fit(sp.LogNormal, x=x, c=c)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.log_likelihood == pytest.approx(
        everyone.log_likelihood, abs=1e-6
    )
    # One time in both failures' ranges, and still no refusal: the law
    # with a step gives 2/3 * 2/3 * 1/3
    limit = limit_to_beat(sp.LogNormal, sp.SurpyvalData(x, c), lfp=True)
    assert limit.log_likelihood == pytest.approx(np.log(4 / 27), rel=1e-12)
    assert "same chance of failure, 0.667, at every age" in limit.what


@pytest.mark.parametrize(
    "data, says",
    [
        (
            # Two units found failed at 6, and intervals that touch at 3
            dict(xl=[0, 0, 2, 3], xr=[6, 6, 3, 5]),
            r"failures all come at 3 \(0.5 of the units just before it",
        ),
        (
            dict(x=[5, 9, 12] * 2, c=[-1] * 3 + [1] * 3),
            "same chance of failure, 0.5, at every age.*of any kind",
        ),
        (
            dict(x=[2, 8, 10, 12], c=[1, -1, -1, 1]),
            r"time in \(2, 8\]\) is consistent with every unit that failed",
        ),
        (
            dict(x=[5, 5], c=[-1, 1]),
            "no single best answer.*only seen at one age.*third age",
        ),
        (
            dict(x=[5, 5, 9, 9], c=[-1, 1, -1, 1], n=[1, 3, 2, 1]),
            "no single best answer.*only seen at two ages.*third age",
        ),
    ],
)
def test_an_inspected_share_with_no_maximum(data, says):
    for dist in (sp.Weibull, sp.LogNormal, sp.LogLogistic):
        with pytest.raises(NoFiniteMaximumError, match=says):
            dist.fit(**data, lfp=True)


def test_a_refit_of_an_inspected_share_ends_at_the_limit():
    data = dict(x=[5, 9, 12] * 2, c=[-1] * 3 + [1] * 3)
    with quiet_maximum_warnings():
        model = sp.Weibull.fit(**data, lfp=True)
    assert model.maximum == "no finite maximum"


# -- known answers ------------------------------------------------------------


def test_a_limited_share_with_two_failures():
    # Two failures and six units running: it wanted three failure times
    model, caught = _fit(
        sp.Weibull, x=[5, 9, 20], c=[0, 0, 1], n=[1, 1, 6], lfp=True
    )
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.params == pytest.approx([7.758, 4.082], rel=1e-3)
    assert model.lfp_p == pytest.approx(0.25, abs=1e-4)


@pytest.mark.parametrize(
    "dist, x, c, gamma, params",
    [
        (sp.Exponential, [12, 15, 16], [0, 1, 1], 12, [1 / 7]),
        (sp.Gompertz, [10, 12, 13], [0, 0, 1], 10, [-0.505, 0.713]),
    ],
)
def test_an_offset_at_the_first_failure(dist, x, c, gamma, params):
    model, caught = _fit(dist, x=x, c=c, offset=True)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.gamma == pytest.approx(gamma)
    assert model.params == pytest.approx(params, abs=1e-3)


@pytest.mark.parametrize(
    "dist, x, c, fixed, params",
    [
        # Their starts, other families' free fits, refused these
        (sp.LogNormal, [7, 7, 7], None, {"sigma": 0.4}, [np.log(7), 0.4]),
        (sp.InverseGaussian, [7, 7, 7], None, {"lam": 46.0}, [7, 46]),
        # Left censored rows only: 1.5 S(1.5 b) = 1.1 S(-1.1 b) at 1/b
        (sp.Logistic, [3.9, 1.3], [-1, -1], {"mu": 2.4}, [2.4, 4.2880]),
        # Right censored rows only: 4^beta = log(3) / log(4 / 3)
        (sp.Weibull, [1, 4], [1, 1], {"alpha": 3.0}, [3, 0.966567]),
    ],
)
def test_a_fixed_parameter_with_a_maximum(dist, x, c, fixed, params):
    model, caught = _fit(dist, x=x, c=c, fixed=fixed)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.params == pytest.approx(params, rel=1e-3)


@pytest.mark.parametrize(
    "dist, data, says",
    [
        # "verified" with a shape of 4.5e-6: flat at F(10) = 0.632
        (
            sp.Weibull,
            dict(x=[8.0, 12], c=[-1, 1], fixed={"alpha": 10.0}),
            "chance of failure, 0.632.*about the fixed alpha = 10",
        ),
        (
            sp.LogNormal,
            dict(x=[7, 7, 5], c=[0, -1, 1], fixed={"mu": np.log(7)}),
            "mass at the fixed mu = 1.94591.*a failure at 7 is",
        ),
        (
            sp.Weibull,
            dict(xl=[0, 0], xr=[3, 5], fixed={"beta": 2.0}),
            "beta is fixed, and no unit is known to have lasted",
        ),
        # Those running may never fail, and the failures are at one time
        (
            sp.Weibull,
            dict(x=[5, 5, 20], c=[0, 0, 1], lfp=True),
            r"time \(5\) is consistent with every unit that failed",
        ),
        # The left censored unit may be a zero ("unverified", 1358)
        (
            sp.Weibull,
            dict(x=[0, 5, 8, 3], c=[0, 0, -1, 1], zi=True),
            r"time \(5\) is consistent with every observation that cannot",
        ),
        # So may an interval from 0, as the likelihood counts them
        (
            sp.LogNormal,
            dict(xl=[0, 3], xr=[1, 3], zi=True),
            r"time \(3\) is consistent with every observation that cannot",
        ),
        (
            sp.Exponential,
            dict(x=[12, 12, 9], c=[0, 0, 1], offset=True),
            r"first failure \(12\).*no unit lasted past that time",
        ),
        (
            sp.Gompertz,
            dict(x=[10, 10, 13], c=[0, 0, 1], offset=True),
            r"first failure \(10\).*every failure is at that time",
        ),
        (
            sp.InverseGaussian,
            dict(x=[1, 1, 2, 5], offset=True),
            "more than one failure in three is at that time",
        ),
    ],
)
def test_data_with_no_maximum_are_refused_with_the_reason(dist, data, says):
    with pytest.raises(NoFiniteMaximumError, match=says):
        dist.fit(**data)


@pytest.mark.parametrize(
    "data",
    [
        # Flat at the fixed alpha's 0.632, gathered at it, and gathered
        # with two rows that only reach it
        dict(x=[8.0, 12], c=[-1, 1]),
        dict(x=[14.0, 6], c=[-1, 1]),
        dict(x=[10.0, 10, 6], c=[-1, 1, 1]),
    ],
)
def test_a_refit_with_a_fixed_position_is_made_next_to_its_limit(data):
    fixed = {"alpha": 10.0}
    limit = limit_to_beat(
        sp.Weibull, sp.SurpyvalData(**data), fixed=fixed
    ).log_likelihood
    with pytest.raises(NoFiniteMaximumError):
        sp.Weibull.fit(**data, fixed=fixed)
    with quiet_maximum_warnings():
        model = sp.Weibull.fit(**data, fixed=fixed)
    assert limit - 1e-2 < model.log_likelihood <= limit + 1e-9


def test_an_inverse_gaussian_offset_is_held_to_both_limits():
    # One failure in three at the first time: a finite limit there,
    # (3/2)(log(3 / 2 pi) - 1) - (3/2) log(1 * 3), above the Normal's
    data = sp.SurpyvalData(x=[1.0, 2.0, 4.0])
    # (sum u) (sum 1 / u) is 16/3, above 9/2: no rise from it
    limit = limit_to_beat(sp.InverseGaussian, data, offset=True)
    at_first = 1.5 * (np.log(3 / (2 * np.pi)) - 1) - 1.5 * np.log(3)
    assert limit.log_likelihood == pytest.approx(at_first, rel=1e-12)
    # Skewed to the left: the Normal, as the offset runs down
    x = np.array([1.0, 5.0, 6.0, 7.0, 7.5])
    limit = limit_to_beat(
        sp.InverseGaussian, sp.SurpyvalData(x=x), offset=True
    )
    normal = sp.Normal.fit(x)
    assert "a Normal" in limit.what
    assert limit.log_likelihood == pytest.approx(normal.log_likelihood)
    model, caught = _fit(sp.InverseGaussian, x=x, offset=True)
    assert model.maximum == "no finite maximum" and len(caught) == 1


def test_one_failure_in_three_at_the_first_time_can_have_a_maximum():
    # u is 2, 2, 2, 4: (sum u) (sum 1 / u) = 10 * 1.75 is below 6^2 / 2, and
    # the skewness is above 0, so the likelihood rises from both limits
    x = [1.0, 1.0, 3.0, 3.0, 3.0, 5.0]
    data = sp.SurpyvalData(x=x)
    assert read_data(sp.InverseGaussian, data, offset=True) == Answer()
    exists, best = search_with_an_offset(
        "InverseGaussian", [("e", v) for v in x]
    )
    assert exists
    model, _ = _fit(sp.InverseGaussian, x=x, offset=True)
    assert model.maximum in PASSED_CHECKS
    assert model.log_likelihood == pytest.approx(best, abs=1e-6)


# -- ages far from 0 ----------------------------------------------------------


@pytest.mark.parametrize(
    "family, options",
    [
        ("Exponential", dict(offset=True)),
        ("Rayleigh", dict(offset=True)),
        ("Gompertz", dict(offset=True)),
        ("InverseGaussian", dict(offset=True)),
        ("Normal", dict(lfp=True)),
        ("Gumbel", dict(lfp=True)),
        ("Normal", dict(fixed={"mu": 2.0})),
        ("Logistic", dict(fixed={"mu": 2.5})),
        ("Normal", dict(fixed={"sigma": 1.0})),
    ],
)
def test_a_law_placed_along_the_ages_does_not_depend_on_where_they_lie(
    family, options
):
    # Nanoseconds since 1970, a millisecond apart: 6e-13 of their size
    dist, now, unit = getattr(sp, family), 1.7e18, 256e3 * 4
    moved = dict(options)
    if "mu" in options.get("fixed", {}):
        moved["fixed"] = {"mu": now + unit * options["fixed"]["mu"]}
    said = []
    rows = [(x, c) for x in (1.0, 2.0, 3.0, 5.0) for c in (-1, 0, 1)]
    for case in itertools.combinations_with_replacement(rows, 3):
        x, c = (np.array(v) for v in zip(*case, strict=True))
        near = read_data(dist, sp.SurpyvalData(x, c), **options)
        far = read_data(dist, sp.SurpyvalData(now + unit * x, c), **moved)
        assert (near is None) == (far is None), case
        if near is not None:
            assert (near.refusal is None) == (far.refusal is None), case
            assert (near.limit is None) == (far.limit is None), case
            said.append(near.refusal is None)
    assert any(said) and not all(said)


# -- what is not read ---------------------------------------------------------


@pytest.mark.parametrize(
    "dist, options",
    [
        # Two options at once
        (sp.Weibull, dict(lfp=True, fixed={"beta": 2.0})),
        (sp.Weibull, dict(fixed={"alpha": 9.0, "beta": 2.0})),
        # Families that no rule was proven for
        (sp.InverseGaussian, dict(lfp=True)),
        (sp.BirnbaumSaunders, dict(lfp=True)),
        (sp.GeneralizedGamma, dict(zi=True)),
        (sp.Weibull, dict(offset=True)),
        (sp.InverseGaussian, dict(fixed={"mu": 9.0})),
        # A hazard ratio
        (sp.Normal, dict(fixed={"mu": 9.0}, hr=2.0)),
    ],
)
def test_other_options_are_not_read(dist, options):
    data = sp.SurpyvalData(x=[5, 9, 20], c=[0, 0, 1])
    assert read_data(dist, data, **options) is None


def test_truncated_rows_and_rows_with_no_failure_are_not_read():
    truncated = sp.SurpyvalData(x=[5, 9, 20], c=[0, 0, 1], tl=[1, 2, 3])
    seen_late = sp.SurpyvalData(x=[5, 9, 20], c=[-1, -1, 1], tl=[1, 2, 3])
    inspected = sp.SurpyvalData(x=[5, 9, 20], c=[-1, 1, 1])
    for options in (
        dict(lfp=True),
        dict(zi=True),
        dict(fixed={"beta": 2.0}),
        dict(fixed={"alpha": 9.0}),
    ):
        for data in (truncated, seen_late):
            assert read_data(sp.Weibull, data, **options) is None
            assert limit_to_beat(sp.Weibull, data, **options) is None
    assert read_data(sp.Exponential, truncated, offset=True) is None
    assert read_data(sp.Exponential, inspected, offset=True) is None


@pytest.mark.parametrize("end", [1.0, 0.999])
def test_a_failure_up_to_the_end_of_the_support_is_a_failure(end):
    """A Beta's unit that failed between 0.7 and 1 needs the share, as one
    that is still running at 0.7 does not: the age of the two others does not
    explain it."""
    x = [[0.5, 0.5], [0.5, 0.5], [0.7, end]]
    model, _ = _fit(sp.Beta, x=x, c=[0, 0, 2], lfp=True)
    assert model.maximum_exists is True and model.lfp
    # every unit failed: the best share is 1, and the rest is the Beta on
    # two failures and a unit running at 0.7
    whole, _ = _fit(sp.Beta, x=[0.5, 0.5, 0.7], c=[0, 0, 1])
    assert model.lfp_p == pytest.approx(1.0)
    assert model.params == pytest.approx(whole.params, rel=1e-3)
    if end == 1.0:
        assert model.neg_ll() == pytest.approx(whole.neg_ll(), rel=1e-6)
    # one that is still running may never fail
    data = {"x": [0.5, 0.5, 0.7], "c": [0, 0, 1], "lfp": True}
    with pytest.raises(NoFiniteMaximumError, match="every unit that failed"):
        sp.Beta.fit(**data)
    # but was seen because it failed, with a window to the end
    with pytest.raises(NoFiniteMaximumError) as refusal:
        sp.Beta.fit(**data, tr=1.0)
    assert "every unit that failed" not in str(refusal.value)


def test_the_age_of_an_exact_failure_still_explains_a_range_to_the_end():
    x = [[0.8, 0.8], [0.8, 0.8], [0.7, 1.0], [0.6, 0.6]]
    with pytest.raises(NoFiniteMaximumError, match="every unit that failed"):
        sp.Beta.fit(x=x, c=[0, 0, 2, 1], lfp=True)


def _step(rows):
    """``one_step`` of rows ``(start, end, weight)``, and the most by which
    its likelihood is beaten by a direct climb over the masses."""
    start, end, n = (np.array(v, dtype=float) for v in zip(*rows))
    step = one_step(Ranges(start, end, n, np.isfinite(end)), 1e-12)
    if step is None:
        return None, 0.0
    ages = np.unique(np.r_[start, end][np.isfinite(np.r_[start, end])])
    low = np.r_[-np.inf, ages]
    holds = (start[:, None] <= low) & (np.r_[ages, np.inf] <= end[:, None])
    q = np.full(low.size, 1 / low.size)
    for _ in range(4000):  # (an EM step never loses)
        q = q * ((n / (holds @ q)) @ holds) / n.sum()
    return step, float(n @ np.log(holds @ q)) - step.log_likelihood


def test_a_refusal_of_an_inspected_share_is_decided_exactly():
    """Every sample of up to 4 units, of ranges between 3 ages."""
    inf = np.inf
    kinds = [(-inf, 1), (-inf, 2), (-inf, 3), (1, inf), (2, inf), (3, inf)]
    kinds += [(1, 2), (1, 3), (2, 3)]
    counts = [0, 0]
    for size in (1, 2, 3, 4):
        for rows in itertools.combinations_with_replacement(kinds, size):
            if not any(np.isfinite(end) for _, end in rows):
                continue
            step, beaten = _step([(*row, 1) for row in rows])
            if step is None:
                continue
            # (the climb is slow next to a tie, and never above the best)
            assert step.unbeaten or beaten > 0, rows
            assert not step.unbeaten or beaten < 1e-9, rows
            counts[step.unbeaten] += 1
    # how many a law of another kind beats, and how many none does
    assert counts == [16, 609]


@pytest.mark.parametrize("by", [0, 1])
def test_a_step_beaten_by_less_than_rounding_is_not_refused(by):
    """Failed 1 in 2 by the first age and ``n + by`` of ``2 n + by`` by the
    second: one unit in 10**11 is what tells the shares apart."""
    n = 10**11
    rows = [(-np.inf, 1, n), (1, np.inf, n)]
    rows += [(-np.inf, 2, n + by), (2, np.inf, n)]
    start, end, weight = (np.array(v, dtype=float) for v in zip(*rows))
    failed = np.isfinite(end)
    step = one_step(Ranges(start, end, weight, failed), 1e-12)
    # equal shares are one step at the first age, and a rising one is one at
    # the first age with more to come: neither is beaten by any law
    assert step.unbeaten
    # a third age, with fewer failed by it than by the second, or more
    for more, unbeaten in ((-1, True), (0, True), (1, False)):
        third = [(-np.inf, 3, n + by + more), (3, np.inf, n)]
        start, end, weight = (
            np.array(v, dtype=float) for v in zip(*rows, *third)
        )
        failed = np.isfinite(end)
        step = one_step(Ranges(start, end, weight, failed), 1e-12)
        assert step.unbeaten == unbeaten, (more, step)
        # weights are not counts: too close to say
        step = one_step(Ranges(start, end, weight / 3, failed), 1e-12)
        assert not step.unbeaten


def test_a_uniform_says_why_the_first_failure_leaves_no_maximum():
    with pytest.raises(NoFiniteMaximumError, match="end of its own window"):
        sp.Uniform.fit([2, 5], tr=[2, np.inf])
    with pytest.raises(NoFiniteMaximumError) as refusal:
        sp.Uniform.fit([2, 2], tr=[2, np.inf])
    assert "own window" not in str(refusal.value)

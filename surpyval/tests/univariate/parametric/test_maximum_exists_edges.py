"""Families that turn into a simpler law at an edge: data on which the
likelihood keeps rising towards it are refused, or not called a maximum
(``_maximum_exists``, ``_edge_laws``).

As ``test_maximum_exists``: compared with a direct search of likelihoods
written by hand, and with exact arithmetic where there is a formula.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._edge_laws import (
    geometric_law,
    half_fail_at_once,
    half_never_fail,
    infinite_mean,
    poisson_law,
)
from surpyval.univariate.parametric._maximum_exists import (
    Answer,
    failure_ranges,
    limit_to_beat,
    read_data,
)
from surpyval.univariate.parametric.distributions.lognormal import (
    lognormal_start,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)

from ._direct_search import (
    _bisect,
    _share,
    as_fit_data,
    direct_search,
    small_cases,
)


def _reader_and_fit(family):
    """The fitter that reads the data, and its ``fit``."""
    dist = getattr(sp, family)
    if family == "Hypoexponential":
        return dist._for_stages(2), lambda **d: dist.fit(**d, stages=2)
    return dist, dist.fit


def _fit(fit, **data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit(**data)
    return model, [str(w.message) for w in caught]


# -- against a direct search -------------------------------------------------


@pytest.mark.parametrize(
    "family, ages, answers",
    [
        # (maximum, none, not settled), of the 90 sets of one or two rows
        ("Exponential", [1.0, 2.0, 4.0], (72, 18, 0)),
        ("Rayleigh", [1.0, 2.0, 4.0], (72, 18, 0)),
        # (values that all allow the first one are fitted, at a limit)
        ("Poisson", [0.0, 1.0, 3.0], (67, 9, 14)),
        ("Geometric", [1.0, 2.0, 5.0], (67, 9, 14)),
        ("BirnbaumSaunders", [1.0, 2.0, 4.0], (13, 77, 0)),
        ("InverseGaussian", [1.0, 2.0, 4.0], (13, 74, 3)),
        ("NegativeBinomial", [1.0, 2.0, 5.0], (7, 45, 38)),
        ("BetaGeometric", [1.0, 2.0, 5.0], (2, 32, 56)),
    ],
)
def test_every_pair_of_rows_agrees_with_a_direct_search(family, ages, answers):
    dist, fit = _reader_and_fit(family)
    counts = {"max": 0, "none": 0, "open": 0}
    for rows in small_cases(ages, 1) + small_cases(ages, 2):
        data = as_fit_data(rows)
        answer = read_data(dist, sp.SurpyvalData(**data))
        exists, best = direct_search(family, rows)
        if answer.refusal is not None:
            counts["none"] += 1
            assert not exists, rows
            with pytest.raises(NoFiniteMaximumError):
                fit(**data)
        elif answer.limit is not None:
            # (none of these has one: the fits are looked at below)
            counts["open"] += 1
            assert not exists, rows
            assert not answer.limit.beaten_by(best), rows
        else:
            counts["max"] += 1
            assert exists, rows
            model, caught = _fit(fit, **data)
            assert model.maximum in PASSED_CHECKS, rows
            assert model.log_likelihood == pytest.approx(best, abs=1e-6)
            assert caught == [], rows
    assert tuple(counts.values()) == answers


def test_two_stages_have_a_maximum_wherever_a_unit_failed():
    # Failures and running units; other rows are not read
    dist, fit = _reader_and_fit("Hypoexponential")
    cases = [
        rows
        for size in (1, 2, 3)
        for rows in small_cases([1.0, 2.0, 4.0], size)
        if all(row[0] in "er" for row in rows)
        and any(row[0] == "e" for row in rows)
    ]
    assert len(cases) == 64
    for rows in cases:
        data = sp.SurpyvalData(**as_fit_data(rows))
        assert read_data(dist, data) == Answer()
        exists, best = direct_search("Hypoexponential", rows)
        assert exists, rows
        model, _ = _fit(fit, **as_fit_data(rows))
        assert model.maximum in PASSED_CHECKS, rows
        assert model.log_likelihood == pytest.approx(best, abs=1e-6), rows


def test_the_counts_rule_is_the_variance_against_the_mean_exactly():
    # Complete data: a NegativeBinomial has a maximum exactly when the
    # variance (divided by n) is above the mean of k - 1
    for size in (2, 3, 4):
        for rows in small_cases([1.0, 2.0, 5.0, 9.0], size):
            if any(row[0] != "e" for row in rows):
                continue
            j = [Fraction(row[1]) - 1 for row in rows]
            mean = sum(j) / size
            dispersed = sum((v - mean) ** 2 for v in j) / size > mean
            data = sp.SurpyvalData(**as_fit_data(rows))
            answer = read_data(sp.NegativeBinomial, data)
            assert (answer.refusal is None) == dispersed, rows
            # (a refit without one is held to the Poisson)
            assert (answer.limit is None) == dispersed


# -- the simpler laws ---------------------------------------------------------


def _rows(dist, **data):
    return failure_ranges(dist, sp.SurpyvalData(**data))


_MIXED = dict(x=[[3, 3], [2, 2], [4, 4], [5, 5], [1, 4]], c=[0, 0, 1, -1, 2])


def test_the_poisson_and_the_geometric_are_those_fitted_directly():
    edge = poisson_law(_rows(sp.NegativeBinomial, **_MIXED))
    shifted = dict(_MIXED, x=np.array(_MIXED["x"]) - 1)
    model = sp.Poisson.fit(**shifted)
    assert edge.value == pytest.approx(model.params[0], rel=1e-6)
    assert edge.log_likelihood == pytest.approx(model.log_likelihood)
    edge = geometric_law(_rows(sp.BetaGeometric, **_MIXED))
    model = sp.Geometric.fit(**_MIXED)
    assert edge.value == pytest.approx(model.params[0], rel=1e-6)
    assert edge.log_likelihood == pytest.approx(model.log_likelihood)


@pytest.mark.parametrize(
    "edge, dist, params",
    [
        # Each law is the family's member far along its own way out
        (half_never_fail, sp.BirnbaumSaunders, lambda v: (1e6 / v, 1e12)),
        (half_fail_at_once, sp.BirnbaumSaunders, lambda u: (1e6 / u, 1e-12)),
        (infinite_mean, sp.InverseGaussian, lambda h: (1e13, h * h)),
    ],
)
def test_a_simpler_law_is_the_familys_limit(edge, dist, params):
    found = edge(_rows(dist, **_MIXED))
    # (u = 1 / (alpha sqrt(beta)), v = sqrt(beta) / alpha)
    a, b = params(found.value)
    if edge is not infinite_mean:
        a = np.sqrt(b) / found.value if b > 1 else 1 / (found.value * b**0.5)
    x = np.array(_MIXED["x"], dtype=float)
    ll = (
        dist.log_df(x[:2, 0], a, b).sum()
        + dist.log_sf(x[2, 0], a, b)
        + dist.log_ff(x[3, 0], a, b)
        + np.log(dist.ff(x[4, 1], a, b) - dist.ff(x[4, 0], a, b))
    )
    assert found.log_likelihood == pytest.approx(ll, abs=1e-5)


# -- known answers ------------------------------------------------------------


@pytest.mark.parametrize(
    "family, x, c, params",
    [
        ("BirnbaumSaunders", [100, 40, 150], [0, 1, 1], [0.37434, 141.09]),
        ("InverseGaussian", [100, 40, 150], [0, 1, 1], [151.46, 1026.2]),
        ("Hypoexponential", [100, 150], [0, 1], [0.010441, 0.010441]),
        ("NegativeBinomial", [3, 1, 8], [0, 1, 1], [1.42665, 0.136472]),
        ("BetaGeometric", [3, 5, 9], [0, 1, 1], [0.64613, 7.9140]),
    ],
)
def test_one_failure_can_have_a_maximum(family, x, c, params):
    # A count of distinct failure times refused each of these
    model, caught = _fit(_reader_and_fit(family)[1], x=x, c=c)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.params == pytest.approx(params, rel=1e-3)
    rows = [("e" if k == 0 else "r", float(v)) for v, k in zip(x, c)]
    exists, best = direct_search(family, rows)
    assert exists
    assert model.log_likelihood == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize(
    "family, data, says",
    [
        # It rises to an infinite mean: 41 million, "verified"
        (
            "InverseGaussian",
            dict(x=[13.5, 1.5, 90, 190, 190, 330], c=[0, 0, 1, 1, 1, 1]),
            "an InverseGaussian with an infinite mean",
        ),
        (
            "BirnbaumSaunders",
            dict(x=[13.5, 1.5, 90, 190, 190, 330], c=[0, 0, 1, 1, 1, 1]),
            "half of the units never fail",
        ),
        (
            "BirnbaumSaunders",
            dict(x=[1, 2, 4, 1000], c=[-1, -1, -1, 0], n=[5, 5, 5, 1]),
            "half of the units fail at once .alpha",
        ),
        (
            # Both slopes are exactly 0, where the two edges meet
            "BirnbaumSaunders",
            dict(x=[1, 3, 1, 3], c=[-1, -1, 1, 1]),
            "half of the units fail at once and the rest never",
        ),
        ("NegativeBinomial", dict(x=[1, 1, 1]), "all of its mass at 1"),
        (
            "NegativeBinomial",
            dict(x=[4, 5, 5, 6, 6]),
            "a Poisson of x - 1 with mean 4.2.*not above the mean",
        ),
        (
            "BetaGeometric",
            dict(x=[1, 2, 9], c=[0, -1, 1], n=[1, 1, 2]),
            "does not rise with age.*the same chance of failure, 0.5",
        ),
        (
            "NegativeBinomial",
            dict(x=[5, 5], c=[-1, 1]),
            "a chance of failure of 0.5 by 5 fits equally well",
        ),
        ("Exponential", dict(xl=[0, 0], xr=[3, 5]), "all of its mass at 0"),
    ],
)
def test_data_with_no_maximum_are_refused_naming_the_simpler_law(
    family, data, says
):
    with pytest.raises(NoFiniteMaximumError, match=says):
        getattr(sp, family).fit(**data)


@pytest.mark.parametrize(
    "family, data, params, log_likelihood",
    [
        # Found failed by 1 and by 20, 60 working at 4: no rise from the
        # law whose units fail at 1 or never (-8.835)
        (
            "NegativeBinomial",
            dict(x=[1, 20, 4], c=[-1, -1, 1], n=[1, 1, 60]),
            [1.921, 0.0519],
            -8.575,
        ),
        # A slope of exactly 0 from that law, whose log-likelihood is
        # -2.249341
        (
            "NegativeBinomial",
            dict(x=[1, 3, 2], c=[-1, -1, 1], n=[1, 2, 1]),
            [0.0722, 0.0071],
            -2.248601,
        ),
        # And a fall from it (-48.183980). (The maximum at 40 digits, to
        # which a search stopped 1e-7 short at b = 18.0498.)
        (
            "BetaGeometric",
            dict(x=[1, 4, 2, 40], c=[-1, -1, 1, 1], n=[5, 6, 317, 1]),
            [0.3072, 18.0698],
            -48.051021,
        ),
        # No rise from the Geometric (-15.448)
        (
            "BetaGeometric",
            dict(x=[1, 35], n=[2, 2]),
            [0.333, 0.410],
            -14.371,
        ),
    ],
)
def test_no_rise_from_a_simpler_law_is_not_a_refusal(
    family, data, params, log_likelihood
):
    dist = getattr(sp, family)
    limit = limit_to_beat(dist, sp.SurpyvalData(**data))
    model, caught = _fit(dist.fit, **data)
    assert model.maximum in PASSED_CHECKS and caught == []
    assert model.params == pytest.approx(params, abs=2e-3)
    assert model.log_likelihood == pytest.approx(log_likelihood, abs=5e-4)
    assert limit.beaten_by(model.log_likelihood)


@pytest.mark.parametrize(
    "family, data",
    [
        # -3.36505860 against the second law's -3.36505834, "verified"
        ("BetaGeometric", dict(x=[12, 38, 36], c=[-1, -1, 1], n=[1, 2, 2])),
        ("InverseGaussian", dict(x=[1, 4], c=[-1, 1])),
    ],
)
def test_a_fit_no_better_than_a_simpler_law_is_not_a_maximum(family, data):
    dist = getattr(sp, family)
    model, caught = _fit(dist.fit, **data)
    assert model.maximum == "no finite maximum"
    assert len(caught) == 1 and "No finite maximum" in caught[0]
    limit = limit_to_beat(dist, sp.SurpyvalData(**data))
    assert not limit.beaten_by(model.log_likelihood)


@pytest.mark.parametrize(
    "family, x, method, bound",
    [
        # No events in ten units: mu is at most chi2(0.975; 2) / 20
        ("Poisson", 0, "exact", 0.368888),
        # and by the likelihood ratio at most chi2(0.95; 1) / 20
        ("Poisson", 0, "lr", 0.192073),
        # p is at least exp(-chi2(0.95; 1) / 20)
        ("Geometric", 1, "lr", 0.825247),
    ],
)
def test_counts_at_the_first_value_have_their_maximum_at_the_end(
    family, x, method, bound
):
    # The end is a law of the family, under which the data are certain. The
    # bound on the other side is right
    model, caught = _fit(getattr(sp, family).fit, x=[x] * 10)
    assert model.maximum == "verified" and caught == []
    assert model.params.tolist() == [x]
    interval = model.param_cb(model.dist.parameter_names[0], method=method)
    assert interval[x] == x
    assert interval[1 - x] == pytest.approx(bound, rel=1e-5)


@pytest.mark.parametrize("family, x", [("Poisson", 0), ("Geometric", 1)])
def test_a_bootstrap_of_counts_keeps_the_end_at_the_first_value(family, x):
    # A third of the resamples hold the first value alone. Left out, the
    # bound stopped at the estimate, 0.2 for the Poisson. They are fits like
    # the others, with the parameter at its end
    model = getattr(sp, family).fit([x, x, x, x, x + 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        interval = model.param_cb(
            model.dist.parameter_names[0],
            method="bootstrap",
            n_boot=100,
            random_state=1,
        )
    assert interval[x] == pytest.approx(x, abs=1e-5)


@pytest.mark.parametrize(
    "family, data",
    [
        ("NegativeBinomial", dict(x=[4, 5, 5, 6, 6])),
        ("NegativeBinomial", dict(x=[1, 1, 1])),
        (
            "BirnbaumSaunders",
            dict(x=[13.5, 1.5, 90, 190, 190, 330], c=[0, 0, 1, 1, 1, 1]),
        ),
        (
            "BirnbaumSaunders",
            dict(x=[1, 2, 4, 1000], c=[-1, -1, -1, 0], n=[5, 5, 5, 1]),
        ),
        (
            "InverseGaussian",
            dict(x=[13.5, 1.5, 90, 190, 190, 330], c=[0, 0, 1, 1, 1, 1]),
        ),
        ("Exponential", dict(xl=[0, 0], xr=[3, 5])),
        ("BetaGeometric", dict(x=[1, 2, 9], c=[0, -1, 1], n=[1, 1, 2])),
    ],
)
def test_a_refit_is_made_next_to_the_simpler_law(family, data):
    # By the family's own likelihood it is just below the simpler law's,
    # which is worked out by itself
    dist = getattr(sp, family)
    with pytest.raises(NoFiniteMaximumError):
        dist.fit(**data)
    with quiet_maximum_warnings():
        model = dist.fit(**data)
    assert model.maximum == "no finite maximum"
    limit = limit_to_beat(dist, sp.SurpyvalData(**data)).log_likelihood
    assert limit - 1e-3 < model.log_likelihood <= limit + 1e-9


# -- starts, and what is not read ---------------------------------------------


def test_a_start_does_not_refuse():
    # No LogNormal fits one failure time; a start from it says so with nan
    # (it raised, and the error of another family named the LogNormal)
    data = sp.SurpyvalData(x=[7.0, 7.0, 7.0])
    assert np.isnan(lognormal_start(data)).all()
    for dist in (sp.BirnbaumSaunders, sp.InverseGaussian):
        start = dist._parameter_initialiser(data)
        assert np.isfinite(start).all() and (start > 0).all()


@pytest.mark.parametrize(
    "family, options",
    [
        ("InverseGaussian", dict(hr=2.0)),
        ("NegativeBinomial", dict(hr=0.5)),
        ("InverseGaussian", dict(offset=True)),
        ("BetaGeometric", dict(lfp=True)),
        ("Poisson", dict(fixed={"mu": 1.0})),
    ],
)
def test_a_fit_with_an_option_is_not_read(family, options):
    data = sp.SurpyvalData(x=[3, 1, 8], c=[0, 1, 1])
    assert read_data(getattr(sp, family), data, **options) is None


def test_three_stages_keep_the_count_and_two_do_not():
    # (three have a maximum where some are above the best two, which only a
    # search can say)
    with pytest.raises(NoFiniteMaximumError, match="distinct non-right"):
        sp.Hypoexponential.fit(x=[3, 8], c=[0, 1], stages=3)
    two = sp.Hypoexponential.fit(x=[[1, 3], [8, 8]], c=[2, 1], stages=2)
    assert two.maximum == "verified"


@pytest.mark.parametrize(
    "family",
    [
        "BirnbaumSaunders",
        "InverseGaussian",
        "Exponential",
        "Rayleigh",
        "Poisson",
        "Geometric",
        "Hypoexponential",
    ],
)
def test_truncated_rows_are_not_read_by_these_proofs(family):
    dist, _ = _reader_and_fit(family)
    x, c = [3, 5, 8], [0, 0, 1]
    assert read_data(dist, sp.SurpyvalData(x, c)) is not None
    for window in (dict(tl=[0, 0, 4]), dict(tr=[9, np.inf, np.inf])):
        data = sp.SurpyvalData(x, c, **window)
        assert read_data(dist, data) is None
        assert limit_to_beat(dist, data) is None


def test_an_inverse_gaussian_of_units_that_entered_late():
    # Without the entries four units that outlast the two failures leave
    # it an infinite mean; entered at 30 they do not
    data = dict(x=[5, 6, 40], c=[0, 0, 1], n=[1, 1, 4])
    with pytest.raises(NoFiniteMaximumError, match="infinite mean"):
        sp.InverseGaussian.fit(**data)
    model = sp.InverseGaussian.fit(**data, tl=[0, 0, 30])
    assert model.maximum in PASSED_CHECKS
    assert model.params == pytest.approx([113.07, 5.9263], rel=1e-3)


@pytest.mark.parametrize("units", [1, 2])
def test_the_searchs_share_by_hand_is_the_one_bisected_for(units):
    # The best limited share given each survivor's chance to have failed by
    # its age: a formula for one or two survivors, against bisection. The
    # share is 0 with no failure, and 1 where the chances are small; the
    # chances run from next to 0 to next to 1, alike in every fourth case.
    rng = np.random.default_rng(2520)
    chance = 1 / (1 + np.exp(-rng.normal(0, 4, (units, 400))))
    chance[:, :100] = chance[0, :100]
    ends = [0.0, 1e-300, 1e-12, 0.5, 1 - 1e-12, 1.0]
    pairs = np.array(np.meshgrid(ends, ends)).reshape(2, -1)
    gone = list(np.concatenate([chance, pairs[:units]], axis=1))
    seen = []
    for m in (0, 1, 2, 5, 40):
        with np.errstate(all="ignore"):
            found = _share(m, gone)
            slow = _bisect(
                lambda p: m / p - sum(f / (1 - p * f) for f in gone)
            )
        np.testing.assert_allclose(found, slow, rtol=0, atol=1e-9)
        seen.append(found)
    assert np.all(seen[0][:400] < 1e-9)
    inside = np.concatenate(seen[1:])
    assert np.sum(inside == 1) > 100
    assert np.sum(inside < 1) > 100

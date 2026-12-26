"""Whether there is a best answer (``model.maximum_exists``) for the count
models, that none is refused without a proof, and what can be said of a law
that is only known to its user (``fitters.declared_concave``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters.concave import Coordinates
from surpyval.univariate.parametric.fitters.declared_concave import (
    refuted,
    shortfall_if_concave,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

COUNTS = {
    "NegativeBinomial": sp.NegativeBinomial,
    "BetaGeometric": sp.BetaGeometric,
    "Geometric": sp.Geometric,
    "Discretize(Weibull)": sp.Discretize(sp.Weibull),
    "Discretize(LogNormal)": sp.Discretize(sp.LogNormal),
    "Discretize(Rayleigh)": sp.Discretize(sp.Rayleigh),
}


def quiet_fit(dist, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **options)


@pytest.mark.parametrize("name", COUNTS)
def test_whether_there_is_a_maximum_is_known_of_every_fit(name):
    """Refused, or proven to have one, or ended at the simpler law."""
    rng = np.random.default_rng([20311, list(COUNTS).index(name)])
    dist = COUNTS[name]
    said = {True: 0, None: 0}
    for size in rng.integers(2, 9, 30):
        k = rng.geometric(rng.uniform(0.15, 0.7), size).astype(float)
        c = rng.choice([0, 0, 0, 1, -1], size)
        try:
            model = quiet_fit(dist, k, c)
        except NoFiniteMaximumError:
            continue
        said[model.maximum_exists] += 1
        verified = model.maximum == "verified"
        assert model.maximum_exists is (True if verified else None)
        assert verified or model.maximum == "no finite maximum"
    assert said[True]


# -- the count of the failures ---------------------------------------------


def test_the_count_is_not_asked_where_the_data_are_read():
    """One failure and running units: each was refused for having fewer
    different failures than parameters, and each has a maximum."""
    x, c = [4, 2, 6, 9], [0, 1, 1, 1]
    assert sp.Hypoexponential.fit(x, c, stages=2).maximum == "verified"
    assert sp.Gompertz.fit(x, c).maximum == "verified"


@pytest.mark.parametrize(
    "fit",
    [
        lambda: GOMPERTZ.fit([4, 2, 6, 9], [0, 1, 1, 1]),
        # (these were searched for up to a minute, out to 1e30)
        lambda: sp.PromotionTime(sp.Gamma).fit(
            [4, 9, 9], [0, 1, 1], tl=[0, 2, 3]
        ),
        lambda: sp.PromotionTime(sp.Weibull).fit([4, 9], [0, 1], tl=1),
        lambda: sp.PromotionTime(sp.LogLogistic).fit([3, 5, 9], [0, 0, 1]),
        lambda: sp.Hypoexponential.fit([4, 9], [0, 1], tl=1, stages=2),
        # (read for a maximum, and nothing settled before the search)
        lambda: quiet_fit(sp.BetaGeometric, [2, 2, 0], None, zi=True),
        lambda: quiet_fit(sp.PromotionTime(sp.LogNormal), [4.1, 6.2], None),
        # (three stages: only a search can say whether they beat two)
        lambda: sp.Hypoexponential.fit([4, 9], [0, 1], stages=3),
        lambda: quiet_fit(
            sp.Hypoexponential, [4, 4, 9], [-1, -1, 1], stages=3
        ),
    ],
)
def test_too_few_failures_are_refused_where_they_are_not(fit):
    with pytest.raises(NoFiniteMaximumError, match="too few to pin"):
        fit()


@pytest.mark.parametrize("name", ["LogLogistic", "ExpoWeibull", "Gamma"])
def test_failures_at_one_age_are_refused_with_the_proof(name):
    law = sp.PromotionTime(getattr(sp, name))
    with pytest.raises(NoFiniteMaximumError, match="every unit that failed"):
        law.fit([4, 4, 6, 9], [0, 0, 1, 1])


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "Own"])
def test_a_law_of_the_users_own_is_not_known_by_its_name(name):
    """An Exponential named "Weibull" was refused on failures at one age, as
    a Weibull is."""
    law = sp.CustomDistribution(
        name, lambda x, a: a * x, ["a"], ((0, None),), (0, np.inf)
    )
    assert law.fit([4, 4, 4]).params == pytest.approx([0.25], rel=1e-5)


def test_three_stages_are_held_to_the_best_two():
    """There is a peak of three stages 0.008 below the best law of two, which
    three tend to as one takes no time: it was "not proven" and no more."""
    x = [3.132, 3.491, 1.394, 4.695, 1.547, 3.488, 0.139]
    two = sp.Hypoexponential.fit(x, stages=2)
    assert two.maximum == "verified"
    with pytest.warns(UserWarning, match="Hypoexponential with 2 stages"):
        three = sp.Hypoexponential.fit(x, stages=3)
    assert three.neg_ll() > two.neg_ll() + 0.005
    assert three.maximum == "no finite maximum"
    assert three.maximum_exists is None


@pytest.mark.parametrize(
    "fit",
    [
        lambda x, c: sp.Discretize(sp.Weibull).fit(x, c),
        lambda x, c: sp.PromotionTime(sp.Gamma).fit(x, c),
        lambda x, c: sp.PromotionTime(sp.Weibull).fit(x, c),
        lambda x, c: sp.NegativeBinomial.fit(x, c, fixed={"r": 2.0}),
        lambda x, c: sp.NegativeBinomial.fit(x, c),
        lambda x, c: sp.BetaGeometric.fit(x, c),
        lambda x, c: sp.Hypoexponential.fit(x, c, stages=2),
    ],
)
def test_a_lost_proof_leaves_the_fit_not_proven_in_silence(fit, monkeypatch):
    from surpyval.univariate.parametric import _chord_ceiling
    from surpyval.univariate.parametric.fitters import mle
    from surpyval.univariate.regression.distributional import _one_shape

    x, c = [1, 1, 1, 2, 3, 4, 9, 9, 9], [0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert fit(x, c).maximum == "verified"
    monkeypatch.setattr(mle, "prove_in", lambda *a, **k: None)
    monkeypatch.setattr(_chord_ceiling, "ceiling", lambda *a, **k: None)
    monkeypatch.setattr(
        _one_shape, "prove", lambda *a, **k: _one_shape.Found(None)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit(x, c).maximum == "not proven"


# -- a law of the user's own --------------------------------------------------


def _law(name, H):
    return sp.CustomDistribution(
        name, H, ["nu", "b"], ((0, None), (0, None)), (0, np.inf)
    )


GOMPERTZ: sp.CustomDistribution = _law(
    "VerdictGompertz", lambda x, nu, b: nu * (sp.np.exp(b * x) - 1)
)
#: The log hazard is a line in the age, with these numbers
LINE = Coordinates(
    frozenset({"exact", "right"}),
    (1,),
    lambda p: sp.np.array([sp.np.log(p[0] * p[1]), p[1]]),
    lambda t: sp.np.array([sp.np.exp(t[0]) / t[1], t[1]]),
    {},
)
DATA = sp.SurpyvalData([1, 2, 3, 4, 5, 5], c=[0, 0, 0, 0, 0, 1])


def test_nothing_is_claimed_of_a_users_law():
    model = GOMPERTZ.fit(DATA)
    assert model.maximum == "not proven"
    assert model.maximum_gap is None
    assert model.maximum_exists is None


def test_a_true_declaration_is_enough_for_a_proof():
    model = GOMPERTZ.fit(DATA)
    gap = shortfall_if_concave(GOMPERTZ, DATA, model.params, LINE)
    assert gap <= PROVEN_WITHIN
    # (the package's own Gompertz is the same law, and proven)
    own = sp.Gompertz.fit(DATA)
    assert own.maximum == "verified"
    assert model.neg_ll() == pytest.approx(own.neg_ll(), abs=1e-6)
    short = 1.01 * np.asarray(model.params)
    assert shortfall_if_concave(GOMPERTZ, DATA, short, LINE) is None


def test_a_false_declaration_is_caught():
    itself = Coordinates(
        frozenset({"exact", "right"}), (0, 1), sp.np.array, sp.np.array, {}
    )
    params = GOMPERTZ.fit(DATA).params
    assert refuted(GOMPERTZ, DATA, params, itself)
    assert shortfall_if_concave(GOMPERTZ, DATA, params, itself) is None
    assert not refuted(GOMPERTZ, DATA, params, LINE)


def test_a_declaration_is_for_the_rows_it_names():
    left = sp.SurpyvalData([1, 2, 3, 4], c=[0, 0, -1, 0])
    params = GOMPERTZ.fit(left).params
    assert shortfall_if_concave(GOMPERTZ, left, params, LINE) is None


# -- proportional odds on counts ----------------------------------------------


def _po_neg_ll(q, b, beta):
    """Units found failed by 4, 7, and one on count 7, and one running at 3."""
    z = np.array([2.9, 2.7, 2.1, 2.3])

    def sf(k, z):
        s = q ** (k**b)
        return s / (s + np.exp(beta * z) * (1 - s))

    chance = [
        1 - sf(4.0, z[0]),
        sf(6.0, z[1]) - sf(7.0, z[1]),
        sf(3.0, z[2]),
        1 - sf(7.0, z[3]),
    ]
    return -np.sum(np.log(chance))


@pytest.mark.parametrize(
    "a, b, beta, value",
    [
        (-6.455723645, 3.724201223, 0.1422151957, -3.3150885007),
        (-16.39652249, 5.13916332, 3.222911915, -3.3941070603),
    ],
)
def test_proportional_odds_on_counts_can_have_two_peaks(a, b, beta, value):
    """So no coordinates make a ``PO(DiscreteWeibull)`` concave, and its fit
    is "not proven". (Both found, and their curvature, at 40 digits.)"""
    at = np.array([a, b, beta])

    def f(v):
        return _po_neg_ll(np.exp(-np.exp(v[0])), v[1], v[2])

    assert f(at) == pytest.approx(-value, abs=1e-8)
    rng = np.random.default_rng(20312)
    for _ in range(200):
        assert f(at + 1e-3 * rng.normal(size=3)) > f(at)
    model = quiet_fit(
        sp.PO(sp.DiscreteWeibull),
        [4, 7, 3, 7],
        Z=np.array([[2.9], [2.7], [2.1], [2.3]]),
        c=[-1, 0, 1, -1],
    )
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(3.3150885007, abs=1e-6)


# -- the hypotheses of the theorems -------------------------------------------

#: Data that the plain theorem refuses, or says to have a best answer
_NEITHER = {
    "NegativeBinomial": (sp.NegativeBinomial, [3, 4, 4, 5], None, {}),
    "Geometric": (sp.Geometric, [1, 1, 1, 1], None, {}),
    "BetaGeometric": (sp.BetaGeometric, [1, 1, 1, 9], None, {}),
    "two stages": (sp.Hypoexponential, [5, 8, 3], None, {"stages": 2}),
    "three stages": (sp.Hypoexponential, [5, 8, 3], None, {"stages": 3}),
    "PromotionTime, some": (
        sp.PromotionTime(sp.Gamma),
        [2, 2.5, 3, 3.5, 9, 9],
        [0, 0, 0, 0, 1, 1],
        {},
    ),
    "PromotionTime, none": (
        sp.PromotionTime(sp.Gamma),
        [1, 2, 3, 4, 5, 5],
        [0, 0, 0, 0, 0, 1],
        {},
    ),
    "Discretize": (sp.Discretize(sp.Weibull), [4, 5], None, {}),
}


def _says(name, **options):
    """What the data are said to do: ``"none"``, or ``maximum_exists``."""
    dist, x, c, stages = _NEITHER[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = dist.fit(x, c, **stages, **options)
        except NoFiniteMaximumError:
            return "none"
    return model.maximum_exists


def test_the_plain_theorems_speak_of_these_data():
    said = {name: _says(name) for name in _NEITHER}
    none = {"NegativeBinomial", "PromotionTime, none", "Discretize"}
    assert said == {n: "none" if n in none else True for n in _NEITHER}


@pytest.mark.parametrize(
    "name, options",
    [
        # a window
        ("NegativeBinomial", dict(tl=[2] * 4)),
        ("NegativeBinomial", dict(tr=[5] * 4)),
        ("Geometric", dict(tr=[3] * 4)),
        ("BetaGeometric", dict(tr=[10] * 4)),
        ("two stages", dict(tl=[1] * 3)),
        ("two stages", dict(tr=[9] * 3)),
        ("three stages", dict(tl=[1] * 3)),
        ("PromotionTime, some", dict(tr=[20.0] * 6)),
        ("PromotionTime, none", dict(tl=[0.5] * 6)),
        # a parameter held
        ("two stages", dict(fixed={"lambda_1": 1.0})),
        ("three stages", dict(fixed={"lambda_1": 1.0})),
        ("PromotionTime, some", dict(fixed={"alpha": 1.0})),
        ("PromotionTime, none", dict(fixed={"beta": 3.0})),
        # a known hazard ratio
        ("NegativeBinomial", dict(hr=2.0)),
        ("BetaGeometric", dict(hr=2.0)),
        ("two stages", dict(hr=2.0)),
        ("three stages", dict(hr=2.0)),
        ("PromotionTime, some", dict(hr=2.0)),
        ("PromotionTime, none", dict(hr=2.0)),
        # a limited share, and an offset
        ("NegativeBinomial", dict(lfp=True)),
        ("PromotionTime, some", dict(lfp=True)),
        ("PromotionTime, none", dict(lfp=True)),
        ("two stages", dict(offset=True)),
    ],
)
def test_nothing_is_said_where_a_hypothesis_is_not_met(name, options):
    """The fit is of another likelihood than the theorem's."""
    assert _says(name, **options) is None


def test_a_theorem_of_its_own_can_speak_for_windows():
    # 4 and 5, later than 2: the two chances add up to 1 at most, so their
    # product is below 1 / 4, which ever steeper laws about 4 come up to
    assert _says("Discretize", tl=[2, 2]) == "none"


def test_a_theorem_of_its_own_can_speak_for_a_held_parameter():
    # one number is left, which only moves the mass later or earlier
    assert _says("NegativeBinomial", fixed={"r": 2.0}) is True
    assert _says("NegativeBinomial", fixed={"p": 0.4}) is True
    assert _says("BetaGeometric", fixed={"a": 1.0}) is True
    assert _says("Discretize", fixed={"beta": 2.0}) is True


def test_a_share_that_can_fail_is_1_where_every_unit_failed():
    # (and then the theorem without one holds)
    assert _says("two stages", lfp=True) is True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        some = sp.Hypoexponential.fit(
            [5, 8, 3, 9], [0, 0, 0, 1], stages=2, lfp=True
        )
    assert some.maximum_exists is None


def test_zeros_are_taken_apart_before_a_theorem_is_asked():
    with pytest.raises(NoFiniteMaximumError, match="Poisson of x - 1"):
        sp.NegativeBinomial.fit([0, 0, 3, 4, 4, 5], zi=True)
    with pytest.warns(UserWarning):
        # (with zeros the end of the range is no law of the fit's)
        model = sp.Geometric.fit([0, 0, 1, 1], zi=True)
    assert model.maximum_exists is None


def test_weights_that_are_not_whole_are_the_theorems_own():
    """The theorems take any weights above 0, and the condition is of the
    weighted variance."""
    x = [3, 4, 4, 5, 14]
    y, results = np.array(x) - 1, {}
    for last in (0.01, 0.9):
        w = np.array([1, 1, 1, 1, last])
        mean = np.average(y, weights=w)
        above = np.average((y - mean) ** 2, weights=w) > mean
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                sp.NegativeBinomial.fit(x, w=w)
                results[last] = True
            except NoFiniteMaximumError:
                results[last] = False
        assert results[last] == above
    assert results == {0.01: False, 0.9: True}


# -- signs next to 0 ----------------------------------------------------------


@pytest.mark.parametrize("first, exists", [(2002002, True), (2002001, False)])
def test_a_variance_next_to_the_mean_is_compared_in_whole_numbers(
    first, exists
):
    """The difference is 1e-13 of its terms. In whole numbers ``n * sum(n y^2)
    - sum(n y)^2 - n * sum(n y)`` is 2, or -4,000,000."""
    n = [first, 2000, 2000001]
    y = [0, 1, 2]
    units, one, two = (sum(b * a**m for a, b in zip(y, n)) for m in range(3))
    assert (units * two - one**2 - units * one > 0) == exists
    if not exists:
        with pytest.raises(NoFiniteMaximumError, match="Poisson"):
            sp.NegativeBinomial.fit([1, 2, 3], n=n)
        return
    model = quiet_fit(sp.NegativeBinomial, [1, 2, 3], n=n)
    assert model.maximum_exists is not False


def test_weights_that_could_have_been_rounded_are_not_refused():
    """With these weights the variance is the mean, 0.6, in decimals, and in
    doubles either can be the larger."""
    y, w = np.array([0, 1, 3]), np.array([0.52, 0.42, 0.06])
    assert np.average(y, weights=w) == pytest.approx(0.6)
    assert np.average((y - 0.6) ** 2, weights=w) == pytest.approx(0.6)
    model = quiet_fit(sp.NegativeBinomial, y + 1, w=w)
    assert model.maximum_exists is None
    # and in whole numbers it is a tie, of which there is none
    with pytest.raises(NoFiniteMaximumError):
        sp.NegativeBinomial.fit(y + 1, n=[52, 42, 6])


@pytest.mark.parametrize("extra, flat", [(0, True), (1, False)])
def test_a_flat_share_is_compared_in_whole_numbers(extra, flat):
    """At 2 the share found failed is 1 / 3, as over all, or 1 unit of 3e8
    below it: a law that rises by as little is then more likely."""
    from surpyval.univariate.parametric._maximum_exists import (
        Ranges,
        is_flat,
    )

    inf = np.inf
    start, end = [-inf, 2.0, -inf, 5.0], [2.0, inf, 5.0, inf]
    n = np.array([1e8, 2e8 + extra, 1e8, 2e8])
    failed = np.array([True, False, True, False])
    rows = Ranges(np.array(start), np.array(end), n, failed)
    assert is_flat(rows) == flat
    assert not is_flat(rows._replace(weight=n / 7))


@pytest.mark.parametrize(
    "law",
    [
        *("Weibull", "LogNormal", "LogLogistic", "Normal", "Logistic"),
        *("Gumbel", "GumbelLEV", "Gamma", "Beta", "Gompertz", "Exponential"),
        *("Rayleigh", "BirnbaumSaunders", "InverseGaussian", "Poisson"),
        *("Geometric", "DiscreteWeibull", "NegativeBinomial"),
        "BetaGeometric",
    ],
)
def test_a_class_of_the_users_own_is_read_as_no_family(law):
    """Whatever it is called: its density can be any."""
    from surpyval.univariate.parametric._maximum_exists import covered

    ours = getattr(sp, law)
    theirs = type(ours)
    own = {"__module__": "mine", "Hf": lambda s, x, *p: ours.Hf(x, *p)}
    mine = type(theirs.__name__, (theirs,), own)(law)
    x = [0.2, 0.4, 0.7] if law == "Beta" else [2, 3, 5]
    data = sp.SurpyvalData(x)
    assert covered(ours, data) is not None
    assert covered(mine, data) is None

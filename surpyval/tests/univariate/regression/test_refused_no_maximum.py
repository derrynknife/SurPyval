"""Regressions refuse data proven to have no maximum before they search.

The check (``regression/_no_maximum.py``) looks for a direction of the
parameters along which no unit's likelihood falls. Here it is compared with
every direction there can be on small samples, in exact arithmetic, and its
refusals with the likelihood itself; and a fit that is not refused with the
maximum of a likelihood written out below.
"""

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import log_ndtr

import surpyval as sp
from surpyval.univariate.regression import _no_maximum, kinds
from surpyval.utils import no_maximum_proof
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)
from surpyval.utils.surpyval_data import SurpyvalData


def _suppliers():
    """Three suppliers of 20 units each, watched to 900 hours. None of the
    third's units failed."""
    rng = np.random.default_rng(4)
    supplier = np.repeat([0, 1, 2], 20)
    scale = np.array([1.0, 1.4, 1.0])[supplier]
    life = np.round(1000 * rng.weibull(2.0, 60) * scale) + 1
    life[supplier == 2] = 5000
    x, c = np.minimum(life, 900), (life > 900).astype(int)
    Z = np.column_stack([supplier == 1, supplier == 2]).astype(float)
    return x, Z, c


FAMILIES = [
    "WeibullPH",
    "ExponentialPH",
    "GammaPH",
    "LogNormalPH",
    "NormalPH",
    "GumbelPH",
    "LogisticPH",
    "WeibullAFT",
    "ExponentialAFT",
    "LogNormalAFT",
    "GammaAFT",
    "NormalAFT",
    "LogisticAFT",
    "GumbelAFT",
    "WeibullPO",
    "LogisticPO",
    "LogNormalPO",
    "GammaPO",
    "RoystonParmarPH",
    "RoystonParmarPO",
]


@pytest.mark.parametrize("window", [{}, {"tl": 0.5}, {"tr": 2000.0}])
@pytest.mark.parametrize("name", FAMILIES)
def test_a_group_with_no_failure_is_refused_by_name(name, window):
    x, Z, c = _suppliers()
    if window and name in ("NormalAFT", "LogisticAFT", "GumbelAFT"):
        # A baseline on the whole line that is scaled: seen through a
        # window, the direction proves nothing. Cut off above, a longer
        # life leaves the third group's units less of their window, and
        # there is a maximum
        if "tr" in window:
            model = getattr(sp, name).fit(x, Z, c=c, **window)
            assert model.maximum in PASSED_CHECKS
            return
        with pytest.warns(UserWarning, match="No finite maximum"):
            model = getattr(sp, name).fit(x, Z, c=c, **window)
        assert model.maximum == "no finite maximum"
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError) as info:
            getattr(sp, name).fit(x, Z, c=c, **window)
    message = str(info.value)
    assert message.startswith("No finite maximum: the likelihood keeps")
    assert "the coefficient of 'coef_1' grows without bound" in message
    assert "Merge the group with another" in message
    assert "penalizer=" in message


def test_the_covariate_is_named_as_in_the_data():
    x, Z, c = _suppliers()
    df = pd.DataFrame({"x": x, "c": c, "B": Z[:, 0], "C": Z[:, 1]})
    with pytest.raises(NoFiniteMaximumError, match="of 'C' grows"):
        sp.WeibullPH.fit_from_df(df, x_col="x", Z_cols=["B", "C"], c_col="c")


def test_what_the_message_says_to_do_works():
    x, Z, c = _suppliers()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # the group merged with the first
        merged = sp.WeibullPH.fit(x, Z[:, :1], c=c)
        # its coefficient given
        fixed = sp.WeibullPH.fit(x, Z, c=c, fixed={"coef_1": -1.0})
        # a penalty
        penalised = sp.WeibullPH.fit(x, Z, c=c, penalizer=0.1)
    assert merged.maximum == fixed.maximum == "verified"
    assert np.all(np.isfinite(penalised.params))


@pytest.mark.parametrize("name", ["GammaPH", "WeibullAFT", "LogisticPO"])
def test_the_likelihood_rises_all_the_way(name):
    # Along the coefficient that is named, from any start, on whole data
    x, Z, c = _suppliers()
    fitter = getattr(sp, name)
    data = SurpyvalData(x, c, group_and_sort=False)
    data.add_covariates(Z)
    baseline = {
        "GammaPH": ([2.0, 0.002], [5.0, 0.01]),
        "WeibullAFT": ([900.0, 1.5], [2000.0, 3.0]),
        "LogisticPO": ([800.0, 200.0], [1500.0, 500.0]),
    }[name]
    side = 1.0 if name == "LogisticPO" else -1.0
    for params in baseline:
        for coefs in ([0.0, 0.0], [0.7, 2.0], [-1.0, -2.0]):
            values = [
                float(
                    fitter.neg_ll(
                        data, *params, coefs[0], coefs[1] + side * move
                    )
                )
                for move in (0.0, 0.5, 1.0, 2.0, 4.0)
            ]
            assert np.all(np.diff(values) < 0)


# -- every small sample -------------------------------------------------------

#: What a row can say: (code, still running at, failed by).
_KINDS = (
    [(0, a, a) for a in (1, 2, 3)]
    + [(1, a, None) for a in (1, 2, 3)]
    + [(-1, None, a) for a in (1, 2, 3)]
    + [(2, 1, 2), (2, 2, 3), (2, 1, 3)]
)


def _has_a_direction(sample):
    """Whether some (a, b, g) leaves each row where it may be and moves one
    (or tightens the law around an exact failure), over every direction
    that two such rows can hold still: these are small whole numbers."""
    for a, b, g in itertools.product(range(-6, 7), (0, 1, 2), range(-4, 5)):
        gains = b > 0 and any(kind[0] == 0 for kind, _ in sample)
        for (code, low, high), z in sample:
            if code == 0:
                if a + b * low + g * z != 0:
                    break
                continue
            if low is not None:
                moved = a + b * low + g * z
                if moved > 0:
                    break
                gains = gains or moved < 0
            if high is not None:
                moved = a + b * high + g * z
                if moved < 0:
                    break
                gains = gains or moved > 0
        else:
            if gains:
                return True
    return False


def _flat_slope(sample):
    """The slope of a logistic law's likelihood where the age does not
    matter, as a fraction: each group's failed share is then its own."""
    slope = Fraction(0)
    for group in (0, 1):
        rows = [kind for kind, z in sample if z == group]
        if not rows:
            continue
        share = Fraction(sum(code == -1 for code, _, _ in rows), len(rows))
        for code, low, high in rows:
            age = low if high is None else high
            slope += ((code == -1) - share) * age
    return slope


@pytest.mark.parametrize("part", range(4))
def test_every_sample_of_three_rows(part):
    # 2,600 samples of a LogisticPO, whose z is linear in the age itself
    rows = [(kind, z) for kind in _KINDS for z in (0, 1)]
    refused = settled = ties = 0
    for sample in itertools.islice(
        itertools.combinations_with_replacement(rows, 3), part, None, 4
    ):
        code = np.array([kind[0] for kind, _ in sample])
        low = [h if lo is None else lo for (_, lo, h), _ in sample]
        high = [lo if h is None else h for (_, lo, h), _ in sample]
        x = np.array([low, high], dtype=float).T
        Z = np.array([[z] for _, z in sample], dtype=float)
        data = SurpyvalData(
            x if np.any(code == 2) else x[:, 0], code, group_and_sort=False
        )
        # (a constant column is left out, as a fit leaves it)
        fixed = {"coef_0": 0.0} if np.ptp(Z) == 0 else {}
        none = _has_a_direction(sample)
        once = np.all((code == 1) | (code == -1))
        tie = False
        if not none and once:
            slope = _flat_slope(sample)
            none, tie = slope < 0, slope == 0
        try:
            answer = _no_maximum.refuse_no_maximum(
                sp.LogisticPO,
                kinds.PROPORTIONAL_ODDS,
                data,
                Z,
                fixed,
                {"coef_0": 0},
                True,
                None,
            )
        except NoFiniteMaximumError:
            assert none or tie, sample
            refused += 1
        else:
            assert not none, sample
            # what cannot be told is not called a maximum
            assert answer.exists != tie, sample
            settled += not tie
        ties += tie
    assert refused > 500 and settled > 100


@pytest.mark.parametrize("name", ["WeibullPH", "LogNormalAFT", "LogisticPO"])
def test_what_is_let_through_has_the_maximum_that_is_found(name):
    # Small samples of every kind of row, against the likelihood in z = a +
    # b y + g Z, which is concave: a zero gradient is its highest point
    from scipy.special import log_ndtr

    log_age = name != "LogisticPO"

    def log_sf(z):
        if name == "WeibullPH":
            return -np.exp(z)
        return log_ndtr(-z) if log_age else -np.logaddexp(0.0, z)

    def log_ff(z):
        if name == "WeibullPH":
            return np.log(-np.expm1(-np.exp(z)))
        return log_ndtr(z) if log_age else -np.logaddexp(0.0, -z)

    def log_df(z):
        if name == "WeibullPH":
            return z - np.exp(z)
        if log_age:
            return -0.5 * z**2 - 0.5 * np.log(2 * np.pi)
        return -z - 2 * np.logaddexp(0.0, -z)

    def neg_ll(v, y, c, Z):
        b = np.exp(v[1])
        z = v[0] + b * y + Z[:, 0] * v[2]
        with np.errstate(all="ignore"):
            each = np.where(
                c == 0,
                v[1] + log_df(z),
                np.where(c == 1, log_sf(z), log_ff(z)),
            )
        total = -np.sum(each)
        return total if np.isfinite(total) else 1e10

    rng = np.random.default_rng(12)
    fitted = refused = 0
    while fitted < 25:
        rows = int(rng.integers(5, 9))
        x = np.round(np.exp(rng.normal(1.0, 0.7, rows)), 2)
        Z = rng.integers(0, 2, (rows, 1)).astype(float)
        share = [0.0, 0.5, 0.5] if fitted % 2 else [0.5, 0.35, 0.15]
        c = rng.choice([0, 1, -1], rows, p=share)
        if np.ptp(Z) == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = getattr(sp, name).fit(x, Z, c=c)
            except NoFiniteMaximumError:
                refused += 1
                continue
        y = np.log(x) if log_age else x
        best = min(
            minimize(
                neg_ll,
                start,
                args=(y, c, Z),
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 20000},
            ).fun
            for start in ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -2.0, 0.5])
        )
        # (the density in the age, for the one in its log)
        best += np.sum(np.log(x[c == 0])) if log_age else 0.0
        assert model.maximum == "verified"
        assert model.neg_ll() <= best + 1e-6
        fitted += 1
    assert refused > 10


# -- data that have a maximum -------------------------------------------------


def test_one_failure_among_five_has_a_maximum():
    # It was refused: its search started at a plain Weibull fit, which has
    # none
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.WeibullAFT.fit(
            [5, 3, 7, 4, 8], Z=[[0.5], [0], [0], [1], [1]], c=[0, 1, 1, 1, 1]
        )
    assert model.maximum in PASSED_CHECKS

    def neg_ll(v):
        z = np.exp(v[1]) * (
            np.log([5, 3, 7, 4, 8]) - v[0] + v[2] * np.array([0.5, 0, 0, 1, 1])
        )
        return np.sum(np.exp(z)) - v[1] - z[0] + np.log(5)

    best = minimize(
        neg_ll,
        [2.0, 0.5, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 5000},
    )
    assert model.neg_ll() == pytest.approx(best.fun, abs=1e-9)
    found = [np.exp(best.x[0]), np.exp(best.x[1]), best.x[2]]
    np.testing.assert_allclose(model.params, found, rtol=1e-5)


def test_pass_fail_data_have_the_binomial_regressions_maximum():
    # It was called "no finite maximum", at a mu of -2e13
    x = np.array([1.2, 1.1, 1.0, 1.2, 0.9, 1.0, 0.9, 1.0, 1.0, 1.2])
    z = np.array([1.1, 0.6, -0.1, 0.7, -0.5, 0.0, -0.4, -0.2, -0.2, 0.7])
    c = np.array([1, -1, -1, 1, 1, 1, -1, -1, -1, 1])
    n = np.array([2, 1, 2, 2, 1, 2, 1, 2, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.LogisticPO.fit(x, z[:, None], c=c, n=n)
        same = sp.BinomialRegression.fit(
            np.where(c == -1, n, 0), n, np.c_[x, z], link="logit"
        )
    assert model.maximum in PASSED_CHECKS
    intercept, slope, coef = same.params
    np.testing.assert_allclose(
        model.params, [-intercept / slope, 1 / slope, -coef], rtol=1e-5
    )


# -- what else runs off -------------------------------------------------------


def test_one_law_through_every_failure():
    # log 1, log 2, log 4 are a mix of 1 and Z exactly
    Z = [[0.0], [1.0], [2.0]]
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        sp.WeibullAFT.fit([1, 2, 4], Z)
    # and the ages themselves here
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        sp.GumbelPH.fit([1, 2, 3], Z)
    # (fixing the shape leaves a maximum, as the message says)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fixed = sp.WeibullAFT.fit([1, 2, 4], Z, fixed={"beta": 2.0})
    assert fixed.maximum == "verified"


def test_one_age_and_a_shape_that_is_given():
    # Every failure at 5: a Weibull can gather there, and one whose shape is
    # 2 cannot. Its rate is each group's failures over its sum of squares
    x, c = [5, 5, 5, 5, 5], [0, 0, 1, 0, 1]
    Z = [[0.0], [0.0], [1.0], [1.0], [1.0]]
    with pytest.raises(NoFiniteMaximumError, match="is at the age 5"):
        sp.WeibullPH.fit(x, Z, c=c)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.WeibullPH.fit(x, Z, c=c, fixed={"beta": 2.0})
    assert model.maximum in PASSED_CHECKS
    rates = np.array([2 / 50, 1 / 75])
    np.testing.assert_allclose(
        model.params,
        [rates[0] ** -0.5, 2.0, np.log(rates[1] / rates[0])],
        rtol=1e-5,
    )


def test_no_failure_at_all():
    Z = [[0.0], [1.0], [1.0]]
    for name in ("WeibullPH", "ExponentialPH", "GammaPO", "NormalAFT"):
        with pytest.raises(NoFiniteMaximumError, match="no unit failed"):
            getattr(sp, name).fit([3, 4, 5], Z, c=[1, 1, 1])
        with pytest.raises(NoFiniteMaximumError, match="none is known to"):
            getattr(sp, name).fit([3, 4, 5], Z, c=[-1, -1, -1])


def test_the_age_does_not_matter():
    # Units looked at once: those found failed were younger
    x, c = [1, 2, 3, 4] * 2, [-1, -1, 1, 1] * 2
    Z = np.repeat([[0.0], [1.0]], 4, axis=0)
    for name in ("WeibullPH", "LogNormalAFT", "LogisticPO"):
        with pytest.raises(NoFiniteMaximumError, match="looked at once"):
            getattr(sp, name).fit(x, Z, c=c)
    # each group looked at at one age: the age is a mix of the covariate
    x, c = [1, 1, 3, 3], [-1, 1, -1, 1]
    Z = [[0.0], [0.0], [1.0], [1.0]]
    with pytest.raises(NoFiniteMaximumError, match="No single best fit"):
        sp.WeibullPH.fit(x, Z, c=c)


def test_level_with_a_law_spread_out_for_ever_is_not_verified():
    # By symmetry the likelihood neither rises nor falls from the law whose
    # age does not matter: a sigma of 3e4 was called verified
    x, c = [1, 4, 2] * 2, [1, 1, -1] * 2
    Z = np.repeat([[0.0], [1.0]], 3, axis=0)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.LogNormalAFT.fit(x, Z, c=c)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("name", ["WeibullPH", "LogNormalAFT"])
def test_a_search_that_ran_off_says_so_wherever_it_stops(name):
    # Every unit entered late, and the search runs off towards a power law.
    # How far it gets hangs on the processor: from some points the baseline
    # cannot be moved to Z = 0, and the fit ended in an error about that,
    # which said to move the covariates. There is a LogNormalAFT that is more
    # likely than the power law, by 0.0033, with a sigma of 4.2265 (its
    # profile over sigma rises to it from both sides): the fit may find it
    x = [85, 9, 60, 97, 74, 113, 74, 45, 100]
    c = [1, 0, 1, 0, 1, 0, 1, 0, 1]
    tl = [54, 7, 34, 43, 49, 57, 40, 38, 48]
    Z = np.array([0.5, 0.5, 1, 1, 1, 1, 1, 1, 1])[:, None]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = getattr(sp, name).fit(x, Z, c=c, tl=tl)
        except ValueError as error:
            said = [str(error)]
            assert "move the covariates" not in said[0]
        else:
            said = [str(w.message) for w in caught]
            if model.maximum == "not proven":
                # (the hazard rate / t of each group: its failures over its
                # sum of log(x / tl))
                x, c, tl, late = np.array(x), np.array(c), np.array(tl), Z == 1
                power_law = np.sum(np.log(x[c == 0]))
                for group in (late.ravel(), ~late.ravel()):
                    d = np.sum(c[group] == 0)
                    logs = np.sum(np.log(x[group] / tl[group]))
                    power_law += d - d * np.log(d / logs)
                assert power_law == pytest.approx(19.81667782)
                assert name == "LogNormalAFT" and not said
                assert model.neg_ll() == pytest.approx(19.81338536)
                return
            assert model.maximum in ("no finite maximum", "unverified")
    assert any(
        text.startswith(("No finite maximum: ", "The maximum-likelihood"))
        for text in said
    )


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "GumbelPH"])
def test_units_that_all_entered_late(name):
    # Three failures hold the baseline and the coefficient, and the
    # likelihood still climbs as the law spreads out
    x, c = [5.1, 5.2, 5.1, 10, 10], [0, 0, 0, 1, 1]
    Z = [[0.0], [0.0], [1.0], [0.0], [1.0]]
    with pytest.raises(NoFiniteMaximumError, match="every unit entered late"):
        getattr(sp, name).fit(x, Z, c=c, tl=[5.0] * 5)
    if name == "GumbelPH":
        # an age of 0 is not the start of its support
        x = np.array(x) - 5.0
        with pytest.raises(NoFiniteMaximumError, match="entered late"):
            sp.GumbelPH.fit(x, Z, c=c, tl=[0.0] * 5)
    # a unit of each group watched from the start
    start = -np.inf if name == "GumbelPH" else 0.0
    tl = [x[0] - 0.1] * 3 + [start] * 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getattr(sp, name).fit(x, Z, c=c, tl=tl).maximum == "verified"


def test_a_law_that_tightens_on_a_late_failure():
    # (5 - 4.9 is little to have been watched for: from most laws the
    # likelihood falls before it rises)
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        sp.NormalAFT.fit([5, 8], [[0.0], [1.0]], tl=[4.9, 0.0])
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        sp.LogNormalAFT.fit([5, 8], [[0.0], [1.0]], tl=[4.9, 0.0])


@pytest.mark.parametrize(
    "name", ["NormalAFT", "LogisticAFT", "GumbelAFT", "GammaAFT"]
)
def test_ages_that_scale_with_a_covariate_and_no_exact_failure(name):
    # Each group looked at at one age, each half of the last's. A law of
    # the log age tightens there for ever: these four do not, as the share
    # of a law that is not on the log age changes as it does
    x, n = [4, 4, 2, 2, 1, 1, 1], [1, 9, 3, 7, 9, 1, 1]
    c = [-1, 1, -1, 1, -1, 1, 1]
    Z = np.array([0.0, 0, 1, 1, 2, 2, 0])[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, name).fit(x, Z, c=c, n=n)
    assert model.maximum in PASSED_CHECKS
    if name == "NormalAFT":
        np.testing.assert_allclose(
            model.params, [10.90, 5.152, 1.430], rtol=1e-3
        )
        assert model.neg_ll() == pytest.approx(12.64647, abs=5e-6)
    with pytest.raises(NoFiniteMaximumError, match="together separate"):
        sp.WeibullAFT.fit(x, Z, c=c, n=n)
    # with a failure at a known age the law tightens on it
    c[0] = c[2] = c[4] = 0
    c[1] = c[3] = c[5] = c[6] = 1
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        getattr(sp, name).fit(x, Z, c=c, n=n)


@pytest.mark.parametrize("name", ["NormalAFT", "LogisticAFT", "GumbelAFT"])
def test_ages_below_0_are_left_to_the_fit(name):
    # A longer life takes them further from 0, on the other side of it
    x, c = [-3.0, 1.0, 2.0, 4.0, 3.0, 5.0], [0, 0, 0, 0, 1, 1]
    Z = np.array([0.0, 0, 0, 0, 1, 1])[:, None]

    def answer(x):
        data = SurpyvalData(x, c, group_and_sort=False)
        return _no_maximum.refuse_no_maximum(
            getattr(sp, name),
            kinds.ACCELERATED_FAILURE_TIME,
            data,
            Z,
            {},
            {"coef_0": 0},
            True,
            None,
        )

    assert answer(x) == _no_maximum.Answer()
    x[0] = 3.0
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows"):
        answer(x)


def test_a_failure_at_0_holds_its_groups_coefficient():
    # An age of 0 stays where it is as the lives grow, but its density
    # falls: the group has a best coefficient, and was refused for having
    # none
    x, c = np.array([-1.0, 2.0, 4.0, 0.0, 5.0]), [0, 0, 0, 0, 1]
    Z = np.array([0.0, 0, 0, 1, 1])[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.NormalAFT.fit(x, Z, c=c)
    assert model.maximum in PASSED_CHECKS

    def neg_ll(p):
        mu, sigma, gamma = p[0], np.exp(p[1]), p[2]
        z = (x * np.exp(gamma * Z[:, 0]) - mu) / sigma
        out = np.sum(z[:4] ** 2) / 2 + 4 * (p[1] + np.log(2 * np.pi) / 2)
        return out - gamma - log_ndtr(-z[4])

    best = minimize(neg_ll, [1.0, 0.5, 0.0], tol=1e-10)
    assert model.neg_ll() == pytest.approx(best.fun, rel=1e-9)


def test_a_covariate_far_out_is_not_taken_for_one_that_separates():
    # The linear programme misses the unit running at 3 by 1e-9 of the
    # covariate's spread. There is a maximum, at a shape of 5.469
    x, c = [1, 2, 3, 1], [0, 0, 1, 1]
    Z = np.array([[0.0], [1.0], [1.0], [1e9]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullPH.fit(x, Z, c=c)
    assert model.maximum != "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.WeibullPH.fit(x[:3], Z[:3], c=c[:3])
    assert model.maximum in PASSED_CHECKS
    np.testing.assert_allclose(model.params, [1, 5.469, -6.112], rtol=1e-3)


def test_failures_a_hair_apart_are_at_two_ages():
    Z = [[0.0], [0.0], [1.0]]
    with pytest.raises(NoFiniteMaximumError, match="one law reproduce"):
        sp.WeibullPH.fit([1, 1, 3], Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullPH.fit([1, 1.0000001, 3], Z)
    assert model.maximum != "no finite maximum"


def test_a_unit_running_at_0_says_nothing():
    # (at a covariate of its own, which nothing else tells of)
    x, c = [1, 2, 3, 4, 0], [0, 0, 0, 0, 1]
    Z = np.array([[0.0, 0], [1, 0], [1, 0], [0, 0], [0, 1]])
    fit = sp.WeibullPH.fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit(x, Z, c=c)
        without = fit(x[:4], Z[:4, :1], c=c[:4])
    np.testing.assert_allclose(model.params[:3], without.params, rtol=1e-6)


# -- the proof is in exact arithmetic -----------------------------------------


def test_a_number_is_the_decimal_it_was_written_as():
    # Every failure has Z1 + Z2 = 0.3 (0.1 + 0.2 is not 0.3 in doubles),
    # and the running unit more
    x, c = [3.0, 5.0, 4.0, 6.0, 2.0], [0, 0, 0, 0, 1]
    Z = np.array(
        [[0.1, 0.2], [0.2, 0.1], [0.3, 0.0], [0.05, 0.25], [0.3, 0.3]]
    )
    with pytest.raises(NoFiniteMaximumError, match="'coef_0', 'coef_1' grow"):
        sp.WeibullPH.fit(x, Z, c=c)
    # one of them off by 1e-10: there is a maximum, however far out, and
    # nothing is refused
    Z[2, 1] = 1e-10
    data = SurpyvalData(x, c, group_and_sort=False)
    _no_maximum.refuse_no_maximum(
        sp.WeibullPH,
        kinds.PROPORTIONAL_HAZARD,
        data,
        Z,
        {},
        {"coef_0": 0, "coef_1": 1},
        True,
        None,
    )


def test_a_sum_of_logs_is_known_to_be_0_exactly():
    one, minus = Fraction(1), Fraction(-1)
    two, four, eight = Fraction(2), Fraction(4), Fraction(8)
    assert no_maximum_proof._sign({}) == 0
    assert no_maximum_proof._sign({two: one, four: Fraction(-1, 2)}) == 0
    assert no_maximum_proof._sign({two: one, four: one, eight: minus}) == 0
    assert no_maximum_proof._sign({two: one, four: minus}) == -1
    near = Fraction(4) + Fraction(1, 10**17)
    assert no_maximum_proof._sign({two: two, near: minus}) is None


# -- who else fits a regression -----------------------------------------------


def test_a_bootstrap_keeps_its_refits_with_no_maximum():
    # A group with two failures: a resample can have none
    x, Z, c = _suppliers()
    third = np.flatnonzero(Z[:, 1] == 1)
    x[third[:2]], c[third[:2]] = [500.0, 700.0], 0
    model = sp.WeibullPH.fit(x, Z, c=c)
    with pytest.warns(UserWarning, match="no finite maximum"):
        lower, upper = model.param_cb(
            "coef_1", method="bootstrap", n_boot=40, random_state=1
        )
    # at its limit
    assert lower == -np.inf and np.isfinite(upper)


def test_a_caller_that_reads_maximum_is_given_the_model():
    x, Z, c = _suppliers()
    with quiet_maximum_warnings():
        model = sp.WeibullPH.fit(x, Z, c=c)
    assert model.maximum == "no finite maximum"
    with fit_anyway(), pytest.warns(UserWarning, match="No fin"):
        model = sp.WeibullPH.fit(x, Z, c=c)
    assert model.maximum == "no finite maximum"


def test_a_coverage_check_counts_its_refits_with_no_maximum():
    # Simulated data in which the small group has no failure: fitted all the
    # same and counted, as a user's bound on them would be read
    rng = np.random.default_rng(3)
    Z = np.repeat([[0.0], [1.0]], [20, 5], axis=0)
    x = np.round(10 * rng.weibull(1.5, 25) * np.exp(Z[:, 0]) + 1, 1)
    c = (x > 14).astype(int)
    x = np.minimum(x, 14.0)
    model = sp.WeibullPH.fit(x, Z, c=c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = model.coverage_check(
            on="param", x="coef_0", n_sim=30, random_state=2
        )
    assert found.unverified > 0 and found.failed == 0


def test_a_time_varying_fit_is_refused():
    # Units 5 to 8 never failed, whatever their covariate was before
    xl = np.array([0.0, 0, 0, 0, 0, 0, 0, 0, 2])
    xr = np.array([3.0, 5, 7, 4, 6, 6, 6, 2, 8])
    i = np.array([1, 2, 3, 4, 5, 6, 7, 8, 8])
    c = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
    Z = np.array([0.0, 0, 0, 0, 1, 1, 1, 0, 1])[:, None]
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' grows"):
        sp.WeibullPH.fit_tvc(i, xl, xr, c, Z)


def test_a_fit_with_a_prior_or_a_penalty_is_not_refused():
    x, Z, c = _suppliers()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = sp.penalty_path(sp.WeibullPH.fit, x, Z, c=c, n_penalties=3)
        chosen = sp.stability_selection(
            sp.WeibullPH.fit,
            x,
            Z,
            c=c,
            q=1,
            pfer=1.0,
            n_subsamples=4,
            n_penalties=5,
            random_state=1,
        )
        posterior = sp.WeibullPH.fit_bayes(x, Z, c=c)
    assert len(path.models) == 3
    assert chosen is not None
    assert np.all(np.isfinite(posterior.sf([500.0], [[0.0, 1.0]])))


# -- the other families: the covariates of one parameter ----------------------


@pytest.mark.parametrize(
    "name, life",
    [
        ("WeibullDistributional", "alpha"),
        ("GammaDistributional", "alpha"),
        ("NormalDistributional", "mu"),
        ("LogNormalMixtureCure", "mu"),
        ("WeibullPromotionTimeCure", "theta"),
        ("WeibullZeroInflated", "alpha"),
        ("WeibullFrailty", None),
        ("GammaFrailty", None),
    ],
)
def test_the_other_families_refuse_a_group_with_no_failure(name, life):
    x, Z, c = _suppliers()
    options = {}
    if name.endswith("Frailty"):
        options["groups"] = np.arange(60) % 12
    if name.endswith("ZeroInflated"):
        x[[0, 25]], c[[0, 25]] = 0.0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError) as info:
            getattr(sp, name).fit(x, Z, c=c, **options)
    named = "coef_1" if life is None else f"{life}_coef_1"
    assert f"'{named}'" in str(info.value)


def test_a_share_whose_covariate_separates_is_refused():
    # Every unit dead on arrival came from the second plant, and no other
    # unit of that plant is in the data
    rng = np.random.default_rng(5)
    x = np.round(10 * rng.weibull(1.5, 40) + 0.1, 1)
    plant = np.repeat([0.0, 1.0], [32, 8])
    x[plant == 1] = 0.0
    with pytest.raises(NoFiniteMaximumError, match="'f0_coef_0' grows"):
        sp.WeibullZeroInflated.fit(
            x, plant, covariates={"f0": [0], "alpha": []}
        )
    # With one that worked there, and one dead on arrival from the first,
    # there is a maximum: each plant's own share
    x[-1], x[0] = 6.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.WeibullZeroInflated.fit(
            x, plant, covariates={"f0": [0], "alpha": []}
        )
    assert model.maximum in PASSED_CHECKS
    share = np.asarray(model.parameters_at([[0.0], [1.0]]))[:, -1]
    np.testing.assert_allclose(share, [1 / 32, 7 / 8], atol=1e-5)


@pytest.mark.parametrize("dist", ["WeibullPH", "LogNormalAFT"])
@pytest.mark.parametrize("running", [False, True])
def test_none_is_called_running_where_every_unit_failed(dist, running):
    """A group in which all were found failed, with exact failures in the
    other: no unit is running, that the covariate could set apart."""
    c = [-1, -1, -1, 0, 0, 0] + [1] * running
    x = [1, 2, 3, 4, 6, 7] + [9] * running
    Z = np.array([1, 1, 1, 0, 0, 0] + [0] * running)[:, None]
    with pytest.raises(NoFiniteMaximumError) as info:
        getattr(sp, dist).fit(x, Z=Z, c=c)
    said = str(info.value)
    # (the one that runs in the other group is not what is separated)
    assert "from the units still running" not in said
    assert "every unit of a group was found failed" in said


@pytest.mark.parametrize("running", [False, True])
def test_ranges_with_one_age_in_each_name_none_running(running):
    """Every unit failed in a range, and one age for each group lies in all of
    its ranges: nothing is separated from a unit still running."""
    x, c = [[1, 3], [2, 5], [4, 7], [6, 9]], [2, 2, 2, 2]
    if running:
        x[0], c[0] = [2, 2], 1
    lives = sp.AcceleratedLife(sp.Weibull, sp.life_models.Power)
    for fitter in (sp.WeibullPH, sp.LogNormalAFT, lives):
        with pytest.raises(NoFiniteMaximumError) as info:
            fitter.fit(x=x, Z=np.array([[1.0], [1], [2], [2]]), c=c)
        said = str(info.value)
        assert ("still running" in said) == running
        assert ("lies in the range in which each unit" in said) != running


def test_the_advice_where_all_units_of_a_stress_were_found_failed():
    lives = sp.AcceleratedLife(sp.Weibull, sp.life_models.Power)
    Z = np.array([1.0, 1, 1, 2, 2, 2])[:, None]
    with pytest.raises(NoFiniteMaximumError, match="Give an age at which"):
        lives.fit(x=[1, 2, 3, 4, 6, 7], Z=Z, c=[-1, -1, -1, 0, 0, 0])


def test_ranges_that_start_with_their_window_are_said_to_be_open():
    """A law that gathers before a unit entered gives all its chance to the
    range that starts there: the one age need not lie in that range."""
    lives = sp.AcceleratedLife(sp.Weibull, sp.life_models.Power)
    shares = "counting a range as open at an end that it shares with its"
    # An age at stress 2 is 7 or below, under the line from 7.2 up at stress 1
    # to 8.9 up at stress 3
    moving = {
        "x": [[5.5, 8.3], [4.2, 7], [8.9, 11.2], [7.2, 13.7]],
        "Z": np.array([[2.0], [2], [3], [1]]),
        "tl": [5.5, 2.9, 8.9, 7.2],
    }
    with pytest.raises(NoFiniteMaximumError, match=shares) as info:
        lives.fit(**moving, c=[2] * 4)
    assert "one age, moving with the stresses" in str(info.value)
    # ... and one age for all, between 1 and 2, with two failures after 4
    one = {"x": [[4, 6], [1, 2], [4, 6]], "Z": np.array([[0.0], [1], [2]])}
    with pytest.raises(NoFiniteMaximumError, match=shares) as info:
        sp.WeibullPH.fit(**one, c=[2] * 3, tl=[4, 0.5, 4])
    assert "between 1 and 2" in str(info.value)
    # Without a window nothing is counted as open
    with pytest.raises(NoFiniteMaximumError) as info:
        sp.WeibullPH.fit(x=[[1, 6], [1, 2], [1, 6]], Z=one["Z"], c=[2] * 3)
    assert "window" not in str(info.value)


def _said(fitter, **data):
    with pytest.raises(NoFiniteMaximumError) as info:
        fitter.fit(**data)
    return str(info.value)


def test_a_group_found_failed_is_not_separated_from_running_units():
    """All of group 1 were found failed. Group 0 has failures and a unit still
    running, which nothing moves: the reason named that one."""
    Z = np.array([1.0, 1, 1, 0, 0, 0, 0])[:, None]
    c = [-1, -1, -1, 0, 0, 0, 1]
    said = _said(sp.WeibullPH, x=[1, 2, 3, 4, 6, 7, 9], Z=Z, c=c)
    assert "every unit of a group was found failed" in said
    assert "still running" not in said
    # ... and where nothing failed in group 1 it is the reason
    said = _said(sp.WeibullPH, x=[1, 2, 3, 4, 6, 7, 9], Z=Z, c=[1] * 3 + c[3:])
    assert "separates the failures from the units still running" in said


def test_a_failure_whose_range_ends_with_its_window_is_not_running():
    """Known to have failed after 3 and before its window closed at 8: the
    likelihood gains as it lives longer, but it did fail."""
    Z = np.array([1.0, 1, 0, 0, 0])[:, None]
    x = [[3, 8], [4, 8], [2, 2], [5, 5], [6, 6]]
    said = _said(sp.WeibullPH, x=x, Z=Z, c=[2, 2, 0, 0, 0], tr=[8] * 5)
    assert "coefficient of 'coef_0' grows without bound" in said
    assert "still running" not in said and "found failed" not in said
    # ... and with nothing else in the data
    said = _said(sp.WeibullPH, x=x[:2], Z=[[0.0], [1.0]], c=[2, 2], tr=[8, 8])
    assert "no unit failed" not in said
    assert "no unit is known to have failed" in said and "(tl, tr)" in said


def test_a_running_unit_and_a_range_open_at_its_window():
    """The one unit still running lived past 7, the ranges lie before it; that
    from 2 to 6 fills its window and says nothing."""
    x = [[2, 6], [5, 9], [7, 7]]
    Z = np.array([[0.0], [1], [1]])
    said = _said(
        sp.WeibullPH, x=x, Z=Z, c=[2, 2, 1], tl=[2, 1, 1], tr=[6, 30, 30]
    )
    assert "counting a range as open at an end that it shares" in said

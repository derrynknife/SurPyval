"""Rows in one order are not a reason for a copula's likelihood to have no
finite maximum; rows on the line of a perfect dependence are.

A fit used to say "No finite maximum" wherever the rows seen in both series
were in one order: any two are, in that order or in the other. With their
margins held a row with ``u != v`` makes the likelihood fall to nothing
towards perfect dependence, so such a fit has a maximum. The references here
are likelihoods written out below, in 30 digits.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import norm

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Joe,
    StudentT,
    Vine,
)
from surpyval.multivariate.parametric.copula._perfect import (
    in_one_order,
    one_from_the_other,
)
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

mp = pytest.importorskip("mpmath")

UNIT = sp.Weibull.from_params([1.0, 1.0])
W = sp.Weibull


def fitted(family, u, c=None, margins=None, **kwargs):
    """The fit to rows of probabilities ``u``, and what it warned of."""
    margins = [UNIT] * u.shape[1] if margins is None else margins
    # (data proven to have no maximum are refused otherwise)
    with fit_anyway(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = family.fit(-np.log1p(-u), c=c, margins=margins, **kwargs)
    return model, [str(w.message) for w in caught]


# -- likelihoods of their own: (0, 0), (0, 1), (1, 0) and (1, 1) rows -------
def _clayton(t):
    def cdf(u, v):
        return (u**-t + v**-t - 1) ** (-1 / t)

    def du(u, v):
        return u ** (-t - 1) * (u**-t + v**-t - 1) ** (-1 / t - 1)

    def pdf(u, v):
        base = u**-t + v**-t - 1
        return (1 + t) * (u * v) ** (-t - 1) * base ** (-1 / t - 2)

    return cdf, du, pdf


def _frank(t):
    g = mp.expm1(-t)

    def cdf(u, v):
        return -mp.log1p(mp.expm1(-t * u) * mp.expm1(-t * v) / g) / t

    def du(u, v):
        a, b = mp.expm1(-t * u), mp.expm1(-t * v)
        return mp.exp(-t * u) * b / (g + a * b)

    def pdf(u, v):
        a, b = mp.expm1(-t * u), mp.expm1(-t * v)
        return -t * g * mp.exp(-t * (u + v)) / (g + a * b) ** 2

    return cdf, du, pdf


def log_likelihood(copula, u, c):
    cdf, du, pdf = copula
    total = mp.mpf(0)
    for (a, b), (ca, cb) in zip(u, c):
        a, b = mp.mpf(float(a)), mp.mpf(float(b))
        if ca == cb == 0:
            row = pdf(a, b)
        elif ca == 0:
            row = 1 - du(a, b)
        elif cb == 0:
            row = 1 - du(b, a)
        else:
            row = 1 - a - b + cdf(a, b)
        total += mp.log(row)
    return float(total)


def censored_sample(seed, above=0.2, rows=40):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], rows)
    u = norm.cdf(z)
    return np.minimum(u, above), (u > above).astype(int)


@pytest.mark.parametrize(
    "family, own",
    [(Clayton, _clayton), (Frank, _frank)],
    ids=lambda f: getattr(f, "name", ""),
)
@pytest.mark.parametrize("seed", range(30))
def test_few_rows_in_one_order_have_a_maximum(family, own, seed):
    u, c = censored_sample(seed)
    model, said = fitted(family, u, c)
    assert model.maximum != "no finite maximum", said
    assert not any("No finite maximum" in s for s in said)
    if (c == 0).all(axis=1).sum() == 0 or model.params[0] <= 1e-6:
        return
    with mp.workdps(30):

        def neg(t):
            return -log_likelihood(own(mp.mpf(float(t))), u, c)

        theta = float(model.params[0])
        near = max(0.5, 0.5 * abs(theta))
        low = theta - near if family is Frank else max(theta - near, 1e-3)
        best = minimize_scalar(
            neg, bounds=(low, theta + near), options={"xatol": 1e-5}
        )
        assert neg(theta) <= best.fun + 1e-6
    # ... and the likelihood falls towards perfect dependence
    both = (c == 0).all(axis=1)
    if (np.abs(u[:, 0] - u[:, 1])[both] > 1e-3).any():
        with mp.workdps(4000):
            values = [neg(t) for t in (theta, 300, 1000)]
        assert values[0] < values[1] < values[2]


@pytest.mark.parametrize("seed", range(30))
def test_few_rows_in_one_order_have_a_maximum_gaussian(seed):
    model, said = fitted(Gaussian, *censored_sample(seed))
    assert model.maximum != "no finite maximum", said


def test_the_example_found():
    """40 rows, two of them seen in both series: rho is 0.4646 and the
    log-likelihood there -9.935, against -17.2 at 0.9 and -111 at 0.99."""
    u, c = censored_sample(2, above=0.15)
    assert (c == 0).all(axis=1).sum() == 2
    model, said = fitted(Gaussian, u, c)
    assert model.params[0] == pytest.approx(0.46457, abs=1e-4)
    assert model.maximum not in ("no finite maximum", "unverified")
    assert said == []


@pytest.mark.parametrize(
    "family, param",
    [(Gaussian, 0.7747), (Clayton, 2.204), (Frank, 6.142)],
    ids=["Gaussian", "Clayton", "Frank"],
)
def test_four_rows_in_one_order(family, param):
    u = np.array([[0.2, 0.45], [0.5, 0.6], [0.6, 0.9], [0.9, 0.95]])
    model, said = fitted(family, u)
    assert model.params[0] == pytest.approx(param, abs=1e-3)
    assert model.maximum != "no finite maximum" and said == []


# -- rows on the line ---------------------------------------------------------
@pytest.mark.parametrize(
    "family",
    [Clayton, Gumbel, Joe, Frank, Gaussian, StudentT],
    ids=lambda f: getattr(f, "name", ""),
)
def test_ranks_in_one_order_have_no_maximum(family):
    x = np.array([1.0, 2.0, 4.0, 5.0, 9.0, 11.0])
    data = np.column_stack([x, x**2 + 1])
    with (
        fit_anyway(),
        pytest.warns(UserWarning, match="No finite maximum.*concordant"),
    ):
        model = family.fit(data, margins=[sp.KaplanMeier, sp.KaplanMeier])
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize(
    "family", [Frank, Gaussian], ids=lambda f: getattr(f, "name", "")
)
def test_ranks_in_opposite_orders_have_no_maximum(family):
    x = np.array([1.0, 2.0, 4.0, 5.0, 9.0, 11.0])
    data = np.column_stack([x, 20 - x])
    with (
        fit_anyway(),
        pytest.warns(UserWarning, match="No finite maximum.*discordant"),
    ):
        model = family.fit(data, margins=[sp.KaplanMeier, sp.KaplanMeier])
    assert model.maximum == "no finite maximum"


def test_a_censored_row_can_rule_perfect_dependence_out():
    on_line = np.array([[0.2, 0.2], [0.4, 0.4], [0.7, 0.7]])
    _, said = fitted(Clayton, on_line)
    assert "No finite maximum" in said[0]
    # one more row, seen at 0.1 in the first and not yet at 0.5 in the other
    u = np.vstack([on_line, [0.1, 0.5]])
    c = np.array([[0, 0], [0, 0], [0, 0], [0, 1]])
    model, said = fitted(Clayton, u, c)
    assert model.maximum != "no finite maximum", said
    # ... and one whose rectangle has a part of the line does not
    _, said = fitted(Clayton, np.vstack([on_line, [0.5, 0.1]]), c)
    assert "No finite maximum" in said[0]


def test_a_family_without_perfect_dependence_has_a_maximum():
    u = np.array([[0.2, 0.2], [0.4, 0.4], [0.7, 0.7]])
    model, said = fitted(AMH, u)
    assert model.maximum != "no finite maximum", said


# -- margins fitted with the copula ---------------------------------------
TWO = np.vstack([[[1.0, 2.0], [3.0, 5.0]], np.full((10, 2), 6.0)])
TWO_C = np.array([[0, 0]] * 2 + [[1, 1]] * 10)


@pytest.mark.parametrize(
    "family", [Clayton, Frank, Gaussian], ids=lambda f: getattr(f, "name", "")
)
def test_two_rows_and_free_margins_have_no_maximum(family):
    """Two Weibull margins map any two points onto the line."""
    with pytest.warns(UserWarning, match="margins of these families can map"):
        model = family.fit(TWO, c=TWO_C, margins=[W, W], how="MLE")
    assert model.maximum == "no finite maximum"


def test_free_margins_cannot_pass_a_censored_row():
    x, c = TWO.copy(), TWO_C.copy()
    # (seen at 2, between the two, and not yet at 9 in the other series)
    x[2], c[2] = (2.0, 9.0), (0, 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Clayton.fit(x, c=c, margins=[W, W], how="MLE")
    assert model.maximum != "no finite maximum"
    assert not any("No finite maximum" in str(w.message) for w in caught)


@pytest.mark.parametrize("how", ["IFM", "MLE"])
def test_a_curve_the_margins_do_not_follow_is_only_warned_of(how):
    """``x + 3`` is a function of ``x`` that no two Weibull margins map onto
    the line: a maximum, set by how near they come."""
    x = W.random(30, 10, 2, random_state=0)
    with pytest.warns(UserWarning, match="in the same order in every one"):
        model = Clayton.fit(
            np.column_stack([x, x + 3]), margins=[W, W], how=how
        )
    assert model.maximum != "no finite maximum"


# -- three series -------------------------------------------------------------
def test_a_pair_in_one_order_among_three_series():
    rng = np.random.default_rng(5)
    u = rng.uniform(0.05, 0.95, (12, 3))
    c = np.zeros((12, 3), int)
    c[2:, 0] = 1  # (two rows see series 0)
    for family in (Gaussian, StudentT):
        model, said = fitted(family, u, c)
        assert not any("perfectly" in s for s in said), said
    u[:, 1] = u[:, 0]
    c[:, 1] = c[:, 0]
    model, said = fitted(Gaussian, u, c)
    assert model.maximum == "no finite maximum"
    assert "series 0 and 1" in said[0]


def test_a_vine_with_a_pair_on_the_line():
    rng = np.random.default_rng(6)
    u = rng.uniform(0.05, 0.95, (20, 3))
    u[:, 1] = u[:, 0]
    vine = Vine.from_params(
        [2.0, 0.3, 0.2],
        [UNIT] * 3,
        families=[[Clayton, Gaussian], [Gaussian]],
    ).copula
    model, said = fitted(vine, u)
    assert any("rows" in s and "No finite maximum" in s for s in said) or any(
        "No finite maximum" in s for s in said
    )
    assert model.maximum == "no finite maximum"


# -- the order itself ---------------------------------------------------------
def test_in_one_order_against_every_pair_of_rows():
    rng = np.random.default_rng(7)
    seen = {True: 0, False: 0}
    for _ in range(400):
        n = int(rng.integers(3, 7))
        x = np.cumsum(rng.uniform(0.1, 1, (n, 2)), axis=0)
        c = rng.choice([0, 0, 1, -1], (n, 2))
        c[:2] = 0
        if rng.random() < 0.5:
            x = x[:, [0, 1]] + rng.normal(0, 0.4, x.shape)
        data = MultivariateSurpyvalData(x + 3.0, c=c)
        low = np.where(data.c == -1, -np.inf, data.x)
        high = np.where(data.c == 1, np.inf, data.x)
        out = any(
            high[i, 0] < low[j, 0] and low[i, 1] > high[j, 1]
            for i in range(len(low))
            for j in range(len(low))
        )
        found = in_one_order(1, data)
        assert found == (not out)
        seen[found] += 1
    assert min(seen.values()) > 50


@pytest.mark.parametrize("family", [Gaussian, StudentT], ids=["Gaussian", "t"])
def test_five_rows_of_three_series_two_in_one_order(family):
    """The log-likelihood over the first correlation, the others refitted, is
    0.432 at 0, 2.3152 at 0.79936 and -35.8 at 0.99."""
    u = np.array(
        [
            [0.20, 0.45, 0.70],
            [0.50, 0.60, 0.10],
            [0.60, 0.90, 0.40],
            [0.90, 0.95, 0.80],
            [0.35, 0.50, 0.30],
        ]
    )
    model, said = fitted(family, u)
    assert not any("perfectly" in s for s in said), said
    np.testing.assert_allclose(
        model.params[:3], [0.79936, 0.53305, 0.37984], atol=1e-3
    )
    if family is Gaussian:
        assert model.maximum not in ("no finite maximum", "unverified")
        assert said == []


# -- what the reading of the rule found ---------------------------------------
@pytest.mark.parametrize("how", ["IFM", "MLE"])
@pytest.mark.parametrize(
    "family", [Clayton, Gumbel, Frank], ids=["Clayton", "Gumbel", "Frank"]
)
def test_rare_failures_among_many_units_have_a_maximum(family, how):
    """Every probability is below 1e-6 there, and so is every difference: the
    Clayton's log-likelihood is 56.88 at 5.15, 54.88 at 10.3 and -499.5 at
    515."""
    x = np.array([[100, 170], [220, 260], [300, 480], [410, 430], [500, 500]])
    c = np.array([[0, 0]] * 4 + [[1, 1]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = family.fit(
            x.astype(float),
            c=c,
            n=[1, 1, 1, 1, 10**7],
            margins=[W, W],
            how=how,
        )
    assert model.maximum != "no finite maximum"
    assert not any("No finite maximum" in str(w.message) for w in caught)


@pytest.mark.parametrize("units", [0, 1000, 10**7])
@pytest.mark.parametrize("power", [1.0, 0.5, 1.7])
def test_a_function_of_the_other_is_still_caught(power, units):
    x = W.random(12, 10, 2, random_state=1)
    data = np.column_stack([x, 2 * x**power])
    c, n = np.zeros((12, 2), int), np.ones(12, int)
    if units:
        top = 1.01 * x.max()
        data = np.vstack([data, [top, 2 * top**power]])
        c, n = np.vstack([c, [1, 1]]), np.append(n, units)
    # (data proven to have no maximum may be refused)
    with fit_anyway(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Clayton.fit(data, c=c, n=n, margins=[W, W])
    assert model.maximum == "no finite maximum", [
        str(w.message)[:80] for w in caught
    ]


def test_rows_that_touch_the_line_at_a_corner_are_outweighed():
    """Two rows on the line and one whose rectangle meets it at a corner: the
    log-likelihood is -2.07 at theta = 20, -0.98 at 60 and 0.11 at 180, and
    grows on. With two that touch it does not."""
    exact, inside = [[0.75, 0.75], [0.65, 0.65]], [0.05, 0.1]
    upper = [[0.75, 0.75], [0.65, 0.65], [0.1, 0.55], [0.05, 0.8]]
    lower = [*exact, [0.1, 0.1], inside]

    def fit(n):
        low, high = (-np.log1p(-np.array(a)) for a in (lower, upper))
        c = np.array([[0, 0], [0, 0], [-1, 2], [1, 2]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = Clayton.fit(
                low, c=c, n=n, xl=low, xr=high, margins=[UNIT, UNIT]
            )
        return model.maximum, [str(w.message) for w in caught]

    # (Theorem 1 of docs/proofs/copulas.rst: two rows grow, one falls)
    with pytest.raises(NoFiniteMaximumError, match="without bound"):
        fit([1, 1, 1, 1])
    with fit_anyway():
        assert fit([1, 1, 1, 1])[0] == "no finite maximum"
    assert fit([1, 1, 3, 1])[0] != "no finite maximum"


# -- near the line is not on it ----------------------------------------------
def _sorted_ages():
    return np.sort(np.random.default_rng(20261226).weibull(1.5, 8) * 10)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("family", [Clayton, Frank])
@pytest.mark.parametrize("off", [3e-11, 3e-7])
def test_a_row_just_off_the_line_of_held_margins(family, off):
    """The margins are held, so one row that is off the line, however little,
    makes the likelihood fall to nothing at the end: there is a maximum."""
    x = _sorted_ages()
    y = x.copy()
    y[3] *= 1 + off
    model = family.fit(np.c_[x, y], margins=[W, W])
    assert model.maximum != "no finite maximum"
    assert model.maximum_exists is True


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("sign", [1, -1])
def test_margins_that_only_their_accuracy_keeps_off_the_line(sign):
    """One series is the other as its law goes along with: the likeliest
    margins put every row on the line, and those found nearly."""
    x = _sorted_ages()
    LN = sp.LogNormal
    y = 3.7 * x ** (0.6 * sign)
    with fit_anyway():
        model = Frank.fit(np.c_[x, y], margins=[LN, LN])
        assert model.maximum == "no finite maximum"
        # laws of two kinds do not go along with it
        model = Frank.fit(np.c_[x, y], margins=[LN, W])
    assert model.maximum != "no finite maximum"


@pytest.mark.parametrize(
    "change, sign, same",
    [
        (lambda x: x / 3, 1, True),
        (lambda x: 2 * x**1.7, 1, True),
        (lambda x: 2 * x**-1.7, -1, True),
        (lambda x: 2 * x**-1.7, 1, False),
        (lambda x: x + 1, 1, False),
        (lambda x: x * (1 + 1e-12 * (x > 5)), 1, False),
    ],
)
def test_one_series_from_the_other(change, sign, same):
    x = _sorted_ages()
    data = MultivariateSurpyvalData(np.c_[x, change(x)])
    models = [sp.LogNormal.from_params([1, 1])] * 2
    assert one_from_the_other(sign, models, data, 0, 1) is same
    # and only a law with two like tails is turned over
    models = [W.from_params([1, 1])] * 2
    found = one_from_the_other(sign, models, data, 0, 1)
    assert found is (same and sign > 0)


@pytest.mark.parametrize(
    "law", [sp.Gamma, sp.Exponential, sp.Rayleigh, sp.ExpoWeibull]
)
def test_laws_that_a_factor_moves(law):
    """In other units the likeliest margin of one series is the other's; a
    power is the same for the laws that it moves too."""
    x = _sorted_ages()
    models = [law.fit(x)] * 2
    for y, same in (
        (x * 2.54, True),
        (x * 2.54 * (1 + 1e-11 * (x > 5)), False),
        (3 * x**1.7, law is sp.ExpoWeibull),
    ):
        data = MultivariateSurpyvalData(np.c_[x, y])
        assert one_from_the_other(1, models, data, 0, 1) is same


LN = sp.LogNormal
NEAR = "nearly determine each other"


def _rounded_units(noise, sign=1, n=60):
    rng = np.random.default_rng(20261227)
    x = np.exp(2 + 0.5 * rng.normal(size=n))
    return x, 2 * x**sign * (1 + noise * rng.normal(size=n))


@pytest.mark.parametrize("noise", [1e-12, 1e-9, 1e-7])
@pytest.mark.parametrize(
    "family, sign",
    [(Clayton, 1), (Gumbel, 1), (Joe, 1), (Frank, -1), (Gaussian, 1)]
    + [(Gaussian, -1)],
)
def test_series_that_nearly_determine_each_other(family, sign, noise):
    """The fit warns that its parameter says little, and its warning, its
    label and ``maximum_exists`` agree: there is a highest point."""
    x, y = _rounded_units(noise, sign)
    model, said = _caught(family, np.c_[x, y], [LN, LN])
    assert model.maximum != "no finite maximum"
    assert model.maximum_exists is True
    (text,) = said
    assert NEAR in text and "has a highest point" in text
    assert "model that relationship directly" in text
    assert "may have no maximum" not in text
    assert ("not a verified maximum" in text) is (
        model.maximum == "unverified"
    )
    assert ("add up to 1" in text) is (sign < 0)


def _caught(family, x, margins):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = family.fit(x, margins=margins)
    return model, [str(w.message) for w in caught]


def test_more_series_that_nearly_determine_each_other():
    x, y = _rounded_units(1e-9)
    z = np.random.default_rng(5).permutation(x)
    for third, near in ((2 * y, True), (z, False)):
        model, said = _caught(Clayton, np.c_[x, y, third], [LN] * 3)
        assert model.maximum_exists is True
        assert any(NEAR in text for text in said) is near
        assert not any("may have no maximum" in text for text in said)
    # (the correlation matrix is too close to a singular one to tell)
    model, said = _caught(Gaussian, np.c_[x, y, z], [LN] * 3)
    assert model.maximum == "no finite maximum"
    assert "model that relationship directly" in said[0]
    model, said = _caught(Vine, np.c_[x, y, z], [LN] * 3)
    assert any(NEAR in text for text in said)


def test_series_that_do_not_are_not_told_so():
    x, y = _rounded_units(1e-2)
    assert not any(
        NEAR in text for text in _caught(Clayton, np.c_[x, y], [LN, LN])[1]
    )
    # held margins of other data: how near the rows are is their own
    x, y = _rounded_units(1e-9)
    known = LN.from_params([2.0, 0.5]), LN.from_params([2 + np.log(2), 0.5])
    assert not any(
        NEAR in text for text in _caught(Clayton, np.c_[x, y], known)[1]
    )

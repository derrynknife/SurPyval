"""Units that entered late under a log-logistic law whose shape is held: a
unit running at ``l`` fails by ``x`` with a chance of no more than ``1 - (l /
x)**beta``. Where more did there is no maximum, and the fits gave a scale of
1e-22 with "not proven" and no warning, or "verified".
"""

import warnings

import numpy as np
import pytest

from surpyval import AFT, PO, LogLogistic, Weibull
from surpyval.univariate.regression._held_logistic import _powers, _sign
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.surpyval_data import SurpyvalData

FITS = {"PO": PO(LogLogistic), "AFT": AFT(LogLogistic)}
#: Two groups that entered late, 1 in 3 and 1 in 2 of which failed.
LATE = {
    "x": [5, 5, 5, 8, 8, 8, 8],
    "c": [-1, 1, 1, -1, -1, 1, 1],
    "tl": [2, 2, 2, 3, 3, 3, 3],
    "Z": [0, 0, 0, 1, 1, 1, 1],
}
#: Others: 1 in 2 and 2 in 5.
MORE = {
    "x": [5, 5, 8, 8],
    "c": [-1, 1, -1, 1],
    "n": [3, 3, 2, 3],
    "tl": [2.3, 2.3, 2.5, 2.5],
    "Z": [0, 0, 1, 1],
}


def _log_likelihood(data, beta, u):
    """Of the two groups, with ``u`` for each: ``S(x) = u / (u +
    x**beta)``."""
    x, tl, Z = (np.asarray(data[k], dtype=float) for k in ("x", "tl", "Z"))
    c, n = np.asarray(data["c"]), np.asarray(data.get("n", 1.0))
    u = np.asarray(u, dtype=float)[Z.astype(int)]
    kept = (u + tl**beta) / (u + x**beta)
    return float(np.sum(n * np.log(np.where(c == 1, kept, 1 - kept))))


@pytest.mark.parametrize("name", FITS)
@pytest.mark.parametrize(
    "data, beta", [(LATE, 0.3), (MORE, 0.4)], ids=["late", "more"]
)
def test_more_failures_than_the_law_lets_are_refused(name, data, beta):
    fit = FITS[name].fit
    with pytest.raises(NoFiniteMaximumError) as err:
        fit(**data, fixed={"beta": beta})
    said = str(err.value)
    assert f"no more than 1 - (l / x)**{beta:g} fail by the age x" in said
    assert "as every life shrinks without end" in said
    assert "Leave beta free, or hold it at a larger value" in said
    # by hand: the likelihood rises as either group's u falls, all the way
    for other in (1e-9, 1.0, 50.0):
        for pair in (lambda u: (u, other), lambda u: (other, u)):
            at = [
                _log_likelihood(data, beta, pair(u))
                for u in np.geomspace(100, 1e-6, 60)
            ]
            assert np.all(np.diff(at) > 0)
    # both ways out that it names
    for fixed in ({"beta": 3.0}, None):
        if fixed is None and data is LATE:
            continue  # (shares alone: many shapes fit equally well)
        if fixed is None:
            with pytest.raises(NoFiniteMaximumError, match="No single best"):
                fit(**data)
            continue
        model = fit(**data, fixed=fixed)
        assert model.maximum in ("verified", "not proven")
        assert model.params[0] > 1
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert fit(**data, fixed={"beta": beta}).params[0] < 1e-3


@pytest.mark.parametrize("name", FITS)
def test_the_limit_is_where_the_law_says(name):
    """One group of 10, entered at 2 and looked at at 8: with the shape held
    at 0.5 at most half can fail."""
    fit = FITS[name].fit
    data = {"x": [8, 8], "c": [-1, 1], "tl": [2, 2], "Z": [0, 0]}
    rest = {"x": [4, 4], "c": [-1, 1], "tl": [0, 0], "Z": [1, 1]}

    def of(failed, running):
        both = {k: data[k] + rest[k] for k in data}
        return fit(**both, n=[failed, running, 3, 2], fixed={"beta": 0.5})

    model = of(4, 6)
    assert model.maximum in ("verified", "not proven")
    given = model.ff(8, [0]) - model.ff(2, [0])
    np.testing.assert_allclose(given / model.sf(2, [0]), 0.4, atol=1e-5)
    # the second group, watched from the start, stays where it is: the
    # coefficient takes the first one on
    with pytest.raises(NoFiniteMaximumError, match="coefficient of 'coef_0'"):
        of(6, 4)


@pytest.mark.parametrize("name", FITS)
def test_failures_at_known_ages_and_windows_count_too(name):
    """A failure at ``x`` of a unit that entered at ``l`` is the likelier the
    shorter lives are if ``x**beta < 2 l**beta``, and so is one known of
    because it failed by ``r``, within which the law can place it."""
    fit = FITS[name].fit
    x, tl = np.array([3.0, 4.0, 5.0, 4.5]), np.array([2.0, 2.5, 3.0, 3.0])
    c, Z = [0, 0, 0, -1], [0, 1, 0, 1]
    data = {"x": x, "c": c, "tl": tl, "Z": Z}
    with pytest.raises(NoFiniteMaximumError, match="every life shrinks"):
        fit(**data, fixed={"beta": 0.5})
    # With three units still running far on in each group there is a maximum:
    # at u = 0 each adds 1 / sqrt(2) - 1 / sqrt(90) = 0.60 to the slope, and
    # the failures of the two groups take 0.76 and 0.84 from it
    data = {
        "x": [*x, 90.0, 90.0],
        "c": [*c, 1, 1],
        "tl": [*tl, 2.0, 2.0],
        "Z": [*Z, 0, 1],
        "n": [1, 1, 1, 1, 3, 3],
    }
    model = fit(**data, fixed={"beta": 0.5})
    assert model.maximum in ("verified", "not proven")


def test_the_powers_are_those_of_the_likelihood():
    """``sum(s log(u + c))`` is the log-likelihood but for a constant."""
    x = [4.0, 6.0, 5.0, [3.0, 7.0], 2.5, 6.0]
    c = [0, 1, -1, 2, 0, -1]
    tl = [1.0, 2.0, 2.0, 1.5, 0.0, 0.0]
    tr = [np.inf, np.inf, 9.0, 8.0, 6.0, np.inf]
    data = SurpyvalData(x, c, tl=tl, tr=tr, group_and_sort=False)
    beta = 0.7
    powers, s = _powers(data, beta)
    unit = 9.0  # (the largest age, which the ages are divided by)
    given = []
    for u in (0.02, 0.4, 3.0):
        alpha = unit * u ** (1 / beta)
        law = LogLogistic.from_params([alpha, beta])
        total = 0.0
        for xi, ci, a, b in zip(x, c, tl, tr):
            window = law.sf(a) - (law.sf(b) if np.isfinite(b) else 0.0)
            if ci == 0:
                value = law.df(xi)
            elif ci == 2:
                value = law.sf(xi[0]) - law.sf(xi[1])
            else:
                value = law.sf(xi) - (law.sf(b) if np.isfinite(b) else 0.0)
                value = value if ci == 1 else window - value
            total += float(np.log(np.squeeze(value / window)))
        given.append(total - np.sum(s * np.log(u + powers)))
    assert np.ptp(given) < 1e-9


def test_the_sign_of_the_slope():
    """Against its values at many ``u``; and 0 where it changes, however
    little."""
    rng = np.random.default_rng(20261225)
    u = np.geomspace(1e-9, 1e9, 4000)
    found = []
    for _ in range(400):
        c = np.round(rng.uniform(0, 3, 5), 1)
        s = rng.integers(-4, 5, 5).astype(float)
        with np.errstate(divide="ignore"):
            slope = (s / (u[:, None] + c)).sum(axis=1)
        size = (np.abs(s) / (u[:, None] + c)).sum(axis=1)
        sign = _sign(c, s)
        found.append(sign)
        if sign:
            assert np.all(sign * slope > -1e-12 * size)
        elif size.any():
            near = np.abs(slope) < 1e-3 * size
            assert near.any() or (slope.min() < 0 < slope.max())
    assert min(found.count(1), found.count(-1), found.count(0)) > 50
    # 1 / (u + 1) - 1.5 / (u + 1.5) is 0 at 0 and below it elsewhere
    assert _sign(np.array([1.0, 1.5]), np.array([1.0, -1.5])) == 0
    assert _sign(np.array([1.0, 1.5]), np.array([1.0, -1.51])) == -1
    assert _sign(np.array([1.0, 1.5]), np.array([1.0, -1.49])) == 0


def test_no_other_law_is_asked():
    """Of the units still running a Weibull with the shape held lets any
    share fail: there is a best fit."""
    model = AFT(Weibull).fit(**LATE, fixed={"beta": 0.3})
    assert model.maximum in ("verified", "not proven")

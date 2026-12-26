"""Where Aalen's least-squares fit at each event time stops, and what it is,
do not depend on the units, the origin or the coding of a covariate.

It stops at the first event time at which the units at risk cannot tell the
covariates apart. That was read from the rank of ``X'YX`` as given. With a
covariate of 10,000 and more, a date in days or a length in nanometres, its
entries differ so much in size that every matrix looked singular:
``AalenAdditive`` stopped at time 0 and predicted nan, and ``CoxAalen``
refused the data. With one arm of a trial gone and the arms coded by a
z-score, rounding made a singular matrix look regular, and the fit went on.
"""

import math
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from surpyval import AalenAdditive, AdditiveHazards, CoxAalen
from surpyval.diagnostics.odds_additive import aalen_cumulative_coefficients
from surpyval.tests.univariate.regression.test_aalen_exact import exact_fit
from surpyval.univariate.regression.proportional_hazards._curve_variance import (  # noqa: E501
    survival_bounds,
)
from surpyval.univariate.regression.proportional_hazards.diagnostics import (
    _risk_set_means,
)
from surpyval.utils.ipcw import censoring_factors
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: A covariate ``z`` of about 1 in other units, or from another origin.
CHANGES = {
    "as it is": lambda z: z,
    "10,000 more": lambda z: z + 1e4,
    "a date in days": lambda z: np.round(100 * z) + 738_000,
    "a year to a tenth": lambda z: np.round(2000 + 0.1 * z, 1),
    "1e8 times": lambda z: 1e8 * z,
    "1e-8 times": lambda z: 1e-8 * z,
    "a millionth apart": lambda z: 1.7 + 1e-6 * np.round(z, 1),
}


def _sample(seed, size=None):
    r = np.random.default_rng([2026, 12, seed])
    n = int(r.integers(6, 30)) if size is None else size
    z = r.normal(size=n)
    arm = (r.random(n) < 0.4).astype(float)
    tl = np.where(r.random(n) < 0.4, np.round(r.uniform(0, 1, n), 1), 0.0)
    x = np.round(tl + r.exponential(1 / (0.3 + 0.3 * arm)) + 0.1, 1)
    c = (r.random(n) < 0.3).astype(int)
    c[np.argmin(x)] = 0
    return x, c, tl, z, arm, r


def _hazards(times, B, tl, x, Z):
    """The cumulative hazard at each time of the units at risk there."""
    for t, row in zip(times, B):
        for i in np.flatnonzero((tl < t) & (x >= t)):
            z = [Fraction(float(v)) for v in Z[i]]
            yield t, i, float(row[0] + sum(b * v for b, v in zip(row[1:], z)))


@pytest.mark.filterwarnings(
    "ignore:.*stopped at", "ignore:.*effective sample size"
)
@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("change", CHANGES)
def test_the_fit_is_the_one_in_fractions_in_any_units(change, beside):
    """Alone, and ``beside`` an arm coded 0 and 1, with weights in every
    third sample."""
    stops = 0
    for seed in range(40):
        x, c, tl, z, arm, r = _sample(seed)
        Z = CHANGES[change](z)[:, None]
        if beside:
            Z = np.c_[Z, arm]
            if np.ptp(arm) == 0:
                continue
        w = np.round(r.uniform(0.5, 2, len(x)), 2) if seed % 3 == 0 else None
        ones = np.ones(len(x))
        times, B = exact_fit(x, c, tl, Z, ones if w is None else w)
        model = AalenAdditive.fit(x, Z, c=c, tl=tl, w=w)
        assert not model.aliased.size
        assert_allclose(model.x, times)
        k = {t: j for j, t in enumerate(times)}
        for t, i, H in _hazards(times, B, tl, x, Z):
            row = model._design(np.r_[1.0, Z[i]][None, :])[0]
            got = model._curves()[0][k[t]] @ row
            assert_allclose(got, H, rtol=1e-7, atol=1e-7)
        stops += len(times) < len(np.unique(x[c == 0]))
    assert stops >= 10


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("late", [False, True])
def test_an_arm_that_is_gone_is_seen_however_it_is_coded(late):
    """Two arms of 1,500 units in all. The fit goes on to the last event
    that has units of both at risk: with z-scores it went on past it in 1 to
    3 samples of 10, by up to hundreds of events."""
    for seed in range(10):
        x, c, tl, _, arm, _ = _sample(seed, 1500)
        x = x + np.linspace(0, 0.04, x.size)  # (few ties)
        tl = tl if late else None
        last = min(x[arm == 0].max(), x[arm == 1].max())
        used = x[(c == 0) & (x <= last)]
        for code in (
            arm,
            (arm - arm.mean()) / arm.std(),
            0.1 + 0.6 * arm,
            1e4 + arm / 3,
        ):
            assert AalenAdditive.fit(x, code, c=c, tl=tl).x[-1] == used.max()


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_an_arm_of_three_that_is_gone_is_seen():
    """As two columns that are both nought point something for the first."""
    for seed in range(10):
        x, c, _, z, _, _ = _sample(seed, 900)
        x = x + np.linspace(0, 0.04, x.size)
        arm = np.digitize(z, [-0.5, 0.5])
        Z = np.c_[arm == 1, arm == 2].astype(float)
        last = min(x[arm == k].max() for k in range(3))
        used = x[(c == 0) & (x <= last)]
        for code in (Z, (Z - Z.mean(0)) / Z.std(0), Z @ [[1, 0.3], [0.7, 1]]):
            assert AalenAdditive.fit(x, code, c=c).x[-1] == used.max()


FAR = ["10,000 more", "a date in days", "1e8 times", "1e-8 times"]


def _far(z, change):
    """``z``, and a multiple of it in other units."""
    return (np.round(z, 2), CHANGES[change](np.round(z, 2)))


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("change", FAR)
@pytest.mark.parametrize("how", ["plain", "weighted", "penalised"])
def test_bounds_and_tests_do_not_depend_on_the_units(change, how):
    x, c, tl, z, arm, r = _sample(3, 150)
    options = {
        "plain": {},
        "weighted": {"w": np.round(r.uniform(0.5, 2, 150), 2)},
        "penalised": {"penalizer": 0.5},
    }[how]
    fits, rows = [], []
    for v in _far(z, change):
        Z = np.c_[v, arm]
        fits.append(AalenAdditive.fit(x, Z, c=c, tl=tl, **options))
        rows.append(Z[:4])
    at = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    assert_allclose(fits[1].x, fits[0].x)
    Hf = [m.Hf(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(Hf[1], Hf[0], rtol=1e-8)
    bands = [m.cb(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(bands[1], bands[0], atol=1e-9)
    # the arm's own effect, and its test
    assert_allclose(fits[1].B[:, 2], fits[0].B[:, 2], atol=1e-9)
    assert_allclose(fits[1].B_var[:, 2], fits[0].B_var[:, 2], rtol=1e-6)
    if how == "plain":
        tests = [
            m.constant_effects_test(n_sim=50, random_state=1) for m in fits
        ]
        assert_allclose(tests[1].iloc[2], tests[0].iloc[2], rtol=1e-6)
        ps = ["KS p", "CvM p"]
        assert_allclose(tests[1][ps].iloc[1:], tests[0][ps].iloc[1:])


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("change", FAR)
def test_cox_aalen_takes_an_additive_covariate_in_any_units(change):
    x, c, tl, z, arm, _ = _sample(4, 200)
    fits, rows = [], []
    for v in _far(z, change):
        Z = np.c_[v, arm]
        fits.append(CoxAalen.fit(x, Z, c=c, tl=tl, additive=[0]))
        rows.append(Z[:4])
    at = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    assert_allclose(fits[1].x, fits[0].x)
    assert_allclose(fits[1].beta, fits[0].beta, rtol=1e-8)
    assert_allclose(fits[1].covariance(), fits[0].covariance(), rtol=1e-8)
    Hf = [m.Hf(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(Hf[1], Hf[0], rtol=1e-8)
    bands = [m.cb(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(bands[1], bands[0], atol=1e-9)


def _dated(seed=4, size=200):
    """Lives that fall with a covariate, and it as a date in days."""
    x, c, _, z, arm, _ = _sample(seed, size)
    z = np.round(z, 2)
    x = np.round(x * np.exp(0.5 * z), 3) + 0.001
    return x, c, arm, z, np.round(100 * z) + 738_000


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_cox_aalen_takes_a_date_as_a_hazard_ratio():
    """Its curves are those of a unit whose multiplicative covariates are 0,
    where no float holds them: they were 0, and every prediction nan, with
    nothing said. Predictions are taken from the median now, and the curves
    are nan, which is said where they are asked for."""
    x, c, arm, z, day = _dated()
    fits = [
        CoxAalen.fit(x, np.c_[arm, v], c=c, additive=[0]) for v in (z, day)
    ]
    near, far = fits
    assert_allclose(100 * far.beta, near.beta, rtol=1e-9)
    assert_allclose(1e4 * far.covariance(), near.covariance(), rtol=1e-9)
    at = np.quantile(x, [0.2, 0.5, 0.8])
    for m in (near, type(near).from_dict(near.to_dict())):
        for f in (far, type(far).from_dict(far.to_dict())):
            for k in range(4):
                a, b = ([[arm[k], v[k]]] for v in (z, day))
                assert_allclose(f.sf(at, b), m.sf(at, a), rtol=1e-9)
                assert_allclose(f.cb(at, b), m.cb(at, a), rtol=1e-8)
    assert_allclose(
        far.concordance().estimate, near.concordance().estimate, rtol=1e-12
    )
    assert np.isnan(far.A).all() and "no float holds" in repr(far)
    with pytest.warns(UserWarning, match="subtract a constant") as said:
        assert np.isnan(far.cumulative_coefficients(at).values).all()
        assert far.cumulative_coefficients_cb(at).shape == (3, 2, 2)
    assert len(said) == 2
    # An older release would read those curves as 0
    assert far.to_dict()["schema"] == 8 and far.to_dict()["middle_only"]
    assert near.to_dict()["schema"] < 8 and "middle" not in near.to_dict()


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_the_curves_at_0_are_the_same_from_the_middle(monkeypatch):
    """Where floats hold them: the curves, their variances and covariances
    with the coefficients, against a fit that takes nothing from the middle."""
    from surpyval.univariate.regression import _risk_set_least_squares as ls
    from surpyval.univariate.regression.cox_aalen import cox_aalen

    x, c, arm, z, _ = _dated()
    Z = np.c_[z + 60.0, z**2, arm + 0.3 * z]
    model = CoxAalen.fit(x, Z, c=c, additive=[2])
    assert (model._middle != 0).tolist() == [True, False, False]
    assert abs(model.beta @ model._middle[:2]) > 10

    def as_given(Z):
        U = np.column_stack([np.ones(len(Z)), Z])
        return ls.OwnUnits(U, np.zeros(Z.shape[1]), np.ones(Z.shape[1]))

    monkeypatch.setattr(cox_aalen, "own_units", as_given)
    plain = CoxAalen.fit(x, Z, c=c, additive=[2])
    assert plain._middle is None
    assert_allclose(model.A, plain.A, rtol=1e-8)
    assert_allclose(model._A_cov, plain._A_cov, rtol=1e-6)
    assert_allclose(model._A_beta_cov, plain._A_beta_cov, rtol=1e-6)
    band = [m.cumulative_coefficients_cb([1.0]) for m in (model, plain)]
    assert_allclose(band[0], band[1], rtol=1e-6)


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_a_time_of_day_as_a_date_keeps_its_digits():
    """In days and fractions of them, seconds apart: what tells the units
    apart is a part in 1e10 of the covariate, and hazards taken from 0 were
    up to 0.05 off."""
    for seed in range(10):
        x, c, tl, z, arm, _ = _sample(seed)
        if np.ptp(arm) == 0:
            continue
        day = 738_000 + np.round(20 * z) / 86_400
        Z = np.c_[day, arm]
        times, B = exact_fit(x, c, tl, Z, np.ones(len(x)))
        model = AalenAdditive.fit(x, Z, c=c, tl=tl)
        assert_allclose(model.x, times)
        again = type(model).from_dict(model.to_dict())
        assert "middle" in model.to_dict()
        for t, i, H in _hazards(times, B, tl, x, Z):
            before = [
                v
                for s, j, v in _hazards(times, B, np.zeros(len(x)), x + 99, Z)
                if j == i and s <= t
            ]
            for m in (model, again):
                got = m.Hf(t, [Z[i]])
                assert_allclose(got, max(0.0, *before), rtol=1e-7, atol=1e-7)


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_a_saved_model_without_a_middle_predicts_as_before():
    """The dictionary of a release before it, whose predictions are from the
    curves at 0: with the same covariances they are the same."""
    x, c, arm, z, _ = _dated()
    Z = np.c_[arm + 0.3 * z - 45, z + 60]
    for fit, more in ((AalenAdditive, {}), (CoxAalen, {"additive": [0]})):
        model = fit.fit(x, Z, c=c, **more)
        saved = {k: v for k, v in model.to_dict().items() if "middle" not in k}
        assert len(saved) < len(model.to_dict())
        old, at = type(model).from_dict(saved), np.quantile(x, [0.2, 0.5])
        for row in Z[:6]:
            assert_allclose(old.Hf(at, row), model.Hf(at, row), rtol=1e-9)
            assert_allclose(old.cb(at, row), model.cb(at, row), rtol=1e-7)


@pytest.mark.filterwarnings(
    "ignore:.*stopped at", "ignore:.*effective sample size"
)
def test_the_weights_do_not_decide_whether_units_differ():
    """Six units a few seconds apart, with a date and its square, and weights
    twelve orders apart: those at risk at the first three events are told
    apart by the two covariates whatever they weigh."""
    second = np.array([13, 25, 15, 19, 27, 19])
    day = 738_000 + second / 86_400
    Z = np.c_[day, second.astype(float) ** 2]
    x = np.array([0.5, 0.4, 0.3, 3.5, 0.9, 0.1])
    c = np.array([0, 1, 0, 1, 1, 0])
    for seed in range(20):
        r = np.random.default_rng([2026, 12, 200, seed])
        w = 10 ** r.uniform(-6, 6, 6)
        times, _ = exact_fit(x, c, np.zeros(6), Z, w)
        assert len(times) == 3
        assert_allclose(AalenAdditive.fit(x, Z, c=c, w=w).x, times)


def test_a_run_off_is_told_in_the_units_given():
    """The warning says which combination of the columns every failure has the
    highest value of. It was one of the columns as the fit scales them, and
    false of those given."""
    x = np.array([4.33, 0.13, 0.42, 0.76, 3.31, 0.1, 0.51])
    c = np.array([0, 1, 0, 0, 1, 1, 0])
    small = [0, -1, 1, 2, -1, -1, 2]
    large = np.array([1, -1, 2, 0, 1, 0, 1]) * 2.0**20
    Z = np.c_[[-2, -4, -1, 0, -1, 1, 1], large, small]
    with pytest.warns(UserWarning, match="highest value") as said:
        model = CoxAalen.fit(x, Z, c=c, additive=[0])
    text = next(str(w.message) for w in said if "highest" in str(w.message))
    terms = re.findall(r"([\d.e+-]+) x column (\d)", text)
    assert [k for _, k in terms] == ["1", "2"]
    # (to the three digits it gives)
    told = sum(float(a) * Z[:, int(k)] for a, k in terms)
    for t in x[(c == 0) & (x <= model.x[-1])]:
        there = told[x >= t]
        assert told[x == t][0] >= there.max() - 1e-3 * np.ptp(told)
    # (not so of the columns with their sizes exchanged)
    ratio = float(terms[1][0]) / float(terms[0][0])
    assert ratio > 1e4


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("unit", [1e-8, 1e-5, 1.0, 1e6, 1e8])
def test_a_run_off_names_the_same_combination_in_any_unit(unit, additive):
    """Every failure has the highest value of ``a + b`` among those at risk,
    with ``a`` in other units: refused with nothing additive, and warned of
    beside an additive covariate."""
    a = np.array([5, 1, 6, 0, 3, 4, 0, 2, 1, 0], float)
    b = np.arange(9.0, -1.0, -1.0) - a
    x, c = np.arange(1.0, 11.0), np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    Z, more = np.c_[unit * a, b], {}
    if additive:
        Z, more = np.c_[Z, np.tile([0.3, 1.1, 0.7, 0.2, 0.9], 2)], {
            "additive": [2]
        }
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            CoxAalen.fit(x, Z, c=c, **more)
        except NoFiniteMaximumError as e:
            assert not additive
            text = str(e)
        else:
            text = next(
                m for m in (str(w.message) for w in said) if "value of" in m
            )
    terms = re.findall(r"([\d.e+-]+) x column (\d)", text)
    size = {k: float(v) for v, k in terms}
    assert set(size) == {"0", "1"}
    told = size["0"] * unit * a + size["1"] * b
    for i in range(9):
        assert told[i] >= told[i:].max() - 0.01 * np.ptp(told)


def test_two_clocks_in_milliseconds_are_told_apart():
    """Times about 1.7e12, and another clock up to 1 ms behind: what tells
    them apart is 4,000 times their last digit. Every event was dropped with
    1,000 units, as the last digits were counted once for each."""
    r = np.random.default_rng(1)
    a = 1.7e12 + r.integers(0, 1_000_000, 1000)
    b = a + r.integers(0, 2, 1000)
    x = np.arange(1, 1001) / 1000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        far = AalenAdditive.fit(x, np.c_[a, b])
        near = AalenAdditive.fit(x, np.c_[a, b] - 1.7e12)
    assert far.x.size == near.x.size > 990
    at = [0.25, 0.5, 0.75]
    assert_allclose(
        far.cb(at, [[a[0], b[0]]]),
        near.cb(at, [[a[0] - 1.7e12, b[0] - 1.7e12]]),
        # (a last digit counts 1 / 2e-6 ** 2 times in a fit of clocks whose
        # difference is 2e-6 of their spread)
        rtol=1e-3,
    )


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("fit", [AalenAdditive, CoxAalen, AdditiveHazards])
def test_no_band_is_a_point_where_the_estimate_is_not_above_0(fit):
    """Ten lives whose estimate for a unit of covariate 0 falls below 0: its
    survival is 1, and the band was 1 to 1, or 0 to 1 where rounding left the
    estimate a hair above."""
    x = np.arange(1.0, 11.0)
    z = np.array([0, 2, 2, 1, 2, 1, 1, 0, 1, 0], float)
    c = np.array([1, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    more = {"additive": [0]} if fit is CoxAalen else {}
    model = fit.fit(x, z, c=c, **more)
    at = [2.0, 4.0, 7.0]
    assert_allclose(model.sf(at, [[0.0]]), 1.0)
    if fit is AdditiveHazards:
        se = model._hazard_with_se(np.array(at), np.zeros((3, 1)))[1]
    elif fit is CoxAalen:
        H, X, Zm, t, risk = model._cumulative_hazard(np.array(at), [[0.0]])[1:]
        se = model._H_se(t, X, Zm, H, risk)
    else:
        rows, t = model._cumulative_hazard(np.array(at), [[0.0]])[2:]
        se = model._H_se(t, rows)
    assert np.all(se > 0.01)
    for level, bound in ((0.025, "two-sided"), (0.05, "lower")):
        for scale, times in (("mixed", np.e), ("log-log", 1.0)):
            low = np.exp(-times * norm.isf(level) * se)
            got = model.cb(at, [[0.0]], bound=bound, bound_type=scale)
            assert_allclose(got if bound == "lower" else got[:, 0], low)
            if bound == "two-sided":
                assert_allclose(got[:, 1], 1.0)
    assert_allclose(model.cb(at, [[0.0]], bound="upper"), 1.0)
    # before the first event nothing has happened, for sure
    if fit is not AdditiveHazards:
        assert_allclose(model.cb(1.5, [[0.0]]), [1.0, 1.0])
    for scale in ("log", "plain"):
        band = model.cb(at, [[0.0]], bound_type=scale)
        assert np.all(band[:, 0] < 0.999) and np.all(band[:, 1] == 1)


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_the_scale_of_a_band_is_the_same_option_everywhere(on):
    """``AalenAdditive.cb`` takes the ``bound_type`` that ``CoxAalen.cb``
    does, which is the same model with nothing multiplicative."""
    x, c, tl, z, arm, _ = _sample(8, 120)
    Z, at = np.c_[z, arm], np.quantile(x, [0.1, 0.4, 0.7])
    aalen = AalenAdditive.fit(x, Z, c=c, tl=tl)
    cox = CoxAalen.fit(x, Z, c=c, tl=tl, additive=[0, 1])
    bands = {}
    for scale in ("mixed", "log-log", "log", "plain"):
        for bound in ("two-sided", "lower", "upper"):
            kw = dict(on=on, bound=bound, bound_type=scale)
            for row in Z[:5]:
                got = aalen.cb(at, row, **kw)
                assert_allclose(got, cox.cb(at, row, **kw), rtol=1e-9)
            bands[scale, bound] = got
    assert not np.allclose(bands["log", "lower"], bands["log-log", "lower"])
    # "mixed", the default, has log's upper end of the survival; its lower one
    # is between those of log-log and log, and log-log's at the later times
    top, end = ("upper", "lower") if on == "sf" else ("lower", "upper")
    assert_allclose(bands["mixed", top], bands["log", top], rtol=1e-12)
    ends = [np.abs(bands[s, end]) for s in ("log-log", "mixed", "log")]
    order = np.diff(ends, axis=0) * (1 if on == "sf" else -1)
    assert np.all(order >= -1e-12)
    assert_allclose(ends[1][-1], ends[0][-1], rtol=1e-12)
    for bound in ("two-sided", "lower", "upper"):
        got = aalen.cb(at, Z[4], on=on, bound=bound)
        assert np.array_equal(got, bands["mixed", bound])
    with pytest.raises(ValueError, match="bound_type"):
        aalen.cb(at, Z[0], bound_type="logit")


@pytest.mark.parametrize(
    "scale, at_0", [("mixed", 0.2 * np.e), ("log-log", 0.2)]
)
def test_a_hair_above_0_is_0(scale, at_0):
    """The last digit of an estimate that is 0 does not open its band."""
    se = np.array([0.1, 0.1, 0.1, 0.0])
    H = np.array([0.0, 9e-18, 1e-13, 9e-18])
    lo, hi = survival_bounds(H, se, 2.0, scale)
    assert_allclose(lo, [0, 0, 0, 9e-18])
    assert_allclose(hi, [at_0, at_0, at_0, 9e-18])


def test_less_hazard_never_raises_the_upper_end_of_the_default():
    """``H exp(z se / H)`` grows without limit as ``H`` falls to 0. The
    default keeps its least value there, and is never inside log's bounds."""
    H, z = np.r_[0.0, np.geomspace(1e-9, 9, 400)], norm.isf(0.025)
    se = np.full(H.size, 0.5)
    lo, hi = survival_bounds(H, se, z, "mixed")
    by_log_log = survival_bounds(H, se, z, "log-log")[1]
    log = survival_bounds(H, se, z, "log")
    assert np.all(np.diff(hi) >= 0) and hi[0] == np.e * z * 0.5
    assert np.array_equal(lo, log[0]) and np.all(hi >= log[1])
    far = H > z * 0.5
    assert np.array_equal(hi[far], by_log_log[far])
    assert_allclose(hi[~far], by_log_log[1:].min(), rtol=1e-3)
    assert np.isnan(
        survival_bounds(np.array([np.nan]), se[:1], z, "mixed")
    ).all()


def test_a_band_just_above_0_says_something():
    """Twenty units, and one time after an estimate of 0 the band was [0, 1]:
    the estimate was 0.015 with a standard error of 0.022 from there on."""
    Z = [2, 1, 1, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 1, 2, 2, 1, 1, 1, 2]
    model = AalenAdditive.fit(np.arange(1.0, 21), Z)
    assert_allclose(model.sf([1, 2], [0]), [1, 0.985], atol=1e-3)
    assert model.cb(2, [0], bound_type="log-log")[0] < 1e-9
    for t in (1, 2):
        low, high = model.cb(t, [0])
        assert 0.4 < low < model.cb(t, [0], bound_type="log")[0] and high == 1


def test_the_median_s_lower_end_is_not_the_first_failure():
    """The lower end of a median life is read from the same band. This one
    was 0.06, for a median of 13.9."""
    rng = np.random.default_rng(1041)
    Z = np.c_[rng.integers(0, 3, 100), rng.normal(size=100)]
    rate = np.exp(0.7 * Z[:, 1]) * (0.05 + 0.45 * Z[:, 0])
    x = (rng.exponential(1, 100) / rate).round(2) + 0.01
    model = CoxAalen.fit(x, Z, additive=[0])
    old, new = (
        model.quantile_cb(0.5, [0, 0], bound_type=scale)[0]
        for scale in ("log-log", "mixed")
    )
    assert old < 0.1 and 1 < new < 13.9
    assert new == model.quantile_cb(0.5, [0, 0])[0]


def test_the_default_band_holds_a_unit_of_low_hazard():
    """A unit at the edge of a covariate, of hazard 0.05 where the others go
    up to 1. On other seeds its 95% band held the truth in 0.84 of samples by
    log-log, 0.90 by log and 0.94 by the default
    (``scripts/studies/additive_band_scale_3.txt``)."""
    t, held = np.array([0.814]), dict.fromkeys(("mixed", "log-log"), 0)
    truth = np.exp(-0.05 * t)
    for r in range(300):
        rng = np.random.default_rng([2026, 12, 400, r])
        z = rng.random(200)
        life = rng.exponential(1 / (0.05 + 0.95 * z))
        end = rng.uniform(0, 6.5, 200)
        model = AdditiveHazards.fit(
            np.minimum(life, end), z, c=(life > end).astype(int)
        )
        for scale in held:
            low, high = model.cb(t, [0.0], bound_type=scale)[0]
            held[scale] += int(low <= truth[0] <= high)
    assert held["mixed"] >= 0.9 * 300 > held["log-log"]


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_the_hazard_of_an_estimate_that_stays_level_is_not_0():
    """In two arms an event of one leaves the other's estimate where it was,
    in exact arithmetic. It came out below its running maximum by its last
    digit at 5% of the times, and there the hazard was 0."""
    level = 0
    for seed in range(40):
        r = np.random.default_rng([2026, 12, 300, seed])
        arm = (r.random(60) < 0.5).astype(float)
        x = r.exponential(1 / (0.3 + 0.2 * arm))
        c = (r.random(60) < 0.2).astype(int)
        model = AalenAdditive.fit(x, arm, c=c)
        for a in (0.0, 1.0):
            H = model._cumulative_hazard(model.x, [[a]])[1]
            level += np.sum(H < np.maximum.accumulate(H))
            hf = model.hf(model.x, [[a]])
            b = model.smoothed_coefficients(model.x).values @ [1.0, a]
            assert_allclose(hf, np.maximum(b, 0.0), rtol=1e-9, atol=1e-12)
    assert level > 50


def test_the_curves_beside_a_parametric_fit_take_any_units():
    """Those a diagnostic draws beside a parametric additive hazards fit."""
    x, c, tl, z, arm, _ = _sample(5, 120)
    out = [
        aalen_cumulative_coefficients(x, np.c_[v, arm], c=c, tl=tl)
        for v in _far(z, "a date in days")
    ]
    assert len(out[0]["time"]) > 20
    assert_allclose(out[1]["time"], out[0]["time"])
    assert_allclose(out[1]["cum"][:, 2], out[0]["cum"][:, 2], atol=1e-9)
    assert_allclose(out[1]["var"][:, 2], out[0]["var"][:, 2], rtol=1e-6)


def test_the_means_behind_the_schoenfeld_residuals_with_late_entries():
    """Units that enter late with hazard ratios of e^20 and more: the mean
    covariate among those at risk before they do was 5e-8 off at e^16, and
    noise beyond, as they were added and taken away again."""
    r = np.random.default_rng([2026, 12, 100])
    n, beta = 40, np.array([1.0, 0.3])
    Z = np.round(r.normal(size=(n, 2)), 2)
    x, tl = np.sort(np.round(r.uniform(1, 10, n), 3)), np.zeros(n)
    tl[30:], Z[30:, 0] = 5.0, Z[30:, 0] + 40.0
    data = dict(x=x, c=np.zeros(n, int), n=np.ones(n), Z=Z, tl=tl)
    times, means, S0, *_ = _risk_set_means(data, beta)
    w = np.exp(Z @ beta)
    for t, mean, total in zip(times, means, S0):
        there = np.flatnonzero((tl < t) & (x >= t))
        assert_allclose(total, math.fsum(w[there]), rtol=1e-13)
        for j in range(2):
            top = math.fsum(w[there] * Z[there, j])
            assert_allclose(
                mean[j] * total, top, rtol=1e-12, atol=1e-13 * total
            )


def test_whole_numbers_as_weights_of_very_different_sizes():
    """Censored units that weigh 1e12 and 1e15 times the one that stays:
    the factor was one less a share, which leaves 4 digits, and 1."""
    x, n = np.array([1.0, 2.0, 3.0]), np.array([1e12, 1e15, 1.0])
    _, factor = censoring_factors(x, np.array([True, True, False]), n)
    exact = [
        Fraction(10**15 + 1, 10**15 + 10**12 + 1),
        Fraction(1, 10**15 + 1),
        1,
    ]
    assert_allclose(factor, [float(v) for v in exact], rtol=1e-15)


def test_nothing_is_said_of_good_data_far_from_0():
    """200 units with a covariate of 10,000 and more stopped "at t = 0:
    the 200 units at risk cannot separate the additive covariates"."""
    x, _, _, z, _, _ = _sample(6, 200)
    x = x + np.linspace(0, 0.04, 200)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = AalenAdditive.fit(x, 1e4 + z)
    assert model.x.size >= 197
    assert np.isfinite(model.sf(np.median(x), [[1e4]])).all()
    assert all("units at risk" in str(w.message) for w in caught)
    assert "the 200 units" not in "".join(str(w.message) for w in caught)

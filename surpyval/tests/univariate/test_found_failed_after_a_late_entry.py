"""A unit that entered late and was found failed was alive at its entry: in
the two-clock and the service-ageing fits it is the interval from there to
where it was found (#2438)."""

import json

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf
LIVES = ("Weibull", "LogNormal", "LogLogistic", "Gamma", "Exponential")

X = np.array([4.0, 6, 7, 9, 10, 12, 5, 8, 11, 3, 14, 6.5])
C = np.array([0, 0, -1, 0, 1, -1, 0, -1, 0, 0, 1, 0])
TL = np.array([-INF, 2, 5, -INF, 3, 8, 1, -INF, -INF, 0, 2, -INF])
READ = np.array([3.0, 8, 5, 9, 12, 7, 2, 11, 3, 9, 4, 15])
SERVICES = [
    *([2.0], [], [3.0], [], [], [4.0]),
    *([1.0, 3.0], [5.0], [6.0], [], [7.0], [2.0]),
]
#: Those found failed after an entry, and the same as intervals
LATE = np.array([2, 5])
AS_INTERVALS = np.column_stack([X, X])
AS_INTERVALS[LATE, 0] = TL[LATE]
C2 = np.where(np.isin(np.arange(12), LATE), 2, C)


def _clock(x):
    rate = READ / X
    tl = np.where(np.isfinite(TL), TL * rate, TL)
    return sp.SecondaryClock((np.asarray(x).T * rate).T, tl=tl)


def _both(kind, life, **options):
    """The model of the data as they are, and of the same as intervals."""
    out = []
    for x, c in ((X, C), (AS_INTERVALS, C2)):
        if kind == "two clocks":
            fitter = sp.Equivalence(getattr(sp, life))
            out.append(fitter.fit(x, _clock(x), c=c, tl=TL, **options))
        else:
            fitter = sp.ServiceAgeing(getattr(sp, life))
            out.append(fitter.fit(x, services=SERVICES, c=c, tl=TL, **options))
    return out


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("life", LIVES)
@pytest.mark.parametrize("kind", ["two clocks", "services"])
def test_it_is_the_interval_from_its_entry(kind, life):
    given, interval = _both(kind, life)
    np.testing.assert_array_equal(given.params, interval.params)
    assert given.neg_ll() == interval.neg_ll()
    assert given.maximum == interval.maximum
    assert given.maximum_gap == interval.maximum_gap
    assert given.maximum_exists is interval.maximum_exists
    # (a chance is at most 1, and a density here is below 1 too)
    assert given.neg_ll() > 0
    # the data stay as they were given
    np.testing.assert_array_equal(given.data["c"], C)
    assert np.ndim(given.data["x" if kind == "services" else "h"]) == 1


def test_the_numbers_of_the_issue():
    """With the second clock at 0 the fit is that of the one life."""
    x, c, tl = X[:6], C[:6], TL[:6]
    rate = READ[:6] / x
    clock = sp.SecondaryClock(
        x * rate, tl=np.where(np.isfinite(tl), tl * rate, tl)
    )
    two = sp.WeibullEquivalence.fit(x, clock, c=c, tl=tl)
    one = sp.Weibull.fit(x, c=c, tl=tl)
    assert two.k == 0
    np.testing.assert_allclose(two.params[:2], one.params, rtol=1e-5)
    assert two.neg_ll() == pytest.approx(one.neg_ll(), rel=1e-9)
    assert two.neg_ll() == pytest.approx(9.65243, abs=1e-5)
    serviced = sp.WeibullServiceAgeing.fit(
        x, services=SERVICES[:6], c=c, tl=tl
    )
    assert serviced.neg_ll() == pytest.approx(4.92551, abs=1e-5)


def test_the_likelihood_by_hand():
    model = sp.WeibullEquivalence.fit(X, _clock(X), c=C, tl=TL)
    a, b, k = model.params
    rate = READ / X
    entry = np.where(np.isfinite(TL), TL, 0.0)
    H, H0 = (((v + k * v * rate) / a) ** b for v in (X, entry))
    T = X * (1 + k * rate)
    density = np.log(b / a * (T / a) ** (b - 1) * (1 + k * rate)) - H + H0
    chance = np.log(-np.expm1(H0 - H))
    terms = np.where(C == 0, density, np.where(C == 1, H0 - H, chance))
    assert model.neg_ll() == pytest.approx(-terms.sum(), rel=1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_with_covariates_and_fixed_rates():
    Z = np.tile([0.0, 1.0, 1.0], 4)
    given, interval = _both("two clocks", "Weibull", Z=Z)
    np.testing.assert_array_equal(given.params, interval.params)
    for options in (
        {"rate": "power", "fixed": {"p": 1.0}},
        {"fixed": {"b": 0.1}},
    ):
        given, interval = _both("services", "Weibull", **options)
        np.testing.assert_array_equal(given.params, interval.params)
        assert given.maximum == interval.maximum


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("kind", ["two clocks", "services"])
def test_bounds_and_a_saved_model(kind):
    given, interval = _both(kind, "Weibull")
    name = "alpha"
    for options in (
        {"method": "wald"},
        {"method": "lr"},
        {"method": "bootstrap", "n_boot": 10, "random_state": 1},
    ):
        one, two = (m.param_cb(name, **options) for m in (given, interval))
        np.testing.assert_array_equal(one, two)
    saved = json.loads(json.dumps(given.to_dict()))
    back = type(given).from_dict(saved)
    np.testing.assert_array_equal(back.params, given.params)
    assert back.neg_ll() == given.neg_ll()


def test_found_failed_at_its_entry_is_refused():
    with pytest.raises(ValueError, match=r"Rows \[1\] were found failed"):
        sp.WeibullEquivalence.fit(
            [4.0, 6, 9],
            sp.SecondaryClock([3.0, 8, 5], tl=[0, 8.0, 0]),
            c=[0, -1, 0],
            tl=[0, 6.0, 0],
        )
    with pytest.raises(ValueError, match="no time to fail in"):
        sp.WeibullServiceAgeing.fit(
            [4.0, 6, 9],
            services=[[2.0], [], [3.0]],
            c=[0, -1, 0],
            tl=[0, 6.0, 0],
        )


def test_an_age_before_its_entry_explains_it_too():
    """Proposition 2 of ``proofs/equivalence_ageing``: a life that closes on an
    age before the entry leaves no chance to outlive what follows it."""
    # one failure at 4 (at k = 0), and a unit found failed at 9 from 6 on
    clock = sp.SecondaryClock([3.0, 5.0, 1.0], tl=[0, 2.0, 0])
    for x, c in (
        ([4.0, 9.0, 3.0], [0, -1, 1]),
        ([[4.0, 4.0], [6.0, 9.0], [3.0, 3.0]], [0, 2, 1]),
    ):
        second = clock
        if np.ndim(x) == 2:
            second = sp.SecondaryClock(
                [[3.0, 3.0], [2.0, 5.0], [1.0, 1.0]], tl=[0, 2.0, 0]
            )
        with pytest.raises(NoFiniteMaximumError, match="no upper limit"):
            sp.WeibullEquivalence.fit(x, second, c=c, tl=[0, 6.0, 0])
        with pytest.raises(NoFiniteMaximumError, match="one effective age"):
            sp.WeibullServiceAgeing.fit(
                x, services=[[1.0], [2.0], []], c=c, tl=[0, 6.0, 0]
            )


@pytest.mark.parametrize(
    "life", ["Weibull", "LogNormal", "LogLogistic", "Gamma"]
)
def test_its_chance_goes_to_one_as_the_life_closes_on_an_earlier_age(life):
    dist, said = getattr(sp, life), []
    for shape in (20.0, 80.0, 320.0):
        params = {
            "Weibull": (4.0, shape),
            "LogLogistic": (4.0, shape),
            "LogNormal": (np.log(4.0), 1.0 / shape),
            "Gamma": (shape**2, shape**2 / 4.0),
        }[life]
        gap = dist.log_sf(9.0, *params) - dist.log_sf(6.0, *params)
        said.append(float(np.exp(gap)))
    assert said[0] >= said[1] >= said[2] and said[2] < 1e-12


#: Three failures of one reading on the second clock, one running before it,
#: and one found failed after an entry from which that clock did not run on
STILL = [
    ([1.0, 2, 4, 3, 1], [5.0, 5, 5, 6, 2], 1.0, 6.0),
    ([1.0, 2, 4, 3, 1], [5.0, 5, 5, 5, 2], 1.0, 5.0),
]


@pytest.mark.parametrize(
    "life", ["Weibull", "LogNormal", "LogLogistic", "Gamma"]
)
@pytest.mark.parametrize("h, s, hl, sl", STILL)
def test_a_clock_that_did_not_run_on_does_not_save_it(life, h, s, hl, sl):
    """Proposition 2 at the ends: k to infinity, and with the clocks exchanged
    k to 0."""
    c, late = [0, 0, 0, -1, 1], np.array([0, 0, 0, 1.0, 0])
    fitter = sp.Equivalence(getattr(sp, life))
    for x, y, xl, yl in ((h, s, hl, sl), (s, h, sl, hl)):
        with pytest.raises(NoFiniteMaximumError, match="no upper limit"):
            fitter.fit(
                x, sp.SecondaryClock(y, tl=yl * late), c=c, tl=xl * late
            )


def test_there_is_no_limit_there():
    """In 60 digits, along the path of the proof: 3 log 10 a decade."""
    mp = pytest.importorskip("mpmath")
    h, s, hl, sl = STILL[0]
    with mp.workdps(60):

        def value(k):
            k = mp.mpf(k)
            scale, total = 5 * k, mp.mpf(0)

            def H(a, b):
                return ((a + k * b) / scale) ** k

            for a, b in zip(h[:3], s[:3]):
                age = a + k * b
                total += mp.log(k / age * (1 + k * b / a)) + mp.log(H(a, b))
                total -= H(a, b)
            # (its chance not to have, all but 0)
            left = H(hl, sl) - H(h[3], s[3])
            if left > -1000:
                total += mp.log(-mp.expm1(left))
            return total - H(h[4], s[4])

        rises = value(1e8) - value(1e6)
        assert float(rises) == pytest.approx(6 * np.log(10), rel=1e-3)


def test_every_k_alike_is_asked_of_the_right_total():
    """An Exponential's end of Theorem 4: the row counts by its width."""
    c, tl = [0, 0, -1, 1], [0, 0, 3.0, 0]
    clock = sp.SecondaryClock([2.0, 4, 2, 1], tl=[0, 0, 1.0, 0])
    with pytest.raises(ValueError, match="Every k fits"):
        sp.ExponentialEquivalence.fit([2.0, 4, 4, 1], clock, c=c, tl=tl)
    clock = sp.SecondaryClock([2.0, 4, 4, 1], tl=[0, 0, 1.0, 0])
    model = sp.ExponentialEquivalence.fit([2.0, 4, 4, 3], clock, c=c, tl=tl)
    assert np.isfinite(model.neg_ll())

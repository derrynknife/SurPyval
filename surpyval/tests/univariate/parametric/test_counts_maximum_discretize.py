"""``Discretize`` of a family is that family on interval data
(``fitters.count_rows``): the same likelihood, so the same answer to whether
there is a maximum, the same fit and the same proof."""

import warnings

import autograd
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters.count_rows import as_ranges
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

#: With a proof for intervals, and without
PROVEN = (
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Exponential",
    "Rayleigh",
    "BirnbaumSaunders",
)
OPEN = ("Gamma", "InverseGaussian", "Gompertz")


def quiet_fit(dist, data, **options):
    """The fit, or ``None`` where the data are refused."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return dist.fit(data, **options)
        except NoFiniteMaximumError:
            return None


def counts(rng, size, most=9, zeros=0):
    """Counts with every kind of row, some tied, as ``SurpyvalData``."""
    k = np.ceil(4.0 * rng.weibull(rng.uniform(0.6, 3.0), size))
    k = np.minimum(k, most)
    c = rng.choice([0, 0, 0, 1, -1, 2], size)
    x = np.column_stack([k, k + np.where(c == 2, rng.integers(1, 4), 0)])
    x = np.concatenate([np.zeros((zeros, 2)), x])
    c = np.concatenate([np.zeros(zeros, int), c])
    return sp.SurpyvalData(x, c, rng.integers(1, 4, len(c)))


def same(one, other):
    """Two fits of one likelihood."""
    assert (one is None) == (other is None)
    if one is None:
        return False
    assert one.neg_ll() == pytest.approx(other.neg_ll(), abs=2e-6)
    if "verified" in (one.maximum, other.maximum):
        assert one.maximum == other.maximum
        assert one.maximum_gap <= PROVEN_WITHIN
        return True
    return False


@pytest.mark.parametrize("name", PROVEN + OPEN)
def test_the_log_likelihood_is_that_of_the_intervals(name):
    rng = np.random.default_rng(20261)
    law = getattr(sp, name)
    params = {"Exponential": [0.3], "Rayleigh": [3.0]}.get(name, [1.3, 0.8])
    for _ in range(10):
        data = counts(rng, 8)
        one = sp.Discretize(law)._neg_ll_func(data, *params, 0.0, 0.0, 1.0)
        other = law._neg_ll_func(as_ranges(data), *params, 0.0, 0.0, 1.0)
        assert one == pytest.approx(other, rel=1e-12)


@pytest.mark.parametrize("name", PROVEN)
def test_a_fit_is_proven_as_that_of_the_intervals(name):
    rng = np.random.default_rng(20262)
    law = getattr(sp, name)
    proven = 0
    for size in (4, 5, 6, 8, 12, 40) * 3:
        data = counts(rng, size)
        proven += same(
            quiet_fit(sp.Discretize(law), data),
            quiet_fit(law, as_ranges(data)),
        )
    assert proven >= 12


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
def test_a_fit_in_windows_is_proven(name):
    rng = np.random.default_rng(20263)
    law = getattr(sp, name)
    proven = 0
    for _ in range(15):
        k = np.ceil(4.0 * rng.weibull(1.2, 30))
        tl, tr = rng.integers(0, 4, 30), rng.integers(5, 30, 30)
        seen = (k > tl) & (k <= tr)
        t = np.column_stack([tl, tr])[seen]
        data = sp.SurpyvalData(k[seen], t=t)
        proven += same(
            quiet_fit(sp.Discretize(law), data),
            quiet_fit(law, as_ranges(data)),
        )
    assert proven >= 10


@pytest.mark.parametrize("name", ["InverseGaussian", "Gompertz"])
def test_a_proof_for_exact_failures_is_not_one_for_counts(name):
    x = [1, 2, 2, 3, 4, 4, 5, 6, 8, 11]
    law = getattr(sp, name)
    assert law.fit(x).maximum == "verified"
    assert sp.Discretize(law).fit(x).maximum == "not proven"


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "LogLogistic"])
def test_a_limited_share_is_read_and_proven_as_the_intervals_are(name):
    rng = np.random.default_rng(20264)
    law = getattr(sp, name)
    proven = 0
    for size in (4, 5, 6, 8, 12, 30) * 2:
        data = counts(rng, size)
        proven += same(
            quiet_fit(sp.Discretize(law), data, lfp=True),
            quiet_fit(law, as_ranges(data), lfp=True),
        )
    assert proven >= 5


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Rayleigh"])
def test_zeros_split_off(name):
    """No left censored row nor interval from 0: the zeros' share is theirs
    of the units, and the rest is the fit of the others."""
    rng = np.random.default_rng(20265)
    dist = sp.Discretize(getattr(sp, name))
    proven = 0
    for size in (4, 6, 8, 12, 30) * 2:
        data = counts(rng, size)
        data = data[np.asarray(data.c) != -1]
        x = data.x if data.x.ndim == 2 else np.column_stack([data.x] * 2)
        zeros = sp.SurpyvalData(
            np.concatenate([[[0.0, 0.0]], x]),
            np.concatenate([[0], data.c]),
            np.concatenate([[3], data.n]),
        )
        with_zeros = quiet_fit(dist, zeros, zi=True)
        without = quiet_fit(dist, data)
        assert (with_zeros is None) == (without is None)
        if with_zeros is None:
            continue
        share = 3.0 / (3.0 + data.n.sum())
        assert with_zeros.f0 == pytest.approx(share, rel=1e-4)
        assert with_zeros.maximum == without.maximum
        proven += with_zeros.maximum == "verified"
    assert proven >= 6


def test_zeros_beside_units_found_failed():
    """A left censored unit may be a zero. A count of 1 is not one, and
    nothing is proven where its range would be read as one."""
    dist = sp.Discretize(sp.Weibull)
    x, c = [0, 0, 2, 3, 3, 4, 5, 7, 4], [0] * 7 + [1, -1]
    data = sp.SurpyvalData(x, c)
    zero = (np.asarray(data.x) == 0) & (np.asarray(data.c) == 0)
    one = quiet_fit(dist, data, zi=True)
    assert same(one, quiet_fit(sp.Weibull, as_ranges(data, zero), zi=True))
    x[2] = 1
    assert dist.fit(x, c, zi=True).maximum == "not proven"


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "LogLogistic"])
@pytest.mark.parametrize("held", [0, 1])
def test_a_fixed_parameter_is_read_as_the_intervals_are(name, held):
    rng = np.random.default_rng(20266)
    law = getattr(sp, name)
    fixed = {law.parameter_names[held]: 1.4}
    proven = 0
    for size in (3, 4, 5, 8, 20) * 2:
        data = counts(rng, size)
        proven += same(
            quiet_fit(sp.Discretize(law), data, fixed=fixed),
            quiet_fit(law, as_ranges(data), fixed=fixed),
        )
    assert proven >= 6


def test_a_ceiling_of_the_familys_own_is_taken_over(monkeypatch):
    """It is asked about the intervals, not about the counts."""
    asked = []

    def ceiling(self, surv_data, params, memo):
        asked.append((surv_data.x_o.size, surv_data.x_il.size))
        return 2e-7

    monkeypatch.setattr(type(sp.Gamma), "_ceiling_above_fit", ceiling)
    model = sp.Discretize(sp.Gamma).fit([1, 2, 4, 6, 9])
    assert model.maximum == "verified" and model.maximum_gap == 2e-7
    assert set(asked) == {(0, 4)}


def _exact_log_mass(name, k, a, b):
    """``log(F(k) - F(k - 1))`` at the working precision of mpmath."""

    def ff(x):
        if x <= 0:
            return mp.mpf(0)
        if name == "BirnbaumSaunders":
            z = (mp.sqrt(x / b) - mp.sqrt(b / x)) / a
            return mp.erfc(-z / mp.sqrt(2)) / 2
        return -mp.expm1(-((x / a) ** b))

    return mp.log(ff(mp.mpf(k)) - ff(mp.mpf(k - 1)))


@pytest.mark.parametrize(
    "name, params",
    [
        ("BirnbaumSaunders", (0.82942588, 38.33354145)),
        ("BirnbaumSaunders", (0.05, 60.0)),
        ("Weibull", (40.0, 9.0)),
        ("Weibull", (3.0, 0.8)),
    ],
)
def test_an_early_count_keeps_its_digits(name, params):
    """The difference of two survivals next to 1 had three of a chance of
    1.8e-13, and the slopes of the likelihood jumped by as much."""
    dist = sp.Discretize(getattr(sp, name))
    counts = np.array([1.0, 2.0, 3.0, 5.0, 10.0, 40.0, 90.0])
    log_df = dist.log_df(counts, *params)
    slopes = autograd.jacobian(lambda p: dist.log_df(counts, *p))(
        np.array(params)
    )
    with mp.workdps(400):
        for i, k in enumerate(counts):
            exact = _exact_log_mass(name, k, *map(mp.mpf, params))
            if exact < -1e4:
                continue
            assert log_df[i] == pytest.approx(float(exact), rel=1e-12)
            for j in range(2):
                way = tuple(int(n == j) for n in range(2))
                slope = mp.diff(
                    lambda a, b: _exact_log_mass(name, k, a, b), params, way
                )
                assert slopes[i, j] == pytest.approx(float(slope), rel=1e-9)


@pytest.mark.parametrize("name", PROVEN)
@pytest.mark.parametrize("x, c", [(0, 1), ([0, np.inf], 2)])
def test_a_row_that_says_nothing_does_not_lose_the_proof(name, x, c):
    dist = sp.Discretize(getattr(sp, name))
    counts = [1, 1, 2, 3, 3, 6, 9, 9, 9]
    cens = [0, 0, 0, 0, 0, 0, 1, 1, 1]
    rows = [[k, k] for k in counts]
    more = dist.fit([*rows, np.broadcast_to(x, 2)], [*cens, c])
    plain = dist.fit(counts, cens)
    assert more.maximum == plain.maximum == "verified"
    assert more.params == pytest.approx(plain.params, rel=1e-3)


def test_three_thousand_units_are_proven():
    """Some of these were "unverified": an early count's slope was wrong."""
    dist = sp.Discretize(sp.BirnbaumSaunders)
    for seed in range(5):
        rng = np.random.default_rng([12, seed])
        t = np.ceil(rng.gamma(2.5, 20, 3000))
        end = np.ceil(rng.uniform(2, 200, 3000))
        model = dist.fit(np.minimum(t, end), (t > end).astype(int))
        assert model.maximum == "verified"


def test_weights_are_kept():
    x, w = [1, 2, 2, 5, 9], [2.0, 0.5, 1.0, 3.0, 0.7]
    model = sp.Discretize(sp.Weibull).fit(x, w=w)
    data = as_ranges(sp.SurpyvalData(x, w=w))
    other = quiet_fit(sp.Weibull, data)
    assert model.maximum == other.maximum == "verified"
    assert model.params == pytest.approx(other.params, rel=1e-4)


@pytest.mark.parametrize(
    "options, x, c",
    [
        ({}, [4, 4, 4], None),
        ({}, [3, 8, 5], [-1, -1, 1]),
        ({"lfp": True}, [4, 4, 9], [0, 0, 1]),
        ({"zi": True}, [0, 0, 4, 4], None),
        ({"fixed": {"beta": 2.0}}, [3, 8], [1, 1]),
    ],
)
def test_data_with_no_maximum_are_refused(options, x, c):
    with pytest.raises(NoFiniteMaximumError):
        sp.Discretize(sp.Weibull).fit(x, c=c, **options)
